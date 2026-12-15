"""``algo_cfg.cuda_graph`` / ``compile_mode`` on PPO -- the guards, and that a replayed update
computes what the eager one does.

The update's steps are recorded one graph each and replayed per minibatch: the policy step, the
critic's, the epoch-0 statistics advances, the target actor's log-prob (target surrogates), the
exploration module's predictor step; the schedule (epochs, the ``predictor_update`` gate, the
KL-adaptive LR) stays on the host between the replays (``PPO._policy_epochs``). PPO's update is a
deterministic function of the acquired batch -- nothing is sampled inside it, and RND's keep-mask
generator is registered with its graph -- so recorded == eager is asked bit for bit over several
updates, with the rollouts seeded per update so both twins train on the same data.
"""

import math

import pytest
import torch
from fixtures import make_critic, make_lstm_critic, make_lstm_policy, make_policy, make_rnd_cfg
from helpers import end_rollout, rollout_step

from dex_rl.algos.dagger import DAgger
from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.buffers.slot_table import ReplayRules
from dex_rl.core.algorithm import PRE_STEP_PREFIX
from dex_rl.core.losses import Loss
from dex_rl.core.step_runner import Eager
from dex_rl.utils.optim import tensorize_lr

OBS_DIM, CRITIC_DIM, ACTION_DIM, N, T = 6, 10, 3, 8, 8

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="recording and capturable optimizers are CUDA-only"
)

#: What a recording needs of every optimizer it steps (the policy's, the critic's, RND's).
CAPTURABLE_ADAM = {"type": "torch.optim.Adam", "lr": 1e-3, "capturable": True, "fused": True}
PLAIN_ADAM = {"type": "torch.optim.Adam", "lr": 1e-3}
LAGGED_TARGET = dict(
    policy_surrogate="ppo_with_target",
    target_tau=0.5,
    target_update_freq=1,
    surrogate_clip="standard",
    target_ratio_clip=5.0,
)
HARD_SNAP_TARGET = dict(LAGGED_TARGET, target_tau=1.0)


def _build(
    cuda_graph: bool,
    device: str = "cuda",
    *,
    lstm: bool = False,
    critic: bool = True,
    exploration: bool = False,
    optimizer=None,
    critic_optimizer=None,
    rnd_optimizer=None,
    critic_minibatch: int = N * T // 2,
    replay=None,
    dist_ctx=None,
    cls: type[PPO] = PPO,
    **overrides,
) -> PPO:
    torch.manual_seed(0)
    seq = 4 if lstm else 1
    if lstm:
        policy = make_lstm_policy(OBS_DIM, ACTION_DIM, num_envs=N, lstm_units=16, mlp_units=[16])
        graph = (
            make_lstm_critic(CRITIC_DIM, num_envs=N, lstm_units=8, mlp_units=[8], device=device)
            if critic
            else None
        )
    else:
        policy = make_policy(OBS_DIM, ACTION_DIM, hidden_dims=[16, 16])
        graph = make_critic(CRITIC_DIM, device=device) if critic else None
    policy.to(device)
    critic_cfg = None
    if critic:
        critic_cfg = {
            "minibatch_size": critic_minibatch,
            "num_epochs": 1,
            "normalize_input": True,
            "optimizer": dict(critic_optimizer or CAPTURABLE_ADAM),
            "obs_specs": {"critic_obs": {"shape": [CRITIC_DIM], "dtype": "float32"}},
        }
    cfg = {
        "obs_shape": (OBS_DIM,),
        "action_shape": (ACTION_DIM,),
        "critic_obs_shape": (CRITIC_DIM,) if critic else None,
        "obs_keys_shapes": {"obs": (OBS_DIM,)},
        "num_envs": N,
        "device": device,
        "seq_length": seq,
        "minibatch_size": N * T // 2,
        "num_epochs": 2,
        "optimizer": dict(optimizer or CAPTURABLE_ADAM),
        "cuda_graph": cuda_graph,
        "normalization": {
            "obs": {"enabled": True, "clip": 5.0},
            "value": {
                "enabled": True,
                "mode": "running",
                "clip": 5.0,
                "update_from": "values_and_returns",
            },
            "advantage": {"enabled": True, "scope": "minibatch"},
        },
    }
    if exploration:
        rnd = make_rnd_cfg(OBS_DIM, predictor_update="every_epoch")
        rnd["optimizer"] = dict(rnd_optimizer or CAPTURABLE_ADAM)
        cfg["exploration"] = rnd
    if replay:
        cfg["replay"] = replay
    cfg.update(overrides)
    buffer = SlotBuffer(
        horizon=T,
        slots_per_round=N,
        device=device,
        replay_rules=ReplayRules.from_config(replay) if replay else None,
    )
    return cls(policy, buffer, cfg, critic=graph, critic_cfg=critic_cfg, dist_ctx=dist_ctx)


def _eager_twin(**kw) -> PPO:
    """The eager comparison run for a recorded one, with the SAME lr operand kind: the recorded
    optimizers hold a tensor lr, and torch's fused Adam rounds a device-scalar lr differently
    from a host float, so the twin's optimizers are tensorized too."""
    algo = _build(cuda_graph=False, **kw)
    for optimizer in algo.optimizers().values():
        tensorize_lr(optimizer)
    return algo


def _fill(algo: PPO, seed: int) -> None:
    """One seeded rollout: random observations, rewards and (never done) episodes."""
    torch.manual_seed(seed)
    device = algo.device
    has_critic = algo.critic is not None
    obs = {"obs": torch.randn(N, OBS_DIM, device=device)}
    for _ in range(T):
        critic_obs = torch.randn(N, CRITIC_DIM, device=device) if has_critic else None
        rollout_step(
            algo,
            obs,
            torch.randn(N, device=device),
            torch.zeros(N, dtype=torch.bool, device=device),
            critic_obs=critic_obs,
        )
        obs = {"obs": torch.randn(N, OBS_DIM, device=device)}
    end_rollout(algo, obs, torch.randn(N, CRITIC_DIM, device=device) if has_critic else None)


def _train_logs(algo: PPO, updates: int = 3) -> list[dict]:
    """``updates`` seeded rollouts and updates; every update's reported metrics, in order."""
    logs = []
    for update in range(updates):
        _fill(algo, seed=100 + update)
        logs.append(algo.update())
    return logs


def _train(algo: PPO, updates: int = 3) -> dict:
    return _train_logs(algo, updates)[-1]


def _params(module) -> dict[str, torch.Tensor]:
    """The module's parameters by name, as detached copies, compared tensor by tensor (a sum of
    parameters cannot establish equality)."""
    return {n: p.detach().clone() for n, p in module.named_parameters()}


def _assert_same(
    a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], *, rtol: float = 0.0, atol: float = 0.0
) -> None:
    """Every named parameter equal: bitwise by default, or within the elementwise tolerance a
    compiled case is documented to hold."""
    assert a.keys() == b.keys(), (sorted(a), sorted(b))
    for name in a:
        if rtol == 0.0 and atol == 0.0:
            assert torch.equal(a[name], b[name]), (name, (a[name] - b[name]).abs().max().item())
        else:
            torch.testing.assert_close(
                a[name], b[name], rtol=rtol, atol=atol, msg=lambda m, n=name: f"{n}: {m}"
            )


def _changed(before: dict[str, torch.Tensor], module) -> bool:
    after = _params(module)
    return any(not torch.equal(before[n], after[n]) for n in before)


def _assert_same_policy(a: PPO, b: PPO, **tol) -> None:
    _assert_same(_params(a.policy), _params(b.policy), **tol)


def _assert_same_critic(a: PPO, b: PPO, **tol) -> None:
    _assert_same(_params(a.critic.graph), _params(b.critic.graph), **tol)


def _recorded_steps(algo: PPO) -> list:
    """The recorded steps by method name (the recorder keys them by qualname: the shared steps
    are ``Algorithm.``'s, PPO's own ``PPO.``'s)."""
    return sorted(
        name.rsplit(".", 1)[-1] for name, r in algo.step_runner.mode.recorders.items() if r.captured
    )


# ---------------------------------------------------------------------------
# Absent, the feature does not exist; the steps are declared either way
# ---------------------------------------------------------------------------


def test_no_graph_is_built_when_the_flag_is_off():
    """The default path is structurally untouched: no recorder, no tensor lr, no optimizer
    requirement -- plain Adam on the CPU -- and the update reports what it always did, plus
    the steps' gradient norms."""
    algo = _build(cuda_graph=False, device="cpu", optimizer=PLAIN_ADAM, critic_optimizer=PLAIN_ADAM)
    logs = _train(algo, updates=1)

    assert algo.cuda_graph is False and algo.compile_mode is None
    assert (
        algo.step_runner.records is False and type(algo.step_runner.mode) is Eager
    )  # no recorder exists
    assert isinstance(algo.optimizer.param_groups[0]["lr"], float)
    for key in (
        "policy_loss",
        "value_loss",
        "kl",
        "critic_loss",
        "policy_grad_norm",
        "critic_grad_norm",
        "lr",
    ):
        assert key in logs and math.isfinite(logs[key]), key


def test_the_update_is_declared_as_optimizer_steps():
    """One optimizer step per optimizer, bound where its math lives: the policy's on the algorithm,
    the critic's on the critic, RND's on the module; the runner registers all three."""
    algo = _build(
        cuda_graph=False,
        device="cpu",
        exploration=True,
        optimizer=PLAIN_ADAM,
        critic_optimizer=PLAIN_ADAM,
    )
    assert set(algo.optimizer_steps) == {"policy", "critic", "rnd"}
    assert algo.policy_opt_step is algo.optimizer_steps["policy"]
    assert algo.critic.critic_opt_step is algo.optimizer_steps["critic"]
    assert algo.exploration.rnd_opt_step is algo.optimizer_steps["rnd"]
    assert algo.step_runner.optimizer_steps == list(algo.optimizer_steps.values())

    algo.close()
    assert algo.optimizer_steps == {}


def _spy_policy_step(algo: PPO) -> list:
    """Every ``(metrics, diagnostics)`` the bound policy step hands the schedule; the schedule looks
    the step up on the algorithm at call time."""
    seen: list = []
    real = algo.policy_opt_step

    def spy(batch):
        out = real(batch)
        seen.append(out)
        return out

    algo.policy_opt_step = spy
    return seen


def test_each_step_autocasts_per_its_owner_and_the_policy_step_hands_back_the_kl_inputs_detached():
    """Each owner's step declares that owner's own precision -- the policy's and the critic's can
    differ, RND runs fp32 -- and the policy step hands the schedule exactly the KL's inputs
    (``kl_snap``, ``log_prob_new``), detached, beside the registry's logs and the clip's metrics;
    DAgger's pure-BC step, which snapshots no distribution, hands back ``log_prob_new`` alone."""
    algo = _build(
        cuda_graph=False,
        device="cpu",
        exploration=True,
        optimizer=PLAIN_ADAM,
        critic_optimizer=PLAIN_ADAM,
        rnd_optimizer=PLAIN_ADAM,
    )
    assert algo.policy_opt_step.amp is algo.amp is False
    assert algo.critic.critic_opt_step.amp is algo.critic.amp
    assert algo.exploration.rnd_opt_step.amp is False
    assert algo.policy_opt_step.diagnostics == ("kl_snap", "log_prob_new")
    assert algo.critic.critic_opt_step.diagnostics == ("value_new", "returns")
    seen = _spy_policy_step(algo)
    _fill(algo, seed=1)
    algo.update()
    assert seen
    for metrics, out in seen:
        assert set(out) == {"kl_snap", "log_prob_new"}
        assert out["log_prob_new"].grad_fn is None
        assert isinstance(out["kl_snap"], dict) and out["kl_snap"]
        assert all(v.grad_fn is None for v in out["kl_snap"].values())
        assert {"policy_grad_norm", "policy_grad_skipped", "policy_loss"} <= set(metrics)
        assert set(metrics).isdisjoint(out)

    dagger = _build_dagger(False, device="cpu", actor_coef=0.0, critic=False, optimizer=PLAIN_ADAM)
    seen = _spy_policy_step(dagger)
    _fill(dagger, seed=1)
    dagger.update()
    assert seen and all(set(out) == {"log_prob_new"} for _, out in seen)


# ---------------------------------------------------------------------------
# Guards, all reachable without a GPU
# ---------------------------------------------------------------------------


def test_every_stepped_optimizer_is_under_the_contract():
    """The refusal names the optimizer whose block lacks the flags, before any device check."""
    with pytest.raises(ValueError, match=r"PPO\.optimizer.*capturable"):
        _build(cuda_graph=True, device="cpu", optimizer=PLAIN_ADAM)
    with pytest.raises(ValueError, match=r"Critic\.optimizer.*capturable"):
        _build(cuda_graph=True, device="cpu", critic_optimizer=PLAIN_ADAM)
    with pytest.raises(ValueError, match=r"RND\.optimizer.*capturable"):
        _build(cuda_graph=True, device="cpu", exploration=True, rnd_optimizer=PLAIN_ADAM)


def test_a_shorter_last_minibatch_is_refused_under_a_recording():
    """A batch that does not cut into whole minibatches (64 rows, minibatches of 24) is refused at
    bind under ``cuda_graph``, naming the block and the sizes that divide the batch: the shorter
    last minibatch would record every step a second time. The critic's schedule is held to the
    same; eagerly the shorter minibatch is fine, and a minibatch larger than the batch (one
    minibatch of the whole batch, one signature) passes the bind -- on CPU it then reaches the
    device check, the bind's last act, so the CPU job pins the refusal."""

    with pytest.raises(
        ValueError,
        match=r"algo_cfg\.minibatch_size=24 cuts the update's 64 rows into "
        r"minibatches of 24 and a shorter last one of 16.*\(16 or 32 rows\)",
    ):
        _build(cuda_graph=True, device="cpu", minibatch_size=24)
    with pytest.raises(ValueError, match=r"critic\.minibatch_size=40 .*\(32 or 64 rows\)"):
        _build(cuda_graph=True, device="cpu", minibatch_size=32, critic_minibatch=40)
    _build(cuda_graph=False, device="cpu", minibatch_size=24, critic_minibatch=40)
    with pytest.raises(ValueError, match="requires a CUDA device"):
        _build(cuda_graph=True, device="cpu", minibatch_size=128, critic_minibatch=96)


def test_a_retaining_replay_rule_is_refused_under_a_recording():
    """The fresh-row mask the normalizers advance over is a data-dependent gather. (A retaining
    rule needs a staleness-tolerant surrogate to compose at all; the recording is refused after
    that check, at the same bind.)"""
    with pytest.raises(ValueError, match="retaining replay rule KeepKUses"):
        _build(
            cuda_graph=True, device="cpu", replay={"retention": "KeepKUses(k=2)"}, **LAGGED_TARGET
        )


class _ClaimsPreStep(Loss):
    """A policy loss whose reported metric sits under the schedule's reserved prefix."""

    consumes = ("log_prob_new",)
    produces = (PRE_STEP_PREFIX + "loc",)

    def compute(self, log_prob_new):
        zero = log_prob_new.sum() * 0.0
        return zero, {PRE_STEP_PREFIX + "loc": zero.detach()}


class _NoSnapshot(PPO):
    """A PPO whose policy step has no pre-step snapshot, as with a head without stored
    distribution parameters (the KL then falls back to the log-prob estimator)."""

    def _snapshot_kl(self, batch, emb, context):
        return None


@pytest.mark.parametrize("cls", [PPO, _NoSnapshot])
def test_a_metric_under_the_pre_step_prefix_is_refused(cls):
    """The schedule pops every ``pre_step/*`` key of the policy step's output and writes it into the
    view, so a metric there is refused whether or not the step snapshotted the pre-step
    distribution -- without a snapshot nothing else would stop it reaching a view column."""
    algo = _build(
        cuda_graph=False, device="cpu", optimizer=PLAIN_ADAM, critic_optimizer=PLAIN_ADAM, cls=cls
    )
    algo.losses.add(_ClaimsPreStep(name="claims", apply_at="policy"))
    with pytest.raises(ValueError, match="reserved for the pre-step distribution parameters"):
        _train(algo, updates=1)


def test_the_cuda_device_check_comes_last():
    """With the optimizer contract met, a CPU run under cuda_graph fails on the device alone."""
    with pytest.raises(ValueError, match="requires a CUDA device"):
        _build(cuda_graph=True, device="cpu")


# ---------------------------------------------------------------------------
# Equivalence
# ---------------------------------------------------------------------------


@requires_cuda
def test_a_replayed_update_matches_the_eager_one():
    """Recorded == eager bit for bit over three updates, the eager-vs-eager control first: the
    parameters, and every update's reported metrics -- the later updates' included, where every
    step is a replay and what the schedule reports after the epochs (the critic's explained
    variance from the last minibatch's context) must come out of the replayed step."""
    eager, control, recorded = _eager_twin(), _eager_twin(), _build(cuda_graph=True)
    eager_logs, control_logs, recorded_logs = (
        _train_logs(algo) for algo in (eager, control, recorded)
    )
    _assert_same_policy(control, eager)
    _assert_same_policy(recorded, eager)
    _assert_same_critic(recorded, eager)
    for key in ("policy_loss", "kl", "critic_loss", "policy_grad_norm"):
        assert key in recorded_logs[-1] and math.isfinite(recorded_logs[-1][key]), key
    assert control_logs == eager_logs
    for update, (expected, replayed) in enumerate(zip(eager_logs, recorded_logs)):
        assert replayed == expected, update


@requires_cuda
def test_one_graph_per_step_recorded_once():
    """Four steps, one graph each in the runner's pool, recorded on the first update and replayed
    on every later minibatch and update; the recorders are the same objects afterwards."""
    algo = _build(cuda_graph=True)
    _train(algo, updates=1)
    assert _recorded_steps(algo) == [
        "_critic_stats_step",
        "_critic_step",
        "_obs_stats_step",
        "_policy_step",
    ]
    graphs = {name: r.graph for name, r in algo.step_runner.mode.recorders.items()}
    assert all(g is not None for g in graphs.values())
    _train(algo, updates=2)
    assert {name: r.graph for name, r in algo.step_runner.mode.recorders.items()} == graphs
    assert algo.step_runner.captured
    assert isinstance(algo.optimizer.param_groups[0]["lr"], torch.Tensor)


@requires_cuda
def test_the_recurrent_update_records():
    """LSTM policy + LSTM critic, ``seq_length`` 4: the per-window seeding inside the steps and the
    rollout state put back after, recorded == eager bit for bit."""
    eager, recorded = _eager_twin(lstm=True), _build(cuda_graph=True, lstm=True)
    for algo in (eager, recorded):
        _train(algo)
    _assert_same_policy(recorded, eager)
    _assert_same_critic(recorded, eager)
    # The rollout's live state survives the update (the collector resumes from it).
    assert torch.isfinite(recorded.policy.get_hidden_states()[0]).all()


@requires_cuda
@pytest.mark.parametrize("target", [LAGGED_TARGET, HARD_SNAP_TARGET], ids=["lagged", "hard_snap"])
def test_target_surrogates_record(target):
    """The target actor's log-prob is a step of its own: filled at epoch 0 (lagged deepcopy) or by
    the pre-pass (hard-snap, the live policy), gathered into the policy step's inputs."""
    eager, recorded = _eager_twin(**target), _build(cuda_graph=True, **target)
    for algo in (eager, recorded):
        _train(algo)
    assert "_target_log_prob_step" in _recorded_steps(recorded)
    _assert_same_policy(recorded, eager)


@requires_cuda
def test_the_exploration_module_records_with_the_update():
    """RND's predictor step inside the recording (its keep-mask generator registered with the
    graph, its rows gathered on the host), bit for bit against eager."""
    eager, recorded = _eager_twin(exploration=True), _build(cuda_graph=True, exploration=True)
    for algo in (eager, recorded):
        logs = _train(algo)
    assert "_exploration_step" in _recorded_steps(recorded)
    _assert_same_policy(recorded, eager)
    _assert_same(_params(recorded.exploration.predictor), _params(eager.exploration.predictor))
    assert "rnd_predictor_loss" in logs


@requires_cuda
def test_the_legacy_kl_schedule_is_followed_under_a_recording():
    """The ``legacy`` KL-adaptive LR decides per minibatch from the recorded step's KL output and
    writes the tensor lr in place; the replayed steps read it. Same LR trajectory as eager."""
    sched = {
        "lr_scheduler": {
            "type": "dex_rl.utils.lr_scheduler.AdaptiveLRScheduler",
            "kl_threshold": 1e-6,
            "schedule_type": "legacy",
            "lr_min": 1e-6,
            "lr_max": 1e-2,
        }
    }
    eager, recorded = _eager_twin(**sched), _build(cuda_graph=True, **sched)
    for algo in (eager, recorded):
        logs = _train(algo)
    assert logs["lr"] != CAPTURABLE_ADAM["lr"]  # the schedule moved it
    assert float(recorded.optimizer.param_groups[0]["lr"]) == float(
        eager.optimizer.param_groups[0]["lr"]
    )
    _assert_same_policy(recorded, eager)


@requires_cuda
def test_compile_composes_with_the_recording():
    """``compile_mode: default`` alone stays at compile's noise floor against eager; with
    ``cuda_graph`` the compiled forward is what the graph records."""
    eager = _eager_twin()
    compiled = _eager_twin(compile_mode="default")
    both = _build(cuda_graph=True, compile_mode="default")
    for algo in (eager, compiled, both):
        _train(algo)
    for algo in (compiled, both):  # the elementwise floor the compiled off-policy cases hold
        _assert_same_policy(algo, eager, rtol=1e-4, atol=1e-3)
        _assert_same_critic(algo, eager, rtol=1e-4, atol=1e-3)
    assert both.step_runner.captured


def _force_overflow(scaler) -> None:
    """Every fp16 gradient overflows at this scale, so the scaler refuses every step."""
    if scaler._scale is None:  # unused yet: the lazy init reads _init_scale
        scaler._init_scale = 2.0**40
    else:
        scaler.update(new_scale=2.0**40)


@requires_cuda
def test_a_refused_step_reports_the_skip_and_a_zero_norm():
    """fp16 AMP: the GradScaler refuses the steps whose gradients overflow (its probes at init_scale
    and at every growth) and leaves their norm non-finite by design; a metric that is non-finite by
    design would trip the training loop's guard on a healthy run (the dextrah student and the ant
    CI tier, both ``--amp``, died on it). So a step reports ``<name>_grad_skipped`` (1.0 when
    refused) and ``<name>_grad_norm`` reads 0 on a refused step: at a scale nothing survives every
    step is a refusal, at the shipped scale every reported value is finite."""
    algo = _build(
        cuda_graph=False,
        amp=True,
        amp_dtype="fp16",
        optimizer=PLAIN_ADAM,
        critic_optimizer=PLAIN_ADAM,
    )
    assert algo.policy_opt_step.scaled and algo.critic.critic_opt_step.scaled
    _force_overflow(algo.policy_opt_step.scaler)
    _force_overflow(algo.critic.critic_opt_step.scaler)
    logs = _train(algo, updates=1)
    assert logs["policy_grad_skipped"] == 1.0 and logs["critic_grad_skipped"] == 1.0
    assert logs["policy_grad_norm"] == 0.0 and logs["critic_grad_norm"] == 0.0
    shipped = _build(
        cuda_graph=False,
        amp=True,
        amp_dtype="fp16",
        optimizer=PLAIN_ADAM,
        critic_optimizer=PLAIN_ADAM,
    )
    logs = _train(shipped, updates=2)
    assert 0.0 <= logs["policy_grad_skipped"] <= 1.0 and 0.0 <= logs["critic_grad_skipped"] <= 1.0
    assert all(math.isfinite(v) for v in logs.values()), logs
    plain = _build(cuda_graph=False, optimizer=PLAIN_ADAM, critic_optimizer=PLAIN_ADAM)
    logs = _train(plain, updates=1)
    assert logs["policy_grad_skipped"] == 0.0 and logs["policy_grad_norm"] > 0.0


@requires_cuda
def test_restore_after_a_recording_is_refused():
    algo = _build(cuda_graph=True)
    state = algo.checkpoint_state()
    algo.restore_checkpoint(state)  # before the first update: fine
    _train(algo, updates=1)
    with pytest.raises(RuntimeError, match="after a recorded update"):
        algo.restore_checkpoint(state)


@requires_cuda
def test_close_retires_the_graphs():
    algo = _build(cuda_graph=True)
    _train(algo, updates=1)
    algo.close()
    assert algo.step_runner.mode.recorders == {} and algo.optimizer_steps == {}


# ---------------------------------------------------------------------------
# DAgger: the same steps and schedule (BC + PPO losses, the critic's epochs)
# ---------------------------------------------------------------------------


@requires_cuda
def test_the_fused_steps_under_cudagraph_trees_survive_the_minibatch_boundaries():
    """PPO's gradient step is a minibatch, so ``compile_mode: reduce-overhead`` declares a
    cudagraph-tree boundary per minibatch; with fused Adam (the device-side protocol) the policy
    and critic steps kept their gradients in place across it, as a recording must, and the second
    minibatch's zero touched an overwritten tree output when gradients outlived the compiled step. The zeroing
    follows the mode now: two updates of two epochs run and report finite norms."""
    from dex_rl.core.optimizer_step import DeviceSideStep

    torch._dynamo.reset()
    algo = _build(cuda_graph=False, compile_mode="reduce-overhead")
    assert (
        type(algo.policy_opt_step.protocol) is DeviceSideStep
        and not algo.step_runner.keeps_gradients
    )
    logs = _train(algo, updates=2)
    for key in ("policy_grad_norm", "critic_grad_norm"):
        assert math.isfinite(float(logs[key])), key
    assert float(logs["policy_grad_skipped"]) == 0 and float(logs["critic_grad_skipped"]) == 0


def test_networks_lists_every_learner_net_whatever_share_networks_selects():
    """``share_networks`` selects what IPC syncs to the rollout side; ``networks()`` is what the
    runner reads for the modules its steps mutate -- the recording's snapshot, the networks a
    distributed recording compiles in place -- so narrowing the one must not narrow the other:
    with ``share_networks: [model]`` the critic's graph stays in ``networks()``, for PPO and
    DAgger alike."""
    ppo = _build(
        cuda_graph=False,
        device="cpu",
        optimizer=PLAIN_ADAM,
        critic_optimizer=PLAIN_ADAM,
        share_networks=["model"],
    )
    assert set(ppo.networks_for_sharing()) == {"model"}
    assert set(ppo.networks()) == {"model", "central_value_net"}
    assert ppo.networks()["central_value_net"] is ppo.critic.graph
    dagger = _build_dagger(False, device="cpu", share_networks=["model"])
    assert set(dagger.networks_for_sharing()) == {"model"}
    assert set(dagger.networks()) == {"model", "central_value_net"}
    assert dagger.networks()["central_value_net"] is dagger.critic.graph


def _build_dagger(
    cuda_graph: bool,
    device: str = "cuda",
    *,
    actor_coef: float = 1.0,
    critic: bool = True,
    dist_ctx=None,
    freeze_blocks: tuple[str, ...] = (),
    optimizer=None,
    **algo_cfg,
) -> DAgger:
    """A DAgger with a frozen teacher: BC + PPO at ``actor_coef`` 1 (the PPO losses, the KL and the
    writeback are active) with an asymmetric critic, or pure BC at 0. ``freeze_blocks`` names the
    student's blocks frozen before construction, as ``freeze: true`` in a block config does."""
    torch.manual_seed(0)
    student = make_policy(OBS_DIM, ACTION_DIM, hidden_dims=[16, 16]).to(device)
    for name in freeze_blocks:
        student.blocks[name].freeze()
    teacher = make_policy(OBS_DIM, ACTION_DIM, hidden_dims=[32]).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    critic_cfg = None
    if critic:
        critic_cfg = {
            "minibatch_size": N * T // 2,
            "num_epochs": 1,
            "normalize_input": True,
            "optimizer": dict(CAPTURABLE_ADAM),
            "obs_specs": {"critic_obs": {"shape": [CRITIC_DIM], "dtype": "float32"}},
        }
    cfg = {
        "obs_shape": (OBS_DIM,),
        "action_shape": (ACTION_DIM,),
        "critic_obs_shape": (CRITIC_DIM,) if critic else None,
        "num_envs": N,
        "device": device,
        "minibatch_size": N * T // 2,
        "num_epochs": 2,
        "actor_coef": actor_coef,
        "optimizer": dict(optimizer or CAPTURABLE_ADAM),
        "cuda_graph": cuda_graph,
        "normalization": {"obs": {"enabled": True, "clip": 5.0}},
        **algo_cfg,
    }
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device=device)
    return DAgger(
        student,
        buffer,
        cfg,
        teacher_policy=teacher,
        critic=make_critic(CRITIC_DIM, device=device) if critic else None,
        critic_cfg=critic_cfg,
        dist_ctx=dist_ctx,
    )


def test_a_freeze_schedule_is_refused_at_construction_under_a_recording():
    """DAgger's ``algo_cfg.warmup`` makes blocks trainable at a later update; a replay re-runs the
    kernels it recorded, so the refusal fires at construction (the bind, where every refusal is
    reachable without a GPU -- this test runs on CPU), naming the schedule -- not at the transition
    update after the first recording. Eagerly the schedule runs."""
    with pytest.raises(
        ValueError, match=r"freeze schedule on policy that advances after update 0 .*updates \[2\]"
    ):
        _build_dagger(True, device="cpu", warmup={"encoder": 2})
    _build_dagger(False, device="cpu", warmup={"encoder": 2})


def test_a_block_the_config_froze_stays_frozen_eagerly_under_a_warmup_schedule():
    """With ``algo_cfg.warmup`` set, DAgger declares its trainable set eagerly as well, so a block
    the config froze (``freeze: true``) and the schedule does not name stays frozen -- the earlier
    closed union un-froze it at update 0. Pure BC on CPU with the action head scheduled from update
    0 (an entry of 0 still declares the set): the frozen encoder untouched and still frozen after
    two updates, the action head trained."""
    algo = _build_dagger(
        False,
        device="cpu",
        actor_coef=0.0,
        critic=False,
        freeze_blocks=("encoder",),
        optimizer=PLAIN_ADAM,
        warmup={"action_head": 0},
    )
    encoder = algo.policy.blocks["encoder"]
    before = [p.detach().clone() for p in encoder.parameters()]
    policy_before = _params(algo.policy)
    _train(algo, updates=2)
    assert encoder.is_frozen and all(
        torch.equal(a, b) for a, b in zip(before, encoder.parameters())
    )
    assert _changed(policy_before, algo.policy)  # the declared head trained


@requires_cuda
def test_a_block_the_config_froze_stays_frozen_under_a_recording():
    """A recording declares DAgger's trainable set in place of DDP's per-iteration search; a block
    the config froze (``freeze: true``, here ``Block.freeze()`` before construction) stays out of
    that set, so recorded and eager train the same network: the frozen encoder untouched and still
    frozen in both, the heads trained."""
    eager, recorded = (
        _build_dagger(cuda_graph, actor_coef=0.0, critic=False, freeze_blocks=("encoder",))
        for cuda_graph in (False, True)
    )
    for optimizer in eager.optimizers().values():  # the recorded twin's lr operand kind
        tensorize_lr(optimizer)
    for algo in (eager, recorded):
        encoder = algo.policy.blocks["encoder"]
        before = [p.detach().clone() for p in encoder.parameters()]
        policy_before = _params(algo.policy)
        _train(algo, updates=2)
        assert encoder.is_frozen and all(
            torch.equal(a, b) for a, b in zip(before, encoder.parameters())
        ), algo.cuda_graph
        assert _changed(policy_before, algo.policy), algo.cuda_graph  # the rest trained
    _assert_same_policy(recorded, eager)


@requires_cuda
def test_dagger_records_its_update():
    eager, recorded = _build_dagger(False), _build_dagger(True)
    for optimizer in eager.optimizers().values():
        tensorize_lr(optimizer)
    for algo in (eager, recorded):
        logs = _train(algo)
    assert _recorded_steps(recorded) == [
        "_critic_stats_step",
        "_critic_step",
        "_obs_stats_step",
        "_policy_step",
    ]
    _assert_same_policy(recorded, eager)
    _assert_same_critic(recorded, eager)
    for key in ("bc_loss", "policy_loss", "kl", "critic_loss"):
        assert key in logs and math.isfinite(logs[key]), key


@requires_cuda
@pytest.mark.parametrize("actor_coef", [0.0, 1.0])
def test_dagger_declares_its_trainable_set_under_a_recording(actor_coef):
    """Under ``cuda_graph`` DAgger's policy wrap declares its trainable set -- every block from
    update 0, the value head left out under pure BC, where no loss reaches it -- with DDP's static
    graph in place of the per-iteration search for unused parameters, whose host-side used-map no
    recording can hold; eager DAgger keeps the search (the wrap is DDP's only on several ranks, the
    declaration and the freeze apply on one)."""
    recorded, eager = (
        _build_dagger(True, actor_coef=actor_coef),
        _build_dagger(False, actor_coef=actor_coef),
    )
    cfg = recorded.distributed_config("policy")
    assert cfg.static_graph and not cfg.find_unused_parameters
    assert all(tm.finetune_after == 0 for tm in cfg.trainable_modules)
    value_head = recorded.policy._value_head
    assert (any(tm.module is value_head for tm in cfg.trainable_modules)) is (actor_coef > 0)
    assert any(p.requires_grad for p in value_head.parameters()) is (actor_coef > 0)
    assert eager.distributed_config("policy").find_unused_parameters
    assert all(p.requires_grad for p in eager.policy.parameters())
