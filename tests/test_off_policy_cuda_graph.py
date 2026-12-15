"""``algo_cfg.cuda_graph`` — the guards, and that a replayed gradient step computes what eager does.

The recording covers every step of the gradient step, one graph each in one memory pool: the critic
step (the exploration module's predictor update and bonus, the critic update) every gradient step,
the actor step (the actor and temperature updates) every ``policy_delay`` gradient steps, the trunk
step, the target step (the Polyak moves) every ``target.update_freq`` gradient steps; the cadence
decisions stay on the host between the replays (``dex_rl.core.step_runner``). Opt-in because whether
it pays is a property of the operating point: 2.3x on the shadow-hand SAC config at ``batch_size``
16384 with ``compile_mode: default`` (5.05 ms a step), more where the step is host-bound.
"""
import copy

import pytest
import torch
from fixtures import fill_replay, make_off_policy, make_q_critic_cfg, make_recurrent_off_policy

from dex_rl.algos.exploration.base import IntrinsicRewardModule
from dex_rl.core.step_runner import Eager
from dex_rl.core.types import TensorSpec

OBS_DIM, ACTION_DIM, NUM_ENVS = 6, 3, 4

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="recording and capturable optimizers are CUDA-only"
)

#: What a recording needs of every optimizer it steps: `capturable` so Adam's step counter
#: lives on device, `fused` so the non-finite skip resolves from a tensor rather than a host
#: read a recording forbids.
CAPTURABLE_ADAM = {"type": "torch.optim.Adam", "lr": 1e-3, "capturable": True, "fused": True}
#: SAC's temperature is stepped inside the recording too, so its optimizer is under the contract.
CAPTURABLE_ENTROPY = {
    "enabled": True,
    "tune": True,
    "init_alpha": 0.2,
    "target_entropy": None,
    "n_step_correction": "none",
    "alpha_max": None,
    "optimizer": dict(CAPTURABLE_ADAM),
}


def _build(cuda_graph: bool, device: str = "cuda", q_optimizer=None, **overrides):
    torch.manual_seed(0)
    # Every step inside the recording has a capturable optimizer: `optimizer` is the actor's,
    # `q_optimizer` the critic's, the entropy block's the temperature's (SAC).
    overrides.setdefault("optimizer", dict(CAPTURABLE_ADAM))
    if overrides.get("policy_loss", "sac") == "sac":
        overrides.setdefault("entropy", copy.deepcopy(CAPTURABLE_ENTROPY))
    algo, _, buffer = make_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, device=device, batch_size=64,
        gradient_steps=1, capacity_per_env=256, cuda_graph=cuda_graph,
        q_optimizer=dict(q_optimizer or CAPTURABLE_ADAM), **overrides)
    fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=64, device=device)
    return algo


def _eager_twin(**overrides):
    """The eager comparison run for a recorded one, with the SAME lr operand kind: the recorded
    optimizers hold a tensor lr, and torch's fused Adam rounds a device-scalar lr differently from a
    host float (~5e-7 on these checksums), so the twin's optimizers are tensorized too. An eager run
    keeps a float lr otherwise (``test_the_tensor_lr_exists_only_under_capture``)."""
    from dex_rl.utils.optim import tensorize_lr
    algo = _build(cuda_graph=False, **overrides)
    for optimizer in algo.optimizers().values():
        tensorize_lr(optimizer)
    return algo


def _recorded_steps(algo) -> list:
    """The steps recorded so far, by name."""
    return sorted(
        name.removeprefix("OffPolicy._")
        for name, r in algo.step_runner.mode.recorders.items()
        if r.captured
    )


def _critic_checksum(algo) -> torch.Tensor:
    """A sum of the critic's parameters: enough to see them MOVE between updates, never to call
    two sets equal (that is :func:`_assert_same`)."""
    return torch.cat([p.detach().flatten()
                      for p in algo.q_critic.parameters()]).sum()


def _actor_checksum(algo) -> torch.Tensor:
    return torch.cat([p.detach().flatten()
                      for p in algo._actor_parameters()]).sum()


def _critic_params(algo) -> list[torch.Tensor]:
    return [p.detach().clone() for p in algo.q_critic.parameters()]


def _actor_params(algo) -> list[torch.Tensor]:
    return [p.detach().clone() for p in algo._actor_parameters()]


def _trunk_params(algo) -> list[torch.Tensor]:
    return [p.detach().clone() for p in algo._trunk.parameters()]


def _predictor_params(algo) -> list[torch.Tensor]:
    return [p.detach().clone() for p in algo.exploration.predictor.parameters()]


def _assert_same(a, b, msg: str, *, rtol: float = 0.0, atol: float = 0.0) -> None:
    """Every parameter tensor of ``a`` equals its counterpart in ``b``: bitwise by default, or
    within the elementwise tolerance a compiled case is documented to hold."""
    assert len(a) == len(b), (msg, len(a), len(b))
    for i, (x, y) in enumerate(zip(a, b)):
        if rtol == 0.0 and atol == 0.0:
            gap = (x - y).abs().max().item()
            assert torch.equal(x, y), f"{msg} (parameter {i}, max |diff| {gap:.3e})"
        else:
            torch.testing.assert_close(
                x, y, rtol=rtol, atol=atol, msg=lambda m, i=i: f"{msg} (parameter {i}): {m}"
            )


def _finite(logs, *keys) -> None:
    for key in keys:
        assert key in logs, f"the recorded update lost {key}"
        assert torch.isfinite(torch.tensor(float(logs[key]))), f"{key} not finite"


# ---------------------------------------------------------------------------
# Absent, the feature does not exist
# ---------------------------------------------------------------------------

def test_no_graph_is_built_when_the_flag_is_off():
    """The default path must be structurally untouched — no recorder, no static buffers, no
    tensor lr, and none of the optimizer requirements a recording imposes."""
    algo = _build(cuda_graph=False, device="cpu")
    algo.update()

    assert algo.cuda_graph is False
    assert algo.step_runner.records is False and not algo.step_runner.captured
    assert type(algo.step_runner.mode) is Eager  # no recorder exists
    assert isinstance(algo.optimizer.param_groups[0]["lr"], float)


# ---------------------------------------------------------------------------
# Equivalence
# ---------------------------------------------------------------------------

_DETERMINISTIC_TD3 = dict(
    policy_loss="td3",
    target={
        "tau": 0.05,
        "update_freq": 1,
        "reduction": "min",
        "policy_source": "lagged",
        "action_noise": None,
    },
)


@requires_cuda
def test_a_replayed_update_matches_the_eager_one():
    """The property a recording has to have: replaying computes what running it did.

    TD3 with mode actions and no smoothing noise makes the critic context a
    deterministic function of the batch, so a difference means what it says —
    under SAC the reparameterized sample would differ between the two and prove
    nothing. The eager-vs-eager control runs first: without it a failure cannot
    separate "recording changed the numbers" from "the RNG advanced between the
    two runs".

    **The seed is pinned before every update, not once before the loop.** A
    recorded run is not seed-comparable to an eager one over a sequence —
    ``torch.cuda.graph`` registers the generator and a replay advances the
    philox offset on its own schedule, so from the second update the two draw
    different batches out of the replay ring and diverge for that reason alone.
    ``compile_mode`` carries the same caveat for the same kind of reason. Seeding
    per update holds the inputs equal and asks the only question the recording is
    responsible for: given this batch and this state, does a replay compute what
    the eager step computes. Written the other way round, this test measured RNG
    drift and read it as a recording defect.
    """
    eager = _eager_twin(**_DETERMINISTIC_TD3)
    control = _eager_twin(**_DETERMINISTIC_TD3)
    recorded = _build(cuda_graph=True, **_DETERMINISTIC_TD3)

    for update in range(5):
        for algo in (eager, control, recorded):
            torch.manual_seed(100 + update)
            algo.update()

    _assert_same(
        _critic_params(control),
        _critic_params(eager),
        "two eager algorithms from one seed disagree, so the comparison below cannot "
        "attribute a difference to the recording",
    )
    _assert_same(
        _critic_params(recorded),
        _critic_params(eager),
        "the recorded critic update moved the weights elsewhere",
    )
    # The actor is in the recording too, so it is checked too: a critic-only assertion
    # would pass with the actor step computing anything at all.
    _assert_same(
        _actor_params(control),
        _actor_params(eager),
        "the eager control's actor disagrees; see above",
    )
    _assert_same(
        _actor_params(recorded),
        _actor_params(eager),
        "the recorded actor update moved the weights elsewhere",
    )
    assert recorded.step_runner.captured, "nothing was recorded, so this compared eager to eager"
    # The fixture's TD3 (no shared trunk) records three steps, whatever the cadences.
    assert _recorded_steps(recorded) == ["actor_step", "critic_step", "target_step"]


@requires_cuda
def test_the_window_reduction_is_recorded_with_the_critic_step():
    """The critic step's graph reads the drawn rows -- the ``(B, n_step)`` reward window and the
    boundary the draw found -- not a target reduced on the host before the replay: the
    discounting, the bootstrap mask and the reward transform are recorded with the step and
    replay on whatever rows the next gradient step stages."""
    algo = _build(cuda_graph=True, n_step=2, policy_loss="td3", policy_delay=1)
    algo.update()
    statics = {name: shape for name, shape, _, _ in algo.step_runner.mode.static_buffers}
    assert statics["reward"] == (64, 2)
    assert statics["window_steps"] == statics["window_terminated"] == (64,)
    assert not {"nstep_reward", "discount", "bootstrap_mask"} & set(statics)
    assert "critic_step" in _recorded_steps(algo)


@requires_cuda
@pytest.mark.parametrize("policy_delay", [1, 2])
def test_one_graph_is_recorded_per_step_whatever_the_cadence(policy_delay):
    """A step holds no host-side decision, so it records once; the cadence (actor step yes/no)
    is decided between the replays and changes which graphs replay, not how many exist. All of
    them record into the runner's one memory pool."""
    algo = _build(cuda_graph=True, policy_delay=policy_delay, **_DETERMINISTIC_TD3)
    algo.update()
    first = {name: r.graph for name, r in algo.step_runner.mode.recorders.items()}
    for _ in range(3):
        algo.update()
    recorders = algo.step_runner.mode.recorders
    assert _recorded_steps(algo) == ["actor_step", "critic_step", "target_step"]
    assert all(recorders[name].graph is graph for name, graph in first.items()), (
        "a step re-recorded"
    )
    assert {r.graph.pool() for r in recorders.values()} == {algo.step_runner.mode.pool()}


COSINE = {"type": "torch.optim.lr_scheduler.CosineAnnealingLR"}


def _scheduled_critic_cfg():
    q_cfg = make_q_critic_cfg(OBS_DIM, ACTION_DIM, hidden_dims=(32, 32), lr=1e-3)
    q_cfg["lr_scheduler"] = dict(COSINE)
    return q_cfg


@requires_cuda
def test_a_replayed_update_follows_the_learning_rate_schedule():
    """A recorded launch keeps the lr it was recorded with unless the lr is a tensor the
    kernel reads at replay; a replay that kept its first lr would leave the eager twin by
    the second update. Both scheduled optimizers are checked."""
    build = lambda cuda_graph: _build(  # noqa: E731
        cuda_graph,
        num_updates=8,
        lr_scheduler=dict(COSINE),
        q_critic_cfg=_scheduled_critic_cfg(),
        **_DETERMINISTIC_TD3,
    )
    from dex_rl.utils.optim import tensorize_lr

    eager, recorded = build(False), build(True)
    tensorize_lr(eager.optimizer)  # same lr operand kind as the recorded twin
    tensorize_lr(eager.q_critic.optimizer)  # (see _eager_twin)
    assert eager.lr_scheduler is not None and eager.q_critic.lr_scheduler is not None

    lr_seen = []
    for update in range(5):
        for algo in (eager, recorded):
            torch.manual_seed(100 + update)
            result = algo.update()
        assert isinstance(result["lr"], float), "the tensor lr must not leak into the metrics"
        lr_seen.append(result["lr"])

    # Cosine over eight updates, five taken: every compared step ran at a different rate.
    assert all(a > b for a, b in zip(lr_seen, lr_seen[1:])) and lr_seen[-1] > 0.0, \
        f"the schedule did not decay as expected: {lr_seen}"
    _assert_same(
        _critic_params(recorded),
        _critic_params(eager),
        "the recorded critic update did not follow the schedule",
    )
    _assert_same(
        _actor_params(recorded),
        _actor_params(eager),
        "the recorded actor update did not follow the schedule",
    )


LINEAR = {"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler", "num_updates": 8, "lr_min": 1e-5}


@requires_cuda
def test_a_replayed_update_follows_a_dex_rl_schedule_too():
    """dex-rl's own schedulers write through ``set_lr``, which fills a tensor lr in place; the
    replayed step must read the decayed value exactly as the eager twin does. Both scheduled
    optimizers (actor and critic) run ``LinearLRScheduler`` here."""
    q_cfg = make_q_critic_cfg(OBS_DIM, ACTION_DIM, hidden_dims=(32, 32), lr=1e-3)
    q_cfg["lr_scheduler"] = dict(LINEAR)
    build = lambda cuda_graph: _build(  # noqa: E731
        cuda_graph,
        num_updates=8,
        lr_scheduler=dict(LINEAR),
        q_critic_cfg=q_cfg,
        **_DETERMINISTIC_TD3,
    )
    from dex_rl.utils.lr_scheduler import LinearLRScheduler
    from dex_rl.utils.optim import tensorize_lr

    eager, recorded = build(False), build(True)
    tensorize_lr(eager.optimizer)  # same lr operand kind as the recorded twin
    tensorize_lr(eager.q_critic.optimizer)  # (see _eager_twin)
    assert isinstance(recorded.lr_scheduler, LinearLRScheduler)
    assert isinstance(recorded.q_critic.lr_scheduler, LinearLRScheduler)

    lr_seen = []
    for update in range(5):
        for algo in (eager, recorded):
            torch.manual_seed(100 + update)
            result = algo.update()
        assert isinstance(result["lr"], float), "the tensor lr must not leak into the metrics"
        lr_seen.append(result["lr"])
    # Linear over eight updates, five taken: every compared step ran at a different rate, and the
    # tensor the recorded launch reads holds the scheduler's value.
    assert all(a > b for a, b in zip(lr_seen, lr_seen[1:])) and lr_seen[-1] > LINEAR["lr_min"], (
        f"the schedule did not decay as expected: {lr_seen}"
    )
    device_lr = recorded.optimizer.param_groups[0]["lr"]
    assert isinstance(device_lr, torch.Tensor) and float(device_lr) == pytest.approx(lr_seen[-1])
    _assert_same(
        _critic_params(recorded),
        _critic_params(eager),
        "the recorded critic update did not follow the schedule",
    )
    _assert_same(
        _actor_params(recorded),
        _actor_params(eager),
        "the recorded actor update did not follow the schedule",
    )


@requires_cuda
def test_replays_keep_training_rather_than_repeating_one_step():
    """A graph replays fixed kernels over fixed buffers, so the failure to rule
    out is a step that reruns stale inputs: the critic would still move, just
    identically every time."""
    algo = _build(cuda_graph=True)
    seen = []
    for _ in range(4):
        algo.update()
        seen.append(_critic_checksum(algo).item())

    deltas = [b - a for a, b in zip(seen, seen[1:])]
    assert all(d != 0.0 for d in deltas), "the critic stopped moving"
    assert len(set(deltas)) == len(deltas), \
        "every replay moved the critic by the same amount — stale static inputs"


# ---------------------------------------------------------------------------
# The shared trunk: zeroed once, accumulated across both backwards, stepped once -- in the graph
# ---------------------------------------------------------------------------

_TRUNK_TD3 = dict(_DETERMINISTIC_TD3, shared_trunk=True, trunk_optimizer=dict(CAPTURABLE_ADAM))


@requires_cuda
@pytest.mark.parametrize("detach", [True, False])
def test_a_shared_trunk_replays_what_eager_computes(detach):
    """The trunk's gradient accumulates across the critic and (when not detached) the actor
    backward and is stepped once at the end of the body; recorded, that is one graph doing all of
    it. Pinned bitwise against the eager twin on the trunk, the critic and the actor."""
    cfg = dict(_TRUNK_TD3, shared_trunk=detach)
    eager, recorded = _eager_twin(**cfg), _build(cuda_graph=True, **cfg)
    assert recorded.trunk_opt_step is not None
    for update in range(4):
        for algo in (eager, recorded):
            torch.manual_seed(100 + update)
            algo.update()
    for name, params in (
        ("trunk", _trunk_params),
        ("critic", _critic_params),
        ("actor", _actor_params),
    ):
        _assert_same(params(recorded), params(eager), f"the recorded step moved the {name}")
    assert recorded.step_runner.captured
    logs = recorded.update()
    _finite(logs, "trunk_grad_norm", "critic_grad_norm", "q_loss")


def test_a_recording_needs_the_trunk_optimizer_capturable_too():
    with pytest.raises(ValueError, match=r"OffPolicy\.trunk_optimizer.*capturable"):
        _build(cuda_graph=True, device="cpu", **dict(_TRUNK_TD3, trunk_optimizer=None))


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

def test_an_optimizer_without_capturable_is_rejected():
    """Torch cannot record Adam's step when its counter lives on the host. It
    says so itself, but only once the run reaches its first gradient step."""
    with pytest.raises(ValueError, match=r"q_critic\.optimizer.*capturable"):
        _build(cuda_graph=True, device="cpu",
               q_optimizer={"type": "torch.optim.Adam", "lr": 1e-3})


def test_an_optimizer_without_fused_is_rejected():
    """The recorded body writes its non-finite verdict into a ``found_inf``
    tensor on the optimizer, a pair only the fused step consumes. An unfused
    step receives it and dies on torch's bare ``assert grad_scale is None and
    found_inf is None`` at the first gradient step, after the simulator has
    booted — so the misconfiguration is named at construction instead. Unfused
    capturable Adam builds on CPU, which keeps this guard in CPU-only CI."""
    capturable_only = {"type": "torch.optim.Adam", "lr": 1e-3, "capturable": True}
    with pytest.raises(ValueError, match=r"q_critic\.optimizer.*fused"):
        _build(cuda_graph=True, device="cpu",
               q_optimizer=dict(capturable_only),
               optimizer=dict(capturable_only))


def test_the_temperature_optimizer_is_under_the_same_contract():
    """SAC's ``log α`` is stepped inside the recording, so ``entropy.optimizer`` must be
    capturable + fused like the others; named as the temperature's."""
    entropy = dict(
        copy.deepcopy(CAPTURABLE_ENTROPY), optimizer={"type": "torch.optim.Adam", "lr": 1e-3}
    )
    with pytest.raises(ValueError, match=r"alpha_optimizer.*capturable"):
        _build(cuda_graph=True, device="cpu", entropy=entropy)


def test_a_cudagraph_compile_mode_is_rejected():
    """`reduce-overhead` is cudagraph trees; recording them inside this graph
    fails with an opaque CUDA error, so it is refused up front."""
    with pytest.raises(ValueError, match="cudagraph"):
        _build(cuda_graph=True, device="cpu", compile_mode="reduce-overhead", **_DETERMINISTIC_TD3)


def test_capture_requires_a_cuda_device():
    """Every other prerequisite is validated at construction; the device was the one that
    waited for `torch.cuda.Stream()` after the simulator had booted. Checked last -- the bind
    of the optimizer steps ends with it -- so the optimizer/compile guards above stay
    individually reachable without a GPU."""
    with pytest.raises(ValueError, match="requires a CUDA device"):
        _build(cuda_graph=True, device="cpu")


def _build_recurrent(cuda_graph: bool, *, tensor_lr: bool = False, **overrides):
    """LSTM actor + LSTM critic on CUDA, every optimizer under the recording's contract; the
    eager twins take the tensor lr for the same reason ``_eager_twin`` does."""
    from dex_rl.utils.optim import tensorize_lr

    torch.manual_seed(0)
    overrides.setdefault("optimizer", dict(CAPTURABLE_ADAM))
    if overrides.get("policy_loss", "sac") == "sac":
        overrides.setdefault("entropy", copy.deepcopy(CAPTURABLE_ENTROPY))
    algo, _, buffer = make_recurrent_off_policy(
        OBS_DIM,
        ACTION_DIM,
        NUM_ENVS,
        device="cuda",
        batch_size=8,
        gradient_steps=1,
        capacity_per_env=128,
        cuda_graph=cuda_graph,
        q_optimizer=dict(CAPTURABLE_ADAM),
        **overrides,
    )
    if tensor_lr:
        for optimizer in algo.optimizers().values():
            tensorize_lr(optimizer)
    fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=128, device="cuda")
    return algo


@requires_cuda
@pytest.mark.parametrize(
    "state_init, critic_state_init, burn_in",
    [("stored", "zero", 4), ("zero", "stored", 4), ("stored", "zero", 0)],
)
def test_a_recorded_recurrent_update_computes_what_eager_does(
    state_init, critic_state_init, burn_in
):
    """LSTM actor + LSTM critic, TD3 at the mode: the window unroll, the burn-in prefix under
    no_grad, the state seeded inside the step (a stored snapshot cloned from the batch, or a
    zero state allocated on the spot) and the fused LSTM layer's backward all record. Five
    updates on the same draws match eager bit for bit; the eager-vs-eager control runs first, so
    a failure is the recording's and not the RNG's. The three steps record, as feed-forward."""
    cfg = dict(
        _DETERMINISTIC_TD3,
        state_init=state_init,
        critic_state_init=critic_state_init,
        burn_in=burn_in,
    )
    eager = _build_recurrent(False, tensor_lr=True, **cfg)
    control = _build_recurrent(False, tensor_lr=True, **cfg)
    recorded = _build_recurrent(True, **cfg)
    for update in range(5):
        for algo in (eager, control, recorded):
            torch.manual_seed(100 + update)
            algo.update()
    for name, params in (("critic", _critic_params), ("actor", _actor_params)):
        _assert_same(params(control), params(eager), f"the eager control's {name} disagrees")
        _assert_same(
            params(recorded),
            params(eager),
            f"the recorded recurrent update moved the {name} elsewhere",
        )
    assert recorded.step_runner.captured
    assert _recorded_steps(recorded) == ["actor_step", "critic_step", "target_step"]


@requires_cuda
def test_a_recorded_compiled_recurrent_update_matches_eager_at_compiles_floor():
    """The arm the ``cuda_graph`` docstring measures (recurrent, ``compile_mode: default`` inside the
    recording): Dynamo traces the LSTM block's stepped loop and the critic's unroll, the graphs record
    the compiled forwards, and five updates land within compile's TF32 noise of the eager twin."""
    torch._dynamo.reset()
    cfg = dict(_DETERMINISTIC_TD3, state_init="stored", critic_state_init="zero", burn_in=4)
    eager = _build_recurrent(False, tensor_lr=True, **cfg)
    recorded = _build_recurrent(True, compile_mode="default", **cfg)
    for update in range(5):
        for algo in (eager, recorded):
            torch.manual_seed(100 + update)
            algo.update()
    for name, params in (("critic", _critic_params), ("actor", _actor_params)):
        _assert_same(
            params(recorded),
            params(eager),
            f"the recorded compiled recurrent update moved the {name} beyond compile's noise",
            rtol=1e-4,
            atol=1e-3,
        )
    assert recorded.step_runner.captured and recorded.step_runner.compile_mode == "default"
    assert _recorded_steps(recorded) == ["actor_step", "critic_step", "target_step"]


@requires_cuda
def test_a_recorded_recurrent_sac_update_runs_and_stays_finite():
    """SAC's sampling actor over a window, the temperature's optimizer step included: mechanics, as
    the feed-forward SAC test (the RNG stream is not seed-comparable to eager)."""
    algo = _build_recurrent(True, policy_loss="sac")
    before = _actor_checksum(algo).clone()
    for _ in range(3):
        logs = algo.update()
    assert _actor_checksum(algo) != before
    assert all(torch.isfinite(torch.as_tensor(float(v))) for v in logs.values())
    assert _recorded_steps(algo) == ["actor_step", "critic_step", "target_step"]


# ---------------------------------------------------------------------------
# SAC: the sampling actor and the temperature, inside the recording
# ---------------------------------------------------------------------------


@requires_cuda
def test_a_recorded_sac_update_runs_and_stays_finite():
    """SAC is checked for mechanics, not for equality against eager.

    Its actor draws a reparameterized sample inside the update, and the recording
    advances the RNG on its own schedule, so the two draw different samples from
    one seed and diverge for that reason — the same non-comparability
    ``compile_mode`` documents, not a defect, which is why the equivalence test
    above uses TD3 with mode actions.

    What is owed here is that the recorded SAC path trains at all — the temperature's optimizer
    step included, now inside the graph: ``log α`` moves across replays and its metric rides out.
    """
    algo = _build(cuda_graph=True)
    before_critic, before_actor = _critic_checksum(algo), _actor_checksum(algo)
    before_alpha = float(algo.alpha)

    for _ in range(4):
        logs = algo.update()

    assert algo.step_runner.captured
    assert algo.temperature_opt_step is not None, "SAC tunes its temperature; the step must exist"
    assert _critic_checksum(algo) != before_critic, "the critic stopped moving"
    assert _actor_checksum(algo) != before_actor, "the actor stopped moving"
    assert float(algo.alpha) != before_alpha, (
        "the recorded temperature optimizer step did not move log_alpha"
    )
    _finite(
        logs, "q_loss", "actor_loss", "alpha", "alpha_loss", "critic_grad_norm", "actor_grad_norm"
    )
    assert "temperature_grad_norm" not in logs, (
        "the temperature is never clipped, so it reports no norm"
    )


@requires_cuda
def test_the_recorded_temperature_step_holds_the_cap():
    """``alpha_max`` caps the parameter after the step, inside the graph.

    A target entropy the policy cannot reach makes every temperature optimizer step raise
    ``log_alpha`` (``TemperatureLoss``: alpha rises while the policy is more deterministic than the
    target), so an uncapped twin climbs away from 0.2 and the capped run can only stay on it if the
    clamp replays with the recording.
    """

    def build(alpha_max):
        entropy = dict(
            copy.deepcopy(CAPTURABLE_ENTROPY),
            init_alpha=0.2,
            alpha_max=alpha_max,
            target_entropy=10.0,
        )
        return _build(cuda_graph=True, entropy=entropy)

    capped, free = build(0.2), build(None)
    for _ in range(4):
        capped.update()
        free.update()
    assert float(free.alpha) > 0.2 + 1e-4, "the target entropy did not drive the temperature up"
    assert float(capped.alpha) == pytest.approx(0.2, abs=1e-6)


@requires_cuda
def test_capture_with_compile_runs_a_sampling_actor():
    """Compiled forwards inside the recording, with the reparameterized draw in them: the
    combination that the torch 2.5.1 image refused (Dynamo's RNG functionalization called
    ``current_seed`` during capture) runs on the torch this repo pins, and it is the fastest arm
    measured. Mechanics only, SAC being non-comparable to eager (see above)."""
    algo = _build(cuda_graph=True, compile_mode="default")
    before = _actor_checksum(algo)
    for _ in range(3):
        logs = algo.update()
    assert algo.step_runner.captured
    assert _actor_checksum(algo) != before
    _finite(logs, "q_loss", "actor_loss", "alpha")


@requires_cuda
def test_capture_with_compile_matches_eager_for_a_deterministic_actor():
    """TD3 at the mode draws nothing, so compile + recording is compared at compile's
    noise floor against the eager twin, not only run."""
    eager = _eager_twin(**_DETERMINISTIC_TD3)
    recorded = _build(cuda_graph=True, compile_mode="default", **_DETERMINISTIC_TD3)
    for update in range(3):
        for algo in (eager, recorded):
            torch.manual_seed(100 + update)
            algo.update()
    assert recorded.step_runner.captured
    _assert_same(
        _critic_params(recorded),
        _critic_params(eager),
        "the recorded compiled critic",
        rtol=1e-5,
        atol=1e-3,
    )
    _assert_same(
        _actor_params(recorded),
        _actor_params(eager),
        "the recorded compiled actor",
        rtol=1e-5,
        atol=1e-3,
    )


@requires_cuda
def test_capture_survives_target_smoothing():
    """Smoothing is on in every shipped TD3 config, and nothing recorded it once.

    The equivalence test above turns ``action_noise`` off so the update stays a
    deterministic function of the batch, so the combination that actually ships
    went uncovered — and it failed. ``smooth_target_action`` took its bounds
    from ``action_head.cfg.action_bounds``, which is config data (a scalar or a
    per-dim list), and materialized them with ``torch.as_tensor`` on every call.
    That is a host-to-device copy, which CUDA refuses on a capturing stream:
    ``operation not permitted when stream is capturing``. A *compiled* recording
    hides it — Dynamo hoists the transfer out of its region — so the arm that
    failed was the recording without ``compile_mode``.
    """
    algo = _build(
        cuda_graph=True, policy_loss="td3",
        target={"tau": 0.05, "update_freq": 1, "reduction": "min",
                "policy_source": "lagged",
                "action_noise": {"std": 0.2, "clip": 0.5}})
    before = _critic_checksum(algo)
    algo.update()

    assert algo.step_runner.captured, "the step was never recorded"
    assert _critic_checksum(algo) != before, "the recorded critic did not move"


def test_the_tensor_lr_exists_only_under_capture():
    """``capturable: true`` without ``cuda_graph`` -- any eager run, DDP included -- keeps a
    float lr on every optimizer: a tensor would buy nothing and cost a device read per reported
    metric."""
    algo = _build(cuda_graph=False, device="cpu")
    assert isinstance(algo.optimizer.param_groups[0]["lr"], float)
    assert isinstance(algo.q_critic.optimizer.param_groups[0]["lr"], float)
    assert isinstance(algo.alpha_optimizer.param_groups[0]["lr"], float)
    logs = algo.update()
    assert isinstance(logs["lr"], float) and isinstance(logs["critic_lr"], float)


@requires_cuda
def test_capture_converts_every_optimizer_and_reports_the_lr_without_a_device_read():
    algo = _build(cuda_graph=True)  # SAC: actor, critic and temperature
    for opt in algo.optimizers().values():
        lr = opt.param_groups[0]["lr"]
        assert isinstance(lr, torch.Tensor) and lr.device.type == "cuda"
        assert lr.host_value == pytest.approx(CAPTURABLE_ADAM["lr"])
    logs = algo.update()
    for key in ("lr", "critic_lr", "alpha_lr"):
        assert logs[key] == pytest.approx(CAPTURABLE_ADAM["lr"])


# ``policy_delay: 1`` so every update steps the actor (the fixture's TD3 default of 2 would
# leave ``actor_loss`` out of every other update's logs).
_SAMPLED_TD3 = dict(
    policy_loss="td3", actor_action="sample", policy_delay=1,
    target={"tau": 0.05, "update_freq": 1, "reduction": "min",
            "policy_source": "lagged", "action_noise": {"std": 0.2, "clip": 0.5}})


@requires_cuda
@pytest.mark.parametrize("sampling_mode", ["icdf", "clamp"])
def test_capture_holds_the_sampled_actor_objective_under_both_samplers(sampling_mode):
    """``actor_action: sample`` draws inside the recorded actor step (``with_noise().rsample()``
    on the head's family, the target's smoothing noise beside it in the critic's). Pinned: the
    step records, the actor keeps training across replays by differing amounts (the in-graph
    draw advances per replay rather than replaying one draw) and the logs stay finite. Not
    bitwise against an eager twin: with RNG inside a graph the recorded stream is not the eager
    one, which is why the exact-equality tests run without target noise."""
    algo = _build(cuda_graph=True, sampling_mode=sampling_mode, **_SAMPLED_TD3)
    seen = []
    for _ in range(4):
        logs = algo.update()
        seen.append(_actor_checksum(algo).item())
        _finite(logs, "actor_loss", "q_loss")
    assert algo.step_runner.captured
    deltas = [b - a for a, b in zip(seen, seen[1:])]
    assert all(d != 0.0 for d in deltas), "the actor stopped moving under the recording"
    assert len(set(deltas)) == len(deltas), "every replay moved the actor by the same amount"


@requires_cuda
def test_restore_after_a_recorded_update_is_refused():
    """A recorded graph replays with the operands it recorded -- Adam's moments, the lr -- and
    ``load_state_dict`` allocates new ones, so a restore after the first recorded update would
    leave the graph stepping on stale tensors with nothing saying so. Restore precedes the
    recording."""
    algo = _build(cuda_graph=True, **_DETERMINISTIC_TD3)
    state = algo.checkpoint_state()
    algo.update()  # records
    with pytest.raises(RuntimeError, match="after a recorded update"):
        algo.restore_checkpoint(state)


@requires_cuda
def test_close_retires_the_graphs():
    algo = _build(cuda_graph=True, **_DETERMINISTIC_TD3)
    algo.update()
    runner = algo.step_runner
    assert runner.captured
    algo.close()
    assert not runner.captured


# ---------------------------------------------------------------------------
# The exploration step is in the recording too: with RND on, the bonus was 5.3 ms of an
# 11.2 ms gradient step and ran eagerly before the graphs.
# ---------------------------------------------------------------------------
def _rnd_cfg(optimizer=None) -> dict:
    """RND under reward_std with the keep-mask at 1.0: the generator is still drawn from,
    but the mask is all ones whatever it yields, so the step does not depend on the RNG stream
    and an eager step and a replayed one can be compared exactly."""
    from test_off_policy_rnd import _expl_cfg

    cfg = _expl_cfg(obs_dim=OBS_DIM, mode="reward_std", update_proportion=1.0)
    cfg["optimizer"] = dict(optimizer or CAPTURABLE_ADAM)
    return cfg


def _predictor_checksum(algo) -> torch.Tensor:
    return torch.cat([p.detach().flatten()
                      for p in algo.exploration.predictor.parameters()]).sum()


# The exploration config's obs shapes resolve from the run's; the fixture has none.
_RND_TD3 = dict(_DETERMINISTIC_TD3, obs_keys_shapes={"obs": (OBS_DIM,)})


def test_capture_requires_a_capturable_fused_exploration_optimizer():
    with pytest.raises(ValueError, match=r"RND\.optimizer.*capturable"):
        _build(cuda_graph=True, device="cpu", exploration=_rnd_cfg(
            {"type": "torch.optim.Adam", "lr": 1e-3}), **_RND_TD3)
    with pytest.raises(ValueError, match=r"RND\.optimizer.*fused"):
        _build(cuda_graph=True, device="cpu", exploration=_rnd_cfg(
            {"type": "torch.optim.Adam", "lr": 1e-3, "capturable": True}), **_RND_TD3)


class _CountBonus(IntrinsicRewardModule):
    """Nothing to train and no ``@optimizer_step``: the shape ``IntrinsicRewardModule.optimizer``
    documents for count-based bonuses. Its ``score_batch`` would run inside the recorded body."""

    def advance_stats(self, next_obs):
        pass

    def score(self, obs):
        return torch.zeros(next(iter(obs.values())).shape[0])

    def score_rollout(self, data, fresh=None):
        return self.score(data), {}

    def train_rows(self, idx):
        return {}

    def train_step(self, rows):
        return {}

    def score_batch(self, obs):
        return self.score(obs), {}

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass

    def networks(self):
        return {}

    @classmethod
    def from_config(cls, cfg, *, num_envs, gamma, device, dist_ctx=None):
        specs = {
            k: TensorSpec(k, tuple(v["shape"]), dtype=v.get("dtype", "float32"))
            for k, v in cfg["obs_specs"].items()
        }
        return cls(specs, cfg["weight"])


@requires_cuda
def test_close_drops_the_recorders_and_the_registrations():
    """``close()`` leaves nothing of a recording behind: the recorder (graphs, outputs and the
    static inputs), the steps, and the state and generator RND declared, all populated here."""
    algo = _build(cuda_graph=True, exploration=_rnd_cfg(), **_RND_TD3)
    algo.update()
    runner = algo.step_runner
    recorder = runner.mode.recorders["OffPolicy._critic_step"]
    assert recorder.captured and runner.mode.static_buffers
    assert runner.optimizer_steps and runner.extra_state and runner.generators

    algo.close()

    assert not runner.mode.recorders and recorder.graph is None and not recorder.captured
    assert runner.optimizer_steps == [] and runner.extra_state == [] and runner.generators == []
    assert algo.critic_opt_step is None and algo.exploration is None


def test_a_recording_refuses_an_exploration_module_without_an_optimizer_step():
    """A recording learns what a module draws from and mutates only through a declared
    ``@optimizer_step``; a module that declares none is refused at construction, by name, rather
    than recorded with whatever state its ``score_batch`` touches frozen or drifting."""
    cfg = dict(_rnd_cfg(), type=f"{__name__}._CountBonus")
    with pytest.raises(ValueError, match=r"_CountBonus.*declares no optimizer step"):
        _build(cuda_graph=True, device="cpu", exploration=cfg, **_RND_TD3)
    algo = _build(cuda_graph=False, device="cpu", exploration=cfg, **_RND_TD3)
    assert isinstance(algo.exploration, _CountBonus)  # eager, the module is fine


@requires_cuda
def test_a_replayed_rnd_step_matches_the_eager_one():
    """Same protocol as the critic/actor equivalence test, with the exploration
    step in the picture: per-update seeding, an eager control, exact equality
    of the predictor, the critic (which trains on the mixed reward the bonus
    wrote) and the actor."""
    eager = _eager_twin(exploration=_rnd_cfg(), **_RND_TD3)
    control = _eager_twin(exploration=_rnd_cfg(), **_RND_TD3)
    recorded = _build(cuda_graph=True, exploration=_rnd_cfg(), **_RND_TD3)
    for update in range(5):
        for algo in (eager, control, recorded):
            torch.manual_seed(100 + update)
            algo.update()
    for name, params in (
        ("predictor", _predictor_params),
        ("critic", _critic_params),
        ("actor", _actor_params),
    ):
        _assert_same(
            params(control),
            params(eager),
            f"two eager algorithms disagree on the {name}; see above",
        )
        _assert_same(params(recorded), params(eager), f"the recorded step moved the {name}")
    assert recorded.step_runner.captured
    assert recorded.exploration.rnd_opt_step is not None


@requires_cuda
def test_capture_gives_the_exploration_optimizer_the_tensor_lr_too():
    """The recorded predictor step replays the launch it recorded; a float lr baked into it
    would leave a later ``set_lr`` / restore unread. Eager runs keep the float."""
    algo = _build(cuda_graph=True, exploration=_rnd_cfg(), **_RND_TD3)
    lr = algo.exploration.optimizer.param_groups[0]["lr"]
    assert isinstance(lr, torch.Tensor) and lr.device.type == "cuda"
    assert lr.host_value == pytest.approx(CAPTURABLE_ADAM["lr"])
    eager = _build(cuda_graph=False, exploration=_rnd_cfg(), **_RND_TD3)
    assert isinstance(eager.exploration.optimizer.param_groups[0]["lr"], float)


@requires_cuda
def test_a_second_batch_shape_is_refused():
    """The static inputs take one batch shape -- ``copy_`` would broadcast a smaller batch in
    silently -- and a step holds one recording; another shape is refused host-side by the recorder,
    naming the step, before any copy."""
    algo = _build(cuda_graph=True, exploration=_rnd_cfg(), **_RND_TD3)
    algo.update()  # records over the 64-row batch
    batch = algo._sample()
    resized = {k: (v[:32] if v.shape[0] == 64 else v) for k, v in batch.items()}
    statics = len(algo.step_runner.mode.static_buffers)
    with (
        pytest.raises(ValueError, match=r"OffPolicy\._critic_step: a second input signature"),
        algo.step_runner.run_gradient_step() as run,
    ):
        run(algo._critic_step, resized)
    assert len(algo.step_runner.mode.static_buffers) == statics  # refused before staging


@requires_cuda
def test_the_replayed_rnd_step_keeps_training_and_reports_its_metrics():
    algo = _build(cuda_graph=True, exploration=_rnd_cfg(), **_RND_TD3)
    seen = []
    for _ in range(4):
        logs = algo.update()
        seen.append(_predictor_checksum(algo).item())
    deltas = [b - a for a, b in zip(seen, seen[1:])]
    assert all(d != 0.0 for d in deltas), "the predictor stopped moving"
    assert len(set(deltas)) == len(deltas), "every replay moved the predictor by the same amount"
    _finite(logs, "rnd_predictor_loss", "rnd_error_mean", "rnd_reward_mean", "rnd_reward_std")


@requires_cuda
@pytest.mark.parametrize("update_proportion", [0.5, 1.0])
def test_the_replayed_keep_mask_is_redrawn_per_replay(update_proportion):
    """The keep-mask draws from the module's own generator inside the recorded
    region; registered with the graph, it advances per replay. Were it frozen
    at the recording, every replay would mask the same rows. Observed through the loss
    over one fixed batch with the predictor put back between replays, so the mask
    is the only thing that can differ: it does at 0.5 and cannot at 1.0."""
    from test_off_policy_rnd import _expl_cfg

    cfg = _expl_cfg(obs_dim=OBS_DIM, mode="reward_std", update_proportion=update_proportion)
    cfg["optimizer"] = dict(CAPTURABLE_ADAM)
    algo = _build(cuda_graph=True, exploration=cfg, **_RND_TD3)
    module = algo.exploration
    algo.update()  # records
    batch = algo._sample()
    params = [p.detach().clone() for p in module.predictor.parameters()]
    losses = []
    for _ in range(3):
        with torch.no_grad():
            for p, saved in zip(module.predictor.parameters(), params):
                p.copy_(saved)
        with algo.step_runner.run_gradient_step() as run:
            metrics = run(algo._critic_step, batch)
        losses.append(float(metrics["rnd_predictor_loss"]))
    if update_proportion < 1.0:
        assert len(set(losses)) == 3, f"replays masked the same rows every time: {losses}"
    else:
        assert len(set(losses)) == 1, f"an all-ones mask cannot change the loss: {losses}"


@requires_cuda
def test_a_restore_before_the_recording_keeps_the_optimizer_state_through_the_warm_up():
    """The warm-up runs real steps, so the recording puts every optimizer's state back to
    what it found: a restored checkpoint's moments and step (restore precedes the recording),
    not Adam's zero start. Pinned by resuming a 3-update run into a recorded twin and an eager
    one and asking for the same critic, actor and predictor after one more per-update-seeded
    update; and by the step counters reading 4 (3 restored + 1 replayed), not 1."""
    source = _eager_twin(exploration=_rnd_cfg(), policy_delay=1, **_RND_TD3)
    for update in range(3):
        torch.manual_seed(200 + update)
        source.update()
    state = source.checkpoint_state()
    control = _eager_twin(exploration=_rnd_cfg(), policy_delay=1, **_RND_TD3)
    recorded = _build(cuda_graph=True, exploration=_rnd_cfg(), policy_delay=1, **_RND_TD3)
    for algo in (control, recorded):
        # A copy per restore: torch's load_state_dict aliases state tensors already on the
        # target device, and two live optimizers must not share one set of moments.
        algo.restore_checkpoint(copy.deepcopy(state))
        torch.manual_seed(300)
        algo.update()
    for name, params in (
        ("predictor", _predictor_params),
        ("critic", _critic_params),
        ("actor", _actor_params),
    ):
        _assert_same(
            params(recorded), params(control), f"the recorded resume moved the {name} elsewhere"
        )
    for name, opt in (
        ("critic", recorded.q_critic.optimizer),
        ("actor", recorded.optimizer),
        ("rnd", recorded.exploration.optimizer),
    ):
        steps = {float(st["step"]) for st in opt.state.values()}
        assert steps == {4.0}, (name, steps)
