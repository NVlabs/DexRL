"""End-to-end off-policy training: collector → replay ring → SAC / TD3 update.

Drives the real :class:`LocalCollector` against a minimal vec env, so the
value-optional rollout record, the declared-key buffer writes, the n-step
window and the whole gradient step are exercised together.
"""
import copy
import math
import re

import pytest
import torch
from fixtures import make_off_policy, make_off_policy_algo_cfg

from dex_rl.algos.off_policy.replay import draw_nstep, draw_sequences
from dex_rl.collectors.local import LocalCollector
from dex_rl.utils.env import TrainingEnv, final_keys_from_declarations
from tests.helpers import fill_rounds, read, reduce_windows

OBS_DIM = ACTION_DIM = 2
NUM_ENVS = 8
HORIZON = 4


class _ReachEnv:
    """Reach a per-env target that the observation reveals.

    The optimal action is the target itself, so a working actor-critic loop
    shows up as rising reward within a few hundred updates. Episodes end every
    ``episode_len`` steps, and every fourth one ends as a *timeout* instead of a
    termination, so both bootstrap paths are exercised.
    """

    def __init__(self, num_envs=NUM_ENVS, episode_len=10, critic_obs_dim=0, timeout_every=4):
        self.num_envs = num_envs
        self.episode_len = episode_len
        self.timeout_every = timeout_every
        # Privileged state for an asymmetric critic, emitted as its own obs
        # key so the collector's declared-key concat path is what runs.
        self._critic_obs = (torch.randn(num_envs, critic_obs_dim)
                            if critic_obs_dim else None)
        self.observation_space = None
        self.action_space = None
        self._target = None
        self._steps = None
        self._episodes = 0

    def _obs(self):
        obs = {"obs": self._target.clone()}
        if self._critic_obs is not None:
            obs["critic_obs"] = self._critic_obs
        return obs

    def _new_targets(self, mask=None):
        fresh = torch.rand(self.num_envs, ACTION_DIM) * 1.6 - 0.8
        if mask is None:
            self._target = fresh
        else:
            self._target[mask] = fresh[mask]

    def reset(self):
        self._new_targets()
        self._steps = torch.zeros(self.num_envs)
        self._episodes = 0
        return self._obs(), {}

    def step(self, action):
        reward = -(action - self._target).pow(2).sum(-1)
        self._steps += 1
        done = self._steps >= self.episode_len
        # Alternate the boundary kind so terminations and timeouts both occur.
        self._episodes += int(done.any())
        timeout = done.any() and self._episodes % self.timeout_every == 0
        terminated = done if not timeout else torch.zeros_like(done)
        truncated = done if timeout else torch.zeros_like(done)
        if done.any():
            self._new_targets(done)
            self._steps[done] = 0.0
        return self._obs(), reward, terminated, truncated, {}

    def close(self):
        pass


class _FinalObsReachEnv(_ReachEnv):
    """``_ReachEnv`` that also reports the observation each step led to *before* any
    reset in ``info["final_obs"]``, the way an auto-resetting env exposes it. The report
    is offset by ``FINAL_OBS_OFFSET``: the target holds still within an episode, so an
    unoffset report would equal the row's own observation and a collector storing the
    pre-step observation (or a sampler reading the next row's) would pass for one
    storing the terminal one."""

    FINAL_OBS_OFFSET = 100.0

    def step(self, action):
        before_reset = self._target.clone()
        obs, reward, terminated, truncated, info = super().step(action)
        info["final_obs"] = {"obs": before_reset + self.FINAL_OBS_OFFSET}
        return obs, reward, terminated, truncated, info


class _MiskeyedFinalObsReachEnv(_FinalObsReachEnv):
    """``_FinalObsReachEnv`` whose ``final_obs`` is not keyed by the policy obs key."""

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["final_obs"] = {"state": info["final_obs"]["obs"]}
        return obs, reward, terminated, truncated, info


class _DoneStepsFinalObsReachEnv(_FinalObsReachEnv):
    """``_FinalObsReachEnv`` that reports ``final_obs`` only on steps where some env finished.
    Isaac Lab 3 (``cfg.compute_final_obs=True``) computes it on those steps and leaves the key in
    ``extras`` between them; this env drops it instead, so the collector's absent-key path is
    exercised on every non-terminal step, not just before the first reset."""

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if not (terminated | truncated).any():
            info = {k: v for k, v in info.items() if k != "final_obs"}
        return obs, reward, terminated, truncated, info


class _NoisyInfoReachEnv(_ReachEnv):
    """``_ReachEnv`` whose step info carries top-level tensors named like ring columns and an
    undeclared entry under ``info["fields"]`` -- env telemetry a collector must never write."""

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["obs"] = torch.zeros(NUM_ENVS, OBS_DIM)
        info["reward"] = torch.zeros(NUM_ENVS)
        info["fields"] = {"bogus": torch.ones(NUM_ENVS)}
        return obs, reward, terminated, truncated, info


class _TruncationDropsFinalObsReachEnv(_FinalObsReachEnv):
    """``_FinalObsReachEnv`` that reports ``final_obs`` on termination steps but drops it on
    steps where some env truncated -- an info-filtering wrapper's failure mode. Every truncated
    row it produces is stored with the post-reset observation."""

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if truncated.any():
            info = {k: v for k, v in info.items() if k != "final_obs"}
        return obs, reward, terminated, truncated, info


class _MisbatchedFinalObsReachEnv(_FinalObsReachEnv):
    """``_FinalObsReachEnv`` whose ``final_obs`` lost its env dim (one observation for all envs)."""

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["final_obs"] = {"obs": info["final_obs"]["obs"][0]}
        return obs, reward, terminated, truncated, info


def _train(algo, env, updates: int, num_envs: int = NUM_ENVS) -> list:
    # ``truncation_bootstrap: terminal_obs`` declares ``final_<key>`` per-step fields; the env
    # wrapper emits them (as scripts/train.py wires it), so a bare test env is wrapped with the
    # declared key list. Anything already wrapped keeps its own construction.
    final_keys = final_keys_from_declarations(algo.buffer.timestep_keys)
    if final_keys and not isinstance(env, TrainingEnv):
        env = TrainingEnv(env, final_keys=final_keys)
    collector = LocalCollector(
        env, policy=algo.rollout_policy, buffer=algo.buffer,
        rollout_horizon=algo.buffer.T, num_envs=num_envs,
        # Same source scripts/train.py uses: the collector must snapshot
        # recurrent state on the algorithm's window cadence, not its own default.
        seq_length=algo.seq_length,
        reward_normalizer=algo.reward_normalizer)
    rewards, logs = [], []
    iterator = iter(collector)
    for _ in range(updates):
        next(iterator)
        logs.append(algo.update())
        rewards.append(collector.mean_episode_reward)
    return rewards, logs


# ---------------------------------------------------------------------------
# Learning
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_off_policy_learns_a_reaching_task(policy_loss):
    torch.manual_seed(0)
    algo, _, _ = make_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss=policy_loss,
        capacity_per_env=256, batch_size=128, gradient_steps=4, lr=3e-3)
    rewards, logs = _train(algo, _ReachEnv(), updates=120)

    for entry in logs:
        for key, value in entry.items():
            assert torch.isfinite(torch.tensor(value)), f"{key} went non-finite"

    early = sum(rewards[5:15]) / 10
    late = sum(rewards[-10:]) / 10
    assert late > early, f"no improvement: {early:.3f} → {late:.3f}"


def test_the_critic_is_built_through_the_construction_hook(monkeypatch):
    """``_build_q_critic`` is the one construction seam: a subclass returns its own ``QCritic`` from
    it and inherits the bookkeeping that follows in ``_init_q_critic`` -- the rollout width, the
    critic obs the collector assembles separately, the bootstrap fields -- without copying it."""
    import dex_rl.algos.off_policy as off_policy_pkg
    from dex_rl.algos.off_policy import OffPolicy
    from dex_rl.models.critics.q_critic import QCritic

    class MarkedQCritic(QCritic):
        pass

    class Hooked(OffPolicy):
        def _build_q_critic(self, cfg):
            assert cfg["num_updates"] == self.num_updates and "weight_init" in cfg  # the merged section
            return MarkedQCritic(
                cfg, device=self.device, obs_clip=self.obs_clip,
                dist_ctx=self.dist, amp=self.amp, amp_dtype=self.amp_dtype)

    monkeypatch.setattr(off_policy_pkg, "OffPolicy", Hooked)
    algo, policy, _ = make_off_policy(OBS_DIM, ACTION_DIM, num_envs=NUM_ENVS, critic_obs_dim=3)
    assert isinstance(algo, Hooked) and isinstance(algo.q_critic, MarkedQCritic)
    assert algo.q_critic._rollout_num_envs == NUM_ENVS
    assert algo._external_critic_obs_keys == ["critic_obs"]  # the privileged slice the collector assembles
    assert algo._next_keys == [*policy.obs_keys, "critic_obs"]


def test_single_env_collection_drops_the_env_dim_from_every_ring_field():
    """One env is a size-1 axis: the collector writes every per-step field env-major, the buffer
    stores it in its ``[T, S=1, *shape]`` row, and every field -- the ``[1]``-shaped reward / done
    flags included -- is there, one row per step."""
    torch.manual_seed(0)
    algo, _, _ = make_off_policy(
        OBS_DIM, ACTION_DIM, 1, policy_loss="td3",
        capacity_per_env=256, batch_size=16, gradient_steps=1, lr=3e-3)
    updates = 30
    _rewards, logs = _train(algo, _ReachEnv(num_envs=1, episode_len=10), updates, num_envs=1)

    ring = algo.buffer
    steps = updates * ring.T
    written = ring.recent(steps, ["obs", "action", "reward", "terminated", "truncated"])
    # ``recent`` reads the storage layout ``[steps, S=1, *shape]``; every per-step field of the
    # one env is there, one row per step, and the learner-facing ``peek`` squeezes the env dim.
    assert written["obs"].reshape(steps, -1).shape == (steps, OBS_DIM)
    assert written["action"].reshape(steps, -1).shape == (steps, ACTION_DIM)
    for key in ("reward", "terminated", "truncated"):
        assert written[key].numel() == steps, key
    # Episodes end every 10 steps, so boundaries were recorded, not flattened away.
    assert int((written["terminated"] | written["truncated"]).sum()) == steps // 10
    for entry in logs:
        for key, value in entry.items():
            assert torch.isfinite(torch.tensor(value)), f"{key} went non-finite"


def test_single_env_recurrent_ring_stores_state_snapshots_without_the_env_dim():
    """``state_init: stored`` on one env writes the live ``(1, layers, H)`` state env-major, as at
    any N; the buffer reshapes it into the declared ``(layers, H)`` row, and the recurrent TD3
    update runs on the stored states."""
    torch.manual_seed(0)
    from fixtures import make_recurrent_off_policy
    algo, _, _ = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, 1, policy_loss="td3", state_init="stored",
        seq_length=2, burn_in=2, capacity_per_env=64, batch_size=8, gradient_steps=1, lr=3e-3)
    written: dict = {}                                   # name -> [(slot of the round, value)]
    real = algo.buffer.add_state_snapshot

    def spy(handle, name, value):
        written.setdefault(name, []).append((handle.slots.start, value.detach().clone()))
        real(handle, name, value)
    algo.buffer.add_state_snapshot = spy
    updates = 6
    _rewards, logs = _train(algo, _ReachEnv(num_envs=1, episode_len=10), updates, num_envs=1)
    from dex_rl.core.types import rnn_state_key
    T, stride = algo.buffer.T, algo.seq_length
    windows = T // stride
    checked = 0
    for name, get_states in algo.policy.rnn_components().items():
        for i, live in enumerate(get_states()):          # live state: (layers, N=1, H)
            key = rnn_state_key(name, i)
            snapshots = algo.buffer._snapshots[key]          # [windows, slots, layers, H]
            per_env = (live.shape[0], live.shape[2])
            assert tuple(snapshots.shape[2:]) == per_env, tuple(snapshots.shape)
            # The value pin: one write per window start of every round (stride ``seq_length``),
            # each the live state env-major, ``(N=1, layers, H)``, reshaped by the buffer into its
            # declared ``(layers, H)`` row. The rows of the LAST round are still held
            # (earlier rounds' slots are recycled once the learner has read them): window ``k``
            # of that round's slot holds exactly the k-th tensor the collector wrote.
            assert len(written[key]) == updates * windows, (key, len(written[key]))
            last_round = written[key][-windows:]
            slot = last_round[0][0]
            assert all(s == slot for s, _ in last_round), "one round writes one slot at one env"
            for k, (_, value) in enumerate(last_round):
                assert tuple(value.shape) == (1, *per_env), (key, tuple(value.shape))   # env-major write
                assert torch.equal(snapshots[k, slot], value.reshape(per_env)), (key, k, slot)
            checked += 1
    assert checked >= 2, "the LSTM actor declares its (h, c) snapshots"
    for entry in logs:
        for key, value in entry.items():
            assert torch.isfinite(torch.tensor(value)), f"{key} went non-finite"


def test_uniform_warmup_actions_are_random_then_the_policy_takes_over():
    """``warmup_actions: uniform``: uniform draws over the action box while the ring is below
    ``algo_cfg.replay.min_complete_slots``, the actor's own draws afterwards."""
    torch.manual_seed(0)
    algo, _, _ = make_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3", capacity_per_env=64,
        batch_size=32, gradient_steps=1, min_complete_slots=2 * NUM_ENVS,      # two rollouts
        warmup_actions="uniform")
    rp = algo.rollout_policy
    warming_up = rp.warming_up          # the constructor-wired predicate, restored below
    obs = {"obs": torch.zeros(NUM_ENVS, OBS_DIM)}
    assert algo.buffer.num_transitions == 0                      # warming up
    torch.manual_seed(0)
    warm = rp.act(obs).action
    rp.warming_up = lambda: False
    torch.manual_seed(0)
    pol = rp.act(obs).action
    assert not torch.allclose(warm, pol), "warm-up must not return the actor's draw"
    rp.warming_up = lambda: True
    torch.manual_seed(1)
    draws = torch.cat([rp.act(obs).action for _ in range(60)])   # 480 x 2 uniform draws
    assert draws.min() < -0.9 and draws.max() > 0.9 and abs(float(draws.mean())) < 0.1
    assert draws.min() >= -1.0 and draws.max() <= 1.0
    # Driven by the real collector with the constructor-wired predicate back in place: the
    # switch flips once the ring holds the warm-up.
    rp.warming_up = warming_up
    _train(algo, _ReachEnv(), updates=3)
    assert algo.buffer.ready_to_draw() and not algo.warming_up
    torch.manual_seed(0)
    after = rp.act(obs).action
    rp.warming_up = lambda: False
    torch.manual_seed(0)
    ref = rp.act(obs).action
    assert torch.allclose(after, ref), "past the warm-up the actor's own draw is executed"


class _LaggingPeerDist:
    """A distributed context whose peers never reach readiness: ``all_ranks`` is the MIN
    consensus ``update()`` gates on, so this rank's own ``ready_to_draw()`` never turns into a
    gradient step."""

    is_distributed = True
    world_size = 2
    global_rank = 0
    is_rank0 = True

    def __init__(self):
        self.votes = []

    def all_ranks(self, flag):
        self.votes.append(bool(flag))
        return False

    def all_reduce(self, tensor, op=None):
        """The lagging peer contributes no fresh observation statistics."""


def test_uniform_warmup_ends_with_the_ranks_consensus_not_the_local_ring():
    """``warming_up`` must agree with the ``warming_up`` metric ``update()`` reports: while the
    consensus gate keeps ``_grad_steps`` at 0 the phase is on, however far ahead this rank's own
    ring is (rank-local ``ready_to_draw()`` used to end it early and hand the ring the untrained
    actor's draws until consensus)."""
    torch.manual_seed(0)
    algo, _, _ = make_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3", capacity_per_env=64,
        batch_size=32, gradient_steps=1, min_complete_slots=2 * NUM_ENVS,      # two rollouts
        warmup_actions="uniform")
    dist = _LaggingPeerDist()
    algo.dist = dist
    _rewards, logs = _train(algo, _ReachEnv(), updates=4)
    assert algo.buffer.ready_to_draw(), "this rank's ring is past min_complete_slots"
    assert dist.votes and dist.votes[-1] is True, "this rank voted ready; the peers did not"
    assert algo._grad_steps == 0
    assert all(entry["warming_up"] == 1.0 for entry in logs)
    assert algo.warming_up is True and algo.rollout_policy.warming_up() is True
    rp = algo.rollout_policy
    obs = {"obs": torch.zeros(NUM_ENVS, OBS_DIM)}
    torch.manual_seed(0)
    drawn = rp.act(obs).action
    rp.warming_up = lambda: False
    torch.manual_seed(0)
    actor = rp.act(obs).action
    assert not torch.allclose(drawn, actor), "still warming up: uniform draws, not the actor's"


def test_uniform_warmup_is_over_for_good_after_a_resume():
    """The ring is not checkpointed, so a resumed run refills it from empty. The warm-up phase
    ends at the first gradient step (``_grad_steps`` restores), so the trained actor — not
    uniform draws — refills the ring, as ``policy_update_after`` skips its phase on resume."""
    torch.manual_seed(0)
    kwargs = dict(policy_loss="td3", capacity_per_env=64, batch_size=32, gradient_steps=1,
                  min_complete_slots=2 * NUM_ENVS, warmup_actions="uniform")
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, **kwargs)
    _train(algo, _ReachEnv(), updates=3)
    assert algo._grad_steps > 0
    state = algo.checkpoint_state()

    resumed, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, **kwargs)
    rp = resumed.rollout_policy
    assert rp.warming_up(), "a fresh run warms up"
    resumed.restore_checkpoint(state)
    assert buffer.num_transitions == 0 and not rp.warming_up()
    obs = {"obs": torch.zeros(NUM_ENVS, OBS_DIM)}
    torch.manual_seed(0)
    drawn = rp.act(obs).action
    rp.warming_up = lambda: False
    torch.manual_seed(0)
    ref = rp.act(obs).action
    assert torch.allclose(drawn, ref), "after a resume the trained actor refills the ring"


def test_uniform_warmup_actions_are_rejected_with_a_weights_only_warm_start():
    """``init_policy_ckpt`` seeds the actor, and ``uniform`` would replace its draws for the
    whole fill. The registry applies the warm start right after ``setup`` returns, so ``setup``
    — where the run config is in hand — refuses the pairing."""
    from types import SimpleNamespace

    from fixtures import make_q_critic_cfg

    from dex_rl.algos.off_policy import OffPolicy

    def setup(warmup_actions: str, init_policy_ckpt):
        # No buffer: the fixture's is already bound to its own algorithm (a SlotBuffer refuses a
        # second declaration), and the pairing check needs only the resolved config.
        _, policy, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3")
        cfg = make_off_policy_algo_cfg(
            OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3", device="cpu",
            optimizer={"type": "torch.optim.Adam", "lr": 3e-4},
            replay={"min_complete_slots": 2 * NUM_ENVS}, warmup_actions=warmup_actions)
        exp = SimpleNamespace(algo_cfg=cfg, init_policy_ckpt=init_policy_ckpt, rollout_horizon=HORIZON,
                              q_critic=make_q_critic_cfg(OBS_DIM, ACTION_DIM, hidden_dims=(32, 32)))
        return OffPolicy.setup(exp=exp, policy=policy, buffer=None)

    with pytest.raises(ValueError, match="warmup_actions='uniform' together with init_policy_ckpt"):
        setup("uniform", "warm_start.pt")
    assert setup("uniform", None).warmup_actions == "uniform"
    assert setup("policy", "warm_start.pt").warmup_actions == "policy"


def test_uniform_warmup_actions_are_rejected_with_the_stored_nstep_entropy_correction():
    """``n_step_correction: stored`` subtracts the ring's ``log_prob`` from the multi-step
    soft-Q target, and a uniform warm-up row's ``log_prob`` scores the actor's draw rather than
    the action that was executed — so the pairing is refused before a single row is written."""
    entropy = {"enabled": True, "tune": True, "init_alpha": 0.2,
               "target_entropy": None, "n_step_correction": "stored",
               "alpha_max": None,
               "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4}}
    # The warm-up must hold a full (n_step + 1)-row window per env for any of these to build.
    multi_step = {"n_step": 2, "min_complete_slots": NUM_ENVS}
    with pytest.raises(ValueError, match="n_step_correction='stored'.*warmup_actions='uniform'"):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, entropy=entropy,
                        warmup_actions="uniform", **multi_step)
    # Either knob on its own constructs: the stored correction under the actor's own warm-up
    # draws, and uniform warm-up draws under the uncorrected target.
    make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, entropy=entropy,
                    warmup_actions="policy", **multi_step)
    make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, warmup_actions="uniform", **multi_step)


def test_uniform_warmup_actions_are_rejected_with_stored_critic_state():
    """``RolloutPolicy.act`` advances the Q critics' recurrent state with the actor's draw before
    the warm-up policy replaces the executed action, so under ``critic_state_init: stored`` every
    stored critic init state would summarize an action history the ring does not hold — the
    same stale-stored-field class as ``n_step_correction: stored``. Rejected at construction."""
    from fixtures import make_recurrent_off_policy
    with pytest.raises(ValueError, match=r"critic_state_init='stored' cannot pair with "
                                         r"algo_cfg.warmup_actions='uniform'"):
        make_recurrent_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3",
                                  critic_state_init="stored", warmup_actions="uniform")
    # The default (zero) critic state pairs fine.
    algo, _, _ = make_recurrent_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3",
                                           critic_state_init="zero", warmup_actions="uniform")
    assert algo.warmup_actions == "uniform" and algo.critic_state_init == "zero"


def test_uniform_warmup_actions_are_rejected_on_the_distributed_rollout_seam():
    """The worker-built rollout policy has no view of the learner's ring, so it could not tell
    when the warm-up ends; the assembler seam rejects ``uniform`` instead of ignoring it."""
    from types import SimpleNamespace

    from dex_rl.algos.off_policy.assembly import assemble_off_policy_rollout_policy

    with pytest.raises(NotImplementedError, match="warmup_actions='uniform'.*min_complete_slots"):
        assemble_off_policy_rollout_policy(
            exp=SimpleNamespace(algo_cfg={"warmup_actions": "uniform"}))


def test_the_learner_refuses_uniform_warmup_under_external_collection():
    """The learner-side twin of the assembler seam: a dex-scale host calls
    ``validate_external_collection`` at assembly, so ``uniform`` fails there — before any
    rollout worker boots a simulator — with the same message; ``policy`` passes."""
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3",
                                 warmup_actions="uniform")
    with pytest.raises(NotImplementedError, match="warmup_actions='uniform'.*min_complete_slots"):
        algo.validate_external_collection()
    plain, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3")
    assert plain.validate_external_collection() is None


def test_the_rollout_assembler_defaults_a_missing_warmup_actions_to_policy():
    """Every shipped off-policy YAML omits ``warmup_actions``, so the assembler seam must fill
    the dataclass default before ``require_choice`` reads the key — dropping that ``setdefault``
    would make every distributed off-policy rollout raise on a key nobody sets."""
    from types import SimpleNamespace

    from fixtures import make_policy_cfg

    from dex_rl.algos.off_policy.algo import _UniformWarmupRolloutPolicy
    from dex_rl.algos.off_policy.assembly import assemble_off_policy_rollout_policy
    from dex_rl.algos.off_policy.config import OffPolicyConfig
    from dex_rl.core.rollout_policy import RolloutPolicy

    cfg = make_off_policy_algo_cfg(OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3")
    assert "warmup_actions" not in cfg
    policy_cfg = make_policy_cfg(
        OBS_DIM, ACTION_DIM, value_head=False, sigma_mode="fixed", fixed_sigma=0.1,
        squash="truncated", tanh_loc=True, action_bounds=[-1.0, 1.0])
    rollout = assemble_off_policy_rollout_policy(
        exp=SimpleNamespace(algo_cfg=cfg, policy=policy_cfg, q_critic=None,
                            num_envs=NUM_ENVS, rollout_horizon=1, device="cpu"))

    assert isinstance(rollout, RolloutPolicy)
    assert not isinstance(rollout, _UniformWarmupRolloutPolicy)
    assert cfg["warmup_actions"] == OffPolicyConfig.warmup_actions == "policy"


def test_sac_temperature_moves_under_the_auto_tuner():
    """α is tuned, not fixed: it must actually move off its initial value."""
    torch.manual_seed(0)
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                 capacity_per_env=128, gradient_steps=4)
    start = algo.alpha.item()
    _train(algo, _ReachEnv(), updates=40)
    assert algo.alpha.item() != pytest.approx(start)
    assert algo.alpha.item() > 0.0


def test_targets_track_the_critics_without_matching_them():
    torch.manual_seed(0)
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                 capacity_per_env=128)
    before = copy.deepcopy(algo.q_critic.targets[0].state_dict())
    _train(algo, _ReachEnv(), updates=20)

    after = algo.q_critic.targets[0].state_dict()
    live = algo.q_critic.graphs[0].state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in after), \
        "targets never moved"
    assert any(not torch.allclose(after[k], live[k]) for k in live), \
        "targets snapped to the critics instead of lagging them"


# ---------------------------------------------------------------------------
# Rollout / buffer wiring
# ---------------------------------------------------------------------------

def test_rollout_record_carries_no_value_for_a_critic_free_actor():
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS)
    record = algo.rollout_policy.act({"obs": torch.randn(NUM_ENVS, OBS_DIM)})
    assert record.value is None
    assert record.action.shape == (NUM_ENVS, ACTION_DIM)


def test_buffer_declares_only_what_the_update_reads():
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS)
    assert buffer.declared_keys == {
        "obs", "action", "reward", "done", "terminated", "truncated"}


def test_collector_fills_the_ring_and_flags_both_boundary_kinds():
    torch.manual_seed(0)
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                      capacity_per_env=128)
    _train(algo, _ReachEnv(), updates=30)
    assert buffer.size == min(30 * HORIZON, 128)
    data = read(buffer)
    assert data["terminated"].any(), "no terminations recorded"
    assert data["truncated"].any(), "no timeouts recorded"


def test_stored_actions_stay_inside_the_action_box():
    """A squashed actor must never hand the critic an action the env would clip."""
    torch.manual_seed(0)
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS)
    _train(algo, _ReachEnv(), updates=10)
    actions = read(buffer)["action"]
    assert actions.abs().max() <= 1.0


def test_restore_checkpoint_keeps_the_lr_kind_the_run_decided():
    """``restore_checkpoint`` loads the actor's and the critic's optimizer state; torch takes the
    lr from the saved dict as is. Whether a group holds a tensor is the RUN's decision (a tensor
    only under ``cuda_graph``, converted by ``tensorize_lr``), never the checkpoint's: an eager run
    with ``capturable: true`` keeps its float, and a converted optimizer keeps the very tensor a
    captured graph would have recorded, refilled with the saved value (``restore_optimizer_state``)."""
    from dex_rl.utils.optim import tensorize_lr
    capturable = {"type": "torch.optim.Adam", "lr": 3e-4, "capturable": True}
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3",
                                 optimizer=dict(capturable), q_optimizer=dict(capturable))
    optimizers = {"actor": algo.optimizer, "critic": algo.q_critic.optimizer}
    for opt in optimizers.values():                       # no capture: float lr everywhere
        assert all(isinstance(g["lr"], float) for g in opt.param_groups)
    state = algo.checkpoint_state()
    for saved in (state["optimizer"], state["q_critic"]["optimizer"]):
        for group in saved["param_groups"]:
            group["lr"] = 1e-4                                  # a float, as an old checkpoint
    algo.restore_checkpoint(state)
    for name, opt in optimizers.items():
        for group in opt.param_groups:
            assert isinstance(group["lr"], float) and group["lr"] == pytest.approx(1e-4), name
    # The captured kind, as OffPolicy converts it under cuda_graph: the live tensor survives.
    for opt in optimizers.values():
        tensorize_lr(opt)
    live = {name: [g["lr"] for g in opt.param_groups] for name, opt in optimizers.items()}
    for saved in (state["optimizer"], state["q_critic"]["optimizer"]):
        for group in saved["param_groups"]:
            group["lr"] = 2e-4
    algo.restore_checkpoint(state)
    for name, opt in optimizers.items():
        for group, tensor in zip(opt.param_groups, live[name]):
            assert group["lr"] is tensor, name
            assert tensor.item() == pytest.approx(2e-4) and tensor.host_value == pytest.approx(2e-4), name


def test_critic_reads_privileged_observations():
    torch.manual_seed(0)
    critic_dim = OBS_DIM + 3
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                      critic_obs_dim=critic_dim)
    assert "critic_obs" in buffer.declared_keys
    assert algo.rollout_policy.critic_obs_keys == ["critic_obs"]

    _, logs = _train(algo, _ReachEnv(critic_obs_dim=critic_dim), updates=20)
    assert all(torch.isfinite(torch.tensor(v))
               for entry in logs for v in entry.values())
    assert read(buffer)["critic_obs"].abs().max() > 0, "privileged obs never reached the buffer"


def test_an_asymmetric_q_critic_refuses_a_missing_critic_obs():
    critic_dim = OBS_DIM + 3
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, critic_obs_dim=critic_dim)
    with pytest.raises(ValueError, match="critic_obs_keys is configured.*critic_obs was not provided"):
        algo.rollout_policy.act({"obs": torch.zeros(NUM_ENVS, OBS_DIM)})


def test_terminal_obs_ring_field_holds_the_observation_each_step_led_to():
    """``truncation_bootstrap: terminal_obs``: the buffer gains the per-step ``final_obs``, the
    collector fills it with the observation each transition led to — at a timeout the pre-reset
    one from ``info["final_obs"]`` — and a truncated window bootstraps from it."""
    torch.manual_seed(0)
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, capacity_per_env=128,
                                      truncation_bootstrap="terminal_obs")
    assert "final_obs" in buffer.timestep_keys
    # Every third episode times out, so timeouts land on interior rows of a T=4 slot
    # (step 29 -> row 1): a slot's last row is never an n-step anchor without a declared
    # per-slot boundary, and every fourth timeout of a 10-step episode would sit exactly there.
    _, logs = _train(algo, _FinalObsReachEnv(timeout_every=3), updates=30)
    assert all(torch.isfinite(torch.tensor(v))
               for entry in logs for v in entry.values())

    data = read(buffer)
    truncated, terminated = data["truncated"], data["terminated"]
    assert truncated.any() and terminated.any()
    # Every finished env's row holds the env's ``final_obs`` report — offset from the row's
    # own observation, so neither the pre-step observation nor the post-reset draw passes for
    # it — on terminations as on timeouts: the field has one meaning, the observation the
    # transition led to, pre-reset. Only the truncated rows' targets read it.
    offset = _FinalObsReachEnv.FINAL_OBS_OFFSET
    assert torch.equal(data["final_obs"][truncated], data["obs"][truncated] + offset)
    assert torch.equal(data["final_obs"][terminated], data["obs"][terminated] + offset)
    batch = draw_nstep(
        buffer,
        256,
        strategy=algo.sampling,
        n_step=1,
        next_keys=["obs"],
        truncation_bootstrap="terminal_obs",
    )
    drawn = batch["truncated"]
    assert drawn.any()
    # The truncated window's target reads the terminal field, not the next row's ``obs``.
    assert torch.equal(batch["next_obs"][drawn], batch["final_obs"][drawn])
    assert torch.equal(batch["next_obs"][drawn], batch["obs"][drawn] + offset)


def test_terminal_obs_trailing_windows_read_final_obs_past_the_slot_end():
    """``window_mode: trailing`` with ``n_step > 1``: a window anchored near the slot end reads its
    truncated row's ``final_<key>`` at ``rows + K - 1``, up to ``n_step - 1`` rows past the slot,
    so the field carries ``n_step - 1`` trailing rows like ``reward`` / ``terminated`` /
    ``truncated`` — without them the gather runs off the field's ``T`` rows."""
    torch.manual_seed(0)
    n_step = 3
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, capacity_per_env=128,
                                      truncation_bootstrap="terminal_obs", n_step=n_step,
                                      window_mode="trailing")
    assert buffer.window_mode == "trailing"
    assert buffer.trailing_steps["final_obs"] == n_step - 1
    assert buffer.trailing_steps["truncated"] == n_step - 1 and buffer.trailing_steps["obs"] == n_step
    # 11-step episodes timing out every third episode rotate the timeout over the four rows of
    # a T=4 slot (step 32 -> row 0, 65 -> row 1, 98 -> row 2, ...), so windows anchored at a
    # slot's last rows read their truncated row's ``final_obs`` one or two rows past the slot.
    _, logs = _train(algo, _FinalObsReachEnv(episode_len=11, timeout_every=3), updates=40)
    assert all(torch.isfinite(torch.tensor(v)) for entry in logs for v in entry.values())
    offset = _FinalObsReachEnv.FINAL_OBS_OFFSET
    # Spy on the buffer's gather to see the rows the draw reads ``final_obs`` at: the one call
    # that names the field, one row per drawn window, in batch order.
    final_rows = []
    gather = buffer.gather

    def spying_gather(rows, cols, keys):
        if list(keys) == ["final_obs"]:  # the draw's bootstrap read of the field alone
            final_rows.append(rows.clone())
        return gather(rows, cols, keys)

    buffer.gather = spying_gather
    try:
        batch = draw_nstep(
            buffer,
            512,
            strategy=algo.sampling,
            n_step=n_step,
            next_keys=["obs"],
            truncation_bootstrap="terminal_obs",
        )
    finally:
        buffer.gather = gather
    reduce_windows(batch, gamma=algo.gamma)
    (rows,) = final_rows
    past = rows >= buffer.T  # the read row is a trailing row
    assert past.any(), "no window read final_obs past the slot end"
    # Which windows actually ended at a truncation: their successor is the report, offset from
    # the anchor's own observation (the target holds still within an episode), the rest read
    # the plain next observation.
    from_report = (batch["next_obs"] == batch["obs"] + offset).all(dim=-1)
    truncated_past = past & from_report
    assert truncated_past.any(), "no truncated window read its final_obs from a trailing row"
    # Every window that ended at a truncation, in-slot or past it, bootstraps from the report,
    # keeps the bootstrap on, and carries gamma**K for its K.
    assert bool(batch["bootstrap_mask"][from_report].eq(1).all())
    gammas = torch.tensor([algo.gamma ** k for k in range(1, n_step + 1)])
    assert torch.isclose(batch["discount"][from_report].unsqueeze(-1), gammas).any(dim=-1).all()
    assert torch.equal(batch["next_obs"][truncated_past], batch["obs"][truncated_past] + offset)


def test_terminal_obs_takes_the_training_env_split_and_clip():
    """``final_obs`` reaches the collector through ``TrainingEnv.step``, which puts it through
    the same policy split and ``clip_obs`` as the step's observation — so the buffer never holds
    a terminal observation outside the range every other stored observation is clamped to."""
    torch.manual_seed(0)
    clip = 5.0
    assert clip < _FinalObsReachEnv.FINAL_OBS_OFFSET - 1.0
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, capacity_per_env=128,
                                      truncation_bootstrap="terminal_obs")
    _train(algo, TrainingEnv(_FinalObsReachEnv(), clip_obs=clip, final_keys=["obs"]), updates=30)
    data = read(buffer)
    truncated = data["truncated"]
    assert truncated.any()
    assert torch.equal(data["final_obs"][truncated],
                       torch.full_like(data["obs"][truncated], clip))
    assert data["final_obs"].abs().max() <= clip and data["obs"].abs().max() <= clip


def test_terminal_obs_final_obs_without_the_policy_key_fails_at_that_step():
    """A ``final_obs`` that is present but not keyed by the policy obs key would let the
    post-reset observation pass for the terminal one; the collector raises at that step —
    before a row is written — naming the key."""
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                      truncation_bootstrap="terminal_obs")
    with pytest.raises(KeyError, match=r"no final_obs\['obs'\]"):
        _train(algo, _MiskeyedFinalObsReachEnv(), updates=1)
    assert buffer.complete_slots == 0


def test_terminal_obs_env_that_never_reports_final_obs_fails_at_the_truncated_rollout():
    """Isaac Lab 3 puts ``final_obs`` in the info only on steps where some env finished, so a
    step without it is not an error. An env that truncates episodes without ever reporting it
    would bootstrap every truncated target from the post-reset observation: the collector
    raises at the end of the rollout that recorded the truncation — one host read per rollout,
    no per-step ``truncated.any()`` sync."""
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                 truncation_bootstrap="terminal_obs")
    with pytest.raises(RuntimeError, match=r"final_keys.*never carried final_obs"):
        _train(algo, _ReachEnv(), updates=60)


def test_terminal_obs_env_that_drops_final_obs_on_truncation_steps_fails_at_that_rollout():
    """An env (or info-filtering wrapper) that reports ``final_obs`` on termination steps but
    not on truncation steps stores every truncated row post-reset. Having seen the key once must
    not excuse that: the check decides on the truncations recorded while the key was absent and
    only words the message by whether the key was ever seen."""
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                 truncation_bootstrap="terminal_obs")
    with pytest.raises(RuntimeError, match=r"a truncated step's info lacked final_obs"):
        _train(algo, _TruncationDropsFinalObsReachEnv(), updates=60)


def test_terminal_obs_accepts_final_obs_only_on_done_steps():
    """The Isaac Lab 3 contract: ``final_obs`` appears only on steps where an episode ended.
    The buffer still holds the observation each transition led to — the step's own where the
    key is absent, the pre-reset report at a timeout."""
    torch.manual_seed(0)
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, capacity_per_env=128,
                                      truncation_bootstrap="terminal_obs")
    _, logs = _train(algo, _DoneStepsFinalObsReachEnv(), updates=30)
    assert all(torch.isfinite(torch.tensor(v)) for entry in logs for v in entry.values())
    data = read(buffer)
    truncated, terminated = data["truncated"], data["terminated"]
    assert truncated.any() and terminated.any()
    offset = _FinalObsReachEnv.FINAL_OBS_OFFSET
    assert torch.equal(data["final_obs"][truncated], data["obs"][truncated] + offset)
    assert torch.equal(data["final_obs"][terminated], data["obs"][terminated] + offset)
    plain = ~(truncated | terminated)
    assert plain.any()
    # Where no env finished, the key was absent and the field holds the step's successor.
    assert (data["final_obs"][plain] != data["obs"][plain] + offset).any(dim=-1).all()


def test_top_level_info_tensors_named_like_ring_fields_never_reach_the_ring():
    """The collector forwards declared per-step fields from ``info["fields"]`` only. A
    top-level ``info["obs"]`` / ``info["reward"]`` tensor is telemetry: it neither overwrites
    the stored observation nor collides with the reward write, and an undeclared name under
    ``fields`` is ignored."""
    torch.manual_seed(0)
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, capacity_per_env=64)
    assert "bogus" not in buffer.timestep_keys
    _train(algo, _NoisyInfoReachEnv(), updates=5)
    data = read(buffer)
    assert data["obs"].abs().sum() > 0 and data["reward"].abs().sum() > 0      # the env's values, not the zeros
    assert "bogus" not in data


def test_external_collection_refuses_terminal_obs_on_both_seams():
    """Only ``LocalCollector`` writes ``final_<key>``; an external (dex-scale) rollout's fill
    path would leave the column zero and every truncated target would bootstrap from an
    all-zero observation with nothing raising. The learner refuses the mode in
    ``validate_external_collection`` (before any worker boots a simulator) and the rollout
    assembler refuses it on the worker — the same text at both seams."""
    from types import SimpleNamespace

    from dex_rl.algos.off_policy.algo import TERMINAL_OBS_NEEDS_LOCAL_COLLECTOR
    from dex_rl.algos.off_policy.assembly import assemble_off_policy_rollout_policy
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, truncation_bootstrap="terminal_obs")
    with pytest.raises(NotImplementedError, match=r"final_<key>.*LocalCollector") as learner:
        algo.validate_external_collection()
    with pytest.raises(NotImplementedError, match=r"final_<key>.*LocalCollector") as worker:
        assemble_off_policy_rollout_policy(
            exp=SimpleNamespace(algo_cfg={"truncation_bootstrap": "terminal_obs"}))
    assert str(learner.value) == str(worker.value) == TERMINAL_OBS_NEEDS_LOCAL_COLLECTOR
    plain, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS)
    plain.validate_external_collection()                # pre_timeout needs no local writer


def test_terminal_obs_rejects_a_mis_batched_final_obs():
    """A ``final_obs`` that lost its env dim would be broadcast by ``where`` into every
    truncated row — two envs timing out together would share one terminal observation — so
    the collector checks the shape at the first step, like the presence check."""
    assert NUM_ENVS > 1
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                      truncation_bootstrap="terminal_obs")
    with pytest.raises(ValueError, match=r"final_obs'\]\['obs'\] has shape"):
        _train(algo, _MisbatchedFinalObsReachEnv(), updates=1)
    assert buffer.complete_slots == 0


# ---------------------------------------------------------------------------
# Warmup / scheduling
# ---------------------------------------------------------------------------

def test_no_gradient_steps_before_the_ring_is_warm():
    torch.manual_seed(0)
    algo, policy, _ = make_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, min_complete_slots=NUM_ENVS * 10)
    before = [p.detach().clone() for p in policy.parameters()]

    _, logs = _train(algo, _ReachEnv(), updates=3)
    assert all("q_loss" not in entry for entry in logs)
    assert all("warmup_frac" in entry for entry in logs)
    # Weights are frozen, but obs statistics still advance over what was
    # collected — that is the point of a warmup.
    assert all(torch.equal(a, b) for a, b in zip(before, policy.parameters()))
    assert algo.policy.obs_normalizer.norms["obs"].count.item() > 1.0


def test_delayed_actor_updates_run_less_often_than_critic_updates():
    torch.manual_seed(0)
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                 policy_loss="td3", gradient_steps=4)
    calls = {"actor": 0, "critic": 0}
    inner_actor, inner_critic = algo.actor_opt_step.fn, algo.critic_opt_step.fn

    def counting_actor(batch):
        calls["actor"] += 1
        return inner_actor(batch)

    def counting_critic(batch):
        calls["critic"] += 1
        return inner_critic(batch)

    # The optimizer steps bound the context builders at construction; count through them.
    algo.actor_opt_step.fn, algo.critic_opt_step.fn = counting_actor, counting_critic
    _, logs = _train(algo, _ReachEnv(), updates=10)
    trained = [entry for entry in logs if "q_loss" in entry]
    assert trained, "never reached the training phase"
    # policy_delay=2: the critic trains on every gradient step, the actor on
    # every second one — and its loss still reaches every update's logs.
    assert calls["actor"] > 0
    assert calls["critic"] == 2 * calls["actor"]
    assert all("actor_loss" in entry for entry in trained)


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_update_reports_the_critic_and_actor_diagnostics(policy_loss):
    """The metrics moved from ``compute_training_diagnostics`` into the losses
    that build them, so they must still arrive under the same names — and only
    under the configuration that has a loss to report them.  ``policy_entropy``
    is SAC's: TD3's actor objective has no log-probability in it.
    """
    torch.manual_seed(0)
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                 policy_loss=policy_loss, gradient_steps=4)
    _, logs = _train(algo, _ReachEnv(), updates=10)
    trained = [entry for entry in logs if "q_loss" in entry]
    assert trained, "never reached the training phase"

    for entry in trained:
        for key in ("q_mean", "q_target_mean"):
            assert key in entry, f"{policy_loss} update missing {key}"
            assert math.isfinite(entry[key]), f"{key} not finite: {entry[key]}"
        assert ("policy_entropy" in entry) == (policy_loss == "sac")


# ---------------------------------------------------------------------------
# Recurrent (sequence replay)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("state_init", ["stored", "zero"])
def test_recurrent_off_policy_learns_a_reaching_task(state_init):
    """Recurrent SAC must actually improve, not merely stay finite.

    Every mechanical test passed while the recurrent critic was affine in the
    action and the actor could only express a constant — mechanics-only coverage
    is exactly what let that through, so this asserts on the learning curve.
    """
    torch.manual_seed(0)
    from fixtures import make_recurrent_off_policy
    # 150 updates, not fewer: the curve is gradual (about -11.8 to -4.7) and the
    # window-to-window scatter is around 1.0, so a shorter horizon leaves the
    # comparison below deciding on noise in either direction.
    algo, _, _ = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, state_init=state_init,
        seq_length=4, burn_in=4, capacity_per_env=256,
        batch_size=32, gradient_steps=8, lr=3e-3)
    rewards, _ = _train(algo, _ReachEnv(), updates=150)

    early = sum(rewards[5:15]) / 10
    late = sum(rewards[-10:]) / 10
    assert late > early, f"no improvement: {early:.3f} → {late:.3f}"


def test_recurrent_distributional_off_policy_learns_a_reaching_task():
    """The recurrent categorical critic has to close the actor-critic loop too.

    Same curve as the scalar test above, with the whole return distribution
    carried through the window's bootstrap gather and the projection. A gather
    that mixed the atom axis with time, or an actor handed logits where it
    expects a value, still trains and still reports finite metrics — the failure
    only shows up as a flat curve.
    """
    torch.manual_seed(0)
    from fixtures import make_recurrent_off_policy
    # The support has to cover the returns this task produces: episodes are 10
    # steps at roughly -1.2 to -0.5 a step, so +/-20 spans them with room for the
    # untrained critic's early estimates.
    algo, _, _ = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, seq_length=4, burn_in=4,
        capacity_per_env=256, batch_size=32, gradient_steps=8, lr=3e-3,
        num_atoms=51, v_min=-20.0, v_max=20.0)
    rewards, _ = _train(algo, _ReachEnv(), updates=150)

    early = sum(rewards[5:15]) / 10
    late = sum(rewards[-10:]) / 10
    assert late > early, f"no improvement: {early:.3f} → {late:.3f}"


def test_overlapping_windows_size_the_snapshot_ring_by_the_stride():
    """One snapshot per window START, and starts advance by the stride — so
    halving it doubles the state ring. That cost is the reason overlap and
    stored critic state cannot be treated as a free cross."""
    from fixtures import make_recurrent_off_policy

    capacity, seq = 64, 4
    tiled, _, _ = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, capacity_per_env=capacity,
        recurrent={"seq_length": seq, "burn_in": seq, "state_init": "stored"})
    overlapped, _, _ = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, capacity_per_env=capacity,
        recurrent={"seq_length": seq, "burn_in": seq, "state_init": "stored",
                   "stride": seq // 2})

    assert tiled.stride == seq and overlapped.stride == seq // 2

    def windows(algo):
        specs = [s for s in algo.algo_tensor_specs()
                 if s.name.startswith("_rnn_")]
        assert specs, "stored-state mode declares no snapshot specs"
        return {s.time_steps for s in specs}

    assert windows(tiled) == {tiled.buffer.T // seq}
    assert windows(overlapped) == {overlapped.buffer.T // (seq // 2)}


def test_a_stride_that_does_not_divide_the_window_is_rejected_at_construction():
    from fixtures import make_recurrent_off_policy

    with pytest.raises(ValueError, match="divide seq_length"):
        make_recurrent_off_policy(
            OBS_DIM, ACTION_DIM, NUM_ENVS,
            recurrent={"seq_length": 4, "burn_in": 4, "state_init": "zero",
                       "stride": 3})


@pytest.mark.parametrize("state_init", ["zero", "stored"])
def test_overlapping_windows_train_end_to_end(state_init):
    """Overlap changes which rows a window starts on and nothing else about the
    update, so it has to train exactly as tiling does."""
    torch.manual_seed(0)
    from fixtures import make_recurrent_off_policy

    algo, _, _ = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, capacity_per_env=128,
        min_complete_slots=NUM_ENVS * 2, batch_size=8, lr=3e-3,
        recurrent={"seq_length": 4, "burn_in": 4, "state_init": state_init,
                   "stride": 2})
    _, logs = _train(algo, _ReachEnv(), updates=40)

    trained = [entry for entry in logs if "q_loss" in entry]
    assert trained, "never reached the training phase"
    for entry in trained:
        for key, value in entry.items():
            assert torch.isfinite(torch.tensor(value)), f"{key} went non-finite"


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_a_recurrent_actor_can_pair_with_a_feedforward_critic(policy_loss):
    """The right shape whenever the critic is privileged.

    A asymmetric critic reads the true state the actor is inferring, so it has
    nothing to remember; making it recurrent asks it to fit Q over a *learned*
    state instead, which is strictly harder for no gain. Its window rows are
    dropped rather than burned in, and the widths it returns have to match what
    a recurrent critic returns or the loss and the bootstrap gather would index
    different positions depending on the critic.
    """
    from fixtures import make_q_critic_cfg, make_recurrent_off_policy

    torch.manual_seed(0)
    seq, burn = 4, 4
    algo, policy, _ = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss=policy_loss,
        seq_length=seq, burn_in=burn, capacity_per_env=128,
        min_complete_slots=NUM_ENVS * 2, batch_size=8, lr=3e-3,
        q_critic_cfg=make_q_critic_cfg(OBS_DIM, ACTION_DIM,
                                       hidden_dims=[32, 32], lr=3e-3))
    assert policy.is_recurrent and algo.is_recurrent
    assert not algo.q_critic.is_recurrent

    _, logs = _train(algo, _ReachEnv(), updates=40)
    trained = [entry for entry in logs if "q_loss" in entry]
    assert trained, "never reached the training phase"
    for entry in trained:
        for key, value in entry.items():
            assert torch.isfinite(torch.tensor(value)), f"{key} went non-finite"


def test_a_recurrent_critic_without_a_recurrent_update_is_rejected():
    """The reverse pairing cannot work: only the sequence update unrolls a
    critic over a window, so the flat update would hand a recurrent critic
    single transitions with no time axis."""
    from fixtures import make_off_policy, make_recurrent_q_critic_cfg

    with pytest.raises(ValueError, match="recurrent but the update is not"):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                        q_critic_cfg=make_recurrent_q_critic_cfg(
                            OBS_DIM, ACTION_DIM, lstm_units=8))


@pytest.mark.parametrize("state_init", ["stored", "zero"])
@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_recurrent_off_policy_trains_end_to_end(policy_loss, state_init):
    torch.manual_seed(0)
    from fixtures import make_recurrent_off_policy
    algo, _, _ = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss=policy_loss,
        state_init=state_init, capacity_per_env=128,
        min_complete_slots=NUM_ENVS * 2, batch_size=8, lr=3e-3)
    _, logs = _train(algo, _ReachEnv(), updates=40)

    trained = [entry for entry in logs if "q_loss" in entry]
    assert trained, "never reached the training phase"
    for entry in trained:
        for key, value in entry.items():
            assert torch.isfinite(torch.tensor(value)), f"{key} went non-finite"


@pytest.mark.parametrize("burn_in,seq_length", [(2, 3), (0, 4)])
def test_recurrent_context_reads_exactly_the_span_rows_it_should(burn_in, seq_length):
    """Pin which span rows each recurrent output is allowed to depend on.

    ``q_values[t]`` scores ``(s_{B+t}, a_{B+t})`` off a state unrolled from the
    span start and ``next_q_values[t]`` bootstraps one step further on, so
    perturbing span row ``p`` must move ``q_values[t]`` for every ``t >= p - B``
    and ``next_q_values[t]`` for every ``t >= p - B - 1``, and nothing besides.
    The target itself is assembled in the loss, and the rest of its ingredients
    come off the ring rather than the network, so the bootstrap values are where
    an observation can reach it. An earlier
    output reacting means a future observation leaked backwards; a later one
    staying put means the bootstrap read a stale row.

    This is the alignment the end-to-end tests cannot see: a target gathered one
    position off still trains, stays finite, and reports plausible losses.
    """
    from fixtures import make_recurrent_off_policy

    torch.manual_seed(0)
    # TD3 with smoothing off: the target action is a mode, so the whole context
    # is a deterministic function of the batch and a per-row delta means what it
    # says. Left on, the redrawn noise is as large as the effect being measured.
    algo, _, buffer = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3", state_init="zero",
        seq_length=seq_length, burn_in=burn_in, capacity_per_env=24,
        target={"tau": 0.05, "update_freq": 1, "reduction": "min",
                "policy_source": "lagged", "action_noise": None})

    torch.manual_seed(1)
    fill_rounds(buffer, 1, lambda: dict(
            obs=torch.randn(NUM_ENVS, OBS_DIM),
            action=torch.randn(NUM_ENVS, ACTION_DIM).clamp(-1.0, 1.0),
            reward=torch.randn(NUM_ENVS),
            done=torch.zeros(NUM_ENVS, dtype=torch.bool),
            terminated=torch.zeros(NUM_ENVS, dtype=torch.bool),
            truncated=torch.zeros(NUM_ENVS, dtype=torch.bool)))

    span = burn_in + seq_length + 1
    torch.manual_seed(2)
    batch = draw_sequences(
        buffer, 16, strategy=algo.sampling, seq_length=seq_length, burn_in=burn_in, n_step=1
    )
    batch.update(algo.reduce_windows(batch))
    with torch.no_grad():
        base = algo.build_critic_context(batch)
        control = algo.build_critic_context(batch)
    assert torch.equal(control["next_q_values"], base["next_q_values"]), (
        "context is not deterministic, so no per-row delta below is meaningful")

    def moved(new, old):
        """Scored positions whose value changed, over all leading axes."""
        delta = (new - old).abs()
        per_position = delta.reshape(-1, delta.shape[-1]).amax(dim=0)
        return [t for t, d in enumerate(per_position.tolist()) if d > 1e-6]

    for row in range(span):
        probe = {key: value.clone() for key, value in batch.items()}
        probe["obs"][:, row] += 10.0
        with torch.no_grad():
            out = algo.build_critic_context(probe)

        # The scored bus stops before the bootstrap tail, but it still covers
        # the burn-in rows: those carry no gradient yet set the start state.
        expected_values = ([t for t in range(seq_length) if t >= row - burn_in]
                           if row < burn_in + seq_length else [])
        expected_target = [t for t in range(seq_length) if t >= row - burn_in - 1]
        assert moved(out["q_values"], base["q_values"]) == expected_values, (
            f"span row {row} moved the wrong scored values")
        assert moved(out["next_q_values"],
                     base["next_q_values"]) == expected_target, (
            f"span row {row} moved the wrong targets")


def test_stored_state_declares_snapshots_and_zero_init_does_not():
    from fixtures import make_recurrent_off_policy
    stored, _, stored_buffer = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, state_init="stored")
    zero, _, zero_buffer = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, state_init="zero")

    assert any(k.startswith("_rnn_") for k in stored_buffer.declared_keys)
    assert not any(k.startswith("_rnn_") for k in zero_buffer.declared_keys)
    assert stored.is_recurrent and zero.is_recurrent


def test_rollout_state_survives_a_gradient_step():
    """Training unrolls the same module the collector acts with, so the live
    rollout state must be put back or the next env step continues from a
    training window's state."""
    torch.manual_seed(0)
    from fixtures import make_recurrent_off_policy
    algo, policy, _ = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, capacity_per_env=128,
        min_complete_slots=NUM_ENVS * 2, batch_size=8)
    _train(algo, _ReachEnv(), updates=30)

    before = [t.clone() for t in policy.get_hidden_states()]
    algo._sampled_gradient_step()
    after = policy.get_hidden_states()
    assert all(torch.equal(a, b) for a, b in zip(before, after))


def test_target_unroll_does_not_clobber_the_stored_actor_snapshot():
    """``load_rnn_state``'s contract: with a size-1 layers dim the loaded state
    ALIASES the batch tensor, and a no_grad unroll updates state in place — so
    an uncloned target pass writes through the alias and the online actor,
    seeded afterwards from the same batch entry, starts every window from the
    target's end-of-window state instead of the collected snapshot. Silent:
    every metric stays finite and training proceeds."""
    torch.manual_seed(0)
    from fixtures import make_recurrent_off_policy
    algo, _, _ = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, state_init="stored",
        capacity_per_env=128, min_complete_slots=NUM_ENVS * 2, batch_size=8)
    _train(algo, _ReachEnv(), updates=30)

    batch = algo._sample()
    snapshots = {k: v.clone() for k, v in batch.items()
                 if k.startswith("_rnn_actor")}
    assert snapshots, "a stored-init batch must carry actor snapshots"
    assert any(v.abs().sum() > 0 for v in snapshots.values()), \
        "trained snapshots should be non-zero, or this test proves nothing"

    algo._recurrent_target_actions(batch)

    for key, before in snapshots.items():
        assert torch.equal(batch[key], before), \
            f"the target unroll wrote through {key} in place"


def test_stored_nstep_entropy_is_rejected_on_the_recurrent_path():
    """Sequence sampling never produces the ``nstep_log_prob`` the stored
    reduction reads (only the flat sampler does), so this combination used to
    KeyError on the first gradient step after the simulator had booted."""
    from fixtures import make_recurrent_off_policy

    entropy = {"enabled": True, "tune": True, "init_alpha": 0.2,
               "target_entropy": None, "n_step_correction": "stored",
               "alpha_max": None,
               "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4}}
    with pytest.raises(ValueError, match="not implemented"):
        make_recurrent_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                  n_step=2, entropy=entropy)


def test_the_dataclass_contract_constructs_the_algorithm():
    """``asdict(OffPolicyConfig(...))`` is documented as passable straight to
    ``OffPolicy``; the contract rots silently whenever the algorithm grows a
    required key the dataclass never carried."""
    from dataclasses import asdict

    from fixtures import make_off_policy_algo_cfg, make_policy, make_q_critic_cfg

    from dex_rl.algos.off_policy import OffPolicy
    from dex_rl.algos.off_policy.config import OffPolicyConfig
    from dex_rl.buffers import RecycleOldest, ReplayRules, SlotBuffer

    for policy_loss in ("sac", "td3"):
        base = make_off_policy_algo_cfg(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                        policy_loss=policy_loss)
        cfg = asdict(OffPolicyConfig(**base))
        if policy_loss == "sac":
            policy = make_policy(OBS_DIM, ACTION_DIM, value_head=False,
                                 squash="tanh", action_bounds=[-1.0, 1.0],
                                 num_envs=NUM_ENVS)
        else:
            policy = make_policy(OBS_DIM, ACTION_DIM, value_head=False,
                                 sigma_mode="fixed", fixed_sigma=0.1,
                                 squash="truncated", tanh_loc=True,
                                 action_bounds=[-1.0, 1.0], num_envs=NUM_ENVS)
        buffer = SlotBuffer(horizon=HORIZON, slots_per_round=NUM_ENVS, capacity_slots=max(1, 8 // HORIZON) * NUM_ENVS, min_complete_slots=NUM_ENVS, replay_rules=ReplayRules(retention=RecycleOldest()))
        OffPolicy(policy, buffer, cfg,
                  q_critic_cfg=make_q_critic_cfg(OBS_DIM, ACTION_DIM))


def test_buffer_block_cross_checks_fail_at_assembly():
    """A missing buffer block and a recurrent span that cannot fit one slot
    both surface at assembly — not after the simulator booted."""
    from types import SimpleNamespace

    from dex_rl.algos.off_policy.assembly import assemble_off_policy_buffer

    with pytest.raises(ValueError, match="capacity_slots is required"):
        assemble_off_policy_buffer(
            exp=SimpleNamespace(num_envs=4, rollout_horizon=16, algo_cfg={}, buffer={}), device="cpu")
    with pytest.raises(ValueError, match="algo_cfg.replay"):           # policy keys are not mechanism
        assemble_off_policy_buffer(
            exp=SimpleNamespace(num_envs=4, rollout_horizon=16, algo_cfg={},
                                buffer={"capacity_slots": 8, "retention": "RecycleOldest"}), device="cpu")
    with pytest.raises(ValueError, match="exceeds rollout_horizon"):
        assemble_off_policy_buffer(
            exp=SimpleNamespace(num_envs=4, rollout_horizon=8, buffer={"capacity_slots": 8},
                                algo_cfg={"recurrent": {"seq_length": 8, "burn_in": 4}}),
            device="cpu")
    with pytest.raises(ValueError, match=r"n_step \+ 1 = 9 exceeds rollout_horizon=8"):   # flat span, at assembly
        assemble_off_policy_buffer(
            exp=SimpleNamespace(num_envs=4, rollout_horizon=8, buffer={"capacity_slots": 8},
                                algo_cfg={"n_step": 8}),
            device="cpu")


def test_recurrent_block_is_required_for_a_recurrent_policy():
    from fixtures import make_recurrent_off_policy
    with pytest.raises(ValueError, match="requires an algo_cfg.recurrent block"):
        make_recurrent_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, recurrent=None)


def test_recurrent_block_on_a_feedforward_policy_is_rejected():
    with pytest.raises(ValueError, match="policy graph is feed-forward"):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                        recurrent={"seq_length": 4, "burn_in": 2,
                                   "state_init": "zero"})


# ---------------------------------------------------------------------------
# Recurrent critic stored state (critic_state_init)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("critic_state_init,expect_stored",
                         [("stored", True), ("zero", False)])
def test_critic_state_init_gates_the_qcritic_snapshots(critic_state_init,
                                                       expect_stored):
    """``stored`` declares ``_rnn_qcritic*`` and wires the rollout to advance the
    critics; ``zero`` (the default) does neither, so the path is unchanged."""
    from fixtures import make_recurrent_off_policy
    algo, _, buffer = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, critic_state_init=critic_state_init)
    has_snapshots = any(k.startswith("_rnn_qcritic") for k in buffer.declared_keys)
    assert has_snapshots is expect_stored
    assert (algo.rollout_policy.q_critic is not None) is expect_stored
    assert algo.critic_state_init == critic_state_init


def test_zero_critic_init_matches_the_pre_feature_spec_set():
    """A config that never mentions critic_state_init must behave exactly as
    before: the actor's snapshots only, never the critics'."""
    from fixtures import make_recurrent_off_policy
    _, _, buffer = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, state_init="stored")
    rnn_keys = {k for k in buffer.declared_keys if k.startswith("_rnn_")}
    assert rnn_keys and not any(k.startswith("_rnn_qcritic") for k in rnn_keys)


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_stored_critic_snapshots_are_collected_and_consumed(policy_loss):
    """A rollout advances and stores the critics' recurrent state, and a
    recurrent update seeds from it and stays finite."""
    torch.manual_seed(0)
    from fixtures import make_recurrent_off_policy
    algo, _, buffer = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss=policy_loss,
        critic_state_init="stored", capacity_per_env=128,
        min_complete_slots=NUM_ENVS * 2, batch_size=8, lr=3e-3)
    _, logs = _train(algo, _ReachEnv(), updates=40)

    snapshots = [read(buffer)[k] for k in buffer.declared_keys
                 if k.startswith("_rnn_qcritic")]
    assert snapshots, "no critic snapshots were declared"
    assert any(s.abs().sum() > 0 for s in snapshots), \
        "critic snapshots never advanced off the zero start"

    trained = [entry for entry in logs if "q_loss" in entry]
    assert trained, "never reached the training phase"
    for entry in trained:
        for key, value in entry.items():
            assert torch.isfinite(torch.tensor(value)), f"{key} went non-finite"


def test_stored_critic_rollout_state_survives_a_gradient_step():
    """The window unrolls overwrite the critics' state (and at the sampled batch
    size); the live rollout state must be restored, exactly as the actor's is."""
    torch.manual_seed(0)
    from fixtures import make_recurrent_off_policy
    algo, _, _ = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, critic_state_init="stored",
        capacity_per_env=128, min_complete_slots=NUM_ENVS * 2, batch_size=8)
    _train(algo, _ReachEnv(), updates=30)

    before = [[t.clone() for t in graph.get_state()["encoder"]]
              for graph in algo.q_critic.graphs]
    algo._sampled_gradient_step()
    after = [graph.get_state()["encoder"] for graph in algo.q_critic.graphs]
    assert all(torch.equal(a, b)
               for was, now in zip(before, after)
               for b, a in zip(was, now))


def test_stored_critic_requires_a_recurrent_critic():
    """A feed-forward Q critic has no recurrent state to snapshot, so asking to
    store it is a misconfiguration caught at construction."""
    from fixtures import make_q_critic_cfg, make_recurrent_off_policy
    ff_critic = make_q_critic_cfg(OBS_DIM, ACTION_DIM)
    with pytest.raises(ValueError, match="feed-forward and has no state"):
        make_recurrent_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                  critic_state_init="stored", q_critic_cfg=ff_critic)


def test_stored_critic_still_rejects_an_affine_critic():
    """The dQ/da probe runs whatever the seeding mode, so stored must not mask an
    action-affine critic (which its own snapshot machinery would happily feed)."""
    from fixtures import make_recurrent_off_policy, make_recurrent_q_critic_cfg
    q_cfg = make_recurrent_q_critic_cfg(OBS_DIM, ACTION_DIM, lstm_units=16)
    del q_cfg["graph"]["post"]
    q_cfg["graph"]["q_head"]["inputs"] = {"emb": "q_fused"}
    q_cfg["graph"]["q_head"]["input_dim"] = 16 + ACTION_DIM
    with pytest.raises(ValueError, match="affine in the action"):
        make_recurrent_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                  critic_state_init="stored", q_critic_cfg=q_cfg)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def test_checkpoint_round_trip_restores_actor_critics_and_temperature():
    torch.manual_seed(0)
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                 capacity_per_env=128)
    _train(algo, _ReachEnv(), updates=15)
    state = copy.deepcopy(algo.checkpoint_state())

    obs = {"obs": torch.randn(NUM_ENVS, OBS_DIM)}
    with torch.no_grad():
        expected = algo.policy.predict(obs)["mode"]
    expected_alpha = algo.alpha.item()

    restored, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                     capacity_per_env=128)
    restored.restore_checkpoint(state)
    with torch.no_grad():
        assert torch.allclose(restored.policy.predict(obs)["mode"], expected)
    assert restored.alpha.item() == pytest.approx(expected_alpha)
    assert restored._update_count == algo._update_count

    bus = {"obs": torch.randn(4, OBS_DIM), "action": torch.randn(4, ACTION_DIM)}
    assert torch.allclose(restored.q_critic.q_values(bus).detach(),
                          algo.q_critic.q_values(bus).detach())


# ---------------------------------------------------------------------------
# Configuration guards
# ---------------------------------------------------------------------------

def _build_off_policy(policy, cfg=None):
    """Construct :class:`OffPolicy` directly, bypassing the fixture's defaults."""
    from fixtures import make_q_critic_cfg

    from dex_rl.algos.off_policy import OffPolicy
    from dex_rl.buffers import RecycleOldest, ReplayRules, SlotBuffer
    return OffPolicy(
        policy, SlotBuffer(horizon=HORIZON, slots_per_round=NUM_ENVS, capacity_slots=max(1, 8 // HORIZON) * NUM_ENVS, min_complete_slots=NUM_ENVS, replay_rules=ReplayRules(retention=RecycleOldest())),
        cfg if cfg is not None
        else make_off_policy_algo_cfg(OBS_DIM, ACTION_DIM, NUM_ENVS),
        q_critic_cfg=make_q_critic_cfg(OBS_DIM, ACTION_DIM))


def test_unbounded_actor_is_rejected():
    from fixtures import make_policy
    policy = make_policy(OBS_DIM, ACTION_DIM, value_head=False, squash="none")
    with pytest.raises(ValueError, match="off-policy actors must be bounded"):
        _build_off_policy(policy)


def test_sac_with_noise_clip_is_rejected():
    """``noise_clip`` clamps the sampled draw around the mean without changing
    ``log_prob``, so under SAC the density feeding the entropy bonus and the
    target's ``next_log_prob`` no longer describes the actions actually drawn —
    alpha and the soft target mis-tune with every metric finite. The head's own
    guard covers ``squash='tanh'``; ``squash='truncated'`` is only closable here,
    where the actor objective is known.
    """
    from fixtures import make_policy_cfg

    from dex_rl.models.policies.composed import ComposedPolicy

    def truncated_policy():
        cfg = make_policy_cfg(OBS_DIM, ACTION_DIM, value_head=False,
                              squash="truncated", action_bounds=[-1.0, 1.0])
        cfg["graph"]["action_head"]["noise_clip"] = 0.3
        return ComposedPolicy(cfg, num_envs=NUM_ENVS)

    with pytest.raises(ValueError, match="noise_clip"):
        _build_off_policy(truncated_policy())

    # TD3 keeps the knob: its actor objective reads Q(s, a) and never this
    # log_prob, so the clamped draw biases nothing it consumes.
    algo = _build_off_policy(
        truncated_policy(),
        make_off_policy_algo_cfg(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                 policy_loss="td3"))
    assert algo is not None


def test_td3_actor_action_selects_mode_or_sample():
    """``mode`` is TD3 as published; ``sample`` is DrQ-v2's actor objective.

    Both reach Q through the actor, so a loss value alone cannot tell them
    apart — the mode is deterministic while the sample is not, which is what
    this checks.
    """
    from fixtures import make_off_policy

    actions = {}
    for choice in ("mode", "sample"):
        torch.manual_seed(0)
        algo, _, buffer = make_off_policy(
            OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3",
            actor_action=choice)
        torch.manual_seed(1)
        fill_rounds(buffer, max(1, (8) // buffer.T), lambda: dict(
                obs=torch.randn(NUM_ENVS, OBS_DIM),
                action=torch.randn(NUM_ENVS, ACTION_DIM).clamp(-1.0, 1.0),
                reward=torch.randn(NUM_ENVS),
                done=torch.zeros(NUM_ENVS, dtype=torch.bool),
                terminated=torch.zeros(NUM_ENVS, dtype=torch.bool),
                truncated=torch.zeros(NUM_ENVS, dtype=torch.bool)))
        batch = draw_nstep(buffer, 4, strategy=algo.sampling, n_step=1, next_keys=["obs"])
        torch.manual_seed(1)
        first = algo.build_actor_context(batch)["q_values_pi"]
        torch.manual_seed(2)
        second = algo.build_actor_context(batch)["q_values_pi"]
        actions[choice] = (first, second)

    assert torch.equal(*actions["mode"]), (
        "mode must be deterministic across draws")
    assert not torch.equal(*actions["sample"]), (
        "sample must draw a fresh action each evaluation")


def _truncated_policy(sampling_mode: str):
    from fixtures import make_policy_cfg

    from dex_rl.models.policies.composed import ComposedPolicy

    cfg = make_policy_cfg(OBS_DIM, ACTION_DIM, value_head=False, squash="truncated",
                          action_bounds=[-1.0, 1.0])
    cfg["graph"]["action_head"]["sampling_mode"] = sampling_mode
    return ComposedPolicy(cfg, num_envs=NUM_ENVS)


def test_sac_with_clamp_sampling_is_rejected():
    """The clamp sampler's law has point masses on the bounds and its log_prob is
    the pre-clamp Gaussian's, so SAC's entropy bonus and soft target would score a
    density that does not describe the actions drawn. TD3 never reads it."""
    with pytest.raises(ValueError, match="sampling_mode='clamp'"):
        _build_off_policy(_truncated_policy("clamp"))
    _build_off_policy(_truncated_policy("clamp"),
                      make_off_policy_algo_cfg(OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3"))


def test_td3_actor_action_is_required_and_rejected_for_sac():
    from fixtures import make_off_policy

    with pytest.raises(ValueError, match="actor_action must be one of"):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3",
                        actor_action="mean")
    # ``asdict(OffPolicyConfig)`` materializes the default "mode" for SAC too,
    # so only a NON-default value is a misconfiguration there.
    with pytest.raises(ValueError, match="only meaningful for"):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="sac",
                        actor_action="sample")


def test_td3_sample_actor_action_requires_target_noise():
    """``sample`` reads its std and clip from ``target.action_noise``; without the
    block there is nothing to draw with."""
    from fixtures import make_off_policy

    with pytest.raises(ValueError, match="target.action_noise"):
        make_off_policy(
            OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3", actor_action="sample",
            target={"tau": 0.05, "update_freq": 1, "reduction": "min",
                    "policy_source": "lagged", "action_noise": None})
    with pytest.raises(ValueError, match="std >= 0 and clip > 0"):
        make_off_policy(
            OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3",
            target={"tau": 0.05, "update_freq": 1, "reduction": "min",
                    "policy_source": "lagged", "action_noise": {"std": 0.2, "clip": 0.0}})
    # std 0 is a legal smoothing setting (none) but not a draw: the icdf sampler would divide by
    # it and the actor gradient would be NaN; ``mode`` is that objective.
    with pytest.raises(ValueError, match="std > 0"):
        make_off_policy(
            OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3", actor_action="sample",
            target={"tau": 0.05, "update_freq": 1, "reduction": "min",
                    "policy_source": "lagged", "action_noise": {"std": 0.0, "clip": 0.3}})


def _sampled_actor_td3(sampling_mode: str, *, fixed_sigma: float, capacity: int = 8,
                       **cfg_overrides):
    """TD3 with ``actor_action: sample`` on a truncated head drawing under ``sampling_mode``."""
    from fixtures import make_policy_cfg, make_q_critic_cfg

    from dex_rl.algos.off_policy import OffPolicy
    from dex_rl.buffers import RecycleOldest, ReplayRules, SlotBuffer
    from dex_rl.models.policies.composed import ComposedPolicy

    cfg = make_policy_cfg(OBS_DIM, ACTION_DIM, value_head=False, sigma_mode="fixed",
                          fixed_sigma=fixed_sigma, log_std_bounds=(-5.0, 2.0),
                          squash="truncated", tanh_loc=True, action_bounds=[-1.0, 1.0])
    cfg["graph"]["action_head"]["sampling_mode"] = sampling_mode
    policy = ComposedPolicy(cfg, num_envs=NUM_ENVS)
    buffer = SlotBuffer(horizon=HORIZON, slots_per_round=NUM_ENVS,
                        capacity_slots=max(1, capacity // HORIZON) * NUM_ENVS,
                        min_complete_slots=NUM_ENVS,
                        replay_rules=ReplayRules(retention=RecycleOldest()))
    algo = OffPolicy(
        policy, buffer,
        make_off_policy_algo_cfg(OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3",
                                 actor_action="sample", **cfg_overrides),
        q_critic_cfg=make_q_critic_cfg(OBS_DIM, ACTION_DIM))
    return algo, policy, buffer


@pytest.mark.parametrize("sampling_mode", ["icdf", "clamp"])
def test_td3_sample_actor_action_draws_through_the_heads_sampler(sampling_mode):
    """``sample`` recentres the head's own family on the mode with the critic
    target's std and clip and draws from it: bitwise the same-seed
    ``TruncatedGaussian(mode, std, noise_clip=clip, sampling_mode)`` draw, within
    ``clip`` of the mode, inside the box, a draw of its own rather than the head's
    exploration draw, and differentiable through to the actor. A saturated mode
    pins draws on the bound under ``clamp`` and never under ``icdf``."""
    from dex_rl.utils.distributions import TruncatedGaussian

    torch.manual_seed(0)
    algo, policy, _ = _sampled_actor_td3(sampling_mode, fixed_sigma=0.1)
    std, clip = algo.target_noise_std, algo.target_noise_clip
    with torch.no_grad():  # saturate the mean so the clamp sampler has draws to pin
        policy.action_head.mean_layer.weight.mul_(50.0)

    bus = {"obs": torch.randn(256, OBS_DIM), "action": torch.zeros(256, ACTION_DIM)}
    out = policy(bus)
    dist = policy.action_head.distribution(out[algo._emb_key])
    assert dist.sampling_mode == sampling_mode

    torch.manual_seed(3)
    action = algo._actor_objective_action(dist)
    torch.manual_seed(3)
    expected = TruncatedGaussian(dist.mode, torch.tensor(std), -1.0, 1.0, noise_clip=clip,
                                 sampling_mode=sampling_mode).rsample()
    assert torch.equal(action, expected)
    assert (action - dist.mode).abs().max() <= clip + 1e-6
    assert (action.abs() <= 1.0).all()
    pinned = bool((action.abs() == 1.0 - 1e-6).any())
    assert pinned == (sampling_mode == "clamp"), (sampling_mode, pinned)
    torch.manual_seed(3)
    assert not torch.equal(action, dist.rsample()), "must not be the head's own draw"

    action.sum().backward()
    grad = policy.action_head.mean_layer.weight.grad
    assert grad is not None and grad.abs().sum() > 0


@pytest.mark.parametrize("noise", [{"std": float("nan"), "clip": 0.3}, {"std": 0.2, "clip": float("inf")}])
def test_target_noise_must_be_finite(noise):
    """``nan < 0`` is False and ``.inf`` would silently disable the clip, so finiteness is part
    of the range check."""
    with pytest.raises(ValueError, match="finite"):
        _sampled_actor_td3("clamp", fixed_sigma=0.1,
                           target={"tau": 0.05, "update_freq": 1, "reduction": "min",
                                   "policy_source": "lagged", "action_noise": noise})


def test_td3_sample_actor_action_rejects_a_tanh_head():
    """``sample`` needs the truncated family's action-space noise; a tanh-squashed
    head has none, so the pairing is a misconfiguration rather than a guess."""
    from fixtures import make_policy

    policy = make_policy(OBS_DIM, ACTION_DIM, value_head=False, squash="tanh",
                         action_bounds=[-1.0, 1.0])
    with pytest.raises(ValueError, match="actor_action='sample'"):
        _build_off_policy(policy, make_off_policy_algo_cfg(
            OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3", actor_action="sample"))


def test_td3_trains_with_clamp_sampling_and_a_sampled_actor_objective():
    """Both switches together on the reaching task: the ring only ever holds
    in-box actions and the update stays finite."""
    torch.manual_seed(0)
    algo, _, buffer = _sampled_actor_td3("clamp", fixed_sigma=0.2, capacity=128,
                                         gradient_steps=4)
    _, logs = _train(algo, _ReachEnv(), updates=20)
    assert read(buffer)["action"].abs().max() <= 1.0
    trained = [entry for entry in logs if "q_loss" in entry]
    assert trained, "never reached the training phase"
    for entry in trained:
        for key in ("q_loss", "q_mean", "q_target_mean"):
            assert math.isfinite(entry[key]), (key, entry[key])


def test_terminal_obs_bootstrap_needs_policy_keys_and_the_flat_sampler():
    """A critic-only key has no terminal observation to pair with, and the sequence sampler
    keeps the pre-timeout bootstrap; both are rejected at construction, as is an unknown mode."""
    from fixtures import make_recurrent_off_policy

    with pytest.raises(NotImplementedError, match="critic-only keys"):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, critic_obs_dim=OBS_DIM + 3,
                        truncation_bootstrap="terminal_obs")
    with pytest.raises(NotImplementedError, match="flat"):
        make_recurrent_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                  truncation_bootstrap="terminal_obs")
    with pytest.raises(ValueError, match="truncation_bootstrap must be one of"):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, truncation_bootstrap="final_obs")


def test_recurrent_critic_wired_straight_into_the_value_head_is_rejected():
    """A recurrent critic must not be affine in the action.

    ``concat(emb, action) -> linear`` makes ``dQ/da`` one constant vector for
    every state, so the actor gets an identical ascent direction everywhere and
    collapses to a constant action — while the TD loss converges and every
    metric stays healthy. This wiring shipped and cost a cartpole bench, so it
    has to fail at construction.
    """
    from fixtures import make_recurrent_off_policy, make_recurrent_q_critic_cfg

    q_cfg = make_recurrent_q_critic_cfg(OBS_DIM, ACTION_DIM, lstm_units=16)
    # Drop the post-fusion MLP and feed the fusion straight to the head.
    del q_cfg["graph"]["post"]
    q_cfg["graph"]["q_head"]["inputs"] = {"emb": "q_fused"}
    q_cfg["graph"]["q_head"]["input_dim"] = 16 + ACTION_DIM

    with pytest.raises(ValueError, match="affine in the action"):
        make_recurrent_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, q_critic_cfg=q_cfg)


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_update_reports_the_pre_clip_gradient_norms(policy_loss):
    """`max_grad_norm` silently sets the step size whenever the raw norm exceeds
    it, and a recurrent critic backpropagates over a whole window where a
    feed-forward one does not. The norm is computed every step regardless, so
    reporting it is what makes the two comparable."""
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                      policy_loss=policy_loss,
                                      min_complete_slots=NUM_ENVS,
                                      batch_size=8, gradient_steps=2,
                                      max_grad_norm=1e-9)
    fill_rounds(buffer, max(1, (8) // buffer.T), lambda: dict(
            obs=torch.randn(NUM_ENVS, OBS_DIM),
            action=torch.randn(NUM_ENVS, ACTION_DIM).clamp(-1.0, 1.0),
            reward=torch.randn(NUM_ENVS),
            done=torch.zeros(NUM_ENVS, dtype=torch.bool),
            terminated=torch.zeros(NUM_ENVS, dtype=torch.bool),
            truncated=torch.zeros(NUM_ENVS, dtype=torch.bool)))

    logs = algo.update()
    assert "critic_grad_norm" in logs and "actor_grad_norm" in logs
    # Pre-clip: a norm reported at the clip would mean the metric was read after
    # the rescale and could never show that the clip was binding.
    assert logs["critic_grad_norm"] > 1e-9
    assert logs["actor_grad_norm"] > 1e-9


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_update_reports_q_at_the_policy_action(policy_loss):
    """`q_pi_mean` beside `q_mean` is the improvement the critic believes the
    actor found. Nothing else reports Q at the policy's action, and a critic
    that has stopped depending on the action reports the two as equal while
    every other metric stays healthy."""
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                      policy_loss=policy_loss,
                                      min_complete_slots=NUM_ENVS,
                                      batch_size=8, gradient_steps=2)
    fill_rounds(buffer, max(1, (8) // buffer.T), lambda: dict(
            obs=torch.randn(NUM_ENVS, OBS_DIM),
            action=torch.randn(NUM_ENVS, ACTION_DIM).clamp(-1.0, 1.0),
            reward=torch.randn(NUM_ENVS),
            done=torch.zeros(NUM_ENVS, dtype=torch.bool),
            terminated=torch.zeros(NUM_ENVS, dtype=torch.bool),
            truncated=torch.zeros(NUM_ENVS, dtype=torch.bool)))

    logs = algo.update()
    assert "q_pi_mean" in logs and "q_mean" in logs
    assert math.isfinite(logs["q_pi_mean"])


def test_feedforward_critic_that_fuses_the_action_late_is_rejected():
    """The affine-action guard is about the graph, not about recurrence.

    ``obs -> mlp -> concat(emb, action) -> linear`` is feed-forward, expressible
    from a config alone, and has the same ``dQ/da``-is-constant defect as the
    recurrent wiring above. The guard used to skip every feed-forward critic on
    the grounds that one fuses the action at its input — true of the graphs
    shipped today, not of what a config can say.
    """
    q_cfg = {
        "num_critics": 2, "normalize_input": False,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "lr_scheduler": None,
        "obs_specs": {"obs": {"shape": [OBS_DIM], "dtype": "float32"}},
        "graph": {
            "encoder": {"type": "MLPEncoderBlock", "input_dim": OBS_DIM,
                "first_activation": None,
                        "hidden_dims": [16], "activation": "elu",
                        "interlayer_norm": False,
                        "inputs": ["obs"], "outputs": {"embedding": "q_emb"}},
            "fuse": {"type": "ConcatBlock", "inputs": ["q_emb", "action"],
                     "outputs": ["q_fused"]},
            "q_head": {"type": "LinearValueHeadBlock",
                       "input_dim": 16 + ACTION_DIM,
                       "inputs": {"emb": "q_fused"},
                       "outputs": {"value": "value"}},
        },
    }
    with pytest.raises(ValueError, match="affine in the action"):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, q_critic_cfg=q_cfg)


def test_recurrent_critic_gradient_varies_with_state():
    """The shipped wiring must give the actor a state-dependent ascent direction."""
    from fixtures import make_recurrent_off_policy

    torch.manual_seed(0)
    algo, _, _ = make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, seq_length=4, burn_in=4, capacity_per_env=64)

    probe = 8
    action = torch.zeros(probe, 1, ACTION_DIM, requires_grad=True)
    bus = {"obs": torch.randn(probe, 1, OBS_DIM) * 3.0, "action": action,
           "_dones": torch.zeros(probe, 1, dtype=torch.bool)}
    grads = torch.autograd.grad(
        algo.q_critic.policy_q_values(bus).sum(), action)[0].squeeze(1)

    spread = (grads - grads.mean(0)).norm(dim=-1).mean()
    assert spread > 1e-4, f"dQ/da is effectively state-independent: {spread:.2e}"


def test_recurrent_actor_without_a_recurrent_block_is_rejected():
    """Sequence replay is a different read path, so it has to be asked for
    rather than inferred from the policy happening to be recurrent."""
    from fixtures import make_lstm_policy_cfg, make_q_critic_cfg

    from dex_rl.algos.off_policy import OffPolicy
    from dex_rl.buffers import RecycleOldest, ReplayRules, SlotBuffer
    from dex_rl.models.policies.composed import ComposedPolicy

    cfg = make_lstm_policy_cfg(OBS_DIM, ACTION_DIM)
    del cfg["graph"]["value_head"]
    policy = ComposedPolicy(cfg, num_envs=NUM_ENVS)
    with pytest.raises(ValueError, match="requires an algo_cfg.recurrent block"):
        OffPolicy(policy, SlotBuffer(horizon=HORIZON, slots_per_round=NUM_ENVS, capacity_slots=max(1, 8 // HORIZON) * NUM_ENVS, min_complete_slots=NUM_ENVS, replay_rules=ReplayRules(retention=RecycleOldest())),
                  make_off_policy_algo_cfg(OBS_DIM, ACTION_DIM, NUM_ENVS),
                  q_critic_cfg=make_q_critic_cfg(OBS_DIM, ACTION_DIM))


@pytest.mark.parametrize("policy_loss,entropy,match", [
    ("sac", {"enabled": False}, "maximum-entropy"),
    ("td3", {"enabled": True, "tune": False, "init_alpha": 0.1}, "no entropy term"),
])
def test_entropy_must_match_the_actor_objective(policy_loss, entropy, match):
    with pytest.raises(ValueError, match=match):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                        policy_loss=policy_loss, entropy=entropy)


def test_on_policy_normalization_blocks_are_rejected():
    with pytest.raises(ValueError, match="on-policy settings"):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, normalization={
            "obs": {"enabled": False, "clip": None},
            "value": {"enabled": True, "mode": "running", "clip": 5.0,
                      "update_from": "returns"},
        })


def test_a_task_block_is_refused_at_construction():
    """``algo_cfg.task`` is recorded at ``null`` only; a block is refused by name at
    construction."""
    with pytest.raises(ValueError, match=r"algo_cfg\.task: .* not in this release"):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, task={"index_key": "context", "num_tasks": 2})


def test_missing_policy_loss_is_rejected():
    from fixtures import make_policy
    policy = make_policy(OBS_DIM, ACTION_DIM, value_head=False, squash="tanh",
                         action_bounds=[-1.0, 1.0])
    cfg = make_off_policy_algo_cfg(OBS_DIM, ACTION_DIM, NUM_ENVS)
    del cfg["policy_loss"]
    with pytest.raises(ValueError, match="policy_loss"):
        _build_off_policy(policy, cfg)


def test_missing_target_block_is_rejected():
    with pytest.raises(ValueError, match="'target' block"):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, target=None)


def test_intake_threshold_must_hold_one_full_sample():
    """min_complete_slots × T must cover what one draw spans — the gap that let a
    run reach its first gradient step with too few rows and fail inside the
    buffer. With windows confined to a slot the bound is one slot, so it bites
    only on a threshold of zero or a horizon shrunk under the span."""
    from dex_rl.buffers import RecycleOldest, ReplayRules, SlotBuffer
    from dex_rl.buffers.sampling import UniformWindows
    buf = SlotBuffer(4, NUM_ENVS, capacity_slots=2 * NUM_ENVS, min_complete_slots=1,
                     replay_rules=ReplayRules(retention=RecycleOldest()))
    with pytest.raises(ValueError, match=r"fewer than the 9 one sample spans"):
        buf.check_composition(UniformWindows(), "window", min_draw_span=9)
    with pytest.raises(ValueError, match="min_complete_slots=0"):
        SlotBuffer(4, NUM_ENVS, min_complete_slots=0)
    # The algorithm passes its own span: n_step + 1 flat, burn_in + seq_length + n_step recurrent.
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, n_step=3)
    assert algo.min_draw_span == 4


@pytest.mark.parametrize("value,match", [
    (None, "use .inf to disable clipping"),
    (0.0, "must be > 0"),
    (-1.0, "must be > 0"),
])
def test_max_grad_norm_is_validated_at_construction(value, match):
    """`null` reads like "no clipping" but reaches clip_grad_norm_ and dies on
    float(None) at the first gradient step, which on a cluster is minutes after
    the sim has booted. Reject it where the config is parsed."""
    from fixtures import make_off_policy

    with pytest.raises(ValueError, match=re.escape(match)):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, max_grad_norm=value)


def test_infinite_max_grad_norm_is_accepted():
    """`.inf` is how the configs express no clipping, so it must survive parsing."""
    from fixtures import make_off_policy

    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                 max_grad_norm=float("inf"))
    assert algo.max_grad_norm == float("inf")


def test_alpha_max_caps_the_tuned_temperature():
    """A diverging critic sharpens the policy, which raises log pi, which makes
    the tuner raise alpha, which inflates the target further. The cap breaks
    that loop; it must bound the parameter, not just a read of it, so the tuner
    can still come back down."""
    from fixtures import make_off_policy

    torch.manual_seed(0)
    algo, _, _ = make_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, capacity_per_env=128, gradient_steps=4,
        entropy={"enabled": True, "tune": True, "init_alpha": 0.2,
                 "target_entropy": -50.0, "n_step_correction": "none",
                 "alpha_max": 0.5,
                 "optimizer": {"type": "torch.optim.Adam", "lr": 0.5}})
    # target_entropy -50 keeps (log pi + H) positive, so the tuner pushes alpha
    # up every step and would run away without the cap.
    _train(algo, _ReachEnv(), updates=30)
    assert algo.alpha.item() <= 0.5 + 1e-6


def test_alpha_max_below_init_alpha_is_rejected():
    from fixtures import make_off_policy

    with pytest.raises(ValueError, match="below init_alpha"):
        make_off_policy(
            OBS_DIM, ACTION_DIM, NUM_ENVS,
            entropy={"enabled": True, "tune": True, "init_alpha": 0.5,
                     "target_entropy": None, "n_step_correction": "none",
                     "alpha_max": 0.1,
                     "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4}})


def test_q_divergence_limit_aborts_a_runaway_critic():
    """A diverging critic stays finite, so nan_guard never sees it: q_mean of
    1e10 has been observed on a run that spent its whole budget and reported a
    number. The ceiling turns that into an immediate failure."""
    from fixtures import make_off_policy

    torch.manual_seed(0)
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                 capacity_per_env=128, q_divergence_limit=1e-6)
    with pytest.raises(RuntimeError, match="q_divergence_limit"):
        _train(algo, _ReachEnv(), updates=20)


def test_q_divergence_limit_is_off_by_default():
    from fixtures import make_off_policy

    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS)
    assert algo.q_divergence_limit is None


# ---------------------------------------------------------------------------
# Temperature learning-rate schedule
# ---------------------------------------------------------------------------

def test_temperature_lr_can_be_scheduled():
    """The actor and the critics each take an lr_scheduler block; the temperature
    did not, so a run annealing "the learning rates" left alpha's at its initial
    value. A schedule that fails to install is indistinguishable from one that
    does nothing, so this asserts the rate actually moves."""
    from fixtures import make_off_policy

    algo, _, buffer = make_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, min_complete_slots=NUM_ENVS,
        batch_size=8, num_updates=10,
        entropy={"enabled": True, "tune": True, "init_alpha": 0.2,
                 "target_entropy": None, "n_step_correction": "none",
                 "alpha_max": None,
                 "optimizer": {"type": "torch.optim.Adam", "lr": 1e-2},
                 "lr_scheduler": {"type": "torch.optim.lr_scheduler.CosineAnnealingLR",
                                  "T_max": 10, "eta_min": 1e-4}})
    assert algo.alpha_lr_scheduler is not None

    _train(algo, _ReachEnv(), updates=10)
    assert algo.alpha_optimizer.param_groups[0]["lr"] == pytest.approx(1e-4, rel=1e-6)


def test_temperature_lr_schedule_is_absent_by_default():
    from fixtures import make_off_policy

    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS)
    assert algo.alpha_lr_scheduler is None
    assert algo.alpha_optimizer.param_groups[0]["lr"] == pytest.approx(3e-4)


def test_temperature_lr_schedule_round_trips_through_a_checkpoint():

    from fixtures import make_off_policy

    def build():
        algo, _, _ = make_off_policy(
            OBS_DIM, ACTION_DIM, NUM_ENVS, min_complete_slots=NUM_ENVS,
            batch_size=8, num_updates=10,
            entropy={"enabled": True, "tune": True, "init_alpha": 0.2,
                     "target_entropy": None, "n_step_correction": "none",
                     "alpha_max": None,
                     "optimizer": {"type": "torch.optim.Adam", "lr": 1e-2},
                     "lr_scheduler": {"type": "torch.optim.lr_scheduler.CosineAnnealingLR",
                                      "T_max": 10, "eta_min": 1e-4}})
        return algo

    algo = build()
    _train(algo, _ReachEnv(), updates=4)
    state = copy.deepcopy(algo.checkpoint_state())
    assert "alpha_lr_scheduler" in state

    fresh = build()
    fresh.restore_checkpoint(state)
    assert (fresh.alpha_optimizer.param_groups[0]["lr"]
            == pytest.approx(algo.alpha_optimizer.param_groups[0]["lr"]))


def test_critic_schedule_horizon_comes_from_the_algorithm():
    """The critic's schedule spans the same run the algorithm does, so its horizon
    is taken from `algo_cfg.num_updates` rather than restated in the q_critic
    block — where the two could drift, and where omitting it made a cosine
    schedule raise for a horizon of zero."""
    from fixtures import make_off_policy, make_q_critic_cfg

    from dex_rl.algos.off_policy import OffPolicy
    from dex_rl.buffers import RecycleOldest, ReplayRules, SlotBuffer

    q_cfg = make_q_critic_cfg(OBS_DIM, ACTION_DIM)
    q_cfg["lr_scheduler"] = {"type": "torch.optim.lr_scheduler.CosineAnnealingLR",
                             "eta_min": 1e-5}
    policy = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS)[1]
    algo = OffPolicy(
        policy, SlotBuffer(horizon=HORIZON, slots_per_round=NUM_ENVS, capacity_slots=max(1, 8 // HORIZON) * NUM_ENVS, min_complete_slots=NUM_ENVS, replay_rules=ReplayRules(retention=RecycleOldest())),
        make_off_policy_algo_cfg(OBS_DIM, ACTION_DIM, NUM_ENVS, num_updates=64),
        q_critic_cfg=q_cfg)
    assert algo.q_critic.lr_scheduler is not None
    assert algo.q_critic.lr_scheduler.T_max == 64


def test_explicit_critic_horizon_is_not_overridden():
    from fixtures import make_off_policy, make_q_critic_cfg

    from dex_rl.algos.off_policy import OffPolicy
    from dex_rl.buffers import RecycleOldest, ReplayRules, SlotBuffer

    q_cfg = make_q_critic_cfg(OBS_DIM, ACTION_DIM)
    q_cfg["num_updates"] = 7
    q_cfg["lr_scheduler"] = {"type": "torch.optim.lr_scheduler.CosineAnnealingLR",
                             "eta_min": 1e-5}
    policy = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS)[1]
    algo = OffPolicy(
        policy, SlotBuffer(horizon=HORIZON, slots_per_round=NUM_ENVS, capacity_slots=max(1, 8 // HORIZON) * NUM_ENVS, min_complete_slots=NUM_ENVS, replay_rules=ReplayRules(retention=RecycleOldest())),
        make_off_policy_algo_cfg(OBS_DIM, ACTION_DIM, NUM_ENVS, num_updates=64),
        q_critic_cfg=q_cfg)
    assert algo.q_critic.lr_scheduler.T_max == 7


def test_update_reports_the_batches_the_normalizers_skipped():
    """The non-finite skip is decided on the device and is silent there; the count in the
    update metrics is the only trace it leaves on a learner without dex-rl's own scan."""
    torch.manual_seed(0)
    algo, _, _ = make_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, capacity_per_env=32, batch_size=16,
        gradient_steps=1, normalize_obs=True, obs_clip=5.0)
    # One collector for both phases: the slot buffer refuses a policy_version that goes
    # backwards, which a second collector on the same buffer would produce.
    collector = LocalCollector(
        _ReachEnv(), policy=algo.rollout_policy, buffer=algo.buffer,
        rollout_horizon=algo.buffer.T, num_envs=NUM_ENVS,
        seq_length=algo.seq_length, reward_normalizer=algo.reward_normalizer)
    iterator = iter(collector)
    logs = []
    for _ in range(2):
        next(iterator)
        logs.append(algo.update())
    assert all(entry["normalizer_skipped_batches"] == 0.0 for entry in logs)

    algo.policy.obs_normalizer.update({"obs": torch.full((8, OBS_DIM), float("nan"))})
    next(iterator)
    assert algo.update()["normalizer_skipped_batches"] == 1.0


# ---------------------------------------------------------------------------
# The draw returns rows; the critic step reduces them
# ---------------------------------------------------------------------------


def test_the_draw_returns_windows_and_the_critic_step_reduces_them():
    """``_sample`` hands back the ring's rows -- the reward over the ``n_step`` window, the rest
    at the anchor row, the bootstrap observation and the window boundary the draw searched to
    pick it -- and none of the target's parts; ``reduce_windows`` adds them, and it runs inside
    the critic step, on the step's own dict, so the caller's batch never sees them (the runner
    hands every step a fresh dict)."""
    from fixtures import fill_replay

    torch.manual_seed(0)
    n_step, gamma = 3, 0.9
    algo, _, buffer = make_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, n_step=n_step, gamma=gamma, capacity_per_env=64
    )
    fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=32)
    batch = algo._sample()
    rows = algo.batch_size
    assert batch["reward"].shape == (rows, n_step)
    assert batch["terminated"].shape == batch["truncated"].shape == (rows,)
    assert torch.equal(batch["window_steps"], torch.full((rows,), n_step))  # no boundaries
    assert not batch["window_terminated"].any()
    assert batch["obs"].shape == batch["next_obs"].shape == (rows, OBS_DIM)
    assert not {"nstep_reward", "discount", "bootstrap_mask"} & set(batch)

    step_input = dict(batch)
    step_input.update(algo.reduce_windows(step_input))
    # fill_replay writes no boundaries: the whole window sums, discount gamma**n, bootstrap on.
    weights = gamma ** torch.arange(n_step, dtype=torch.float32)
    torch.testing.assert_close(step_input["nstep_reward"], (batch["reward"] * weights).sum(1))
    torch.testing.assert_close(step_input["discount"], torch.full((rows,), gamma**n_step))
    assert torch.equal(step_input["bootstrap_mask"], torch.ones(rows))

    with algo.step_runner.run_gradient_step() as run:
        metrics = run(algo._critic_step, batch)
    assert "q_loss" in metrics
    assert not {"nstep_reward", "discount", "bootstrap_mask"} & set(batch)


def test_the_reward_normalizer_applies_inside_the_window_reduction():
    """The reward transform is the algorithm's, applied to the drawn window before the
    discounting -- a ``scalar`` normalizer at scale 0.5 halves the n-step sum and touches
    nothing else."""
    from fixtures import fill_replay

    torch.manual_seed(0)
    normalization = {
        "obs": {"enabled": True, "clip": 5.0},
        "reward": {"enabled": True, "mode": "scalar", "scale": 0.5},
    }
    plain, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, n_step=3, capacity_per_env=64)
    scaled, _, _ = make_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, n_step=3, capacity_per_env=64, normalization=normalization
    )
    fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=32)
    batch = plain._sample()
    raw, halved = dict(batch), dict(batch)
    raw.update(plain.reduce_windows(raw))
    halved.update(
        scaled.reduce_windows(halved)
    )  # the same drawn rows, reduced by the scaling algorithm
    torch.testing.assert_close(halved["nstep_reward"], 0.5 * raw["nstep_reward"])
    assert torch.equal(halved["discount"], raw["discount"])
    assert torch.equal(halved["bootstrap_mask"], raw["bootstrap_mask"])


def test_the_recurrent_reduction_indexes_each_steps_bootstrap():
    """A sequence draw is the span; the reduction cuts training step ``t``'s n-step sub-window
    out of it and records where that step bootstraps. With no boundary the window runs its
    full length, so the bootstrap sits ``n_step`` past each training row and inside the span."""
    from fixtures import fill_replay, make_recurrent_off_policy

    torch.manual_seed(0)
    seq_length, burn_in, n_step, gamma = 2, 2, 3, 0.9
    algo, _, buffer = make_recurrent_off_policy(
        OBS_DIM,
        ACTION_DIM,
        NUM_ENVS,
        seq_length=seq_length,
        burn_in=burn_in,
        n_step=n_step,
        gamma=gamma,
        capacity_per_env=64,
    )
    fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=64)
    batch = algo._sample()
    rows, span = algo.batch_size, burn_in + seq_length + n_step
    assert batch["reward"].shape == (rows, span)
    assert not {"nstep_reward", "discount", "bootstrap_mask", "bootstrap_index"} & set(batch)

    batch.update(algo.reduce_windows(batch))
    for key in ("nstep_reward", "discount", "bootstrap_mask", "bootstrap_index"):
        assert batch[key].shape == (rows, seq_length), key
    expected_index = burn_in + torch.arange(seq_length) + n_step
    assert torch.equal(batch["bootstrap_index"], expected_index.expand(rows, seq_length))
    assert int(batch["bootstrap_index"].max()) < span
    # Step t's window is the span's rows [burn_in + t, burn_in + t + n_step).
    windows = batch["reward"].unfold(1, n_step, 1)[:, burn_in : burn_in + seq_length]
    weights = gamma ** torch.arange(n_step, dtype=torch.float32)
    torch.testing.assert_close(batch["nstep_reward"], (windows * weights).sum(-1))
    torch.testing.assert_close(batch["discount"], torch.full((rows, seq_length), gamma**n_step))
    assert torch.equal(batch["bootstrap_mask"], torch.ones(rows, seq_length))
