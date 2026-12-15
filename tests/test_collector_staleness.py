"""LocalCollector async-staleness simulation (``rollout_staleness``).

A behavior policy lagged S updates behind the learner is what makes a
standalone rollout's stored behavior log-prob (mu) genuinely off-policy — the
single-process way to exercise the decoupled / off-policy corrections. The lag
mechanism is tested directly: ``_refresh_lagged_policy`` reads the live policy's
weights and loads the S-old snapshot into the behavior policy, touching only
``networks()`` (no env needed).
"""
import math

import pytest
import torch

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.local import LocalCollector
from tests.fixtures import make_policy, make_ppo


def _collector(algo, staleness):
    # env is only stored in __init__ (never touched by the lag path), so a
    # placeholder suffices for this mechanism-level test.
    return LocalCollector(
        env=object(), policy=algo.rollout_policy, buffer=algo.buffer,
        rollout_horizon=4, num_envs=1, staleness=staleness)


def test_staleness_zero_acts_through_live_policy():
    # Default: no copy, no history — bit-identical to pre-staleness behavior.
    algo, _, _ = make_ppo(4, 2)
    c = _collector(algo, staleness=0)
    assert c._act_policy is algo.rollout_policy
    assert c._weight_history is None


def test_negative_staleness_raises():
    algo, _, _ = make_ppo(4, 2)
    with pytest.raises(ValueError, match="staleness must be >= 0"):
        _collector(algo, staleness=-1)


def test_refresh_lags_behavior_policy_by_s():
    S = 2
    algo, _, _ = make_ppo(4, 2)
    c = _collector(algo, staleness=S)
    # Independent copy, not an alias of the live policy.
    assert c._act_policy is not algo.rollout_policy

    live = algo.rollout_policy.networks()["policy"]
    # Track one param by name so we read the same tensor on both sides.
    name = next(iter(dict(live.named_parameters())))
    live_p = dict(live.named_parameters())[name]
    behav_p = dict(c._act_policy.networks()["policy"].named_parameters())[name]

    # Stamp the live weights with an integer "version" each round; the behavior
    # policy must trail by exactly S once warmed up (lag ramps 0 -> S before
    # the history fills). load_state_dict copies in place, so behav_p stays live.
    for v in range(6):
        with torch.no_grad():
            live_p.fill_(float(v))
        c._refresh_lagged_policy()
        expected = float(max(0, v - S))
        got = behav_p.flatten()[0].item()
        assert got == expected, f"v={v}: behavior at version {got}, expected {expected}"


# ---------------------------------------------------------------------------
# End-to-end: staleness (A) + decoupled surrogate (B) compose
# ---------------------------------------------------------------------------

class _ReachEnv:
    """Minimal VecEnv — reach a per-env target action (mirrors test_ppo_regression)."""

    def __init__(self, num_envs, obs_dim, action_dim):
        self.num_envs = num_envs
        self._obs_dim = obs_dim
        self._action_dim = action_dim
        self._target = None
        self._steps = None
        self.observation_space = None
        self.action_space = None

    def reset(self):
        self._target = torch.randn(self.num_envs, self._action_dim)
        self._steps = torch.zeros(self.num_envs)
        return {"obs": torch.randn(self.num_envs, self._obs_dim)}, {}

    def step(self, action):
        reward = -(action - self._target).pow(2).sum(-1)
        self._steps += 1
        terminated = self._steps >= 20
        if terminated.any():
            self._target[terminated] = torch.randn(int(terminated.sum()), self._action_dim)
            self._steps[terminated] = 0
        return ({"obs": torch.randn(self.num_envs, self._obs_dim)}, reward,
                terminated, torch.zeros(self.num_envs, dtype=torch.bool), {})

    def close(self):
        pass


def test_decoupled_surrogate_trains_under_staleness():
    """The decoupled surrogate (B) consumes the genuinely off-policy behavior
    data that rollout_staleness (A) produces: training stays finite across many
    updates, the behavior policy demonstrably trails the learner in the loop,
    and the agent still learns. Exercises the full build_loss_context ->
    decoupled loss (log_prob_behavior + log_prob_target) path end to end."""
    torch.manual_seed(0)
    N, T, S = 8, 16, 2
    obs_dim, action_dim = 6, 2
    env = _ReachEnv(N, obs_dim, action_dim)
    policy = make_policy(obs_dim, action_dim, hidden_dims=[32, 16])
    cfg = {
        "obs_shape": (obs_dim,), "action_shape": (action_dim,),
        "gamma": 0.99, "lam": 0.95,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-3},
        "minibatch_size": N * T, "num_epochs": 4, "num_envs": N, "device": "cpu",
        "policy_surrogate": "decoupled", "target_tau": 0.5, "target_update_freq": 1,
        "surrogate_clip": "dual_clip", "dual_clip_c": 3.0, "behave_weight_threshold": 2.0,
    }
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    algo = PPO(policy, buffer, cfg)
    collector = LocalCollector(env, policy=algo.rollout_policy, buffer=buffer,
                               rollout_horizon=T, num_envs=N, staleness=S)

    live_net = algo.rollout_policy.networks()["policy"]
    beh_net = collector._act_policy.networks()["policy"]
    name = next(iter(dict(live_net.named_parameters())))
    live_p = dict(live_net.named_parameters())[name]
    beh_p = dict(beh_net.named_parameters())[name]

    rewards, max_gap = [], 0.0
    for update, _ in enumerate(collector):
        logs = algo.update()
        for k, v in logs.items():
            assert v is None or math.isfinite(float(v)), f"{k} not finite @ update {update}"
        if not math.isnan(collector.mean_episode_reward):
            rewards.append(collector.mean_episode_reward)
        if update >= S + 1:  # lag fully ramped
            max_gap = max(max_gap, (live_p - beh_p).abs().max().item())
        if update >= 24:
            break

    # A active in the real loop: the behavior policy genuinely trailed the learner.
    assert max_gap > 1e-6, "behavior policy never diverged from the learner"
    # A + B compose into learning, not just finiteness.
    assert len(rewards) >= 5
    early, late = sum(rewards[:3]) / 3, sum(rewards[-3:]) / 3
    assert late > early, f"decoupled+staleness didn't learn: {early:.2f} -> {late:.2f}"
