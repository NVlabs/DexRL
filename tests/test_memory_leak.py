"""Memory leak tests for LSTM PPO training loop.

Runs multiple PPO updates and checks that GPU/CPU tensor counts don't grow
unboundedly. Catches leaks from:
- Unreleased buffer tensors
- flatten_rollout/window_rollout creating copies that aren't freed
- RNN hidden states accumulating
- Asymmetric critic creating extra copies
"""
import gc
import torch

from tests.helpers import read
import torch.nn as nn

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.local import LocalCollector
from tests.fixtures import make_lstm_critic


# ---------------------------------------------------------------------------
# Simple env with dict obs (policy + critic keys)
# ---------------------------------------------------------------------------

class DictObsEnv:
    def __init__(self, num_envs=16, obs_dim=8, critic_dim=12, action_dim=3):
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.critic_dim = critic_dim
        self.action_dim = action_dim
        self._target = None
        self._step_count = None
        self.observation_space = None
        self.action_space = None

    def reset(self):
        self._target = torch.randn(self.num_envs, self.action_dim)
        self._step_count = torch.zeros(self.num_envs)
        return self._make_obs(), {}

    def step(self, action):
        reward = -(action - self._target).pow(2).sum(dim=-1)
        self._step_count += 1
        terminated = self._step_count >= 50
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        if terminated.any():
            self._target[terminated] = torch.randn(terminated.sum(), self.action_dim)
            self._step_count[terminated] = 0
        return self._make_obs(), reward, terminated, truncated, {}

    def _make_obs(self):
        state = torch.randn(self.num_envs, self.obs_dim)
        # Concatenate state + noisy target into a single ``obs`` key so
        # the policy graph reads a flat observation (the multi-key
        # structure isn't load-bearing for this test's intent).
        obs = torch.cat([
            state,
            self._target + 0.1 * torch.randn_like(self._target),
        ], dim=-1)
        return {
            "obs": obs,
            "critic_obs": torch.cat([
                state,
                self._target,
                torch.randn(self.num_envs, self.critic_dim - self.obs_dim - self.action_dim),
            ], dim=-1),
        }

    def close(self):
        pass


def _count_tensors():
    """Count live torch tensors (forces GC first)."""
    gc.collect()
    return sum(1 for obj in gc.get_objects()
               if isinstance(obj, torch.Tensor))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_lstm_ppo_no_memory_leak():
    """LSTM PPO with asymmetric critic: tensor count must not grow over updates."""
    torch.manual_seed(42)
    N, T, S = 16, 8, 4
    obs_dim, critic_dim, action_dim = 8, 12, 3

    env = DictObsEnv(num_envs=N, obs_dim=obs_dim,
                     critic_dim=critic_dim, action_dim=action_dim)

    from tests.fixtures import make_lstm_policy
    policy_input_dim = obs_dim + action_dim
    policy = make_lstm_policy(
        policy_input_dim, action_dim,
        num_envs=N, lstm_units=32, mlp_units=(),
        layer_norm=True, concat_output=True,
    )

    cv_net = make_lstm_critic(
        critic_dim, num_envs=N,
        lstm_units=24, mlp_units=[16], layer_norm=True, before_mlp=True,
    )
    cv_net.obs_keys = ["critic_obs"]

    cfg = {
        "obs_shape": (policy_input_dim,),
        "action_shape": (action_dim,),
        "critic_obs_shape": (critic_dim,),
        "gamma": 0.99, "lam": 0.95, "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        "minibatch_size": N * T, "num_epochs": 2, "num_envs": N,
        "device": "cpu", "seq_length": S,
        "normalization": {"obs": {"enabled": True, "clip": 5.0}, "value": {"enabled": True, "mode": "running", "clip": 5.0, "update_from": "values_and_returns"}, "advantage": {"enabled": True, "scope": "rollout"}},
        "clip_value": True, "value_coef": 0.5,
    }
    pc_cfg = {
        "normalize_input": True, "minibatch_size": N * T,
        "num_epochs": 2, "clip_value": True,
        "rnn": {"zero_rnn_on_done": True},
        "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}},
    }

    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    algo = PPO(policy, buffer, cfg,
               critic=cv_net,
               critic_cfg=pc_cfg)

    collector = LocalCollector(
        env, policy=algo.rollout_policy, buffer=buffer,
        rollout_horizon=T, num_envs=N, seq_length=S,
    )

    # Warm up (first few updates allocate lazy tensors)
    it = iter(collector)
    for _ in range(3):
        next(it)
        algo.update()

    # Measure baseline after warmup
    baseline = _count_tensors()

    # Run more updates
    num_extra = 10
    for _ in range(num_extra):
        next(it)
        algo.update()

    after = _count_tensors()

    # Allow small fluctuation (GC timing) but not linear growth
    growth = after - baseline
    max_allowed = 20  # small fixed tolerance, not per-update growth
    assert growth <= max_allowed, (
        f"Tensor count grew by {growth} over {num_extra} updates "
        f"(baseline={baseline}, after={after}). Possible memory leak."
    )


def test_mlp_ppo_no_memory_leak():
    """MLP PPO (no LSTM): tensor count must not grow over updates."""
    torch.manual_seed(42)
    N, T = 16, 16
    obs_dim, action_dim = 6, 2

    class SimpleEnv:
        def __init__(self):
            self.num_envs = N
            self._target = None
            self._steps = None
            self.observation_space = None
            self.action_space = None
        def reset(self):
            self._target = torch.randn(N, action_dim)
            self._steps = torch.zeros(N)
            return {"obs": torch.randn(N, obs_dim)}, {}
        def step(self, action):
            reward = -(action - self._target).pow(2).sum(-1)
            self._steps += 1
            terminated = self._steps >= 20
            if terminated.any():
                self._target[terminated] = torch.randn(terminated.sum(), action_dim)
                self._steps[terminated] = 0
            return {"obs": torch.randn(N, obs_dim)}, reward, terminated, \
                   torch.zeros(N, dtype=torch.bool), {}
        def close(self): pass

    from dex_rl.models.policies.composed import ComposedPolicy

    env = SimpleEnv()
    from tests.fixtures import make_policy
    policy = make_policy(obs_dim, action_dim, hidden_dims=[32, 16])

    cfg = {
        "obs_shape": (obs_dim,), "action_shape": (action_dim,),
        "gamma": 0.99, "lam": 0.95, "optimizer": {"type": "torch.optim.Adam", "lr": 3e-3},
        "minibatch_size": N * T, "num_epochs": 4, "num_envs": N,
        "device": "cpu",
    }
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    algo = PPO(policy, buffer, cfg)
    collector = LocalCollector(env, policy=algo.rollout_policy,
                               buffer=buffer, rollout_horizon=T, num_envs=N)

    it = iter(collector)
    for _ in range(3):
        next(it)
        algo.update()

    baseline = _count_tensors()

    num_extra = 10
    for _ in range(num_extra):
        next(it)
        algo.update()

    after = _count_tensors()

    growth = after - baseline
    max_allowed = 20
    assert growth <= max_allowed, (
        f"MLP PPO tensor count grew by {growth} over {num_extra} updates "
        f"(baseline={baseline}, after={after}). Possible memory leak."
    )


def test_lstm_ppo_memory_profile():
    """Profile WHERE tensors are allocated across updates.

    Prints per-update tensor count breakdown to identify growth sources.
    Not an assertion test — run with -s to see output.
    """
    import gc
    torch.manual_seed(42)
    N, T, S = 8, 8, 4
    obs_dim, critic_dim, action_dim = 8, 12, 3

    env = DictObsEnv(num_envs=N, obs_dim=obs_dim,
                     critic_dim=critic_dim, action_dim=action_dim)

    from tests.fixtures import make_lstm_policy
    policy_input_dim = obs_dim + action_dim
    policy = make_lstm_policy(
        policy_input_dim, action_dim,
        num_envs=N, lstm_units=32, mlp_units=[16],
        layer_norm=True, concat_output=False,
    )

    cv_net = make_lstm_critic(
        critic_dim, num_envs=N,
        lstm_units=24, mlp_units=[16], layer_norm=True, before_mlp=True,
    )
    cv_net.obs_keys = ["critic_obs"]

    cfg = {
        "obs_shape": (policy_input_dim,),
        "action_shape": (action_dim,),
        "critic_obs_shape": (critic_dim,),
        "gamma": 0.99, "lam": 0.95, "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        "minibatch_size": N * T, "num_epochs": 2, "num_envs": N,
        "device": "cpu", "seq_length": S,
        "normalization": {"obs": {"enabled": True, "clip": 5.0}, "value": {"enabled": True, "mode": "running", "clip": 5.0, "update_from": "values_and_returns"}, "advantage": {"enabled": True, "scope": "rollout"}},
        "clip_value": True, "value_coef": 0.5,
    }
    pc_cfg = {
        "normalize_input": True, "minibatch_size": N * T,
        "num_epochs": 2, "clip_value": True,
        "rnn": {"zero_rnn_on_done": True},
        "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}},
    }

    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    algo = PPO(policy, buffer, cfg,
               critic=cv_net,
               critic_cfg=pc_cfg)
    collector = LocalCollector(
        env, policy=algo.rollout_policy, buffer=buffer,
        rollout_horizon=T, num_envs=N, seq_length=S,
    )

    it = iter(collector)
    # Warmup
    for _ in range(3):
        next(it)
        algo.update()

    # Profile 20 updates
    counts = []
    for i in range(20):
        next(it)
        algo.update()
        gc.collect()
        n = sum(1 for obj in gc.get_objects() if isinstance(obj, torch.Tensor))
        counts.append(n)

    # Check for linear growth
    first_half = sum(counts[:10]) / 10
    second_half = sum(counts[10:]) / 10
    growth_rate = (second_half - first_half) / first_half

    print(f"\nTensor counts over 20 updates: {counts}")
    print(f"First 10 avg: {first_half:.0f}, Last 10 avg: {second_half:.0f}")
    print(f"Growth rate: {growth_rate:.2%}")

    # Fail if growing more than 5%
    assert growth_rate < 0.05, (
        f"Tensor count growing at {growth_rate:.1%} per 10 updates. "
        f"Counts: {counts}"
    )


def test_rnn_states_only_at_window_boundaries():
    """Verify RNN states are only written at seq_length boundaries, not every step."""
    torch.manual_seed(42)
    N, T, S = 4, 8, 4
    obs_dim, action_dim = 6, 2

    class SimpleEnv:
        def __init__(self):
            self.num_envs = N
            self._steps = None
            self.observation_space = None
            self.action_space = None
        def reset(self):
            self._steps = torch.zeros(N)
            return {"obs": torch.randn(N, obs_dim)}, {}
        def step(self, action):
            reward = torch.randn(N)
            self._steps += 1
            terminated = self._steps >= 100  # long episodes, no resets
            return {"obs": torch.randn(N, obs_dim)}, reward, \
                   torch.zeros(N, dtype=torch.bool), \
                   torch.zeros(N, dtype=torch.bool), {}
        def close(self): pass

    from tests.fixtures import make_lstm_policy
    policy = make_lstm_policy(
        obs_dim, action_dim,
        num_envs=N, lstm_units=16, mlp_units=[8],
        layer_norm=True,
    )

    cfg = {
        "obs_shape": (obs_dim,), "action_shape": (action_dim,),
        "gamma": 0.99, "lam": 0.95, "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        "minibatch_size": N * T, "num_epochs": 1, "num_envs": N,
        "device": "cpu", "seq_length": S,
    }

    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    algo = PPO(policy, buffer, cfg)

    collector = LocalCollector(
        SimpleEnv(), policy=algo.rollout_policy, buffer=buffer,
        rollout_horizon=T, num_envs=N, seq_length=S,
    )

    # Run one rollout
    it = iter(collector)
    next(it)

    # Check buffer: RNN tensors should have reduced time dim (num_windows, N, ...)
    data = read(buffer)
    rnn_keys = [k for k in data if k.startswith("_rnn_") and isinstance(data[k], torch.Tensor)]
    assert len(rnn_keys) > 0, "No RNN keys found in buffer"

    num_windows = T // S  # = 2 windows
    for key in rnn_keys:
        t = data[key]
        # Tensor should be (num_windows, N, layers, units), NOT (T, N, ...)
        assert t.shape[0] == num_windows, (
            f"RNN key '{key}' has time dim {t.shape[0]}, expected "
            f"num_windows={num_windows} (T={T}, seq_length={S})"
        )
