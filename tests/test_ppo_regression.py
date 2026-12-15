"""PPO training regression tests.

Short training runs that verify reward progression and training dynamics
for the full LSTM + asymmetric critic pipeline. Catches structural bugs
like wrong obs dims, broken obs normalization, disconnected writeback, etc.

These tests use a simple continuous control env with dict obs (policy +
critic keys) to simulate dextrah-style asymmetric actor-critic training.
"""
import torch
import torch.nn as nn
import math

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.local import LocalCollector
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.types import rnn_state_key
from tests.fixtures import make_lstm_critic, make_critic, make_lstm_policy
from dex_rl.models.policies.composed import ComposedPolicy


# ---------------------------------------------------------------------------
# Simple continuous control env with dict obs (policy + critic keys)
# ---------------------------------------------------------------------------

class DictObsEnv:
    """Minimal env with separate policy and critic obs keys.

    The task: move action toward a random target. Reward = -|action - target|.
    Policy sees noisy obs, critic sees true state (privileged).
    """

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
        # Auto-reset
        if terminated.any():
            self._target[terminated] = torch.randn(terminated.sum(), self.action_dim)
            self._step_count[terminated] = 0
        return self._make_obs(), reward, terminated, truncated, {}

    def _make_obs(self):
        state = torch.randn(self.num_envs, self.obs_dim)
        obs = torch.cat([
            state,
            self._target + 0.1 * torch.randn_like(self._target),
        ], dim=-1)
        return {
            "obs": obs,
            # Critic sees privileged info
            "critic_obs": torch.cat([state, self._target,
                                       torch.randn(self.num_envs, self.critic_dim - self.obs_dim - self.action_dim)], dim=-1),
        }

    def close(self):
        pass


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_lstm_critic_reward_increases():
    """LSTM + asymmetric critic: reward must increase over 30 updates.

    Regression test for:
    - obs_groups handling (wrong obs dim → LSTM shape mismatch)
    - critic backbone obs_keys (KeyError on individual state keys)
    - mu/sigma writeback (stale distributions → no learning)
    - obs normalization (wrong stats → garbage actions)
    """
    torch.manual_seed(42)
    N, T, S = 16, 8, 4
    obs_dim, critic_dim, action_dim = 8, 12, 3

    env = DictObsEnv(num_envs=N, obs_dim=obs_dim,
                     critic_dim=critic_dim, action_dim=action_dim)

    # Policy: LSTM encoder on concatenated obs
    from tests.fixtures import make_lstm_policy
    policy_input_dim = obs_dim + action_dim
    policy = make_lstm_policy(
        policy_input_dim, action_dim,
        num_envs=N, lstm_units=32, mlp_units=[16],
        layer_norm=True,
    )

    # Asymmetric critic: sees critic_obs (flat)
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

    rewards = []
    for update, _ in enumerate(collector):
        logs = algo.update()

        # Verify no NaN
        for k, v in logs.items():
            assert math.isfinite(v), f"Update {update}: {k} = {v} (not finite)"

        # Verify expected loss keys
        assert "policy_loss" in logs
        assert "value_loss" in logs
        assert "critic_loss" in logs

        # Track reward
        if not math.isnan(collector.mean_episode_reward):
            rewards.append(collector.mean_episode_reward)

        if update >= 29:
            break

    # Reward must increase (last 5 avg > first 5 avg)
    assert len(rewards) >= 10, f"Not enough episodes completed: {len(rewards)}"
    early = sum(rewards[:5]) / 5
    late = sum(rewards[-5:]) / 5
    assert late > early, (
        f"Reward did not increase: early={early:.2f} → late={late:.2f}. "
        f"Full: {[f'{r:.1f}' for r in rewards]}"
    )


def test_mlp_reward_increases():
    """MLP policy (no LSTM, no asymmetric critic): basic sanity check."""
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

    rewards = []
    for update, _ in enumerate(collector):
        logs = algo.update()
        for k, v in logs.items():
            assert math.isfinite(v), f"{k} not finite at update {update}"
        if not math.isnan(collector.mean_episode_reward):
            rewards.append(collector.mean_episode_reward)
        if update >= 29:
            break

    assert len(rewards) >= 5
    early = sum(rewards[:3]) / 3
    late = sum(rewards[-3:]) / 3
    assert late > early, f"MLP reward didn't increase: {early:.2f} → {late:.2f}"


def test_obs_dims_match_backbone():
    """Verify env produces obs / critic_obs with the expected dims."""
    env = DictObsEnv(num_envs=4, obs_dim=8, critic_dim=12, action_dim=3)
    obs, _ = env.reset()

    # The env concatenates policy_obs + target_hint into a single "obs"
    # of dim obs_dim + action_dim = 8 + 3 = 11.
    assert obs["obs"].shape[-1] == 8 + 3
    assert obs["critic_obs"].shape[-1] == 12


def test_critic_receives_flat_obs():
    """Verify asymmetric critic graph consumes a flat ``critic_obs`` tensor.

    The graph's encoder reads ``critic_obs`` from the bus, so the
    collector's flat critic-obs tensor flows straight in without needing
    a per-key obs dict.
    """
    critic_dim = 12
    cv_net = make_critic(critic_dim, hidden_dims=[8])
    cv_net.obs_keys = ["critic_obs"]

    flat_input = torch.randn(4, critic_dim)
    out = cv_net.predict({"critic_obs": flat_input})
    assert out["value"].shape == (4,), f"Critic value shape: {out['value'].shape}"


class _OneEnv:
    """A one-env env with random observations under ``obs_keys`` (and a critic observation when
    ``critic_dim`` is given); an episode ends every third step, so a rollout of four steps
    carries a done. (``DictObsEnv`` above ends at 50 steps and always emits a critic key.)"""

    def __init__(self, obs_dim: int, critic_dim: int | None = None, obs_keys=("obs",)):
        self.num_envs = 1
        self._obs_dim, self._critic_dim, self._obs_keys = obs_dim, critic_dim, tuple(obs_keys)
        self._steps = 0
        self.observation_space = None
        self.action_space = None

    def _obs(self):
        obs = {k: torch.randn(1, self._obs_dim) for k in self._obs_keys}
        if self._critic_dim is not None:
            obs["critic_obs"] = torch.randn(1, self._critic_dim)
        return obs

    def reset(self):
        self._steps = 0
        return self._obs(), {}

    def step(self, action):
        self._steps += 1
        terminated = torch.tensor([self._steps % 3 == 0])
        return (self._obs(), -action.pow(2).sum(-1), terminated,
                torch.zeros(1, dtype=torch.bool), {})

    def close(self):
        pass


def _spy_on_state_snapshots(buffer) -> dict:
    """Record every ``add_state_snapshot`` write (name -> values in write order) and pass it on."""
    written: dict = {}
    real = buffer.add_state_snapshot

    def spy(handle, name, value):
        written.setdefault(name, []).append(value.detach().clone())
        real(handle, name, value)
    buffer.add_state_snapshot = spy
    return written


def test_single_env_rollout_writes_batch_fields_without_the_env_dim():
    """One env is a size-1 axis and nothing more: the collector writes every field env-major at
    any N, and the buffer stores it as declared -- the boundary fields ``terminal_value`` /
    ``terminal_done`` (``last_done`` where declared) arrive 0-dim like their ``()`` specs
    (``terminal_done`` used to keep ``(1,)`` while its sibling was squeezed by hand), no per-step
    field keeps a size-1 env dim on the learner's read, and the update that consumes them runs."""
    torch.manual_seed(0)
    obs_dim, action_dim, T = 4, 2, 4

    from tests.fixtures import make_ppo
    algo, _, buffer = make_ppo(obs_dim, action_dim, num_envs=1, horizon=T)
    collector = LocalCollector(_OneEnv(obs_dim), policy=algo.rollout_policy, buffer=buffer,
                               rollout_horizon=T, num_envs=1)
    next(iter(collector))
    data = buffer.peek().data
    for name in ("terminal_value", "terminal_done", "last_done"):
        if name in data:
            assert data[name].shape == (), name
    assert "terminal_done" in data
    _assert_one_env_layout(algo, buffer, T)
    logs = algo.update()
    assert all(math.isfinite(v) for v in logs.values())


def _assert_one_env_layout(algo, buffer, T: int) -> None:
    """Every field the learner reads (``SlotBuffer.peek``) has exactly the shape its spec
    declares, with ``T`` and no env dim in front of the per-step ones -- the algorithm's own
    specs and the policy's obs specs -- and the boundary fields are 0-dim like their specs."""
    data = buffer.peek().data
    for key, spec in algo.policy.obs_specs.items():
        assert tuple(data[key].shape) == (T, *spec.shape), (key, tuple(data[key].shape))
    for spec in algo.algo_tensor_specs():
        if spec.per_timestep:
            assert tuple(data[spec.name].shape) == (T, *spec.shape), (spec.name, tuple(data[spec.name].shape))
        else:
            assert tuple(data[spec.name].shape) == tuple(spec.shape), spec.name


def test_single_env_rollout_stores_a_multi_key_obs_dict_with_size_1_dims():
    """The buffer's reshape keeps the declared per-sample shape: a ``(1, 1)`` observation or action
    of a one-env collector lands as ``(T, 1)`` on the learner's read, not flattened to ``(T,)``, for
    every key of a multi-key policy observation."""
    torch.manual_seed(0)
    T = 4
    from tests.fixtures import make_policy
    policy = make_policy(2, 1, hidden_dims=[8], obs_keys=("obs", "vel"),
                         obs_shapes={"obs": (1,), "vel": (1,)})
    buffer = SlotBuffer(horizon=T, slots_per_round=1, device="cpu")
    algo = PPO(policy, buffer, {"obs_shape": (2,), "action_shape": (1,), "num_envs": 1,
                                "device": "cpu", "minibatch_size": T, "num_epochs": 1,
                                "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3}})
    collector = LocalCollector(_OneEnv(1, obs_keys=("obs", "vel")), policy=algo.rollout_policy,
                               buffer=buffer, rollout_horizon=T, num_envs=1)
    next(iter(collector))
    data = buffer.peek().data
    assert tuple(data["obs"].shape) == (T, 1) and tuple(data["vel"].shape) == (T, 1)
    assert tuple(data["action"].shape) == (T, 1)
    _assert_one_env_layout(algo, buffer, T)
    logs = algo.update()
    assert all(math.isfinite(v) for v in logs.values())


def test_single_env_recurrent_rollout_snapshots_states_without_the_env_dim():
    """At ``num_envs == 1`` the live state ``(N=1, layers, H)`` of the LSTM policy and the LSTM
    critic is written env-major like at any N and lands in the ``(layers, H)`` row the algorithm
    declared -- the buffer reshapes every write to its row -- and the recurrent update runs on it."""
    torch.manual_seed(0)
    obs_dim, critic_dim, action_dim, T, S = 4, 6, 2, 4, 2
    policy = make_lstm_policy(obs_dim, action_dim, num_envs=1, lstm_units=32, lstm_layers=2,
                              mlp_units=[16], layer_norm=True)
    cv_net = make_lstm_critic(critic_dim, num_envs=1, lstm_units=24, mlp_units=[16],
                              layer_norm=True, before_mlp=True)
    cv_net.obs_keys = ["critic_obs"]
    cfg = {"obs_shape": (obs_dim,), "action_shape": (action_dim,), "critic_obs_shape": (critic_dim,),
           "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3}, "minibatch_size": T,
           "num_epochs": 1, "num_envs": 1, "device": "cpu", "seq_length": S}
    pc_cfg = {"normalize_input": False, "minibatch_size": T, "num_epochs": 1, "clip_value": False,
              "rnn": {"zero_rnn_on_done": True},
              "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4},
              "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}}}
    buffer = SlotBuffer(horizon=T, slots_per_round=1, device="cpu")
    algo = PPO(policy, buffer, cfg, critic=cv_net, critic_cfg=pc_cfg)
    collector = LocalCollector(_OneEnv(obs_dim, critic_dim), policy=algo.rollout_policy,
                               buffer=buffer, rollout_horizon=T, num_envs=1, seq_length=S)
    written = _spy_on_state_snapshots(buffer)
    next(iter(collector))
    data = buffer.peek().data
    checked = 0
    components = dict(policy.rnn_components()) | {"priv": algo.critic.get_hidden_states}
    for name, get_states in components.items():
        for i, live in enumerate(get_states()):          # live state: (layers, N=1, H)
            key = rnn_state_key(name, i)
            per_env = (live.shape[0], live.shape[2])
            assert tuple(data[key].shape) == (T // S,) + per_env, (key, tuple(data[key].shape))
            # The value pin: each window start wrote the live state env-major, ``(N=1, layers, H)``
            # -- the same tensor the collector writes at any N -- and the buffer's row holds exactly
            # those values in the declared ``(layers, H)`` (the allocation alone is true on develop).
            assert len(written[key]) == T // S, (key, len(written[key]))
            for row, value in enumerate(written[key]):
                assert tuple(value.shape) == (1, *per_env), (key, tuple(value.shape))
                assert torch.equal(data[key][row], value.reshape(per_env)), (key, row)
            checked += 1
    assert checked >= 3, "the LSTM policy (h, c) and the LSTM critic declare state snapshots"
    logs = algo.update()
    assert all(math.isfinite(v) for v in logs.values())
