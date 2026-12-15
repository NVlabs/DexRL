import math

import torch

from dex_rl.utils.returns import compute_gae
from tests.fixtures import make_ppo
from tests.helpers import end_rollout, read, rollout_step


def _drive(algo, obs_dim, T, N, reward_fn=None):
    obs = {"obs": torch.randn(N, obs_dim)}
    for _ in range(T):
        r = reward_fn() if reward_fn else torch.randn(N)
        rollout_step(algo, obs, r, torch.zeros(N, dtype=torch.bool))
        obs = {"obs": torch.randn(N, obs_dim)}
    end_rollout(algo, obs)


def test_setting1_reward_std_without_value_norm():
    algo, _, _ = make_ppo(4, 2, num_envs=4, horizon=4, hidden_dims=[8],
                          value={"enabled": False}, reward={"enabled": True, "mode": "return_std", "g_max": 10.0})
    assert algo.value_normalizer is None
    assert algo.reward_normalizer.mode == "return_std"
    _drive(algo, 4, 4, 4, reward_fn=lambda: torch.randn(4) * 2.0 + 1.0)
    assert algo.reward_normalizer._rms.count.item() == 16  # stats updated at collection
    logs = algo.update()
    assert math.isfinite(logs["value_loss"]) and math.isfinite(logs["policy_loss"])


def test_advantages_use_normalized_rewards():
    algo, _, _ = make_ppo(4, 2, num_envs=4, horizon=4, hidden_dims=[8],
                          value={"enabled": False}, reward={"enabled": True, "mode": "return_std", "g_max": 10.0})
    _drive(algo, 4, 4, 4, reward_fn=lambda: torch.randn(4) * 3.0 + 1.0)
    data = read(algo.buffer)
    gae_reward = algo.rollout_rewards(data)
    assert torch.allclose(gae_reward, algo.reward_normalizer.normalize(data["reward"]))
    assert not torch.allclose(gae_reward, data["reward"])


def test_scalar_default_feeds_raw_reward_to_gae():
    algo, _, _ = make_ppo(4, 2, num_envs=4, horizon=4, hidden_dims=[8])
    assert algo.reward_normalizer.mode == "scalar"
    _drive(algo, 4, 4, 4)
    data = read(algo.buffer)
    assert torch.equal(algo.rollout_rewards(data), data["reward"])


def test_both_advantage_scopes_run():
    for scope in ("rollout", "minibatch"):
        algo, _, _ = make_ppo(4, 2, num_envs=8, horizon=8, hidden_dims=[8],
                              advantage={"enabled": True, "scope": scope})
        _drive(algo, 4, 8, 8)
        logs = algo.update()
        assert math.isfinite(logs["policy_loss"]), scope


def _gae_into(algo):
    data = read(algo.buffer)
    algo._advantages, algo._returns = compute_gae(
        values=data["value"], rewards=algo.rollout_rewards(data), dones=data["done"],
        terminal_value=data["terminal_value"], terminal_done=data["terminal_done"],
        gamma=algo.gamma, lam=algo.lam, truncated=data.get("truncated"), gae_impl=algo.gae_impl)
    return data


def test_rollout_scope_standardizes_advantages():
    algo, _, _ = make_ppo(4, 2, num_envs=8, horizon=8, hidden_dims=[8],
                          advantage={"enabled": True, "scope": "rollout"})
    _drive(algo, 4, 8, 8)
    data = _gae_into(algo)
    algo._prepare_training_data(data)
    assert abs(algo._advantages.mean().item()) < 1e-4
    assert abs(algo._advantages.std().item() - 1.0) < 1e-1


def test_minibatch_scope_defers_advantage_norm():
    algo, _, _ = make_ppo(4, 2, num_envs=8, horizon=8, hidden_dims=[8],
                          advantage={"enabled": True, "scope": "minibatch"})
    _drive(algo, 4, 8, 8)
    data = _gae_into(algo)
    raw = algo._advantages.clone()
    algo._prepare_training_data(data)
    assert torch.equal(algo._advantages, raw)
