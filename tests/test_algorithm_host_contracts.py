"""Hosts discover algorithm-owned state without inspecting concrete attributes."""

from typing import Any

import pytest

from dex_rl.algos.dagger.algo import DAgger
from dex_rl.algos.ppo.algo import PPO
from dex_rl.core.algorithm import Algorithm
from tests.fixtures import make_critic, make_off_policy, make_policy, make_rnd_cfg


def _on_policy(
    algorithm_type: type[PPO] | type[DAgger],
    *,
    critic: bool = False,
    reward: dict[str, Any] | None = None,
    exploration: dict[str, Any] | None = None,
) -> PPO | DAgger:
    cfg = {
        "obs_shape": (3,),
        "action_shape": (2,),
        "critic_obs_shape": (5,) if critic else None,
        "obs_keys_shapes": {"obs": (3,)},
        "num_envs": 2,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "num_epochs": 1,
        "minibatch_size": 8,
        "normalization": {"reward": reward or {"enabled": False}},
    }
    if exploration is not None:
        cfg["exploration"] = exploration
    critic_cfg = None
    if critic:
        critic_cfg = {
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            "obs_specs": {"critic_obs": {"shape": [5], "dtype": "float32"}},
        }
    return algorithm_type(
        make_policy(3, 2, num_envs=2),
        None,
        cfg,
        rollout_horizon=4,
        critic=make_critic(5) if critic else None,
        critic_cfg=critic_cfg,
    )


@pytest.mark.parametrize("algorithm_type", [PPO, DAgger])
@pytest.mark.parametrize("critic", [False, True])
def test_whole_horizon_algorithm_lists_its_optimizers(
    algorithm_type: type[PPO] | type[DAgger], critic: bool
) -> None:
    algorithm = _on_policy(algorithm_type, critic=critic)
    optimizers = algorithm.optimizers()

    assert optimizers["policy"] is algorithm.optimizer
    if critic:
        assert optimizers["critic"] is algorithm.critic.optimizer
    assert set(optimizers) == ({"policy", "critic"} if critic else {"policy"})


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
@pytest.mark.parametrize("shared_trunk", [None, True])
def test_off_policy_lists_critic_temperature_and_shared_trunk_optimizers(
    policy_loss: str, shared_trunk: bool | None
) -> None:
    algorithm, _, _ = make_off_policy(3, 2, policy_loss=policy_loss, shared_trunk=shared_trunk)
    optimizers = algorithm.optimizers()

    assert optimizers["policy"] is algorithm.optimizer
    assert optimizers["critic"] is algorithm.q_critic.optimizer
    expected = {"policy", "critic"}
    if policy_loss == "sac":
        assert optimizers["temperature"] is algorithm.alpha_optimizer
        expected.add("temperature")
    if shared_trunk is not None:
        assert optimizers["trunk"] is algorithm.trunk_optimizer
        expected.add("trunk")
    assert set(optimizers) == expected


def test_off_policy_reports_the_exploration_optimizer() -> None:
    algorithm, _, _ = make_off_policy(
        3, 2, exploration=make_rnd_cfg(3, predictor_update=None), obs_keys_shapes={"obs": (3,)}
    )
    optimizers = algorithm.optimizers()

    assert set(optimizers) == {"policy", "critic", "temperature", "exploration"}
    assert optimizers["exploration"] is algorithm.exploration.optimizer


@pytest.mark.parametrize("algorithm_name", ["ppo", "dagger", "sac"])
@pytest.mark.parametrize("reward_mode", ["disabled", "scalar", "return_std", "reward_std"])
def test_external_collection_rejects_only_ordered_extrinsic_reward_updates(
    algorithm_name: str, reward_mode: str
) -> None:
    reward = {
        "disabled": {"enabled": False},
        "scalar": {"enabled": True, "mode": "scalar", "scale": 0.5},
        "return_std": {"enabled": True, "mode": "return_std", "g_max": 10.0},
        "reward_std": {"enabled": True, "mode": "reward_std"},
    }[reward_mode]
    algorithm: Algorithm
    if algorithm_name == "sac":
        algorithm, _, _ = make_off_policy(3, 2, normalization={"reward": reward})
    else:
        algorithm = _on_policy(PPO if algorithm_name == "ppo" else DAgger, reward=reward)

    if reward_mode in ("return_std", "reward_std"):
        # Both running-std modes need the collector's ordered per-step reward stream
        # (RewardNormalizer.has_running_stats); the message names the configured mode.
        with pytest.raises(ValueError, match=f"{reward_mode}.*external collection"):
            algorithm.validate_external_collection()
    else:
        algorithm.validate_external_collection()


def test_exploration_optimizer_is_reported_and_learner_reward_stats_remain_valid() -> None:
    graph = {
        "embed": {
            "type": "MLPHeadBlock",
            "input_dim": 3,
            "output_dim": 4,
            "hidden_dims": [8],
            "activation": "elu",
            "inputs": {"emb": "obs"},
            "outputs": {"prediction": "rnd_emb"},
        }
    }
    exploration = {
        "type": "dex_rl.algos.exploration.rnd.RND",
        "weight": 0.5,
        "obs_specs": {"obs": "???"},
        "obs_clip": 5.0,
        "reward_normalization": {"enabled": True, "mode": "return_std", "g_max": 10.0},
        "update_proportion": 1.0,
        "predictor_update": "first_epoch",
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        "target_graph": graph,
        "predictor_graph": graph,
    }
    algorithm = _on_policy(PPO, critic=True, exploration=exploration)

    algorithm.validate_external_collection()
    optimizers = algorithm.optimizers()
    assert set(optimizers) == {"policy", "critic", "exploration"}
    assert optimizers["exploration"] is algorithm.exploration.optimizer
    assert algorithm.exploration.reward_normalizer.mode == "return_std"
