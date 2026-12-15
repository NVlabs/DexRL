"""Tests for the factory and config dataclasses."""
import pytest
import torch

from dex_rl.algos.ppo.config import CriticConfig, PPOConfig
from dex_rl.config import TrainingRunConfig
from dex_rl.models.factory import build_critic, build_policy

# ---------------------------------------------------------------------------
# Factory — graph-backed
# ---------------------------------------------------------------------------

class TestFactoryFromConfig:
    def test_build_mlp_policy(self):
        from tests.fixtures import make_policy_cfg
        policy_cfg = make_policy_cfg(obs_dim=16, action_dim=4,
                                     hidden_dims=[32, 32])
        policy = build_policy(policy_cfg, num_envs=1, device="cpu")
        assert not policy.is_recurrent
        obs = {"obs": torch.randn(2, 16)}
        bus = policy.predict(obs)
        assert bus["action"].shape == (2, 4)

    def test_build_lstm_policy(self):
        from tests.fixtures import make_lstm_policy_cfg
        policy_cfg = make_lstm_policy_cfg(
            obs_dim=16, action_dim=4,
            lstm_units=32, mlp_units=[32], layer_norm=True,
        )
        policy = build_policy(policy_cfg, num_envs=2, device="cpu")
        assert policy.is_recurrent

    def test_build_graph_policy_runs_predict(self):
        """Graph-backed policy can rollout (predict — sampled) and infer (predict mu)."""
        from tests.fixtures import make_policy_cfg
        policy_cfg = make_policy_cfg(obs_dim=16, action_dim=4,
                                     hidden_dims=[64, 32])
        policy = build_policy(policy_cfg, num_envs=1, device="cpu")
        obs = {"obs": torch.randn(3, 16)}
        bus = policy.predict(obs)
        assert bus["action"].shape == (3, 4)
        assert bus["log_prob"].shape == (3,)
        assert bus["value"].shape == (3,)
        det_bus = policy.predict({"obs": torch.randn(3, 16)})
        assert det_bus["loc"].shape == (3, 4)

    def test_build_policy_rejects_legacy_backbone_shape(self):
        with pytest.raises(ValueError, match="must have a 'graph' key"):
            build_policy({"backbone": {"type": "mlp"}}, num_envs=1, device="cpu")

    def test_build_critic_none_when_no_config(self):
        result = build_critic(None, 0, num_envs=1, device="cpu")
        assert result is None

    def test_build_critic_mlp(self):
        from tests.fixtures import make_critic_cfg
        pc_cfg = make_critic_cfg(critic_dim=48, hidden_dims=[64, 32])
        net = build_critic(pc_cfg, 48, num_envs=1, device="cpu")
        assert net is not None
        out = net.predict({"critic_obs": torch.randn(2, 48)})
        assert out["value"].shape == (2,)

    def test_build_critic_rejects_legacy_backbone_shape(self):
        with pytest.raises(ValueError, match="must have a 'graph' key"):
            build_critic({"backbone": {"type": "mlp"}}, 48,
                              num_envs=1, device="cpu")


# ---------------------------------------------------------------------------
# PPOConfig — __post_init__ type casting
# ---------------------------------------------------------------------------

class TestPPOConfig:
    def test_defaults(self):
        cfg = PPOConfig()
        assert cfg.gamma == 0.99
        assert cfg.optimizer is None  # required, never defaulted (fail-loud)
        assert cfg.lr_scheduler is None

    def test_nested_blocks(self):
        cfg = PPOConfig(
            optimizer={"type": "torch.optim.AdamW", "lr": 1e-3, "weight_decay": 0.01},
            lr_scheduler={"type": "dex_rl.utils.lr_scheduler.AdaptiveLRScheduler", "kl_threshold": 0.008},
        )
        assert cfg.optimizer["lr"] == 1e-3
        assert cfg.optimizer["type"] == "torch.optim.AdamW"
        assert cfg.lr_scheduler["type"] == "dex_rl.utils.lr_scheduler.AdaptiveLRScheduler"

    def test_normalization_defaults_to_empty_block(self):
        """Normalization is a nested block; defaults to empty (all off)."""
        assert PPOConfig().normalization == {}


class TestCriticConfig:
    def test_from_dict_nested(self):
        d = {"optimizer": {"type": "torch.optim.Adam", "lr": 1e-4}, "num_epochs": 8,
             "lr_scheduler": {"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler", "num_updates": 100}}
        cfg = CriticConfig.from_dict(d)
        assert cfg.optimizer["lr"] == 1e-4
        assert cfg.num_epochs == 8
        assert cfg.lr_scheduler["type"] == "dex_rl.utils.lr_scheduler.LinearLRScheduler"

    def test_defaults(self):
        cfg = CriticConfig()
        assert cfg.optimizer is None  # required, never defaulted (fail-loud)
        assert cfg.num_epochs == 4

    @pytest.mark.parametrize("stale, current", [
        ("mini_epochs", "num_epochs"),
        ("batch_size", "minibatch_size"),
    ])
    def test_renamed_key_raises_instead_of_reverting_to_default(self, stale, current):
        """A pre-rename key must fail loud. The known-field filter would otherwise
        drop it and silently revert that knob to its dataclass default — a wrong
        schedule that trains to completion without an error."""
        d = {"optimizer": {"type": "torch.optim.Adam", "lr": 1e-4}, stale: 16384}
        with pytest.raises(ValueError, match=f"{stale} -> .*{current}"):
            CriticConfig.from_dict(d)

    def test_an_unknown_key_is_refused_naming_the_admitted_ones(self):
        """A misspelled knob would otherwise be dropped by the known-field filter and run at its
        default; it is refused naming the keys the block takes."""
        d = {"optimizer": {"type": "torch.optim.Adam", "lr": 1e-4}, "bogus": 1}
        with pytest.raises(ValueError, match=r"critic has unknown key\(s\) \['bogus'\]; it takes \[.*'graph'.*'obs_specs'"):
            CriticConfig.from_dict(d)


# ---------------------------------------------------------------------------
# TrainingRunConfig
# ---------------------------------------------------------------------------

class TestTrainingRunConfig:
    # Minimal self-contained fixture for the dataclass — not a real run cfg.
    _FIXTURE = {
        "experiment_name": "cartpole_direct",
        "task": "Isaac-Cartpole-Direct",
        "num_envs": 512,
        "device": "cuda",
        "seed": 42,
        "rollout_horizon": 32,
        "num_updates": 150,
        "save_interval": 25,
        "save_best_after": 50,
        "policy": {
            "graph": {
                "encoder": {"type": "MLPEncoderBlock",
                    "interlayer_norm": False, "first_activation": None,
                 "inputs": ["obs"], "outputs": {"embedding": "emb"},
                 "input_dim": 16, "hidden_dims": [32, 32]},
            },
        },
        "algo_cfg": {"gamma": 0.99, "optimizer": {"lr": 5e-4}},
    }

    def test_from_yaml(self):
        cfg = TrainingRunConfig(**self._FIXTURE)
        assert cfg.experiment_name == "cartpole_direct"
        assert cfg.task == "Isaac-Cartpole-Direct"
        assert cfg.num_envs == 512
        assert cfg.policy["graph"]["encoder"]["type"] == "MLPEncoderBlock"
        assert cfg.algo_cfg["gamma"] == 0.99

    def test_to_dict_roundtrip(self):
        cfg = TrainingRunConfig(**self._FIXTURE)
        d = cfg.to_dict()
        cfg2 = TrainingRunConfig(**d)
        assert cfg2.experiment_name == cfg.experiment_name
        assert cfg2.algo_cfg == cfg.algo_cfg

    def test_pbt_config_survives_native_parse_and_serialization(self):
        pbt = {
            "enabled": True,
            "objective_key": "true_objective",
            "objective_window": 256,
        }
        cfg = TrainingRunConfig.from_dex_rl_cfg(
            {"algorithm": "ppo", "pbt": pbt},
            task_id="test-task",
            algorithm="ppo",
            num_envs=4,
            device="cpu",
        )

        assert cfg.pbt == pbt
        assert cfg.to_dict()["pbt"] == pbt
