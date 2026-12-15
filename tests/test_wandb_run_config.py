from types import SimpleNamespace

import pytest

from dex_rl.config import TrainingRunConfig
from dex_rl.utils import logger as logger_module
from dex_rl.utils.logger import build_wandb_run_config


def _experiment():
    return TrainingRunConfig(
        algo_cfg={"optimizer": {"lr": 3.0e-4}, "num_epochs": 4},
        algorithm="ppo",
        task="Dextrah-KukaAllegro-Pose-Lift-Program",
        num_envs=4096,
    )


def test_adds_nested_config_without_removing_legacy_fields():
    agent = {"policy": {"type": "test"}}
    env = {"sim": {"dt": 1.0 / 120.0}}

    config = build_wandb_run_config(_experiment(), {"agent": agent, "env": env})

    assert config == {
        "optimizer": {"lr": 3.0e-4},
        "num_epochs": 4,
        # The run config resolves the algorithm's data defaults at construction, so
        # W&B records the rules in force even though the config never spelled them.
        "replay": {
            "retention": "FreeAfterUse",
            "flow_control": "NoFlowControl",
            "sampling": "OldestFirst",
        },
        "planner": "EpochPermutation",
        "algorithm": "ppo",
        "task": "Dextrah-KukaAllegro-Pose-Lift-Program",
        "num_envs": 4096,
        "rollout_horizon": 32,
        "task_overrides": [],
        "agent": agent,
        "env": env,
    }


def test_records_network_sections_so_overrides_are_checkable():
    """An override on a policy or critic leaf must be verifiable against the
    run's recorded config; the algo_cfg-only snapshot could not answer for
    them."""
    exp = _experiment()
    exp.policy = {"graph": {"encoder": {"lstm_units": 1024}}}
    exp.q_critic = {"optimizer": {"lr": 3.77e-4}}

    config = build_wandb_run_config(exp)

    assert config["policy"] == exp.policy
    assert config["q_critic"] == exp.q_critic
    assert config["rollout_horizon"] == 32
    # An absent section stays absent rather than appearing as an empty
    # placeholder.
    assert "critic" not in config


def test_rejects_incomplete_config_sections():
    with pytest.raises(ValueError, match="must be exactly.*agent.*env"):
        build_wandb_run_config(_experiment(), {"agent": {}})


def test_rejects_config_section_that_replaces_legacy_field():
    exp = _experiment()
    exp.algo_cfg["agent"] = "legacy"
    with pytest.raises(ValueError, match="cannot replace.*agent"):
        build_wandb_run_config(exp, {"agent": {}, "env": {}})


def test_loggers_from_args_forwards_wandb_config_sections(monkeypatch):
    config_sections = {"agent": {"policy": {"type": "test"}}, "env": {}}
    captured = {}

    def fake_make_loggers(exp, run_dir, dist_ctx, **kwargs):
        captured.update(kwargs)
        return "print", "composite"

    monkeypatch.setattr(logger_module, "make_loggers", fake_make_loggers)

    result = logger_module.loggers_from_args(
        SimpleNamespace(),
        _experiment(),
        "run-dir",
        SimpleNamespace(),
        wandb_config_sections=config_sections,
    )

    assert result == ("print", "composite")
    assert captured["wandb_config_sections"] is config_sections
