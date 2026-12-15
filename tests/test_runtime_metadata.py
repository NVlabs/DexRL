"""Runtime geometry is recorded at output boundaries, never read as launch config."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dex_rl.config import EvaluationConfig, TrainingRunConfig
from dex_rl.utils import logger as logger_module
from dex_rl.utils import training
from dex_rl.utils.checkpoint import load_run_config
from dex_rl.utils.distributed import DistributedContext
from tests.training_fixtures import _algorithm_double


@pytest.mark.parametrize("world_size", [1, 4])
def test_sync_training_records_live_geometry_in_yaml_and_wandb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
) -> None:
    exp = TrainingRunConfig(
        experiment_name="runtime-metadata",
        device="cpu",
        num_envs=4096,
        evaluation=EvaluationConfig(enabled=False),
    )
    original = exp.to_dict()
    dist_ctx = DistributedContext(device="cpu", world_size=world_size)
    monkeypatch.setattr(dist_ctx, "broadcast_weights", Mock())
    # This fixture models rank geometry without starting a process group.
    monkeypatch.setattr(dist_ctx, "any_bool", lambda value: value)
    monkeypatch.setattr(dist_ctx, "broadcast_object", lambda value, src=0: value)
    monkeypatch.setattr(dist_ctx, "all_gather_object", lambda value: [value] * world_size)
    train_loop = Mock()
    monkeypatch.setattr(training, "default_train_loop", train_loop)
    monkeypatch.setattr(training, "write_wandb_run_sidecar", Mock(return_value=None))
    wandb_logger = Mock()
    monkeypatch.setattr(logger_module, "WandbLogger", wandb_logger)
    env = SimpleNamespace(close=Mock())
    collector = SimpleNamespace(num_envs=exp.num_envs, rollout_horizon=exp.rollout_horizon)
    algo = _algorithm_double()
    args = SimpleNamespace(
        resume=None,
        init_policy_ckpt=None,
        print_enabled=False,
        tensorboard_enabled=False,
        wandb_enabled=True,
        wandb_project="runtime-test",
    )

    training.run_sync_training(
        env=env,
        algo=algo,
        collector=collector,
        exp=exp,
        dist_ctx=dist_ctx,
        args=args,
        log_dir_root=str(tmp_path),
        print_arch=False,
    )

    [saved_path] = tmp_path.glob("*/configs/dex_rl_exp.yaml")
    checkpoint_path = saved_path.parent.parent / "nn" / "checkpoint.pth"
    saved = load_run_config(str(checkpoint_path))
    wandb_logger.assert_called_once()
    tracked = wandb_logger.call_args.kwargs["config"]
    expected = {
        "world_size": world_size,
        "num_envs_per_process": 4096,
        "total_num_envs": 4096 * world_size,
    }
    assert saved["runtime"] == tracked["runtime"] == expected
    assert saved["num_envs"] == tracked["num_envs"] == 4096
    assert exp.to_dict() == original
    train_loop.assert_called_once()
    env.close.assert_called_once()

    # Reusing a snapshot under a different launch must not revive its old rank count.
    reloaded = TrainingRunConfig.from_yaml_dict(saved, scalar_overrides={"num_envs": 8})
    assert "runtime" not in reloaded.to_dict()
    current = logger_module.with_runtime_metadata(
        saved,
        world_size=1,
        num_envs_per_process=reloaded.num_envs,
    )
    assert current["runtime"] == {
        "world_size": 1,
        "num_envs_per_process": 8,
        "total_num_envs": 8,
    }
    assert saved["runtime"] == expected


def test_runtime_metadata_replaces_stale_summary_without_mutating_snapshot() -> None:
    snapshot = {
        "num_envs": 16,
        "buffer": {"capacity_slots": 16},
        "runtime": {"world_size": 99, "num_envs_per_process": 99, "obsolete": True},
    }
    original = deepcopy(snapshot)

    result = logger_module.with_runtime_metadata(
        snapshot,
        world_size=4,
        num_envs_per_process=16,
    )

    assert result is not snapshot
    assert result["runtime"] == {
        "world_size": 4,
        "num_envs_per_process": 16,
        "total_num_envs": 64,
    }
    assert result["num_envs"] == 16
    assert snapshot == original


@pytest.mark.parametrize(
    "world_size,num_envs",
    [
        (0, 16),
        (-1, 16),
        (True, 16),
        (1.0, 16),
        (1, 0),
        (1, -16),
        (1, False),
        (1, 16.0),
    ],
)
def test_runtime_metadata_requires_positive_integer_counts(
    world_size: int | float,
    num_envs: int | float,
) -> None:
    with pytest.raises((TypeError, ValueError), match="positive"):
        logger_module.with_runtime_metadata(
            {},
            world_size=world_size,
            num_envs_per_process=num_envs,
        )
