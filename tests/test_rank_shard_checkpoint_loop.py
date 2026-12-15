"""The training loop's rank-shard hook against a real CheckpointManager.

The hook runs once per shared file rank 0 actually wrote, never twice for the same file, and
retention prunes the previous generation only after the new generation's shards committed.
save_best is refused with rank shards (retention follows the periodic files only), and so is a
manager that prunes inside its own save; run_sync_training builds the manager that does not.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from dex_rl.config import EvaluationConfig, TrainingRunConfig
from dex_rl.utils import logger as logger_module
from dex_rl.utils import training
from dex_rl.utils.checkpoint import CheckpointManager
from dex_rl.utils.distributed import DistributedContext
from tests.training_fixtures import (
    _FakeAlgorithm,
    _FakeDistributedContext,
    _FakeLogger,
    _FakeTrainingCollector,
    _run_config,
)


class _ShardAlgo(_FakeAlgorithm):
    writes_rank_shards = True

    def __init__(self, fail_at: int | None = None) -> None:
        super().__init__()
        self.hooks: list[tuple[int, str]] = []
        self.kept: list[list[int]] = []
        self.fail_at = fail_at

    def checkpoint_state(self) -> dict:
        return {"w": 0}

    def rank_shard_checkpoint(self, generation: int, shared_path) -> None:
        if generation == self.fail_at:
            raise OSError(f"injected shard failure at generation {generation}")
        self.hooks.append((generation, shared_path))

    def prune_rank_shards(self, kept_generations: list[int]) -> None:
        self.kept.append(list(kept_generations))


def _train(tmp_path, algo, *, num_updates, prune_on_save=False, **ckpt_kw):
    ckpt = CheckpointManager(str(tmp_path), "exp", prune_on_save=prune_on_save, **ckpt_kw)
    exp = _run_config(num_updates=num_updates)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    training.default_train_loop(
        collector=_FakeTrainingCollector(),
        algo=algo,
        dist_ctx=_FakeDistributedContext(),
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=ckpt,
    )
    return ckpt


def _lasts(tmp_path) -> list[str]:
    return sorted(p.name.split("_rew_")[0] for p in tmp_path.glob("last_exp_ep_*.pth"))


def test_a_failed_shard_commit_keeps_the_previous_generation(tmp_path):
    algo = _ShardAlgo(fail_at=4)
    with pytest.raises(OSError, match="generation 4"):
        _train(tmp_path, algo, num_updates=6, save_interval=2, keep_last=1)
    assert [g for g, _ in algo.hooks] == [2]
    # generation 2 (shared file + committed shards) is still there to resume from
    assert _lasts(tmp_path) == ["last_exp_ep_2", "last_exp_ep_4"]
    assert algo.kept == [[2]]  # no retention ran for the failed generation


def test_retention_prunes_after_each_committed_generation(tmp_path):
    algo = _ShardAlgo()
    _train(tmp_path, algo, num_updates=6, save_interval=2, keep_last=1)
    assert [g for g, _ in algo.hooks] == [2, 4, 6]
    assert _lasts(tmp_path) == ["last_exp_ep_6"]
    # the shards follow the shared files that survived pruning, generation by generation
    assert algo.kept == [[2], [4], [6]]


def test_shard_retention_lists_a_shared_file_whose_unlink_failed(tmp_path, monkeypatch):
    import os

    real_remove = os.remove

    def remove(path):
        if "_ep_2_" in os.path.basename(str(path)):
            raise PermissionError("injected unlink failure")
        real_remove(path)

    monkeypatch.setattr(os, "remove", remove)
    algo = _ShardAlgo()
    _train(tmp_path, algo, num_updates=4, save_interval=2, keep_last=1)
    assert _lasts(tmp_path) == ["last_exp_ep_2", "last_exp_ep_4"]
    assert algo.kept == [[2], [2, 4]]  # generation 2's shards stay while its shared file does


def test_keep_last_zero_keeps_every_generation_and_prunes_no_shards(tmp_path):
    algo = _ShardAlgo()
    _train(tmp_path, algo, num_updates=6, save_interval=2, keep_last=0)
    assert _lasts(tmp_path) == ["last_exp_ep_2", "last_exp_ep_4", "last_exp_ep_6"]
    assert algo.kept == []


def test_save_best_with_rank_shards_is_refused_before_any_save(tmp_path):
    # shard retention follows the periodic files: a best_* copy would outlive its generation's shards
    algo = _ShardAlgo()
    with pytest.raises(ValueError, match="save_best is not supported with rank shards"):
        _train(
            tmp_path,
            algo,
            num_updates=4,
            save_interval=100,
            save_best=True,
            save_best_after=0,
            keep_last=1,
        )
    assert algo.hooks == [] and not list(tmp_path.glob("*.pth"))


def test_a_run_ending_on_a_save_boundary_runs_the_hook_once_for_that_file(tmp_path):
    algo = _ShardAlgo()
    ckpt = _train(tmp_path, algo, num_updates=4, save_interval=2, keep_last=1)
    assert [g for g, _ in algo.hooks] == [2, 4]  # save_final handed back the update-4 periodic file
    marker = (tmp_path / "final_checkpoint.txt").read_text().strip()
    assert marker == algo.hooks[-1][1].rsplit("/", 1)[-1]
    assert ckpt.written_path is None  # save_final wrote no new file


def test_a_manager_that_prunes_on_save_is_refused_with_rank_shards(tmp_path):
    # pruning inside the shared write would delete the previous generation before the new shards commit
    algo = _ShardAlgo()
    with pytest.raises(ValueError, match="prune_on_save=False"):
        _train(tmp_path, algo, num_updates=4, prune_on_save=True, save_interval=2, keep_last=1)
    assert algo.hooks == [] and not list(tmp_path.glob("*.pth"))


@pytest.mark.parametrize("writes_rank_shards", [True, False])
def test_run_sync_training_builds_the_manager_retention_needs(
    tmp_path, monkeypatch, writes_rank_shards
):
    exp = TrainingRunConfig(
        experiment_name="shards",
        device="cpu",
        num_envs=4,
        evaluation=EvaluationConfig(enabled=False),
    )
    train_loop = Mock()
    monkeypatch.setattr(training, "default_train_loop", train_loop)
    monkeypatch.setattr(training, "write_wandb_run_sidecar", Mock(return_value=None))
    monkeypatch.setattr(logger_module, "WandbLogger", Mock())
    algo = _ShardAlgo()
    algo.writes_rank_shards = writes_rank_shards
    algo.policy, algo.critic, algo.aux_heads = torch.nn.Linear(1, 1), None, None
    dist_ctx = DistributedContext(device="cpu", world_size=1)
    monkeypatch.setattr(dist_ctx, "broadcast_weights", Mock())
    training.run_sync_training(
        env=SimpleNamespace(close=Mock()),
        algo=algo,
        collector=SimpleNamespace(num_envs=exp.num_envs, rollout_horizon=exp.rollout_horizon),
        exp=exp,
        dist_ctx=dist_ctx,
        args=SimpleNamespace(
            resume=None,
            init_policy_ckpt=None,
            print_enabled=False,
            tensorboard_enabled=False,
            wandb_enabled=False,
        ),
        log_dir_root=str(tmp_path),
        print_arch=False,
    )
    ckpt_mgr = train_loop.call_args.args[7]
    assert isinstance(ckpt_mgr, CheckpointManager)
    assert ckpt_mgr.prune_on_save is (not writes_rank_shards)


class _OwnShardAlgo(_FakeAlgorithm):
    """Writes one shard file per committed generation and prunes its own files to the kept list."""

    writes_rank_shards = True

    def __init__(self, root) -> None:
        super().__init__()
        self.root = root
        self.kept: list[list[int]] = []

    def checkpoint_state(self) -> dict:
        return {"w": 0}

    def rank_shard_checkpoint(self, generation: int, shared_path) -> None:
        (self.root / f"rank0-{generation}.shard").write_text("committed")

    def prune_rank_shards(self, kept_generations: list[int]) -> None:
        self.kept.append(list(kept_generations))
        for path in self.root.glob("rank0-*.shard"):
            if int(path.stem.split("-")[1]) not in kept_generations:
                path.unlink()


@pytest.mark.parametrize(
    ("name", "subdir"),
    [
        ("ordinary", "run"),
        ("run_ep_999_rew_trial", "run"),  # the name itself looks like a generation suffix
        ("run[trial]", "run"),  # glob metacharacters in the name
        ("ordinary", "run[trial]"),  # glob metacharacters in the directory
    ],
)
def test_a_retained_shared_file_keeps_its_own_generations_shards(tmp_path, name, subdir):
    from dex_rl.utils.checkpoint_coordinator import CheckpointCoordinator

    root = tmp_path / subdir
    root.mkdir()
    algo = _OwnShardAlgo(root)
    mgr = CheckpointManager(str(root), name, save_interval=1, keep_last=2, prune_on_save=False)
    coordinator = CheckpointCoordinator(mgr, algo, DistributedContext(device="cpu"))
    for update in range(4):
        coordinator.periodic(update, {})
    assert algo.kept == [[1], [1, 2], [2, 3], [3, 4]]
    assert sorted(p.name.rsplit("_rew_", 1)[0] for p in root.glob("last_*.pth")) == [
        f"last_{name}_ep_3",
        f"last_{name}_ep_4",
    ]
    assert sorted(p.name for p in root.glob("rank0-*.shard")) == ["rank0-3.shard", "rank0-4.shard"]


def test_files_of_another_name_are_neither_pruned_nor_listed(tmp_path):
    from dex_rl.utils.checkpoint_coordinator import CheckpointCoordinator

    other = tmp_path / "last_run_ep_999_rew_trial_ep_7_rew_0.0000.pth"
    other.write_text("another experiment's checkpoint")
    algo = _OwnShardAlgo(tmp_path)
    mgr = CheckpointManager(str(tmp_path), "run", save_interval=1, keep_last=1, prune_on_save=False)
    coordinator = CheckpointCoordinator(mgr, algo, DistributedContext(device="cpu"))
    for update in range(2):
        coordinator.periodic(update, {})
    assert algo.kept == [[1], [2]] and other.exists()
