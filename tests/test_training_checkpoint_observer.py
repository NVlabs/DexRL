"""Optional selection storage preserves checkpoint decisions without reward-only writes."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from dex_rl.config import EvaluationConfig, TrainingRunConfig
from dex_rl.utils import training
from dex_rl.utils.checkpoint import BestCheckpointPolicy, CheckpointManager
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.training_control import (
    CheckpointSelectionStore,
    ControlResult,
    RolloutInfo,
    TrainingController,
)
from tests.training_fixtures import (
    _algorithm_double,
    _FakeAlgorithm,
    _FakeDistributedContext,
    _FakeLogger,
    _FakeTrainingCollector,
    _FakeTrainingController,
    _run_config,
)


class _CheckpointAlgorithm(_FakeAlgorithm):
    def prepare_checkpoint(self) -> None:
        self.prepared_update = self.update_calls

    def checkpoint_state(self) -> dict[str, int]:
        assert self.prepared_update == self.update_calls
        return {"completed_updates": self.update_calls}


class _SelectionStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.writes: list[Path] = []

    def load(self) -> None:
        return None

    def persist(self, state: dict[str, int | float | dict[None, float]]) -> None:
        path = self.directory / f"selection-{len(self.writes)}.pth"
        torch.save(state, path)
        self.writes.append(path)


def _run(
    manager: CheckpointManager,
    controller: TrainingController | None = None,
    *,
    selection_store: CheckpointSelectionStore | None = None,
    updates: int = 5,
) -> None:
    exp = _run_config(num_updates=updates)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    training.default_train_loop(
        collector=_FakeTrainingCollector(),
        algo=_CheckpointAlgorithm(),
        dist_ctx=_FakeDistributedContext(),
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=manager,
        training_controller=controller,
        checkpoint_selection_store=selection_store,
    )


def test_selection_persistence_skips_unchanged_updates_and_final_save(tmp_path: Path) -> None:
    manager = CheckpointManager(str(tmp_path / "nn"), "test", save_interval=3)
    observer = _FakeTrainingController(stop_after_update=99)
    store = _SelectionStore(tmp_path)

    _run(manager, observer, selection_store=store, updates=6)

    states = [torch.load(path, weights_only=True) for path in store.writes]
    assert len(states) == 2  # Only actual saves persist selection history.
    assert [state["last_periodic_update"] for state in states] == [3, 6]
    assert all(state["last_reward"] == 1.0 for state in states)
    assert [update for _, update in observer.checkpoints] == [3, 6]
    assert (
        (tmp_path / "nn" / "final_checkpoint.txt")
        .read_text()
        .strip()
        .endswith("ep_6_rew_1.0000.pth")
    )


@pytest.mark.parametrize(("smoothing", "min_score"), [(0.0, None), (0.5, 100.0)])
def test_selection_history_persists_with_best_saves_or_final_save(
    tmp_path: Path, smoothing: float, min_score: float | None
) -> None:
    policy = BestCheckpointPolicy(
        score=lambda metrics: metrics["Loss/policy"],
        required_keys=("Loss/policy",),
        smoothing=smoothing,
        min_score=min_score,
    )
    manager = CheckpointManager(
        str(tmp_path / "nn"),
        "test",
        save_interval=50,
        save_best=True,
        save_best_after=0,
        best_policy=policy,
    )
    observer = _FakeTrainingController(stop_after_update=99)
    store = _SelectionStore(tmp_path)

    _run(manager, observer, selection_store=store, updates=3)

    # EMA is captured with a real file save, rather than fsyncing every sample.
    assert len(store.writes) == (4 if min_score is None else 1)
    assert observer.checkpoints == []
    state = torch.load(store.writes[-1], weights_only=True)
    restored = CheckpointManager(str(tmp_path / "resumed"), "test", best_policy=policy)
    restored.restore_selection_state(state)
    assert restored.selection_state() == manager.selection_state()
    if min_score is None:
        assert restored.best_reward == 3.0
        best = torch.load(tmp_path / "nn" / "best_test.pth", weights_only=True)
        assert best["completed_updates"] == 3
    else:
        assert state["best_ema"] == {None: 2.25}
        assert state["best_score"] == {}
        assert not (tmp_path / "nn" / "best_test.pth").exists()


def test_controller_needs_no_optional_checkpoint_hooks(tmp_path: Path) -> None:
    class StatelessController(TrainingController):
        def after_rollout(self, rollout: RolloutInfo) -> ControlResult:
            return ControlResult()

    manager = CheckpointManager(str(tmp_path / "nn"), "test", save_interval=1)
    _run(manager, StatelessController(), updates=2)
    assert (tmp_path / "nn" / "final_checkpoint.txt").exists()


def test_explicit_store_missing_persist_fails_loudly(tmp_path: Path) -> None:
    manager = CheckpointManager(str(tmp_path / "nn"), "test", save_interval=1)
    store = SimpleNamespace(load=lambda: None)

    with pytest.raises(AttributeError, match="persist"):
        _run(manager, selection_store=store)

    assert not (tmp_path / "nn" / "final_checkpoint.txt").exists()


def test_explicit_store_missing_load_fails_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = Mock()
    monkeypatch.setattr(training, "default_train_loop", loop)
    monkeypatch.setattr(training, "write_wandb_run_sidecar", lambda _: None)
    store = SimpleNamespace(persist=Mock())
    exp = TrainingRunConfig(
        experiment_name="observer",
        device="cpu",
        num_envs=2,
        evaluation=EvaluationConfig(enabled=False),
    )
    with pytest.raises(AttributeError, match="load"):
        training.run_sync_training(
            env=SimpleNamespace(close=Mock()),
            algo=_algorithm_double(),
            collector=SimpleNamespace(num_envs=2, rollout_horizon=exp.rollout_horizon),
            exp=exp,
            dist_ctx=DistributedContext(device="cpu"),
            args=SimpleNamespace(
                resume=None,
                print_enabled=False,
                tensorboard_enabled=False,
                wandb_enabled=False,
            ),
            log_dir_root=str(tmp_path),
            checkpoint_selection_store=store,
            print_arch=False,
        )
    loop.assert_not_called()


def test_selection_store_does_not_require_a_training_controller(tmp_path: Path) -> None:
    manager = CheckpointManager(str(tmp_path / "nn"), "test", save_interval=2)
    store = _SelectionStore(tmp_path)
    _run(manager, selection_store=store, updates=3)
    states = [torch.load(path, weights_only=True) for path in store.writes]
    assert len(states) == 2  # Periodic and separate final files both save history.
    assert [state["last_periodic_update"] for state in states] == [2, 2]
    assert (tmp_path / "nn" / "final_checkpoint.txt").exists()


def test_failed_final_selection_persistence_does_not_certify_completion(tmp_path: Path) -> None:
    manager = CheckpointManager(str(tmp_path / "nn"), "test", save_interval=50)
    store = SimpleNamespace(persist=Mock(side_effect=OSError("selection storage unavailable")))
    with pytest.raises(OSError, match="selection storage unavailable"):
        _run(manager, selection_store=store, updates=2)
    assert list((tmp_path / "nn").glob("last_*.pth"))
    assert not (tmp_path / "nn" / "final_checkpoint.txt").exists()
