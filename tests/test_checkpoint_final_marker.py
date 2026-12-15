"""``mark_complete`` records the terminal checkpoint in ``final_checkpoint.txt``."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from dex_rl.utils.checkpoint import (
    FINAL_CHECKPOINT_MARKER,
    REWARD_METRIC_KEY,
    CheckpointManager,
)


class _StubAlgo:
    def checkpoint_state(self) -> dict[str, int]:
        return {"weight": 1}


def _manager(tmp_path: Path, save_interval: int) -> CheckpointManager:
    return CheckpointManager(str(tmp_path), "exp", save_interval=save_interval,
                             save_best=False, logger=MagicMock())


def _marker(tmp_path: Path) -> str:
    return (tmp_path / FINAL_CHECKPOINT_MARKER).read_text().strip()


def test_marker_names_the_periodic_save_that_landed_on_the_terminal_update(
    tmp_path: Path,
) -> None:
    manager = _manager(tmp_path, save_interval=2)
    manager.step(1, {REWARD_METRIC_KEY: 1.0}, _StubAlgo())  # periodic save at update 2
    periodic = sorted(tmp_path.glob("last_exp_*.pth"))
    assert len(periodic) == 1

    path = manager.save_final(2, _StubAlgo())
    manager.mark_complete(path)

    # No duplicate save; the marker points at the existing file.
    assert Path(path) == periodic[0]
    assert sorted(tmp_path.glob("last_exp_*.pth")) == periodic
    assert _marker(tmp_path) == periodic[0].name


def test_marker_names_the_fresh_terminal_save(tmp_path: Path) -> None:
    manager = _manager(tmp_path, save_interval=10)
    manager.step(0, {REWARD_METRIC_KEY: 1.0}, _StubAlgo())  # no periodic save yet

    path = manager.save_final(1, _StubAlgo())
    manager.mark_complete(path)

    assert Path(path).parent == tmp_path and Path(path).exists()
    assert _marker(tmp_path) == Path(path).name
    # Written whole via os.replace; nothing half-written is left behind.
    assert not list(tmp_path.glob("*.tmp"))


def test_no_marker_without_mark_complete(tmp_path: Path) -> None:
    # An interrupted run exits 0 without reaching mark_complete; the missing
    # marker is what tells a consumer the run did not complete. A host that
    # saves a last checkpoint from a finally (dex_scale) calls save_final
    # only, so the marker must not come from there either.
    manager = _manager(tmp_path, save_interval=1)
    manager.step(0, {REWARD_METRIC_KEY: 1.0}, _StubAlgo())
    manager.save_final(1, _StubAlgo())
    assert list(tmp_path.glob("last_exp_*.pth"))
    assert not (tmp_path / FINAL_CHECKPOINT_MARKER).exists()


def test_mark_complete_rejects_a_missing_checkpoint(tmp_path: Path) -> None:
    manager = _manager(tmp_path, save_interval=1)
    with pytest.raises(FileNotFoundError):
        manager.mark_complete(str(tmp_path / "never_saved.pth"))
    assert not (tmp_path / FINAL_CHECKPOINT_MARKER).exists()


def test_restored_selection_state_keeps_progress_but_saves_in_the_new_run(tmp_path: Path) -> None:
    source = _manager(tmp_path / "source", save_interval=2)
    source.step(1, {REWARD_METRIC_KEY: 1.0}, _StubAlgo())
    state = source.selection_state()
    assert state["last_periodic_update"] == 2

    resumed = _manager(tmp_path / "resumed", save_interval=2)
    resumed.restore_selection_state(state)
    assert resumed.selection_state() == state
    path = Path(resumed.save_final(2, _StubAlgo()))
    assert path.is_file() and path.parent == tmp_path / "resumed"
    resumed.mark_complete(str(path))
    assert _marker(tmp_path / "resumed") == path.name

    resumed.step(3, {REWARD_METRIC_KEY: 2.0}, _StubAlgo())
    assert resumed.selection_state()["last_periodic_update"] == 4
