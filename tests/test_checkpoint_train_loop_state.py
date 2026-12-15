"""Loop-level state rides in the checkpoint under one key and comes back on resume."""

from pathlib import Path
from unittest.mock import MagicMock

from dex_rl.utils.checkpoint import (
    REWARD_METRIC_KEY,
    TRAIN_LOOP_STATE_KEY,
    CheckpointManager,
)


class _StubAlgo:
    def checkpoint_state(self) -> dict[str, int]:
        return {"weight": 1}


def _manager(tmp_path: Path, save_interval: int) -> CheckpointManager:
    return CheckpointManager(str(tmp_path), "exp", save_interval=save_interval,
                             save_best=False, logger=MagicMock())


def test_periodic_and_final_saves_carry_the_loop_state(tmp_path: Path) -> None:
    manager = _manager(tmp_path, save_interval=1)
    loop_state = {"early_stop": {"history": [0.4, 0.41], "gate_open": True}}
    manager.step(0, {REWARD_METRIC_KEY: 1.0}, _StubAlgo(), train_loop_state=loop_state)
    periodic = next(tmp_path.glob("last_exp_*.pth"))
    assert CheckpointManager.load_train_loop_state(str(periodic)) == loop_state

    final = manager.save_final(2, _StubAlgo(), train_loop_state=loop_state)
    assert CheckpointManager.load_train_loop_state(final) == loop_state
    assert TRAIN_LOOP_STATE_KEY not in _StubAlgo().checkpoint_state()


def test_checkpoints_without_loop_state_resume_with_nothing(tmp_path: Path) -> None:
    manager = _manager(tmp_path, save_interval=1)
    manager.step(0, {REWARD_METRIC_KEY: 1.0}, _StubAlgo())
    periodic = next(tmp_path.glob("last_exp_*.pth"))
    assert CheckpointManager.load_train_loop_state(str(periodic)) == {}
