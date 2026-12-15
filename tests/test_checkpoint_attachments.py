"""Checkpoint attachments follow periodic, final, best, upload, and pruning saves."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from dex_rl.utils.checkpoint import (
    REWARD_METRIC_KEY,
    CheckpointManager,
    checkpoint_attachment_path,
)


class _StubAlgo:
    def checkpoint_state(self) -> dict[str, int]:
        return {"weight": 1}


def _write_metadata(checkpoint_path: str) -> dict[str, str]:
    path = checkpoint_attachment_path(checkpoint_path, "_meta.pkl")
    Path(path).write_bytes(b"metadata")
    return {"_meta.pkl": path}


def test_periodic_and_best_checkpoints_keep_paired_attachments(tmp_path: Path) -> None:
    logger = MagicMock()
    manager = CheckpointManager(
        str(tmp_path),
        "exp",
        save_interval=1,
        save_best=True,
        save_best_after=0,
        checkpoint_attachment_writer=_write_metadata,
        logger=logger,
    )

    manager.step(0, {REWARD_METRIC_KEY: 1.0}, _StubAlgo())

    periodic = next(tmp_path.glob("last_exp_*.pth"))
    best = tmp_path / "best_exp.pth"
    assert Path(checkpoint_attachment_path(str(periodic), "_meta.pkl")).exists()
    assert Path(checkpoint_attachment_path(str(best), "_meta.pkl")).exists()
    latest_attachments = logger.save_checkpoint.call_args_list[0].kwargs["attachments"]
    best_attachments = logger.save_checkpoint.call_args_list[1].kwargs["attachments"]
    assert latest_attachments == {
        "_meta.pkl": checkpoint_attachment_path(str(periodic), "_meta.pkl")
    }
    assert best_attachments == {"_meta.pkl": checkpoint_attachment_path(str(best), "_meta.pkl")}


def test_retention_prunes_periodic_checkpoint_attachments(tmp_path: Path) -> None:
    manager = CheckpointManager(
        str(tmp_path),
        "exp",
        save_interval=1,
        keep_last=1,
        checkpoint_attachment_writer=_write_metadata,
    )
    manager.step(0, {REWARD_METRIC_KEY: 1.0}, _StubAlgo())
    first = next(tmp_path.glob("last_exp_*.pth"))
    first_attachment = Path(checkpoint_attachment_path(str(first), "_meta.pkl"))

    manager.step(1, {REWARD_METRIC_KEY: 2.0}, _StubAlgo())

    assert not first.exists()
    assert not first_attachment.exists()
    remaining = next(tmp_path.glob("last_exp_*.pth"))
    assert Path(checkpoint_attachment_path(str(remaining), "_meta.pkl")).exists()


def test_zero_retention_limit_keeps_periodic_and_best_attachments(tmp_path: Path) -> None:
    manager = CheckpointManager(
        str(tmp_path),
        "exp",
        save_interval=1,
        save_best=True,
        save_best_after=0,
        keep_last=0,
        checkpoint_attachment_writer=_write_metadata,
    )

    manager.step(0, {REWARD_METRIC_KEY: 1.0}, _StubAlgo())
    manager.step(1, {REWARD_METRIC_KEY: 2.0}, _StubAlgo())

    periodic = list(tmp_path.glob("last_exp_*.pth"))
    assert len(periodic) == 2
    for checkpoint in periodic:
        assert Path(checkpoint_attachment_path(str(checkpoint), "_meta.pkl")).exists()
    assert Path(checkpoint_attachment_path(str(tmp_path / "best_exp.pth"), "_meta.pkl")).exists()


def test_final_checkpoint_writes_attachment(tmp_path: Path) -> None:
    manager = CheckpointManager(
        str(tmp_path),
        "exp",
        save_interval=10,
        checkpoint_attachment_writer=_write_metadata,
    )

    manager.save_final(3, _StubAlgo())

    checkpoint = next(tmp_path.glob("last_exp_*.pth"))
    assert Path(checkpoint_attachment_path(str(checkpoint), "_meta.pkl")).exists()


def test_attachment_writer_must_create_canonical_path(tmp_path: Path) -> None:
    wrong_path = tmp_path / "wrong.pkl"

    def _write_wrong_path(checkpoint_path: str) -> dict[str, str]:
        del checkpoint_path
        wrong_path.write_bytes(b"metadata")
        return {"_meta.pkl": str(wrong_path)}

    manager = CheckpointManager(
        str(tmp_path),
        "exp",
        save_interval=1,
        checkpoint_attachment_writer=_write_wrong_path,
    )

    with pytest.raises(ValueError, match="must be written"):
        manager.step(0, {REWARD_METRIC_KEY: 1.0}, _StubAlgo())


def test_attachment_suffixes_must_be_stable(tmp_path: Path) -> None:
    calls = 0

    def _write_changing_suffix(checkpoint_path: str) -> dict[str, str]:
        nonlocal calls
        suffix = "_meta.pkl" if calls == 0 else "_state.pkl"
        calls += 1
        path = checkpoint_attachment_path(checkpoint_path, suffix)
        Path(path).write_bytes(b"metadata")
        return {suffix: path}

    manager = CheckpointManager(
        str(tmp_path),
        "exp",
        save_interval=1,
        keep_last=0,
        checkpoint_attachment_writer=_write_changing_suffix,
    )
    manager.step(0, {REWARD_METRIC_KEY: 1.0}, _StubAlgo())

    with pytest.raises(ValueError, match="inconsistent suffixes"):
        manager.step(1, {REWARD_METRIC_KEY: 2.0}, _StubAlgo())
