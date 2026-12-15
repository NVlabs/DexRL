"""Transition-threshold checkpoint cadence: one ``periodic_due`` predicate shared by
``prepare_step`` and ``step``; cursor adopted only after an atomic save; resume restores it; legacy cadence byte-identical."""

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from dex_rl.utils.checkpoint import CKPT_SCHEDULE_KEY, REWARD_METRIC_KEY, CheckpointManager

I5M = 5_000_000


class _StubAlgo:
    def checkpoint_state(self) -> dict[str, int]:
        return {"weight": 1}


class _T:
    """A persisted-T stand-in: T after round u for a fixed shape C."""

    def __init__(self, c: int):
        self.c, self.u = c, 0

    def set_round(self, u: int):
        self.u = u

    def __call__(self) -> int:
        return self.u * self.c


def _mgr(tmp_path: Path, **kw) -> CheckpointManager:
    return CheckpointManager(str(tmp_path), "exp", save_best=False, logger=MagicMock(), **kw)


def test_legacy_modulo_cadence_unchanged(tmp_path: Path) -> None:
    m = _mgr(tmp_path, save_interval=3)
    assert [m.prepare_step(u, {}) for u in range(6)] == [False, False, True, False, False, True]
    assert (
        m.step(2, {REWARD_METRIC_KEY: 0.0}, _StubAlgo()) is not None
        and m.step(3, {REWARD_METRIC_KEY: 0.0}, _StubAlgo()) is None
    )
    assert (
        CheckpointManager.load_train_loop_state(str(next(tmp_path.glob("last_exp_*.pth")))) == {}
    )  # no schedule key in legacy mode


def test_threshold_save_fires_in_prepare_step_and_step_off_the_legacy_interval(
    tmp_path: Path,
) -> None:
    """C = 8192, legacy save_interval 100000: at update 610 (round 611) legacy prepare_step is False, so a step-only change
    would lose the save; with the shared predicate both fire because T = 611*8192 = 5,005,312 crosses 5M."""
    t = _T(8192)
    m = _mgr(tmp_path, save_interval=100_000, save_interval_transitions=I5M, transitions_provider=t)
    t.set_round(610)
    assert m.prepare_step(609, {}) is False and m.periodic_due(609) is False
    t.set_round(611)
    assert m.prepare_step(610, {}) is True and m.periodic_due(610) is True
    path = m.step(610, {REWARD_METRIC_KEY: 0.0}, _StubAlgo())
    assert path is not None
    assert CheckpointManager.load_train_loop_state(path)[CKPT_SCHEDULE_KEY] == {
        "interval": I5M,
        "last_completed_k": 1,
        "T": 611 * 8192,
    }
    t.set_round(612)
    assert m.periodic_due(611) is False  # k=1 completed; next at round 1221 (k=2)
    t.set_round(1221)
    assert m.periodic_due(1220) is True
    # legacy modulo must NOT fire in threshold mode
    t.set_round(100_000)
    assert m.periodic_due(99_999) is True  # due because many k crossed, not because of the modulo
    assert m.step(99_999, {REWARD_METRIC_KEY: 0.0}, _StubAlgo()) is not None


def test_cursor_adopted_only_after_atomic_save(tmp_path: Path, monkeypatch) -> None:
    t = _T(2048)
    m = _mgr(tmp_path, save_interval=10**9, save_interval_transitions=I5M, transitions_provider=t)
    t.set_round(2442)  # first crossing of 5M at C = 2048
    assert m.periodic_due(2441) is True

    def boom(state, fh):
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", boom)
    with pytest.raises(OSError):
        m.step(2441, {REWARD_METRIC_KEY: 0.0}, _StubAlgo())
    monkeypatch.undo()
    assert m.periodic_due(2441) is True  # failed commit left the prior cursor authoritative
    assert not list(tmp_path.glob("last_exp_*.pth")) and not list(
        tmp_path.glob("*.tmp-*")
    )  # no partial file at the final path
    path = m.step(2441, {REWARD_METRIC_KEY: 0.0}, _StubAlgo())
    assert path and os.path.exists(path)
    assert m.periodic_due(2441) is False


def test_resume_restores_cursor_and_refuses_bad_state(tmp_path: Path) -> None:
    t = _T(2048)
    m = _mgr(tmp_path, save_interval=10**9, save_interval_transitions=I5M, transitions_provider=t)
    t.set_round(2442)
    path = m.step(2441, {REWARD_METRIC_KEY: 0.0}, _StubAlgo())
    loop = CheckpointManager.load_train_loop_state(path)
    m2 = _mgr(
        tmp_path / "resumed",
        save_interval=10**9,
        save_interval_transitions=I5M,
        transitions_provider=t,
    )
    m2.restore_schedule_state(loop)
    t.set_round(2442)
    assert m2.periodic_due(2441) is False  # k=1 completed per the checkpoint
    t.set_round(4883)
    assert m2.periodic_due(4882) is True  # k=2
    # an opt-in run cannot resume from a checkpoint without its cursor once T > 0 (refused); at T = 0 it is a fresh run
    t.set_round(2442)
    m3 = _mgr(
        tmp_path / "legacy",
        save_interval=10**9,
        save_interval_transitions=I5M,
        transitions_provider=t,
    )
    with pytest.raises(ValueError, match="carries no checkpoint schedule state"):
        m3.restore_schedule_state({})
    t.set_round(0)
    m3.restore_schedule_state({})
    t.set_round(2442)
    assert m3.periodic_due(2441) is True
    # opt-in removed on resume: the saved schedule is ignored (reported to the caller), the update cadence applies
    off = _mgr(tmp_path / "off", save_interval=10**9)
    assert off.restore_schedule_state(loop) is True
    assert off.committed_cursor == 0 and off.schedule_digest()["interval"] is None
    assert _mgr(tmp_path / "off-legacy", save_interval=10**9).restore_schedule_state({}) is False
    for bad in (
        {CKPT_SCHEDULE_KEY: {"interval": I5M, "last_completed_k": 1.0, "T": 1}},
        {CKPT_SCHEDULE_KEY: {"interval": I5M, "last_completed_k": True, "T": 1}},
        {CKPT_SCHEDULE_KEY: {"interval": 4_000_000, "last_completed_k": 1, "T": 1}},
    ):
        with pytest.raises(ValueError):
            _mgr(
                tmp_path / "bad",
                save_interval=10**9,
                save_interval_transitions=I5M,
                transitions_provider=t,
            ).restore_schedule_state(bad)
    # saved T must equal the restored algorithm T; cursor above floor(T/I) refused
    t.set_round(100)
    m4 = _mgr(
        tmp_path / "mm", save_interval=10**9, save_interval_transitions=I5M, transitions_provider=t
    )
    with pytest.raises(ValueError, match="counters disagree"):
        m4.restore_schedule_state(
            {CKPT_SCHEDULE_KEY: {"interval": I5M, "last_completed_k": 3, "T": 3 * I5M}}
        )
    with pytest.raises(ValueError, match="counters disagree"):
        m4.restore_schedule_state(
            {CKPT_SCHEDULE_KEY: {"interval": I5M, "last_completed_k": 1, "T": 0}}
        )
    t.set_round(2442)
    with pytest.raises(ValueError, match="exceeds floor"):
        m4.restore_schedule_state(
            {CKPT_SCHEDULE_KEY: {"interval": I5M, "last_completed_k": 3, "T": 2442 * 2048}}
        )


def test_every_save_path_carries_the_schedule_and_adoption_is_at_the_rename(tmp_path: Path) -> None:
    """A periodic k=1 file carries the prospective cursor; a later save_final
    (off-threshold) and a best save carry the COMMITTED cursor instead of nothing."""
    t = _T(2048)
    m = _mgr(tmp_path, save_interval=10**9, save_interval_transitions=I5M, transitions_provider=t)
    t.set_round(2442)
    periodic = m.step(2441, {REWARD_METRIC_KEY: 0.0}, _StubAlgo())
    assert CheckpointManager.load_train_loop_state(periodic)[CKPT_SCHEDULE_KEY] == {
        "interval": I5M,
        "last_completed_k": 1,
        "T": 2442 * 2048,
    }
    t.set_round(2443)
    final = m.save_final(2443, _StubAlgo(), train_loop_state={})
    assert CheckpointManager.load_train_loop_state(final)[CKPT_SCHEDULE_KEY] == {
        "interval": I5M,
        "last_completed_k": 1,
        "T": 2443 * 2048,
    }
    best = m._save(2444, 0.0, _StubAlgo(), None)  # the best path calls _save without loop state
    assert CheckpointManager.load_train_loop_state(best)[CKPT_SCHEDULE_KEY]["last_completed_k"] == 1
    # the committed cursor is adopted at the rename of a periodic save, not before
    m2 = _mgr(
        tmp_path / "adopt",
        save_interval=10**9,
        save_interval_transitions=I5M,
        transitions_provider=t,
    )
    t.set_round(2442)
    assert m2._ckpt_schedule_last_completed_k == 0
    import dex_rl.utils.checkpoint as ck

    seen = {}
    orig = ck._atomic_torch_save

    def spy(state, path):
        seen["before_rename"] = m2._ckpt_schedule_last_completed_k
        orig(state, path)

    ck._atomic_torch_save = spy
    try:
        m2.step(2441, {REWARD_METRIC_KEY: 0.0}, _StubAlgo())
    finally:
        ck._atomic_torch_save = orig
    assert seen["before_rename"] == 0 and m2._ckpt_schedule_last_completed_k == 1


def test_adopting_rank0_cursor_makes_rank_predicates_agree(tmp_path: Path) -> None:
    """prepare_step on every rank, step only on rank 0 -> after the first save the
    predicates were [False, True]; after adopt_committed_cursor every rank holds rank 0's committed cursor."""
    t = _T(2048)
    d = tmp_path
    r0 = _mgr(d / "r0", save_interval=10**9, save_interval_transitions=I5M, transitions_provider=t)
    r1 = _mgr(d / "r1", save_interval=10**9, save_interval_transitions=I5M, transitions_provider=t)
    t.set_round(2442)
    assert r0.prepare_step(2441, {REWARD_METRIC_KEY: 0.0}) and r1.prepare_step(
        2441, {REWARD_METRIC_KEY: 0.0}
    )
    r0.step(2441, {REWARD_METRIC_KEY: 0.0}, _StubAlgo())  # only rank 0 saves and adopts
    t.set_round(2443)
    assert [r0.periodic_due(2442), r1.periodic_due(2442)] == [False, True]  # the divergence
    r1.adopt_committed_cursor(r0.committed_cursor)  # rank 1 receives rank 0's value
    assert [r0.periodic_due(2442), r1.periodic_due(2442)] == [
        False,
        False,
    ] and r0.schedule_digest() == r1.schedule_digest()


def test_constructor_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _mgr(tmp_path, save_interval=5, save_interval_transitions=I5M)  # provider required
    for bad in (0, -1, True, 1.5):
        with pytest.raises((ValueError, TypeError)):
            _mgr(
                tmp_path,
                save_interval=5,
                save_interval_transitions=bad,
                transitions_provider=lambda: 0,
            )
    m = _mgr(
        tmp_path, save_interval=5, save_interval_transitions=I5M, transitions_provider=lambda: -1
    )
    with pytest.raises(ValueError):
        m.periodic_due(0)


def test_save_final_reuses_same_round_periodic_in_threshold_mode(tmp_path: Path) -> None:
    t = _T(512)
    m = _mgr(tmp_path, save_interval=10**9, save_interval_transitions=I5M, transitions_provider=t)
    t.set_round(9766)
    path = m.step(9765, {REWARD_METRIC_KEY: 0.0}, _StubAlgo())
    assert (
        m.save_final(9766, _StubAlgo()) == path
    )  # no duplicate file for a shared final/threshold round


def test_adopt_committed_cursor_refuses_a_malformed_value(tmp_path: Path) -> None:
    m = _mgr(tmp_path, save_interval=10**9, save_interval_transitions=I5M, transitions_provider=_T(2048))
    for bad in (-1, 1.0, True, None):
        with pytest.raises(ValueError, match="non-negative int"):
            m.adopt_committed_cursor(bad)
    assert m.committed_cursor == 0
