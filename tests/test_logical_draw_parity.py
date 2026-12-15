"""The trimmed logical draw path is bit-identical to the pre-trim implementation.

Two SlotTables run the same randomized script (claims of 1/2/4 blocks from
several writers, out-of-order completion, ring wrap, frees, overlapping draws
and releases); the old index is the frozen copy ``tests/_frozen/logical_windows_pretrim.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dex_rl.buffers.logical_windows import LogicalStorage, LogicalWindowIndex
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.buffers.slot_table import COLUMNS, ReplayRules, SlotTable, Status
from dex_rl.core.buffer import NotEnoughUnits
from tests._frozen import logical_windows_pretrim as frozen

pytestmark = pytest.mark.replay_buffer

FRAGMENT_SLOTS = 4


class Side:
    """One table + logical index, either implementation."""

    def __init__(self, index_cls, n_slots: int, horizon: int, learner_read: str, min_complete: int):
        self.table = SlotTable(
            n_slots, horizon, ReplayRules.from_config({"retention": "RecycleOldest"}),
            round_slots=FRAGMENT_SLOTS, learner_read=learner_read,
        )
        self.storage = LogicalStorage.allocate(n_slots, FRAGMENT_SLOTS)
        self.index = index_cls(self.table, storage=self.storage, min_complete_slots=min_complete)
        self.table.logical = self.index
        self.pending: dict[int, tuple[np.ndarray, int]] = {}
        self.plans: list = []


def make_pair(n_slots=64, horizon=1, learner_read="zero_copy", min_complete=8) -> tuple[Side, Side]:
    old = Side(frozen.LogicalWindowIndex, n_slots, horizon, learner_read, min_complete)
    new = Side(LogicalWindowIndex, n_slots, horizon, learner_read, min_complete)
    return old, new


def assert_same_state(old: Side, new: Side) -> None:
    for name in COLUMNS:
        np.testing.assert_array_equal(getattr(old.table, name), getattr(new.table, name), err_msg=name)
    torch.testing.assert_close(old.storage.words, new.storage.words)
    for name in ("next_claim_seq", "inserted", "trained", "discarded_unread", "cursor"):
        assert getattr(old.table.counters, name) == getattr(new.table.counters, name), name
    for key, pool in new.index._caches.items():
        other = old.index._caches[key]
        torch.testing.assert_close(pool.counts, other.counts)
        assert (pool.total, pool.maximum, pool.size) == (other.total, other.maximum, other.size)


def assert_same_plan(old_plan, new_plan, n_slots: int) -> None:
    assert (old_plan is None) == (new_plan is None)
    if old_plan is None:
        return
    for name in ("anchor_slots", "starts", "leased_slots", "versions"):
        np.testing.assert_array_equal(getattr(old_plan, name), getattr(new_plan, name), err_msg=name)
    assert (old_plan.span, old_plan.horizon) == (new_plan.span, new_plan.horizon)
    # One row per anchor now; the fence marks exactly this anchor's unused entries,
    # while the old row shared the deepest duplicate's. Every gathered address is the same.
    same = new_plan.address_columns == old_plan.address_columns[old_plan.anchor_indices]
    unique, table = new_plan.unique_tables
    np.testing.assert_array_equal(unique, old_plan.address_slots)
    assert np.all((table == old_plan.address_columns) | (table == n_slots))
    assert np.all(same | (new_plan.address_columns == n_slots))
    np.testing.assert_array_equal(old_plan.columns, new_plan.columns)
    np.testing.assert_array_equal(old_plan.rows, new_plan.rows)


def assert_lease_invariants(side: Side) -> None:
    expected = np.zeros(side.table.n_slots, dtype=np.int32)
    for plan in side.plans:
        assert np.unique(plan.leased_slots).size == plan.leased_slots.size
        expected[plan.leased_slots] += 1
    np.testing.assert_array_equal(side.table.lease, expected)
    assert int(side.storage.control[2]) == int(expected.sum())
    per_block = expected.reshape(-1, FRAGMENT_SLOTS).sum(1)
    np.testing.assert_array_equal(side.storage.records[:, frozen._Field.LEASES].numpy(), per_block)
    for plan in side.plans:
        assert (side.table.status[plan.leased_slots] == Status.COMPLETE).all()


def _both(old: Side, new: Side, fn):
    outcomes = []
    for side in (old, new):
        try:
            outcomes.append(("ok", fn(side)))
        except NotEnoughUnits:
            outcomes.append(("none", None))
    assert outcomes[0][0] == outcomes[1][0]
    return outcomes[0][0] == "ok"


def run_script(old: Side, new: Side, rng: np.random.Generator, steps: int, *, span: int,
               stride: int, count: int) -> int:
    n_slots = old.table.n_slots
    draws = 0
    for step in range(steps):
        op = rng.choice(["claim", "complete", "draw", "release", "free", "reset"],
                        p=[0.3, 0.32, 0.2, 0.12, 0.05, 0.01])
        if op == "claim":
            # A worker keeps its block count so its stream can grow chains.
            worker = int(rng.integers(3))
            blocks = (1, 2, 4)[worker]
            _both(old, new, lambda s: s.pending.setdefault(
                len(s.pending), (s.table.claim_block(blocks * FRAGMENT_SLOTS, step, worker_id=worker)[0], worker)))
        elif op == "complete" and old.pending:
            key = list(old.pending)[int(rng.integers(len(old.pending)))]
            version = None if rng.random() < 0.5 else step
            for side in (old, new):
                slots, _ = side.pending.pop(key)
                side.table.complete(slots, version)
        elif op == "draw" and len(old.plans) < 3:
            seed = int(rng.integers(2**31))
            strategy = UniformWindows() if rng.random() < 0.5 else None
            plans = [side.index.draw(count, span, stride, strategy, np.random.default_rng(seed))
                     for side in (old, new)]
            assert_same_plan(plans[0], plans[1], n_slots)
            if plans[0] is not None:
                draws += 1
                for side, plan in zip((old, new), plans):
                    side.plans.append(plan)
        elif op == "release" and old.plans:
            which = int(rng.integers(len(old.plans)))
            for side in (old, new):
                plan = side.plans.pop(which)
                side.index.account(plan)
                side.index.release(plan)
        elif op == "free":
            table = old.table
            blocks = ((table.status.reshape(-1, FRAGMENT_SLOTS) == Status.COMPLETE).all(1)
                      & (table.lease.reshape(-1, FRAGMENT_SLOTS) == 0).all(1))
            candidates = np.flatnonzero(blocks)
            if candidates.size:
                block = int(candidates[int(rng.integers(candidates.size))])
                slots = np.arange(block * FRAGMENT_SLOTS, (block + 1) * FRAGMENT_SLOTS)
                for side in (old, new):
                    side.table.free(slots)
        elif op == "reset" and not old.plans:
            for side in (old, new):
                side.table.reset()
        assert_same_state(old, new)
        assert_lease_invariants(old)
        assert_lease_invariants(new)
        assert old.index.ready(span, stride) == new.index.ready(span, stride)
    return draws


@pytest.mark.parametrize("horizon, span, stride, learner_read", [
    (1, 4, 1, "zero_copy"), (1, 2, 1, "copy_out"), (4, 9, 1, "zero_copy"), (4, 6, 2, "zero_copy"),
])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_randomized_script_draws_identically(horizon, span, stride, learner_read, seed):
    old, new = make_pair(n_slots=128, horizon=horizon, learner_read=learner_read)
    rng = np.random.default_rng(seed)
    draws = run_script(old, new, rng, 600, span=span, stride=stride, count=int(rng.integers(8, 48)))
    assert draws >= 10, "the script must exercise the draw path"
    for side in (old, new):
        for plan in side.plans:
            side.index.account(plan)
            side.index.release(plan)
        side.plans.clear()
        assert not side.table.lease.any()
    assert_same_state(old, new)


def test_gather_by_anchor_row_matches_the_searched_path():
    from tests.test_logical_windows import fill, make_buffer

    buf = make_buffer(4)
    fill(buf, 0, 8)
    starts, slots = buf.draw_anchors(UniformWindows(), 256, span=9)
    rows = starts[:, None] + torch.arange(9)
    direct = buf.gather(rows, slots, ["obs"])["obs"]
    searched = buf.gather(rows, slots.clone(), ["obs"])["obs"]
    plan = buf._logical_draw
    expected = buf._tensors["obs"][torch.from_numpy(plan.rows), torch.from_numpy(plan.columns)]
    buf.end_draw()
    torch.testing.assert_close(direct, searched)
    torch.testing.assert_close(direct, expected)


def test_release_below_zero_with_duplicates_leaves_the_column_untouched():
    table = SlotTable(8, 1, ReplayRules.from_config({"retention": "RecycleOldest"}), round_slots=2)
    table.acquire(np.array([3, 3, 5], dtype=np.int64))
    with pytest.raises(RuntimeError, match=r"below zero on slot\(s\) \[3\]"):
        table.release(np.array([3, 3, 3], dtype=np.int64))
    np.testing.assert_array_equal(table.lease[[3, 5]], [2, 1])
    table.release(np.array([3, 3, 5], dtype=np.int64))
    assert not table.lease.any()
