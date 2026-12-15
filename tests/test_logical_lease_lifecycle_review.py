"""Lease lifecycle of logical draws across two index mirrors over one shared table.

dex-scale runs the same ``SlotTable`` / ``LogicalWindowIndex`` code from several
processes over shared columns; each process keeps its own ring mirror and syncs
from the shared journal under the allocator lock. This test builds two mirrors
over one set of columns, one ``Counters`` and one ``LogicalStorage``: a writer
that claims (1/2/4 blocks), completes, abandons and clears, and a learner that
keeps up to three draws outstanding (dex-scale releases only after CUDA
completes). After every operation the drawn addresses of every outstanding
plan must still be COMPLETE with their claim sequence unchanged (nothing was
recycled under a gather), the lease column must equal the sum of the
outstanding plans' leases, and the block/total lease mirrors must agree.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dex_rl.buffers.logical_windows import LogicalStorage, _Field
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.buffers.slot_table import COLUMNS, Counters, ReplayRules, SlotTable, Status
from dex_rl.core.buffer import NotEnoughUnits

pytestmark = pytest.mark.replay_buffer


def _shared_pair(n_slots: int, fragment_slots: int, horizon: int, learner_read: str):
    columns = {name: np.full(n_slots, fill, dtype=dtype) for name, (dtype, fill) in COLUMNS.items()}
    counters = Counters()
    storage = LogicalStorage.allocate(n_slots, fragment_slots)
    tables = []
    for _ in range(2):
        table = SlotTable.over(
            columns, counters, horizon, ReplayRules.from_config({"retention": "RecycleOldest"}),
            round_slots=fragment_slots, learner_read=learner_read,
        )
        table.index_logical(storage, min_complete_slots=2 * fragment_slots)
        tables.append(table)
    return tables[0], tables[1], storage, columns


def _check_invariants(table: SlotTable, storage: LogicalStorage, plans: list, fragment_slots: int) -> None:
    expected = np.zeros(table.n_slots, dtype=np.int32)
    for plan, claim_at_draw in plans:
        assert np.unique(plan.leased_slots).size == plan.leased_slots.size
        expected[plan.leased_slots] += 1
        # Every address a gather may read is leased, COMPLETE and the same unit it was.
        gathered = np.unique(plan.columns)
        np.testing.assert_array_equal(gathered, plan.leased_slots)
        assert (table.status[gathered] == Status.COMPLETE).all()
        np.testing.assert_array_equal(table.claim_seq[gathered], claim_at_draw)
        assert (plan.address_columns[plan.address_columns != table.n_slots] >= 0).all()
    np.testing.assert_array_equal(table.lease, expected)
    assert int(storage.control[2]) == int(expected.sum())
    per_block = expected.reshape(-1, fragment_slots).sum(1)
    np.testing.assert_array_equal(storage.records[:, _Field.LEASES].numpy(), per_block)
    # A leased block is never FILLING (a claim over a lease would be a torn read).
    leased_blocks = np.flatnonzero(per_block)
    assert (storage.records[leased_blocks, _Field.STATE].numpy() == Status.COMPLETE).all()


@pytest.mark.parametrize("fragment_slots", [4, 6])
@pytest.mark.parametrize("horizon, span, stride, learner_read", [
    (1, 4, 1, "zero_copy"), (1, 3, 1, "copy_out"), (4, 9, 1, "zero_copy"), (4, 6, 2, "zero_copy"),
    (4, 5, 3, "copy_out"),
])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_two_mirrors_never_recycle_under_an_outstanding_lease(fragment_slots, horizon, span, stride,
                                                              learner_read, seed):
    n_slots = 24 * fragment_slots
    writer, learner, storage, _ = _shared_pair(n_slots, fragment_slots, horizon, learner_read)
    rng = np.random.default_rng(seed)
    pending: dict[int, np.ndarray] = {}
    plans: list = []
    draws = claims_refused = 0
    for step in range(700):
        op = rng.choice(["claim", "complete", "abandon", "draw", "release", "reset"],
                        p=[0.34, 0.31, 0.03, 0.18, 0.13, 0.01])
        if op == "claim":
            worker = int(rng.integers(3))
            blocks = (1, 2, 4)[worker]
            try:
                slots, _ = writer.claim_block(blocks * fragment_slots, step, worker_id=worker)
            except NotEnoughUnits:
                claims_refused += 1
            else:
                pending[len(pending) + step * 10] = slots
        elif op == "complete" and pending:
            key = list(pending)[int(rng.integers(len(pending)))]
            writer.complete(pending.pop(key), step)
        elif op == "abandon" and pending:
            key = list(pending)[int(rng.integers(len(pending)))]
            writer.abandon(pending.pop(key))
        elif op == "draw" and len(plans) < 3:
            strategy = UniformWindows() if rng.random() < 0.5 else None
            plan = learner.logical.draw(int(rng.integers(4, 40)), span, stride, strategy, rng)
            if plan is not None:
                draws += 1
                plans.append((plan, learner.claim_seq[np.unique(plan.columns)].copy()))
        elif op == "release" and plans:
            plan, _ = plans.pop(int(rng.integers(len(plans))))
            learner.logical.account(plan)
            learner.logical.release(plan)
        elif op == "reset":
            if plans:
                with pytest.raises(RuntimeError, match="still leased"):
                    writer.reset()
            else:
                # In-flight FILLING claims survive a clear and complete later.
                writer.reset()
        _check_invariants(learner, storage, plans, fragment_slots)
    assert draws >= 10 and claims_refused >= 1, (draws, claims_refused)
    for plan, _ in plans:
        learner.logical.account(plan)
        learner.logical.release(plan)
    assert not learner.lease.any()
    assert int(storage.control[2]) == 0
    assert not storage.records[:, _Field.LEASES].any()


def test_failed_release_leaves_block_and_total_mirrors_untouched():
    writer, learner, storage, _ = _shared_pair(32, 4, 1, "zero_copy")
    for step in range(8):
        slots, _ = writer.claim_block(4, step)
        writer.complete(slots)
    plan = learner.logical.draw(16, 3, 1, None, np.random.default_rng(0))
    assert plan is not None
    before = (learner.lease.copy(), storage.records[:, _Field.LEASES].clone(), int(storage.control[2]))
    with pytest.raises(RuntimeError, match="below zero"):
        learner.release(np.concatenate([plan.leased_slots, plan.leased_slots[:1]]))
    np.testing.assert_array_equal(learner.lease, before[0])
    torch.testing.assert_close(storage.records[:, _Field.LEASES], before[1])
    assert int(storage.control[2]) == before[2]
    learner.logical.release(plan)
    assert not learner.lease.any() and int(storage.control[2]) == 0


def test_lease_and_draw_accounting_accept_int32_slot_ids():
    writer, learner, storage, _ = _shared_pair(32, 4, 1, "zero_copy")
    for step in range(8):
        slots, _ = writer.claim_block(4, step)
        writer.complete(slots)
    trained_before = storage.records[:, _Field.TRAINED].clone()
    slots = np.array([5, 5, 9], dtype=np.int32)
    learner.acquire(slots)
    np.testing.assert_array_equal(learner.lease[[5, 9]], [2, 1])
    np.testing.assert_array_equal(
        storage.records[:, _Field.LEASES].numpy(), [0, 2, 1, 0, 0, 0, 0, 0])
    assert int(storage.control[2]) == 3
    learner.account_draw(slots, 1)
    np.testing.assert_array_equal(
        (storage.records[:, _Field.TRAINED] - trained_before).numpy(), [0, 2, 1, 0, 0, 0, 0, 0])
    learner.release(slots)
    assert not learner.lease.any() and int(storage.control[2]) == 0
    assert not storage.records[:, _Field.LEASES].any()
