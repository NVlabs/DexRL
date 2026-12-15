"""Both hosts use table operations that keep derived replay metadata coherent."""

import numpy as np
import pytest
import torch

from dex_rl.buffers.logical_windows import LogicalStorage
from dex_rl.buffers.sampling import LeastTrainedFirst, UniformWindows
from dex_rl.buffers.slot_table import COLUMNS, ReplayRules, SlotTable, Status

pytestmark = pytest.mark.replay_buffer


def _table() -> SlotTable:
    return SlotTable(
        32, 1, ReplayRules.from_config({"retention": "RecycleOldest"}),
        round_slots=2, learner_read="copy_out",
    )


def test_table_mutations_keep_logical_residency_and_read_counts_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _table()
    logical = table.index_logical(LogicalStorage.allocate(32, 2))
    first, first_seq = table.claim_block(2, 3, worker_id=7)
    assert first_seq == 0
    table.complete(first, policy_version=4)
    second, _ = table.claim_block(2, 4, worker_id=7)
    table.complete(second)
    assert logical.ready(2)
    journal = int(logical.changes[0])

    def no_status_scan(*args, **kwargs) -> None:
        raise AssertionError("lease/account updates must not rescan fragment status")

    with monkeypatch.context() as patch:
        patch.setattr(logical, "record_status", no_status_scan)
        repeated = np.array([0, 0, 3, 0], dtype=np.int64)
        table.acquire(repeated)
        assert int(logical.storage.control[2]) == 4
        table.release(repeated)
        assert int(logical.storage.control[2]) == 0
        patch.setattr(torch, "bincount", no_status_scan)
        table.account_draw(repeated, 2)
        assert table.counters.trained == 8
    assert int(logical.changes[0]) == journal
    plan = logical.draw(32, 2, 1, UniformWindows(), np.random.default_rng(0))
    assert plan is not None
    logical.account(plan)
    logical.release(plan)
    assert int(logical.storage.control[2]) == 0
    assert table.counters.trained == 72
    table.free(second)
    assert not logical.ready(2)


@pytest.mark.parametrize("slots", [[-2, -1], [32, 33], [0, 2], [1, 2]])
def test_invalid_logical_claim_does_not_mutate_residency(slots: list[int]) -> None:
    table = _table()
    logical = table.index_logical(LogicalStorage.allocate(32, 2))
    journal = int(logical.changes[0])
    with pytest.raises(ValueError, match="whole aligned rollout blocks"):
        table.claim(np.asarray(slots, dtype=np.int64), 0)
    assert (table.status == Status.EMPTY).all()
    assert table.counters.next_claim_seq == 0
    assert int(logical.changes[0]) == journal


@pytest.mark.parametrize("blocks", [1, 2, 4])
def test_new_table_attachment_starts_a_new_writer_incarnation(blocks: int) -> None:
    table = _table()
    logical = table.index_logical(LogicalStorage.allocate(32, 2))
    old, _ = table.claim_block(2 * blocks, 0, worker_id=7)
    table.complete(old)
    attached = SlotTable.over(
        {name: vars(table)[name] for name in COLUMNS}, table.counters,
        table.horizon, table.replay_rules, round_slots=table.round_slots,
        learner_read=table.learner_read,
    )
    attached.index_logical(logical.storage)
    new, _ = attached.claim_block(2 * blocks, 0, worker_id=7)
    before, old_env = logical.stream_identity(torch.from_numpy(old))
    after, new_env = logical.stream_identity(torch.from_numpy(new))
    assert torch.all(before != after)
    torch.testing.assert_close(old_env, new_env)


def test_shared_selection_matches_strategy_scope_and_does_not_lease() -> None:
    table = _table()
    for step in range(8):
        slots, _ = table.claim_block(2, step)
        table.complete(slots)
    within = slice(4, 16)
    expected = UniformWindows().select(table.view(within), 128, np.random.default_rng(9)) + 4
    actual = table.select_windows(128, 1, UniformWindows(), np.random.default_rng(9), within=within)
    assert actual.tolist() == expected.tolist()
    chosen = LeastTrainedFirst().select(table.block_view(2, within), 3, np.random.default_rng(2))
    expected = (chosen[:, None] * 2 + np.arange(2)[None, :] + 4).flatten()
    actual = table.select_blocks(6, 2, LeastTrainedFirst(), np.random.default_rng(2), within=within)
    assert actual.tolist() == expected.tolist()
    assert not table.lease.any()
    assert table.counters.trained == 0


def test_reset_retires_complete_data_but_preserves_in_flight_claims() -> None:
    table = _table()
    logical = table.index_logical(LogicalStorage.allocate(32, 2))
    complete, _ = table.claim_block(2, 0, worker_id=7)
    table.complete(complete)
    filling, sequence = table.claim_block(2, 0, worker_id=7)
    table.acquire(complete)
    with pytest.raises(RuntimeError, match="leased"):
        table.reset()
    table.release(complete)
    retired = table.reset()
    assert not np.isin(filling, retired).any()
    assert (table.status[filling] == Status.FILLING).all()
    assert (table.claim_seq[filling] == sequence).all()
    assert not logical.ready(1)
    table.abandon(filling)
    assert (table.status == Status.EMPTY).all()
