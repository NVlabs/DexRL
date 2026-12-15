"""Logical residency owns fragment recycling; attachment never joins incarnations."""

import numpy as np
import pytest
import torch

from dex_rl.buffers.logical_windows import LogicalStorage, LogicalWindowIndex
from dex_rl.buffers.retention import RecycleOldest
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.buffers.slot_table import COLUMNS, ReplayRules, SlotTable
from dex_rl.core.buffer import NotEnoughUnits

pytestmark = pytest.mark.replay_buffer


def make_index(capacity: int = 32, block: int = 2) -> LogicalWindowIndex:
    table = SlotTable(
        capacity,
        1,
        ReplayRules.from_config({"retention": "RecycleOldest"}),
        round_slots=block,
        learner_read="copy_out",
    )
    return table.index_logical(LogicalStorage.allocate(capacity, block))


def attach(index: LogicalWindowIndex) -> LogicalWindowIndex:
    source = index.table
    table = SlotTable.over(
        {name: vars(source)[name] for name in COLUMNS}, source.counters,
        source.horizon, source.replay_rules, round_slots=source.round_slots,
        learner_read=source.learner_read,
    )
    return table.index_logical(index.storage)


def claim(index: LogicalWindowIndex, worker: int, *, num_slots: int | None = None) -> torch.Tensor:
    count = index.fragment_slots if num_slots is None else num_slots
    slots, _ = index.table.claim_block(count, 0, worker_id=worker)
    return torch.from_numpy(slots)


def publish(index: LogicalWindowIndex, worker: int, rounds: int) -> list[int]:
    result = []
    for _ in range(rounds):
        slots = claim(index, worker)
        index.table.complete(slots.numpy())
        result.append(int(slots[0]))
    return result


def test_metadata_scales_with_fragments_not_environments() -> None:
    storage = LogicalStorage.allocate(8_388_608, 4096)
    assert storage.records.shape[0] == 2048
    assert storage.words.numel() * storage.words.element_size() < 256 * 1024


@pytest.mark.parametrize("block", [0, -1, 3, True, 1.5, None])
def test_invalid_block_geometry_fails_before_allocation(block) -> None:
    with pytest.raises(ValueError, match="fragment_slots"):
        LogicalStorage.allocate(8, block)


def test_physical_allocator_cannot_choose_a_logical_victim(monkeypatch: pytest.MonkeyPatch) -> None:
    index = make_index(capacity=8)

    def refuse(*args, **kwargs):
        raise AssertionError("physical retention was consulted for logical residency")

    monkeypatch.setattr(index.table, "claimable_block", refuse)
    assert publish(index, 7, 6) == [0, 2, 4, 6, 0, 2]


def test_reader_reconstructs_existing_rings_but_restarted_writer_starts_new_stream() -> None:
    writer = make_index()
    publish(writer, 7, 4)
    reader = attach(writer)
    assert reader.ready(4)
    restarted = attach(writer)
    publish(restarted, 7, 3)
    plan = reader.draw(512, 4, 1, UniformWindows(), np.random.default_rng(5))
    assert plan is not None
    # The new worker's three fragments cannot borrow the old incarnation's tail.
    assert set(plan.anchor_slots.tolist()) == {0, 1}
    reader.account(plan)
    reader.release(plan)
    publish(restarted, 7, 1)
    plan = reader.draw(512, 4, 1, UniformWindows(), np.random.default_rng(6))
    assert set(plan.anchor_slots.tolist()) == {0, 1, 8, 9}
    reader.release(plan)


def test_lease_blocks_recycling_and_missing_fragment_breaks_a_window() -> None:
    index = make_index(capacity=8)
    publish(index, 7, 4)
    plan = index.draw(32, 4, 1, None, np.random.default_rng(8))
    assert plan is not None
    with pytest.raises(NotEnoughUnits):
        claim(index, 7)
    index.release(plan)
    middle = torch.tensor([2, 3])
    index.table.free(middle.numpy())
    assert not index.ready(3)


def test_uneven_leases_do_not_hide_other_environments() -> None:
    index = make_index(capacity=8)
    publish(index, 7, 4)
    slots = torch.tensor([0, 2, 4, 6])
    index.table.acquire(slots.numpy())
    plan = index.draw(64, 4, 1, None, np.random.default_rng(9))
    assert plan is not None
    assert set(plan.anchor_slots.tolist()) == {1}
    index.release(plan)
    index.table.release(slots.numpy())


def test_a_custom_physical_retention_is_not_silently_ignored() -> None:
    class CustomRetention(RecycleOldest):
        def victim(self, table, k, learner_read):
            return None

    table = SlotTable(8, 1, ReplayRules(retention=CustomRetention()), round_slots=2)
    with pytest.raises(ValueError, match="claimable_fragment"):
        table.index_logical(LogicalStorage.allocate(8, 2))


def test_workers_with_one_two_and_four_blocks_keep_their_environment_identity() -> None:
    index = make_index(capacity=128)
    payload = torch.full((128, 3), -1, dtype=torch.int64)
    for step in range(16):
        for worker, blocks in ((10, 1), (20, 2), (30, 4)):
            slots = claim(index, worker, num_slots=blocks * 2)
            payload[slots, 0] = worker
            payload[slots, 1] = torch.arange(blocks * 2)
            payload[slots, 2] = step
            index.table.complete(slots.numpy())
        plan = index.draw(1024, 4, 1, None, np.random.default_rng(step))
        if step < 3:
            assert plan is None
            continue
        assert plan is not None
        windows = payload[torch.from_numpy(plan.columns)]
        assert torch.all(windows[:, :, 0] == windows[:, :1, 0])
        assert torch.all(windows[:, :, 1] == windows[:, :1, 1])
        assert torch.all(windows[:, :, 2].diff(dim=1) == 1)
        assert set(windows[:, 0, 0].tolist()) == {10, 20, 30}
        index.account(plan)
        index.release(plan)


def test_changing_a_workers_environment_batch_starts_a_new_stream() -> None:
    index = make_index(capacity=32)
    publish(index, 7, 2)
    for _ in range(2):
        slots = claim(index, 7, num_slots=4)
        index.table.complete(slots.numpy())
    assert not index.ready(3)


def test_attachment_recovers_worker_incarnation_and_all_environment_offsets() -> None:
    writer = make_index(capacity=32)
    fragments = []
    for _ in range(2):
        slots = claim(writer, 7, num_slots=8)
        writer.table.complete(slots.numpy())
        fragments.append(slots)
    reader = attach(writer)
    incarnations, environments = reader.stream_identity(torch.stack(fragments))
    assert incarnations.unique().numel() == 1
    torch.testing.assert_close(environments, torch.arange(8).expand(2, 8))
    restarted = attach(writer)
    new_slots = claim(restarted, 7, num_slots=8)
    new_incarnations, _ = reader.stream_identity(new_slots)
    assert torch.all(new_incarnations != incarnations[0, 0])


def test_uniform_sampling_weights_different_worker_sizes_by_environment_count() -> None:
    index = make_index(capacity=128)
    owners = torch.zeros(128, dtype=torch.int64)
    for _ in range(4):
        for worker, blocks in ((0, 1), (1, 2), (2, 4)):
            slots = claim(index, worker, num_slots=blocks * 2)
            owners[slots] = worker
            index.table.complete(slots.numpy())
    plan = index.draw(14000, 4, 1, None, np.random.default_rng(10))
    counts = torch.bincount(owners[torch.from_numpy(plan.anchor_slots)])
    torch.testing.assert_close(
        counts.float(), torch.tensor([2000.0, 4000.0, 8000.0]), rtol=0.06, atol=0
    )
    index.release(plan)
