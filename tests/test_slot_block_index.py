"""Block summaries must preserve per-slot residency, leases and seeded draws."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest
import torch
from numpy.random import default_rng

from dex_rl.buffers import RecycleOldest, ReplayRules, SlotBuffer
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.buffers.slot_table import COLUMNS, SlotTable, Status
from dex_rl.buffers.slot_view import SlotView
from dex_rl.core.buffer import NotEnoughUnits
from dex_rl.core.types import TensorSpec

if TYPE_CHECKING:
    from numpy import int64
    from numpy.random import Generator
    from numpy.typing import NDArray

pytestmark = pytest.mark.replay_buffer


def test_default_uniform_draw_does_not_build_a_capacity_sized_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer = SlotBuffer(
        4, 4, capacity_slots=4096, replay_rules=ReplayRules(retention=RecycleOldest())
    )
    buffer.create_from_specs([TensorSpec("obs", (1,))])
    handle = buffer.begin_rollout(0)
    for _ in range(4):
        buffer.add_timestep(handle, obs=torch.ones(4, 1))
    buffer.end_rollout(handle)

    def no_full_view() -> SlotView:
        raise AssertionError("uniform sampling must not scan the full slot table")

    monkeypatch.setattr(buffer.table, "view", no_full_view)
    rows, slots = buffer.draw_anchors(UniformWindows(), 128, span=4)
    assert not rows.any()
    assert set(slots.tolist()) == {0, 1, 2, 3}
    assert buffer.table.counters.trained == 512


def test_index_matches_uncached_table_after_partial_changes() -> None:
    reference = SlotTable(24, 4, ReplayRules(retention=RecycleOldest()), round_slots=4)
    indexed = SlotTable(24, 4, ReplayRules(retention=RecycleOldest()), round_slots=4)
    indexed.index_blocks(4)

    def check(action: Callable[[SlotTable], object]) -> None:
        for table in (reference, indexed):
            action(table)
        for name in COLUMNS:
            torch.testing.assert_close(
                torch.from_numpy(vars(indexed)[name]), torch.from_numpy(vars(reference)[name])
            )
        assert vars(indexed.counters) == vars(reference.counters)
        for status in Status:
            assert indexed.count(status) == reference.count(status)
            assert indexed.count(status, slice(2, 18)) == reference.count(status, slice(2, 18))
        for block_size in (1, 4, 8):
            assert (
                indexed.complete_blocks(block_size).tolist()
                == reference.complete_blocks(block_size).tolist()
            )
            assert (
                indexed.recyclable_blocks(block_size).tolist()
                == reference.recyclable_blocks(block_size).tolist()
            )
            assert indexed.first_empty_block(block_size) == reference.first_empty_block(block_size)
            assert indexed.oldest_recyclable_block(block_size) == reference.oldest_recyclable_block(
                block_size
            )
        pool = reference.view().drawable()
        if pool.size:
            expected = UniformWindows().select(reference.view(), 1024, default_rng(9))
            actual = indexed.uniform_slots(1024, default_rng(9))
            assert actual.tolist() == expected.tolist()
        else:
            with pytest.raises(NotEnoughUnits):
                indexed.uniform_slots(1, default_rng(9))

    first = torch.arange(8).numpy()
    second = torch.arange(8, 16).numpy()
    fragment = torch.tensor([1, 3, 6]).numpy()
    repeated = torch.tensor([0, 0, 3, 9, 9]).numpy()
    check(lambda table: table.claim(first, 5))
    check(lambda table: table.complete(first))
    check(lambda table: table.claim(second, 6))
    check(lambda table: table.complete(second))
    check(lambda table: table.acquire(repeated))
    check(lambda table: table.release(repeated))
    check(lambda table: table.account_draw(repeated, 4))
    check(lambda table: table.free(fragment))
    check(lambda table: table.claim(fragment, 7))
    check(lambda table: table.abandon(fragment))
    check(lambda table: table.claim(first, 8))
    check(lambda table: table.complete(first))
    check(lambda table: table.free(first))
    check(lambda table: table.free(second))


def test_uniform_subclass_select_override_is_honored() -> None:
    class LastSlot(UniformWindows):
        requirements = UniformWindows.requirements

        def select(self, view: SlotView, count: int, rng: Generator) -> NDArray[int64]:
            return torch.full((count,), int(view.drawable()[-1])).numpy()

    buffer = SlotBuffer(2, 4, capacity_slots=8, replay_rules=ReplayRules(retention=RecycleOldest()))
    buffer.create_from_specs([TensorSpec("obs", (1,))])
    handle = buffer.begin_rollout(0)
    for _ in range(2):
        buffer.add_timestep(handle, obs=torch.ones(4, 1))
    buffer.end_rollout(handle)
    _, slots = buffer.draw_anchors(LastSlot(), 32, span=2)
    assert slots.tolist() == [3] * 32


def test_shared_tables_refuse_a_private_block_index() -> None:
    source = SlotTable(8, 4, ReplayRules(), round_slots=4)
    shared = SlotTable.over(
        {name: vars(source)[name] for name in COLUMNS},
        source.counters,
        4,
        source.replay_rules,
        round_slots=4,
    )
    with pytest.raises(ValueError, match="shared slot table"):
        shared.index_blocks(4)


def test_index_keeps_metadata_on_cpu_with_a_non_cpu_default_device() -> None:
    slots = torch.arange(4, dtype=torch.int32).numpy()
    with torch.device("meta"):
        table = SlotTable(8, 4, ReplayRules(retention=RecycleOldest()), round_slots=4)
        table.index_blocks(4)
        table.claim(slots, 0)
        table.complete(slots)
        table.account_draw(slots, 4)
        table.acquire(slots)
        table.release(slots)
        assert table.count(Status.COMPLETE) == 4
        assert table.uniform_slots(64, default_rng(0)).max() == 3


def test_lease_updates_remain_visible_through_independent_table_bindings() -> None:
    source = SlotTable(8, 4, ReplayRules(), round_slots=4)
    attached = SlotTable.over(
        {name: vars(source)[name] for name in COLUMNS},
        source.counters,
        4,
        source.replay_rules,
        round_slots=4,
    )
    first = torch.tensor([0, 0, 3, 3, 3], dtype=torch.int32).numpy()
    second = torch.tensor([0, 2, 3], dtype=torch.int64).numpy()
    source.acquire(first)
    attached.acquire(second)
    assert source.lease.tolist() == attached.lease.tolist() == [3, 0, 1, 4, 0, 0, 0, 0]
    attached.release(first)
    assert source.lease.tolist() == [1, 0, 1, 1, 0, 0, 0, 0]
    source.release(second)
    assert not attached.lease.any()


def test_cached_retention_still_recycles_unread_expired_blocks() -> None:
    from dex_rl.buffers.sampling import VersionWindow

    table = SlotTable(8, 4, ReplayRules(retention=RecycleOldest()), round_slots=4)
    table.index_blocks(4)
    table.bind_strategy(VersionWindow(max_version_gap=1))
    first, second = torch.arange(4).numpy(), torch.arange(4, 8).numpy()
    table.claim(first, 0)
    table.complete(first)
    table.claim(second, 5)
    table.complete(second)
    assert table.oldest_recyclable_block(4) == 0
    table.acquire(first)
    assert table.oldest_recyclable_block(4) is None
    table.release(first)
    assert table.oldest_recyclable_block(4) == 0
