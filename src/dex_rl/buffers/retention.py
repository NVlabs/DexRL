"""Retention rules — how long a slot's data stays resident.

A :class:`Retention` decides two things over a :class:`~dex_rl.buffers.slot_table.SlotTable`:
what a whole-horizon read frees when it ends (:meth:`frees`), and, when the
pool has no EMPTY block, which COMPLETE block a claim may overwrite
(:meth:`victim`). It declares, at class definition, what the composition
check needs to know about it; a rule that lies in its declarations is a
bug in the rule, not in the check.

Configured as ``retention: {type: dex_rl.buffers.retention.KeepKUses, k: 2}``
(absent = :class:`FreeAfterUse`). Subclass anywhere importable to add one.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np

from dex_rl.core.retention import COPY_OUT, READ_MODES, Retention

if TYPE_CHECKING:
    from dex_rl.buffers.logical_windows import LogicalWindowIndex
    from dex_rl.buffers.slot_table import SlotTable

class FreeAfterUse(Retention):
    """Free every slot as soon as its one read ends — the on-policy default."""

    retains = False
    has_victim_rule = False
    legal_reads = READ_MODES
    frees_at_consume = True
    frees_on_draw = False

    @property
    def max_slot_reads(self) -> int:
        return 1

    def frees(self, slots: np.ndarray, table: SlotTable) -> np.ndarray:
        """Every consumed slot goes back to EMPTY."""
        return slots


class KeepKUses(Retention):
    """Free a slot at its ``k``-th training read. Frees only at consume —
    after the read's lease is released — so it never waits on a lease and
    works under either read mode.

    Under claim pressure (the pool is full and nothing has reached ``k``) it
    carries the universal escape hatch: a claim may recycle the oldest block
    that is unleased and has been read at least once — the natural victim
    rule, never a wait on a leased block — so a writer is not wedged behind
    reads that have not yet happened. The one exception is a flow control
    whose contract IS writer back-pressure (``ReplayRatio``): there the claim
    waits, because training is what admits it.
    """

    retains = True
    has_victim_rule = True
    legal_reads = READ_MODES
    frees_at_consume = True
    frees_on_draw = False

    def __init__(self, k: int) -> None:
        """Bind ``k`` (a positive int), the read count at which a slot is freed."""
        if int(k) != k or k < 1:
            raise ValueError(f"k must be a positive int, got {k!r}")
        self.k = int(k)

    @property
    def max_slot_reads(self) -> int:
        return self.k

    def frees(self, slots: np.ndarray, table: SlotTable) -> np.ndarray:
        """The consumed slots whose read count has reached ``k``."""
        return slots[table.times_trained[slots] >= self.k]

    def victim(self, table: SlotTable, k: int, learner_read: str) -> Optional[int]:
        """Oldest unleased, read block — unless writer back-pressure is the flow contract,
        in which case the claim waits (``None``) because training is what admits it."""
        if table.replay_rules.flow.writer_backpressure_is_contract:
            return None
        return table.oldest_recyclable_block(k)


class KeepUntilStale(Retention):
    """Retain until a slot's version falls more than ``max_version_gap`` below
    the pool's newest; each consume sweeps every unleased stale slot. When the
    pool fills before anything is stale, a claim may recycle the oldest read
    block (the escape hatch)."""

    retains = True
    has_victim_rule = True
    legal_reads = frozenset({COPY_OUT})
    frees_at_consume = True
    frees_on_draw = False

    def __init__(self, max_version_gap: int) -> None:
        """Bind ``max_version_gap`` (a non-negative int) below the pool's newest version."""
        if int(max_version_gap) != max_version_gap or max_version_gap < 0:
            raise ValueError(f"max_version_gap must be a non-negative int, got {max_version_gap!r}")
        self.max_version_gap = int(max_version_gap)

    def frees(self, slots: np.ndarray, table: SlotTable) -> np.ndarray:
        """Sweep every unleased complete slot more than ``max_version_gap`` versions behind
        the pool's newest, regardless of which ``slots`` were consumed."""
        complete = table.complete_mask()
        if not complete.any():
            return np.empty(0, dtype=np.int64)
        floor = int(table.version[complete].max()) - self.max_version_gap
        return np.flatnonzero(complete & (table.lease == 0) & (table.version < floor))

    def victim(self, table: SlotTable, k: int, learner_read: str) -> Optional[int]:
        """Oldest unleased, read-or-dead block: the escape hatch while nothing is stale yet."""
        return table.oldest_recyclable_block(k)


class RecycleOldest(Retention):
    """Never free at consume; a claim recycles COMPLETE data instead.

    Under ``copy_out`` leases are one copy long, so claims walk an address
    cursor and wait only on a lease on their own block: age order is address
    order by construction and unread data the cursor reaches is overwritten
    (a classic ring; counted in ``discarded_unread``), which is what lets a
    gated learner be released without a read. Under ``zero_copy`` a lease
    spans the update, so the claim takes the oldest unleased block that has
    been read or is dead (natural eviction) and an unread selectable block is
    never sacrificed: the learner's own progress unblocks the writer.
    """

    retains = True
    has_victim_rule = True
    legal_reads = READ_MODES
    frees_at_consume = False
    frees_on_draw = False

    def frees(self, slots: np.ndarray, table: SlotTable) -> np.ndarray:
        """Nothing frees at consume; residency ends only through a claim."""
        return np.empty(0, dtype=np.int64)

    def empty_block(self, table: SlotTable, k: int, order: Optional[np.ndarray],
                    learner_read: str) -> Optional[int]:
        """Ring allocation at the cursor under ``copy_out``; first EMPTY block in ``order``
        otherwise."""
        if learner_read == COPY_OUT:
            return table.cursor_block_if_empty(k)      # the ring claims at its cursor
        return table.first_empty_block(k, order)

    def victim(self, table: SlotTable, k: int, learner_read: str) -> Optional[int]:
        """The cursor's block under ``copy_out`` (read or not); the oldest read, unleased
        block under ``zero_copy``."""
        if learner_read == COPY_OUT:
            return table.cursor_block_if_recyclable(k)
        return table.oldest_recyclable_block(k)

    def frees_without_read(self, learner_read: str) -> bool:
        """True under ``copy_out``: the ring cursor makes space on the writer's own schedule."""
        return learner_read == COPY_OUT

    def claimable_fragment(self, replay: LogicalWindowIndex, blocks: int) -> int | None:
        """Logical-mode recycling delegates to ``LogicalWindowIndex.recycle_oldest``."""
        return replay.recycle_oldest(blocks)


BUILTIN_RETENTIONS = (FreeAfterUse, KeepKUses, KeepUntilStale, RecycleOldest)
