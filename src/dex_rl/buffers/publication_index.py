"""Publication order for incremental reads of retained nominal transitions.

CPU Torch views can own memory or map the host's shared memory. The host holds
its allocator lock for publication and selection. The bounded journal serves
normal reads; a reader that falls behind recovers from per-slot ordinals.
"""
from __future__ import annotations

import torch
from torch import Tensor

from dex_rl.buffers.slot_table import Status


class PublicationIndex:
    """One monotonic ordinal per publication of a slot, independent of claims.

    Storage reset leaves the clock intact. EMPTY/FILLING status excludes retired
    data; republishing a physical slot gives it a new ordinal. Thus an old
    journal entry cannot name a newer incarnation of the same slot.
    """

    def __init__(self, words: Tensor, n_slots: int, *, journal_capacity: int | None = None) -> None:
        """Carve ``words`` (CPU int64, exactly ``word_count`` long, possibly a host's
        shared memory) into the clock, one ordinal per slot and the journal ring."""
        size = self.word_count(n_slots, journal_capacity=journal_capacity)
        if words.device.type != "cpu" or words.dtype != torch.int64 or words.shape != (size,):
            raise ValueError(f"publication storage must be a CPU int64 tensor of shape ({size},)")
        self.n_slots = n_slots
        self.capacity = n_slots if journal_capacity is None else min(n_slots, journal_capacity)
        self.clock = words[:1]
        self.sequence = words[1:1 + n_slots]
        self.journal = words[1 + n_slots:]

    @staticmethod
    def word_count(n_slots: int, *, journal_capacity: int | None = None) -> int:
        """Words a host must allocate: one clock, ``n_slots`` ordinals and a journal of at
        most ``n_slots`` entries."""
        if n_slots < 1 or (journal_capacity is not None and journal_capacity < 1):
            raise ValueError("publication slot and journal capacities must be positive")
        capacity = n_slots if journal_capacity is None else min(n_slots, journal_capacity)
        return 1 + n_slots + capacity

    @classmethod
    def allocate(cls, n_slots: int, *, journal_capacity: int | None = None) -> PublicationIndex:
        """A private, zeroed index for a local buffer."""
        words = torch.zeros(cls.word_count(n_slots, journal_capacity=journal_capacity),
                            dtype=torch.int64, device="cpu")
        return cls(words, n_slots, journal_capacity=journal_capacity)

    def publish(self, slots: Tensor) -> None:
        """Record newly COMPLETE slots. Called once under the allocator lock."""
        count = slots.numel()
        if not count:
            return
        start = int(self.clock[0])
        ordinals = torch.arange(start + 1, start + count + 1, device="cpu")
        self.sequence[slots] = ordinals
        # A publication wider than the journal still stamps every slot; lagged
        # readers recover the missing prefix from sequence instead.
        keep = min(count, self.capacity)
        positions = (ordinals[-keep:] - 1) % self.capacity
        self.journal[positions] = slots[-keep:]
        self.clock[0] = start + count

    def select_since(self, cursor: int, status: Tensor, *,
                     within: slice | None = None) -> tuple[int, Tensor]:
        """Snapshot new, still-resident publications in the reader's slot range.

        Returned slots are unique and ordered by publication. Already-leased
        COMPLETE slots remain eligible: readers may hold concurrent read leases.
        Selection does not lease or account training. The caller must lease the
        selected slots before releasing its allocator lock.
        """
        head = int(self.clock[0])
        if not 0 <= cursor <= head:
            raise ValueError(f"publication cursor {cursor} is outside this storage lifetime [0, {head}]")
        lo, hi, step = (within or slice(None)).indices(self.n_slots)
        if step != 1:
            raise ValueError("publication reads require a contiguous shard range")
        if cursor == head:
            return head, self.journal[:0]
        if head - cursor > self.capacity:
            # Cold/overflow recovery scans only this reader's shard. Normal
            # reads inspect the journal suffix, independent of buffer capacity.
            seq = self.sequence[lo:hi]
            slots = torch.nonzero((seq > cursor) & (status[lo:hi] == Status.COMPLETE)).flatten() + lo
            return head, slots[torch.argsort(self.sequence[slots], stable=True)]
        ordinals = torch.arange(cursor + 1, head + 1, device="cpu")
        slots = self.journal[(ordinals - 1) % self.capacity]
        valid = ((slots >= lo) & (slots < hi) & (status[slots] == Status.COMPLETE)
                 & (self.sequence[slots] == ordinals))
        return head, slots[valid]
