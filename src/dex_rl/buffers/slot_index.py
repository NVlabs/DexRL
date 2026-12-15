"""Derived block summaries for a locally owned slot table.

Only affected blocks are refreshed from the authoritative per-slot columns.
CPU Torch keeps bookkeeping independent of the CUDA stream; the summaries
contain no payload and use a few words per block, not per environment slot.
Shared-memory tables cannot use a process-private summary.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from dex_rl.buffers.slot_table import Status
from dex_rl.core.buffer import NotEnoughUnits

if TYPE_CHECKING:
    from numpy import int64
    from numpy.random import Generator
    from numpy.typing import NDArray

    from dex_rl.buffers.slot_table import SlotTable


class SlotBlockIndex:
    """Small summaries; status/lease changes reread only their affected blocks."""

    def __init__(self, table: SlotTable, block_size: int) -> None:
        """Alias the table's columns as ``(blocks, block_size)`` CPU Torch views, without
        copying, and compute every block's status counts, drawable count and read flag
        once; later refreshes touch only the blocks a mutation named."""
        self.block_size = block_size
        blocks = table.n_slots // block_size
        self.status = torch.from_numpy(table.status).reshape(blocks, block_size)
        self.lease = torch.from_numpy(table.lease).reshape(blocks, block_size)
        self.trained = torch.from_numpy(table.times_trained).reshape(blocks, block_size)
        self.claim_seq = torch.from_numpy(table.claim_seq)[::block_size]
        self.counts = torch.empty((len(Status), blocks), dtype=torch.int64, device="cpu")
        self.drawable = torch.empty(blocks, dtype=torch.int64, device="cpu")
        self.read = torch.empty(blocks, dtype=torch.bool, device="cpu")
        self._uniform_range: tuple[int, int] | None = None
        ids = torch.arange(blocks, device="cpu")
        self._refresh_status(ids)
        self._refresh_read(ids)

    def _blocks(self, slots: NDArray[int64]) -> Tensor:
        """Unique block ids of ``slots`` (sorted CPU int64): the granularity every refresh
        works at."""
        return torch.unique(
            torch.as_tensor(slots, dtype=torch.int64, device="cpu") // self.block_size
        )

    def _refresh_status(self, blocks: Tensor) -> None:
        """Recount the statuses of ``blocks`` from the live column, then what they make
        drawable."""
        status = self.status.index_select(0, blocks)
        for value in Status:
            self.counts[int(value)].index_copy_(0, blocks, (status == int(value)).sum(dim=1))
        self._refresh_drawable(blocks, status)

    def _refresh_drawable(self, blocks: Tensor, status: Tensor) -> None:
        """Recount COMPLETE-and-unleased slots of ``blocks`` and re-prove the contiguous,
        fully drawable range that lets ``uniform_slots`` sample arithmetically."""
        mask = (status == int(Status.COMPLETE)) & (self.lease.index_select(0, blocks) == 0)
        self.drawable.index_copy_(0, blocks, mask.sum(dim=1))
        # The common local pool is a full prefix while filling, then the full
        # ring. Prove that range from block counts once when residency changes.
        active = self.drawable.nonzero().flatten()
        self._uniform_range = None
        if active.numel() and bool((self.drawable[active] == self.block_size).all()):
            first, last = int(active[0]), int(active[-1])
            if last - first + 1 == active.numel():
                self._uniform_range = (first * self.block_size, (last + 1) * self.block_size)

    def _refresh_read(self, blocks: Tensor) -> None:
        """Recompute whether any slot of ``blocks`` has been trained on."""
        self.read.index_copy_(0, blocks, (self.trained.index_select(0, blocks) > 0).any(dim=1))

    def refresh_status(self, slots: NDArray[int64]) -> None:
        """Table hook after a status transition of ``slots``."""
        self._refresh_status(self._blocks(slots))

    def refresh_leases(self, slots: NDArray[int64]) -> None:
        """Table hook after a lease change of ``slots``; only drawability moves."""
        blocks = self._blocks(slots)
        self._refresh_drawable(blocks, self.status.index_select(0, blocks))

    def refresh_read(self, slots: NDArray[int64]) -> None:
        """Table hook after ``times_trained`` of ``slots`` was reset by a claim or reset."""
        self._refresh_read(self._blocks(slots))

    def account_draw(self, slots: NDArray[int64]) -> None:
        """Table hook after a draw: the touched blocks are now read; counts are unchanged."""
        # Every occurrence increments a nonnegative training count. Recycling
        # resets counts and refreshes the affected block from the source again.
        indices = torch.as_tensor(slots, dtype=torch.int64, device="cpu")
        self.read.index_fill_(0, indices // self.block_size, True)

    def complete_blocks(self) -> Tensor:
        """Blocks whose slots are all COMPLETE, oldest claim first, from the counts alone."""
        blocks = (self.counts[int(Status.COMPLETE)] == self.block_size).nonzero().flatten()
        order = self.claim_seq.index_select(0, blocks).argsort(stable=True)
        return blocks.index_select(0, order)

    def uniform_slots(self, count: int, rng: Generator) -> Tensor:
        """Map uniform tickets onto drawable slots in physical order.

        A full block maps arithmetically. Only partially drawable blocks need
        their per-slot masks, e.g. when one environment's slot is leased.
        Ticket order matches uniform sampling from the expanded sorted pool.
        """
        if self._uniform_range is not None:
            return torch.from_numpy(rng.integers(*self._uniform_range, size=count))
        ends = self.drawable.cumsum(0)
        total = int(ends[-1])
        if total == 0:
            raise NotEnoughUnits("UniformWindows: 0 unit(s) available, 1 requested")
        # The generator belongs to the existing sampling-plugin interface.
        tickets = torch.from_numpy(rng.integers(total, size=count))
        blocks = torch.searchsorted(ends, tickets, right=True)
        offsets = tickets - (ends - self.drawable).index_select(0, blocks)
        slots = blocks * self.block_size + offsets
        partial = self.drawable.index_select(0, blocks) != self.block_size
        if bool(partial.any()):
            selected = blocks.masked_select(partial)
            unique, inverse = selected.unique(return_inverse=True)
            mask = (self.status.index_select(0, unique) == int(Status.COMPLETE)) & (
                self.lease.index_select(0, unique) == 0
            )
            positions = mask.nonzero()[:, 1]
            lengths = self.drawable.index_select(0, unique)
            starts = lengths.cumsum(0) - lengths
            positions = positions[starts[inverse] + offsets.masked_select(partial)]
            slots[partial] = selected * self.block_size + positions
        return slots
