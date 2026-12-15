"""The pre-trim logical window index, frozen as the parity oracle.

This is ``src/dex_rl/buffers/logical_windows.py`` as it stood before the per-anchor
draw trims (one address row per anchor, argsort instead of searchsorted,
block-descriptor validation): the implementation whose draws the trimmed path
must reproduce bit-for-bit in ``tests/test_logical_draw_parity*.py``. It is test
data, not a fallback — nothing in ``dex_rl`` imports it. It does import the live
``SlotTable`` / ``SlotView`` / ``ReplaySampler``, so a signature change there has
to be mirrored here to keep the parity tests importable. Delete it, with the
differential tests that need it, once the trimmed index has shipped in a release
and invariant tests guard the draw path instead (filed in ``docs/TODO.md``).

Logical rings of rollout fragments; tensor payloads stay on the learner device.

Metadata is Torch on CPU so validation and leases share the host's process
lock without a CUDA synchronization. NumPy views occur only at the existing
SlotTable, sampling-plugin and LogicalDraw interface boundaries.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum
from functools import cached_property
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from dex_rl.buffers.sampling import UniformWindows
from dex_rl.buffers.slot_table import SlotTable, Status
from dex_rl.buffers.slot_view import SlotView
from dex_rl.core.buffer import NotEnoughUnits
from dex_rl.core.replay_sampler import ReplaySampler
from dex_rl.core.retention import COPY_OUT, Retention

if TYPE_CHECKING:
    from numpy import int64
    from numpy.random import Generator
    from numpy.typing import NDArray


def logical_change_size(n_slots: int) -> int:
    """Int64 words for a bounded change log, including its monotonic cursor."""
    return min(262144, max(4096, n_slots)) + 1


@dataclass
class LogicalDraw:
    anchor_slots: NDArray[int64]
    starts: NDArray[int64]
    span: int
    horizon: int
    anchor_indices: NDArray[int64]
    leased_slots: NDArray[int64]
    versions: NDArray[int64]
    address_slots: NDArray[int64]
    address_columns: NDArray[int64]
    accounted: bool = False
    released: bool = False

    @cached_property
    def rows(self) -> NDArray[int64]:
        """Diagnostic coordinates; training resolves addresses on the payload device."""
        absolute = torch.from_numpy(self.starts)[:, None] + torch.arange(self.span, device="cpu")
        return (absolute % self.horizon).numpy()

    @cached_property
    def columns(self) -> NDArray[int64]:
        addresses = torch.from_numpy(self.address_columns)
        inverse = torch.from_numpy(self.anchor_indices)
        starts = torch.from_numpy(self.starts)
        columns = torch.empty((starts.numel(), self.span), dtype=torch.int64, device="cpu")
        offsets = torch.arange(self.span, device="cpu")
        step = max(1, 16384 // self.span)
        for begin in range(0, starts.numel(), step):
            end = min(begin + step, starts.numel())
            absolute = starts[begin:end, None] + offsets
            columns[begin:end] = addresses.index_select(0, inverse[begin:end]).gather(
                1, absolute // self.horizon
            )
        return columns.numpy()

    def device_addresses(
        self, device: str | torch.device
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
        """Upload one packed address table; CUDA payload copies never stage on CPU."""
        batch, slots = self.anchor_slots.size, self.address_slots.size
        host = torch.cat(
            (
                torch.from_numpy(self.starts),
                torch.from_numpy(self.anchor_slots),
                torch.from_numpy(self.address_slots),
                torch.from_numpy(self.address_columns).flatten(),
            )
        )
        target = torch.device(device)
        if target.type == "cuda":
            host = host.pin_memory()
        addresses = host.to(target, non_blocking=True)
        starts = addresses[:batch]
        anchors = addresses[batch : 2 * batch]
        unique = addresses[2 * batch : 2 * batch + slots]
        columns = addresses[2 * batch + slots :].reshape(self.address_columns.shape)
        return starts, anchors, (unique, columns)


class _CandidatePool:
    """Compact eligible slots, weighted by their number of legal row starts."""

    def __init__(self, n_slots: int, horizon: int, span: int, stride: int) -> None:
        self.span, self.stride, self.n_slots = span, stride, n_slots
        self.counts = torch.zeros(n_slots, dtype=torch.int64, device="cpu")
        self.active = torch.empty(n_slots, dtype=torch.int64, device="cpu")
        self.positions = torch.full((n_slots,), -1, dtype=torch.int64, device="cpu")
        self.histogram = torch.zeros(
            (horizon + stride - 1) // stride + 1, dtype=torch.int64, device="cpu"
        )
        self.size = self.total = self.maximum = 0

    def build(self) -> None:
        slots = self.counts.nonzero().flatten()
        self.size = slots.numel()
        self.active[: self.size].copy_(slots)
        self.positions.index_copy_(0, slots, torch.arange(self.size, device="cpu"))
        self.histogram.copy_(torch.bincount(self.counts, minlength=self.histogram.numel()))
        self.total = int(self.counts.sum())
        self.maximum = int(self.histogram.nonzero().max())

    def update(self, slots: Tensor, counts: Tensor) -> None:
        old = self.counts.index_select(0, slots)
        changed = old != counts
        slots, counts, old = (
            slots.masked_select(changed),
            counts.masked_select(changed),
            old.masked_select(changed),
        )
        if not slots.numel():
            return
        self.counts.index_copy_(0, slots, counts)
        removed = slots.masked_select(counts == 0)
        if removed.numel():
            new_size = self.size - removed.numel()
            holes = self.positions.index_select(0, removed)
            holes = holes.masked_select(holes < new_size)
            tail = self.active[new_size : self.size]
            moved = tail.masked_select(self.counts.index_select(0, tail) > 0)
            self.active.index_copy_(0, holes, moved)
            self.positions.index_copy_(0, moved, holes)
            self.positions.index_fill_(0, removed, -1)
            self.size = new_size
        added = slots.masked_select(old == 0)
        self.active[self.size : self.size + added.numel()].copy_(added)
        self.positions.index_copy_(
            0, added, torch.arange(self.size, self.size + added.numel(), device="cpu")
        )
        self.size += added.numel()
        ones = torch.ones_like(old)
        self.histogram.index_add_(0, old, -ones)
        self.histogram.index_add_(0, counts, ones)
        self.total += int(counts.sum()) - int(old.sum())
        self.maximum = int(self.histogram.nonzero().max())

    def sample(self, count: int, rng: Generator) -> tuple[Tensor, Tensor]:
        # Rejection from (active slot, row ticket) is exactly uniform over
        # legal starts. Bounding by the largest *current* count also keeps
        # sparse intake cheap: empty capacity is never proposed.
        slots = torch.empty(count, dtype=torch.int64, device="cpu")
        offsets = torch.empty_like(slots)
        written = 0
        while written < count:
            remaining = count - written
            expected = (remaining * self.size * self.maximum + self.total - 1) // self.total
            proposals = min(16384, max(remaining, expected))
            tickets = torch.from_numpy(rng.integers(self.size * self.maximum, size=proposals))
            proposed = self.active.index_select(0, tickets // self.maximum)
            rows = tickets % self.maximum
            accepted = rows < self.counts.index_select(0, proposed)
            proposed, rows = proposed.masked_select(accepted), rows.masked_select(accepted)
            take = min(remaining, proposed.numel())
            slots[written : written + take].copy_(proposed[:take])
            offsets[written : written + take].copy_(rows[:take])
            written += take
        return slots, offsets


class _Field(IntEnum):
    STATE = 0
    CLAIM = 1
    STREAM = 2
    STEP = 3
    ENV_GROUP = 4
    TRAINED = 5
    LEASES = 6


class LogicalStorage:
    """Shared Torch metadata, one descriptor per physical rollout block.

    Hosts own the allocation and lock. STREAM identifies a writer incarnation;
    ENV_GROUP identifies a group of fragment_slots environments within it.
    Writers may claim several blocks, with a shared incarnation and step counter.
    Environment identity includes the offset within the group. No payload lives here.
    """

    def __init__(self, words: Tensor, n_slots: int, fragment_slots: int) -> None:
        size = self.word_count(n_slots, fragment_slots)
        if words.device.type != "cpu" or words.dtype != torch.int64 or words.shape != (size,):
            raise ValueError(f"logical storage needs a CPU int64 vector of length {size}")
        self.words = words
        self.fragment_slots = fragment_slots
        self.n_fragments = n_slots // fragment_slots
        self.control = words[:3]  # next incarnation, reset epoch, total slot leases
        end = 3 + self.n_fragments * len(_Field)
        self.records = words[3:end].reshape(self.n_fragments, len(_Field))
        self.changes = words[end:]

    @staticmethod
    def word_count(n_slots: int, fragment_slots: int) -> int:
        if (
            type(fragment_slots) is not int
            or type(n_slots) is not int
            or fragment_slots < 1
            or n_slots < 1
            or n_slots % fragment_slots
        ):
            raise ValueError("logical fragment_slots must be positive and divide capacity_slots")
        fragments = n_slots // fragment_slots
        return 3 + fragments * len(_Field) + logical_change_size(fragments)

    @classmethod
    def allocate(cls, n_slots: int, fragment_slots: int) -> LogicalStorage:
        return cls(
            torch.zeros(cls.word_count(n_slots, fragment_slots), dtype=torch.int64, device="cpu"),
            n_slots,
            fragment_slots,
        )


class LogicalWindowIndex:
    """Off-policy residency and window sampling over per-incarnation rings.

    Each ring maps monotonically increasing steps to physical fragment IDs.
    Publication/recycling changes only those entries and nearby candidates.
    Readers reconstruct rings from the compact shared descriptors on attach
    or journal overflow. Physical order never implies trajectory order.
    All methods run under the host allocator lock. CPU metadata avoids CUDA
    synchronization while that lock is held; gathered payload stays on device.
    """

    _CHUNK = 16384

    def __init__(
        self, table: SlotTable, *, storage: LogicalStorage, min_complete_slots: int = 1
    ) -> None:
        if storage.n_fragments * storage.fragment_slots != table.n_slots:
            raise ValueError("logical storage capacity differs from the physical table")
        if type(table.replay_rules.retention).claimable_fragment is Retention.claimable_fragment:
            raise ValueError("logical retention must implement claimable_fragment")
        for base in type(table.replay_rules.retention).__mro__:
            if "claimable_fragment" in vars(base):
                break
            if {"victim", "empty_block"}.intersection(vars(base)):
                raise ValueError("a custom physical retention hook also needs claimable_fragment")
        self.table, self.storage = table, storage
        self.fragment_slots = storage.fragment_slots
        self.min_complete_slots = min_complete_slots
        self.horizon = table.horizon
        self.records, self.changes = storage.records, storage.changes
        self._status = torch.from_numpy(table.status)
        self._claims = torch.from_numpy(table.claim_seq)
        self._lease = torch.from_numpy(table.lease)
        self._version = torch.from_numpy(table.version)
        self._times_trained = torch.from_numpy(table.times_trained)
        self._transitions_drawn = torch.from_numpy(table.transitions_drawn)
        self._priority = torch.from_numpy(table.priority)
        self._writers: dict[int, tuple[int, int, int, int]] = {}
        self._rings: dict[tuple[int, int], dict[int, int]] = {}
        self._cursor = -1
        self._next = torch.empty(0, dtype=torch.int64, device="cpu")
        self._previous = torch.empty_like(self._next)
        self._stream = torch.empty_like(self._next)
        self._group = torch.empty_like(self._next)
        self._step = torch.empty_like(self._next)
        self._claim = torch.empty_like(self._next)
        self._complete = torch.empty(0, dtype=torch.bool, device="cpu")
        self._complete_count = 0
        self._caches: OrderedDict[tuple[int, int], _CandidatePool] = OrderedDict()

    def _append(self, entries: Tensor) -> None:
        count = entries.numel()
        if not count:
            return
        cursor, capacity = int(self.changes[0]), self.changes.numel() - 1
        retained = min(count, capacity)
        start = (cursor + count - retained) % capacity
        first = min(retained, capacity - start)
        entries = entries[-retained:]
        self.changes[1 + start : 1 + start + first].copy_(entries[:first])
        self.changes[1 : 1 + retained - first].copy_(entries[first:])
        self.changes[0] = cursor + count

    def _slots(self, fragments: Tensor) -> Tensor:
        return fragments[:, None] * self.fragment_slots + torch.arange(
            self.fragment_slots, device="cpu"
        )

    def record_status(self, slots: NDArray[int64]) -> None:
        """Refresh affected residency after the physical table finishes a mutation."""
        slots = torch.as_tensor(slots, dtype=torch.int64, device="cpu")
        if not slots.numel():
            return
        fragments = torch.unique(slots // self.fragment_slots)
        physical = self._slots(fragments)
        self.records[fragments, _Field.TRAINED] = (
            self._times_trained.index_select(0, physical.flatten()).reshape_as(physical).sum(1)
        )
        status = self._status.index_select(0, physical.flatten()).reshape_as(physical)
        state = torch.where(
            (status == Status.COMPLETE).all(1),
            int(Status.COMPLETE),
            torch.where((status == Status.EMPTY).all(1), int(Status.EMPTY), int(Status.FILLING)),
        )
        self.records[fragments, _Field.STATE] = state
        self._append(fragments)

    def reset(self) -> None:
        """Preserve in-flight fills, retire old residency, start new incarnations."""
        filling = self.records[:, _Field.STATE] == Status.FILLING
        self.records[~filling] = 0
        self.storage.control[1] += 1
        self._writers.clear()
        self._append(torch.tensor([-1], dtype=torch.int64, device="cpu"))

    def recycle_oldest(self, blocks: int = 1) -> int | None:
        """Logical FIFO for copy-out; oldest read/unleased block group for zero-copy.

        Copy-out waits on the oldest resident fragment if leased or FILLING.
        Zero-copy protects selectable unread data, matching the existing local
        replay contract. Empty physical space has no trajectory identity yet.
        """
        state = self.records[:, _Field.STATE].reshape(-1, blocks)
        empty = (state == Status.EMPTY).all(1).nonzero().flatten()
        if empty.numel():
            return int(empty[0]) * blocks
        available = (state == Status.EMPTY) | (state == Status.COMPLETE)
        eligible = available.all(1) & (self.records[:, _Field.LEASES].reshape(-1, blocks) == 0).all(
            1
        )
        claims = self.records[:, _Field.CLAIM].reshape(-1, blocks)
        claims = claims.masked_fill(state == Status.EMPTY, torch.iinfo(torch.int64).max).amin(1)
        if self.table.learner_read == COPY_OUT:
            oldest = int(claims.argmin())
            return oldest * blocks if bool(eligible[oldest]) else None
        read = self.records[:, _Field.TRAINED] > 0
        strategy = self.table.strategy
        if strategy is not None and type(strategy) is not UniformWindows:
            # Custom selectable() can depend on per-environment metadata.
            # Preserve that plugin contract; the uniform path stays compact.
            selectable = torch.from_numpy(strategy.selectable(self.table.view()))
            read = read | ~selectable.reshape(-1, self.fragment_slots).any(1)
        candidates = (eligible & read.reshape(-1, blocks).any(1)).nonzero().flatten()
        return int(candidates[claims[candidates].argmin()]) * blocks if candidates.numel() else None

    def claimable_block(self, count: int) -> int:
        """Select an aligned writer range through logical retention."""
        if (
            type(count) is not int
            or count < 1
            or count % self.fragment_slots
            or self.table.n_slots % count
        ):
            raise ValueError(
                "logical claims must contain whole allocation blocks and tile capacity_slots"
            )
        blocks = count // self.fragment_slots
        fragment = self.table.replay_rules.retention.claimable_fragment(self, blocks)
        if fragment is None:
            raise NotEnoughUnits("logical replay has no recyclable fragment now")
        if not 0 <= fragment <= self.storage.n_fragments - blocks or fragment % blocks:
            raise RuntimeError("logical retention returned an invalid fragment")
        return fragment // blocks

    def validate_claim(self, slots: NDArray[int64]) -> None:
        """Claims/publications must cover one contiguous aligned writer range."""
        indices = torch.as_tensor(slots, dtype=torch.int64, device="cpu")
        count = indices.numel()
        if (
            indices.ndim != 1 or not count or count % self.fragment_slots
            or self.table.n_slots % count or int(indices[0]) % count
            or int(indices[0]) < 0 or int(indices[-1]) >= self.table.n_slots
            or not bool((indices[1:] - indices[:-1] == 1).all())
        ):
            raise ValueError("logical claims and publications must contain whole aligned rollout blocks")

    def validate_release(self, slots: NDArray[int64]) -> None:
        """Mirror of the live index's release check; ``SlotTable.free`` / ``abandon`` call it."""
        indices = torch.unique(torch.as_tensor(slots, dtype=torch.int64, device="cpu"))
        if indices.numel() and (
            indices.numel() % self.fragment_slots
            or torch.unique(indices // self.fragment_slots).numel() * self.fragment_slots != indices.numel()
        ):
            raise ValueError("logical frees and abandons must cover whole rollout blocks")

    def record_claim(self, slots: NDArray[int64], sequence: int, worker: int) -> None:
        """Stamp stream identity after the physical claim, within the same host lock."""
        fragment = int(slots[0]) // self.fragment_slots
        blocks = slots.size // self.fragment_slots
        epoch = int(self.storage.control[1])
        previous = self._writers.get(worker)
        if previous is None or previous[2:] != (epoch, blocks):
            stream = int(self.storage.control[0])
            self.storage.control[0] += 1
            step = 0
        else:
            stream, step, _, _ = previous
            step += self.horizon
        self._writers[worker] = (stream, step, epoch, blocks)
        fragments = torch.arange(fragment, fragment + blocks, device="cpu")
        self.records[fragments] = torch.tensor(
            [int(Status.FILLING), sequence, stream, step, 0, 0, 0], device="cpu"
        )
        self.records[fragments, _Field.ENV_GROUP] = torch.arange(blocks, device="cpu")
        self._append(fragments)

    def stream_steps(self, slots: Tensor) -> Tensor:
        """Logical first step for physical addresses (diagnostics, no payload read)."""
        return self.records[slots // self.fragment_slots, _Field.STEP]

    def complete_blocks(self) -> Tensor:
        """Complete physical blocks in claim order, from shared residency descriptors."""
        blocks = (self.records[:, _Field.STATE] == Status.COMPLETE).nonzero().flatten()
        order = torch.argsort(self.records[blocks, _Field.CLAIM], stable=True)
        return blocks[order]

    def stream_identity(self, slots: Tensor) -> tuple[Tensor, Tensor]:
        """Return worker incarnation and environment identity for physical addresses."""
        fragments = slots // self.fragment_slots
        incarnation = self.records[fragments, _Field.STREAM]
        environment = (
            self.records[fragments, _Field.ENV_GROUP] * self.fragment_slots
            + slots % self.fragment_slots
        )
        return incarnation, environment

    def _ancestors(self, fragments: Tensor, depth: int) -> Tensor:
        parts = [fragments]
        for _ in range(depth - 1):
            fragments = self._previous.index_select(0, fragments)
            fragments = fragments.masked_select(fragments >= 0)
            if not fragments.numel():
                break
            parts.append(fragments)
        return torch.unique(torch.cat(parts))

    def _update_rings(self, fragments: Tensor) -> None:
        affected = set(fragments.tolist())
        for fragment in fragments.tolist():
            if bool(self._complete[fragment]):
                stream, step = int(self._stream[fragment]), int(self._step[fragment])
                key = (stream, int(self._group[fragment]))
                ring = self._rings[key]
                for neighbor in (step - self.horizon, step + self.horizon):
                    if neighbor in ring:
                        affected.add(ring[neighbor])
                del ring[step]
                if not ring:
                    del self._rings[key]
        self._complete_count -= int(self._complete[fragments].sum()) * self.fragment_slots
        complete = self.records[fragments, _Field.STATE] == Status.COMPLETE
        self._complete[fragments] = complete
        self._complete_count += int(complete.sum()) * self.fragment_slots
        self._stream[fragments] = self.records[fragments, _Field.STREAM]
        self._group[fragments] = self.records[fragments, _Field.ENV_GROUP]
        self._step[fragments] = self.records[fragments, _Field.STEP]
        self._claim[fragments] = self.records[fragments, _Field.CLAIM]
        for fragment in fragments.masked_select(complete).tolist():
            stream, step = int(self._stream[fragment]), int(self._step[fragment])
            ring = self._rings.setdefault((stream, int(self._group[fragment])), {})
            if step in ring:
                raise RuntimeError("duplicate logical fragment in a worker incarnation")
            ring[step] = fragment
            for neighbor in (step - self.horizon, step + self.horizon):
                if neighbor in ring:
                    affected.add(ring[neighbor])
        for fragment in affected:
            self._next[fragment] = self._previous[fragment] = -1
            if bool(self._complete[fragment]):
                stream, step = int(self._stream[fragment]), int(self._step[fragment])
                ring = self._rings[(stream, int(self._group[fragment]))]
                self._next[fragment] = ring.get(step + self.horizon, -1)
                self._previous[fragment] = ring.get(step - self.horizon, -1)

    def _rebuild(self) -> None:
        self._rings.clear()
        n = self.storage.n_fragments
        self._next = torch.full((n,), -1, dtype=torch.int64, device="cpu")
        self._previous = torch.full_like(self._next, -1)
        self._stream = torch.full_like(self._next, -1)
        self._group = torch.full_like(self._next, -1)
        self._step = torch.full_like(self._next, -1)
        self._claim = torch.full_like(self._next, -1)
        self._complete = torch.zeros(n, dtype=torch.bool, device="cpu")
        self._complete_count = 0
        self._update_rings(torch.arange(n, device="cpu"))
        layouts = list(self._caches)
        self._caches.clear()
        for span, stride in layouts:
            self._candidates(span, stride)
        self._cursor = int(self.changes[0])

    def _sync(self) -> None:
        cursor, capacity = int(self.changes[0]), self.changes.numel() - 1
        if self._cursor < 0 or cursor - self._cursor > capacity:
            self._rebuild()
            return
        if cursor == self._cursor:
            return
        positions = torch.arange(self._cursor, cursor, device="cpu") % capacity + 1
        changes = self.changes[positions]
        if bool((changes == -1).any()):
            self._rebuild()
            return
        fragments = torch.unique(changes)
        depth = max((self._depth(span) for span, _ in self._caches), default=1)
        old = self._ancestors(fragments, depth)
        self._update_rings(fragments)
        affected = torch.unique(torch.cat((old, self._ancestors(fragments, depth))))
        for candidates in self._caches.values():
            candidates.update(affected, self._weights(affected, candidates.span, candidates.stride))
        self._cursor = cursor

    def _depth(self, span: int) -> int:
        return (self.horizon + span - 2) // self.horizon + 1

    def _weights(self, fragments: Tensor, span: int, stride: int) -> Tensor:
        current = fragments
        valid = self._complete.index_select(0, fragments)
        available = valid.to(torch.int64) * self.horizon
        for _ in range(self._depth(span) - 1):
            current = self._next.index_select(0, current.clamp_min(0))
            valid = valid & (current >= 0)
            available += valid * self.horizon
        last = (available - span).clamp_max(self.horizon - 1)
        first = (-self._step.index_select(0, fragments)) % stride
        return (torch.div(last - first, stride, rounding_mode="floor") + 1).clamp_min(0)

    def _candidates(self, span: int, stride: int) -> _CandidatePool:
        key = (span, stride)
        if key in self._caches:
            self._caches.move_to_end(key)
            return self._caches[key]
        if len(self._caches) == 2:
            self._caches.popitem(last=False)
        candidates = _CandidatePool(self.storage.n_fragments, self.horizon, span, stride)
        fragments = self._complete.nonzero().flatten()
        candidates.counts[fragments] = self._weights(fragments, span, stride)
        candidates.build()
        self._caches[key] = candidates
        return candidates

    def _unleased(self, anchors: Tensor, starts: Tensor, span: int) -> Tensor:
        fragment, env = anchors // self.fragment_slots, anchors % self.fragment_slots
        valid = self._lease.index_select(0, anchors) == 0
        for depth in range(1, self._depth(span)):
            fragment = self._next.index_select(0, fragment.clamp_min(0))
            needed = starts + span > depth * self.horizon
            columns = fragment.clamp_min(0) * self.fragment_slots + env
            valid &= ~needed | ((fragment >= 0) & (self._lease.index_select(0, columns) == 0))
        return valid

    def _enumerate(self, candidates: _CandidatePool) -> Iterator[tuple[Tensor, Tensor]]:
        """Stream candidate metadata in bounded chunks, including exact lease filtering."""
        weights = candidates.counts * self.fragment_slots
        cumulative = weights.cumsum(0)
        total = candidates.total * self.fragment_slots
        for first in range(0, total, self._CHUNK):
            ticket = torch.arange(first, min(first + self._CHUNK, total), device="cpu")
            fragments = torch.searchsorted(cumulative, ticket, right=True)
            local = ticket - (cumulative - weights)[fragments]
            anchors = fragments * self.fragment_slots + local % self.fragment_slots
            starts = (-self._step[fragments]) % candidates.stride + (
                local // self.fragment_slots
            ) * candidates.stride
            valid = self._unleased(anchors, starts, candidates.span)
            yield anchors.masked_select(valid), starts.masked_select(valid)

    def _uniform_sample(
        self, candidates: _CandidatePool, count: int, rng: Generator
    ) -> tuple[Tensor, Tensor] | None:
        anchors = torch.empty(count, dtype=torch.int64, device="cpu")
        starts = torch.empty_like(anchors)
        written = 0
        for _ in range(8):
            fragments, offsets = candidates.sample(count - written, rng)
            proposed = fragments * self.fragment_slots + torch.from_numpy(
                rng.integers(self.fragment_slots, size=fragments.numel())
            )
            rows = (
                -self._step.index_select(0, fragments)
            ) % candidates.stride + offsets * candidates.stride
            if int(self.storage.control[2]):
                valid = self._unleased(proposed, rows, candidates.span)
                proposed, rows = proposed.masked_select(valid), rows.masked_select(valid)
            take = proposed.numel()
            anchors[written : written + take], starts[written : written + take] = proposed, rows
            written += take
            if written == count:
                return anchors, starts
        # Heavy contention: exact streaming reservoir, bounded memory and no
        # partial leases while waiting. Each output remains uniform with replacement.
        total = 0
        for proposed, rows in self._enumerate(candidates):
            total += proposed.numel()
            if not proposed.numel():
                continue
            ticket = torch.from_numpy(rng.integers(total, size=count - written))
            replace = ticket < proposed.numel()
            anchors[written:][replace] = proposed[ticket[replace]]
            starts[written:][replace] = rows[ticket[replace]]
        return (anchors, starts) if total else None

    def _plugin_sample(
        self, candidates: _CandidatePool, count: int, strategy: ReplaySampler, rng: Generator
    ) -> tuple[Tensor, Tensor]:
        # The plugin API explicitly requests metadata for every eligible start.
        parts = list(self._enumerate(candidates))
        anchors, starts = (torch.cat([part[i] for part in parts]) for i in (0, 1))
        view = SlotView(
            complete=torch.ones(anchors.numel(), dtype=torch.bool, device="cpu").numpy(),
            version=self._version[anchors].numpy(),
            claim_seq=self._claims[anchors].numpy(),
            times_trained=self._times_trained[anchors].numpy(),
            transitions_drawn=self._transitions_drawn[anchors].numpy(),
            priority=self._priority[anchors].numpy(),
        )
        selected = torch.from_numpy(strategy.select(view, count, rng))
        return anchors[selected], starts[selected]

    def draw(
        self, count: int, span: int, stride: int, strategy: ReplaySampler | None, rng: Generator
    ) -> LogicalDraw | None:
        if min(count, span, stride) < 1:
            raise ValueError("logical window count, span and stride must be positive")
        if strategy is not None and strategy.requirements.granularity != "window":
            raise ValueError("window_mode=logical requires a window sampling strategy")
        self._sync()
        if self._complete_count < self.min_complete_slots or not self.table.learner_may_draw(
            count * span
        ):
            return None
        candidates = self._candidates(span, stride)
        if not candidates.total:
            return None
        if strategy is None or type(strategy) is UniformWindows:
            selection = self._uniform_sample(candidates, count, rng)
            if selection is None:
                return None
            anchors, starts = selection
        else:
            try:
                anchors, starts = self._plugin_sample(candidates, count, strategy, rng)
            except NotEnoughUnits:
                return None
        address_slots, inverse = torch.unique(anchors, sorted=True, return_inverse=True)
        fragment, env = address_slots // self.fragment_slots, address_slots % self.fragment_slots
        chain = [address_slots]
        for _ in range(self._depth(span) - 1):
            fragment = self._next.index_select(0, fragment.clamp_min(0))
            chain.append(torch.where(fragment >= 0, fragment * self.fragment_slots + env, -1))
        address_columns = torch.stack(chain, dim=1)
        used_depth = torch.zeros(address_slots.numel(), dtype=torch.int64, device="cpu")
        used_depth.scatter_reduce_(
            0, inverse, (starts + span - 1) // self.horizon + 1, reduce="amax", include_self=True
        )
        used = torch.arange(address_columns.shape[1], device="cpu")[None, :] < used_depth[:, None]
        leased = torch.unique(address_columns.masked_select(used))
        if (
            bool((leased < 0).any())
            or bool((self._status.index_select(0, leased) != Status.COMPLETE).any())
            or bool((self._lease.index_select(0, leased) != 0).any())
            or bool(
                (
                    self._claims.index_select(0, leased)
                    != self._claim.index_select(0, leased // self.fragment_slots)
                ).any()
            )
        ):
            raise RuntimeError("logical candidates changed without an allocator notification")
        # Only addresses covered by this draw's atomic lease may be gathered.
        positions = torch.searchsorted(leased, address_columns)
        permitted = (positions < leased.numel()) & (
            leased.index_select(0, positions.clamp_max(leased.numel() - 1).flatten()).reshape_as(
                address_columns
            )
            == address_columns
        )
        address_columns.masked_fill_(~permitted, self.table.n_slots)
        plan = LogicalDraw(
            anchors.numpy(),
            starts.numpy(),
            span,
            self.horizon,
            inverse.numpy(),
            leased.numpy(),
            self._version.index_select(0, anchors).numpy(),
            address_slots.numpy(),
            address_columns.numpy(),
        )
        self.table.acquire(plan.leased_slots)
        return plan

    def ready(self, span: int, stride: int = 1) -> bool:
        if min(span, stride) < 1:
            raise ValueError("logical window span and stride must be positive")
        self._sync()
        if self._complete_count < self.min_complete_slots:
            return False
        candidates = self._candidates(span, stride)
        if not candidates.total:
            return False
        if not int(self.storage.control[2]):
            return True
        return any(anchors.numel() > 0 for anchors, _ in self._enumerate(candidates))

    def record_leases(self, slots: Tensor, delta: int) -> None:
        """Update block lease totals without a status scan or candidate invalidation."""
        fragments, counts = torch.unique_consecutive(
            slots // self.fragment_slots, return_counts=True
        )
        self.records[:, _Field.LEASES].index_add_(0, fragments, counts * delta)
        self.storage.control[2] += slots.numel() * delta

    def record_draw(self, slots: Tensor) -> None:
        """Count each anchor occurrence without rescanning its physical block."""
        fragments = slots // self.fragment_slots
        self.records[:, _Field.TRAINED].index_add_(0, fragments, torch.ones_like(fragments))

    def account(self, plan: LogicalDraw) -> None:
        if plan.accounted:
            raise RuntimeError("logical draw already accounted")
        self.table.account_draw(plan.anchor_slots, plan.span)
        plan.accounted = True

    def release(self, plan: LogicalDraw) -> None:
        if plan.released:
            raise RuntimeError("logical draw already released")
        self.table.release(plan.leased_slots)
        plan.released = True
