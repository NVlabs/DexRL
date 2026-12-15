"""The slot table — bookkeeping for a buffer whose unit is one env's horizon.

NumPy per-slot columns, with no payloads or locks. A single-process
buffer owns the columns directly (:class:`SlotTable`); a multi-process host
keeps the same columns in shared memory and binds a table over them
(:meth:`SlotTable.over`), calling the same functions under its own lock. So
"which slot is claimed, freed, evicted or gated" is written once — and the
rules that decide it (:class:`~dex_rl.core.retention.Retention`,
:class:`~dex_rl.core.flow_control.FlowControl`) are plugins the table calls, so a
developer extends them here and every host runs them unchanged.

Status machine, through one function only::

    EMPTY --claim--> FILLING --complete--> COMPLETE --free--> EMPTY
                                                   \\--recycle--> FILLING

Counts derive from the status column. A local owner can index blocks with
CPU Torch summaries that reread affected columns at mutation, avoiding full
capacity scans at every draw. Shared-memory hosts use their live columns.

Leases guard a read in flight: a leased slot is never recycled by a claim nor
swept by retention. A reader leases what it selects and releases when its
copy or update is over; the table does not care which process holds the lease.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np
import torch

from dex_rl.buffers.flow import NoFlowControl
from dex_rl.buffers.retention import FreeAfterUse
from dex_rl.buffers.slot_view import SlotView
from dex_rl.core.buffer import NotEnoughUnits
from dex_rl.core.flow_control import FlowControl
from dex_rl.core.plugin import build_plugin
from dex_rl.core.replay_sampler import ReplaySampler
from dex_rl.core.retention import READ_MODES, ZERO_COPY, Retention

if TYPE_CHECKING:
    from dex_rl.buffers.logical_windows import LogicalStorage, LogicalWindowIndex
    from dex_rl.buffers.publication_index import PublicationIndex
    from dex_rl.buffers.slot_index import SlotBlockIndex


class Status(IntEnum):
    """Per-slot lifecycle state, the int8 ``status`` column; the module docstring draws
    the machine."""
    EMPTY = 0
    FILLING = 1
    COMPLETE = 2


_ALLOWED = {
    (Status.EMPTY, Status.FILLING),      # claim
    (Status.FILLING, Status.COMPLETE),   # complete
    (Status.FILLING, Status.EMPTY),      # abandon (writer gave up / died)
    (Status.COMPLETE, Status.EMPTY),     # free
    (Status.COMPLETE, Status.FILLING),   # recycle (claim over a read block)
}

#: The per-slot columns, name -> (dtype, fill). A host that stores them itself
#: must provide exactly these, with these dtypes.
COLUMNS: dict[str, tuple[type, int | float]] = {
    "status": (np.int8, int(Status.EMPTY)),
    "claim_seq": (np.int64, -1),
    "version": (np.int64, 0),
    # int64: a slot under RecycleOldest / KeepUntilStale with heavy replay is read
    # without bound, and an int32 count that wrapped negative made `read = max > 0`
    # False forever — the writer wedged on a block it could never recycle.
    "times_trained": (np.int64, 0),
    "transitions_drawn": (np.int64, 0),
    "priority": (np.float32, 1.0),
    "lease": (np.int32, 0),
}


class Counters:
    """Table-wide scalars, all monotonic. Plain ints here; a shared-memory
    host subclasses and backs each with a property over its own storage.

    ``next_claim_seq``    the claim_seq the next claim stamps (the age key)
    ``inserted``          transitions claimed so far (reserved at claim, so a
                          flow-control gate is exact when writers race it)
    ``trained``           transitions drawn so far
    ``discarded_unread``  slots recycled or swept before any draw touched them
    ``cursor``            next block of the ring allocator
    """

    def __init__(self) -> None:
        """Start every counter at zero; a shared-memory subclass skips this and reads its own
        storage instead."""
        self.next_claim_seq = 0
        self.inserted = 0
        self.trained = 0
        self.discarded_unread = 0
        self.cursor = 0


@dataclass(frozen=True)
class ReplayRules:
    """Retention and flow-control rules for the replay table.

    The two plugins decide how long data stays
    (:class:`Retention`) and what paces the two sides (:class:`FlowControl`).
    They are the ALGORITHM's replay rules — built from ``algo_cfg.replay`` by
    :meth:`from_config` — while the host ``buffer:`` block holds mechanism only
    (capacity, per-update batch, read mode)."""

    retention: Retention = field(default_factory=FreeAfterUse)
    flow: FlowControl = field(default_factory=NoFlowControl)

    #: The rules a bare buffer serves a consumer that has no Algorithm behind it
    #: (raw-horizon consumers, storage tests): read once, then free. PPO and
    #: DAgger's ``REPLAY_DEFAULTS`` point at this same table, so the whole-horizon
    #: default has one owner; algorithms with other needs (OffPolicy) state theirs.
    RAW_CONSUMER_RULES = {"retention": FreeAfterUse.__name__, "flow_control": NoFlowControl.__name__}

    #: Keys of ``algo_cfg.replay`` — the algorithm's replay rules. Two are this
    #: class's (retention / flow_control); the others are read by the algorithm
    #: (sampling) and the buffer (min_complete_slots).
    REPLAY_KEYS = frozenset({"sampling", "retention", "flow_control", "min_complete_slots"})

    @classmethod
    def from_config(cls, replay: Optional[Dict[str, Any]]) -> "ReplayRules":
        """Build from ``algo_cfg.replay`` — ``retention`` / ``flow_control`` as
        bare built-in names or ``{type, ...params}``. A key the caller left out
        means :attr:`RAW_CONSUMER_RULES` for it: algorithms resolve their own
        tables first (``Algorithm.resolve_replay_config``), so on that path every
        key is present. The block's other keys belong to the algorithm and the
        buffer and are left alone; anything else is a config error."""
        replay = dict(replay or {})
        unknown = set(replay) - cls.REPLAY_KEYS
        if unknown:
            raise ValueError(
                f"algo_cfg.replay has unknown key(s) {sorted(unknown)}; it takes "
                f"{sorted(cls.REPLAY_KEYS)}. A plugin's parameters live inside its block, "
                f"e.g. retention: {{type: KeepKUses, k: 2}}.")
        return cls(
            retention=build_plugin(replay.get("retention"), base=Retention, default=FreeAfterUse,
                                   block="algo_cfg.replay.retention"),
            flow=build_plugin(replay.get("flow_control"), base=FlowControl, default=NoFlowControl,
                              block="algo_cfg.replay.flow_control"))

    @property
    def retaining(self) -> bool:
        """True when ``retention`` keeps slots after a read, so a round can be read again."""
        return self.retention.retains


class SlotTable:
    """Per-slot columns plus the transitions and decisions over them.

    ``n_slots`` rows. Every state change goes through :meth:`_transition`, which
    checks the edge is one the machine allows. Block-granular helpers take
    ``k`` (slots per block) and treat the table as aligned blocks of ``k``;
    ``within`` restricts them to a slice of slots (a host's shard), and the
    indices they return are block indices relative to that slice.

    Args:
        n_slots:      Rows.
        horizon:      Transitions per slot (T) — the slots↔transitions rate.
        replay_rules: Retention + flow control.
        round_slots:  One horizon from every writer, in slots; sizes flow
                      control's tolerance.
        learner_read: ``zero_copy`` (a read leases its slots for the whole
                      update) or ``copy_out`` (one copy long); retention's
                      victim rule keys on it.
    """

    def __init__(self, n_slots: int, horizon: int, replay_rules: ReplayRules, *, round_slots: int,
                 learner_read: str = ZERO_COPY) -> None:
        """Allocate fresh ``COLUMNS`` for ``n_slots`` rows and bind them; this table owns its
        arrays (``over`` binds a host's instead)."""
        if n_slots < 1:
            raise ValueError(f"n_slots={n_slots} must be >= 1")
        columns = {name: np.full(n_slots, fill, dtype=dtype) for name, (dtype, fill) in COLUMNS.items()}
        self._bind(columns, Counters(), horizon, replay_rules, round_slots, learner_read)
        self._shared = False

    @classmethod
    def over(cls, columns: dict[str, np.ndarray], counters: Counters, horizon: int,
             replay_rules: ReplayRules, *, round_slots: int, learner_read: str = ZERO_COPY) -> "SlotTable":
        """A table over columns the caller owns (shared memory, typically).
        The arrays are used in place, never copied."""
        table = cls.__new__(cls)
        table._bind(columns, counters, horizon, replay_rules, round_slots, learner_read)
        table._shared = True
        return table

    def _bind(self, columns: dict[str, np.ndarray], counters: Counters, horizon: int,
              replay_rules: ReplayRules, round_slots: int, learner_read: str) -> None:
        """Attach columns and counters, checking the geometry, that ``learner_read`` is a
        read mode the retention rule allows, and that ``columns`` are exactly ``COLUMNS``
        with their dtypes and one shared length. Indices and the strategy start unbound."""
        if horizon < 1:
            raise ValueError(f"horizon={horizon} must be >= 1")
        if round_slots < 1:
            raise ValueError(f"round_slots={round_slots} must be >= 1")
        if learner_read not in READ_MODES:
            raise ValueError(f"learner_read={learner_read!r}; must be one of {sorted(READ_MODES)}")
        if learner_read not in replay_rules.retention.legal_reads:
            raise ValueError(
                f"{type(replay_rules.retention).__name__} declares legal_reads="
                f"{sorted(replay_rules.retention.legal_reads)}; learner_read={learner_read!r} is not one.")
        if set(columns) != set(COLUMNS):
            raise ValueError(
                f"slot columns must be exactly {sorted(COLUMNS)}; got {sorted(columns)}")
        n = columns["status"].shape[0]
        for name, (dtype, _) in COLUMNS.items():
            col = columns[name]
            if col.ndim != 1 or col.shape[0] != n or col.dtype != np.dtype(dtype):
                raise ValueError(
                    f"column {name!r} must be 1-D {np.dtype(dtype).name} of length {n}; "
                    f"got shape {col.shape} dtype {col.dtype}")
        self.horizon = int(horizon)
        self.round_slots = int(round_slots)
        self.learner_read = learner_read
        self.replay_rules = replay_rules
        self.counters = counters
        # The consumer's strategy once bound (see :meth:`bind_strategy`); its
        # ``selectable`` mask refines never-evict-unread to never-evict-unread-
        # AND-still-selectable, so a gate never waits on a read it prevents.
        self.strategy = None
        self.logical: LogicalWindowIndex | None = None
        self.publications: PublicationIndex | None = None
        self._block_index: SlotBlockIndex | None = None
        self._columns = columns
        self.status: np.ndarray = columns["status"]
        self.claim_seq: np.ndarray = columns["claim_seq"]
        self.version: np.ndarray = columns["version"]
        self.times_trained: np.ndarray = columns["times_trained"]
        self.transitions_drawn: np.ndarray = columns["transitions_drawn"]
        self.priority: np.ndarray = columns["priority"]
        self.lease: np.ndarray = columns["lease"]
        self._lease_tensor = torch.from_numpy(self.lease)

    # -- derived facts ------------------------------------------------------

    @property
    def n_slots(self) -> int:
        """Rows in the table: the host's ``capacity_slots``, fixed at construction."""
        return int(self.status.shape[0])

    def count(self, status: Status, within: Optional[slice] = None) -> int:
        """Slots in ``status`` over ``within`` (a slice) or the whole table.

        A whole-table count comes from the process-private block index when one exists,
        else from a status-column scan; under logical windows the whole-table COMPLETE count
        is the index's incremental total, and ``free`` / ``abandon`` keep it equal to a scan
        by refusing partial fragments.
        """
        if status == Status.COMPLETE and within is None and self.logical is not None:
            return self.logical.complete_count
        if self._block_index is not None and within is None:
            return int(self._block_index.counts[int(status)].sum())
        return int((self.status[_span(within)] == status).sum())

    def index_blocks(self, block_size: int) -> None:
        """Index locally owned columns, refreshing only blocks changed here.

        A shared-memory host has other writers; its columns cannot be cached
        in one process without a shared invalidation protocol.
        """
        if self._shared:
            raise ValueError("a shared slot table cannot use a process-private block index")
        if self.logical is not None:
            raise ValueError("a logical table already indexes its allocation blocks")
        self._blocks(block_size, None)
        if self._block_index is not None:
            if self._block_index.block_size != block_size:
                raise ValueError("slot table already indexes a different block size")
            return
        from dex_rl.buffers.slot_index import SlotBlockIndex
        self._block_index = SlotBlockIndex(self, block_size)

    def index_publications(self, index: PublicationIndex) -> None:
        """Bind publication tracking before local collection, or over shared state."""
        if index.n_slots != self.n_slots:
            raise ValueError("publication index must cover every table slot")
        if self.publications is not None and self.publications is not index:
            raise ValueError("slot table already has a publication index")
        if not self._shared and self.publications is None and self.count(Status.COMPLETE):
            raise ValueError("enable publication tracking before collecting data")
        self.publications = index

    def read_publications(self, cursor: int, *, within: slice | None = None,
                          whole_rounds: int | None = None) -> tuple[int, torch.Tensor]:
        """Select new resident publications; shared hosts lease inside the same lock.

        ``whole_rounds=N`` asks that the publications form whole rounds of ``N``
        grid-aligned slots (:func:`round_ranges`) -- what a reader folding them to
        per-env time series needs -- and raises ``ValueError`` otherwise: on a sharded host
        a shard boundary inside a round, or slots freed outside a whole round (no built-in
        retention rule does that on this path). Checked here, before any lease, so both
        hosts share one definition of a whole round.
        """
        if self.publications is None:
            raise RuntimeError("publication tracking is not enabled for this buffer")
        next_cursor, slots = self.publications.select_since(
            cursor, torch.from_numpy(self.status), within=within)
        if whole_rounds is not None and slots.numel():
            widths = [stop - start for start, stop in round_ranges(slots, whole_rounds)]
            if any(width != whole_rounds for width in widths):
                raise ValueError(
                    f"read_since(rounds=True) folds whole rounds of {whole_rounds} slots, but the "
                    f"publications since cursor {cursor} span rounds of {widths} slots and cannot "
                    f"be folded to per-env order: on a sharded host a shard boundary falls inside a "
                    f"round (slots_per_shard must be a multiple of the round), or slots were freed "
                    f"outside a whole round (SlotTable.free, a custom plugin -- no built-in "
                    f"retention rule frees part of a round on this path).")
        return next_cursor, slots

    def index_logical(self, storage: LogicalStorage, *, min_complete_slots: int = 1) -> LogicalWindowIndex:
        """Bind trajectory metadata to this table's mutation boundary."""
        from dex_rl.buffers.logical_windows import LogicalWindowIndex

        if self.logical is not None or self._block_index is not None:
            raise ValueError("slot table already has an index")
        self.logical = LogicalWindowIndex(self, storage=storage, min_complete_slots=min_complete_slots)
        return self.logical

    def uniform_slots(self, count: int, rng: np.random.Generator) -> np.ndarray:
        """Uniform drawable slots, without expanding an indexed block pool."""
        if self._block_index is not None:
            return self._block_index.uniform_slots(count, rng).numpy()
        pool = self.view().drawable()
        if not pool.size:
            raise NotEnoughUnits("UniformWindows: 0 unit(s) available, 1 requested")
        return rng.choice(pool, size=count, replace=True)

    def complete_mask(self, within: Optional[slice] = None) -> np.ndarray:
        """Fresh bool array over ``within``: True on COMPLETE slots, leased or not."""
        return self.status[_span(within)] == Status.COMPLETE

    def view(self, within: Optional[slice] = None) -> SlotView:
        """The live ``SlotView`` over ``within``: columns aliased, masks computed, nothing
        copied (``Buffer.metadata`` copies)."""
        s = _span(within)
        return SlotView(
            complete=self.status[s] == Status.COMPLETE, version=self.version[s],
            claim_seq=self.claim_seq[s], times_trained=self.times_trained[s],
            transitions_drawn=self.transitions_drawn[s], priority=self.priority[s],
            leased=self.lease[s] != 0)

    def _blocks(self, k: int, within: Optional[slice]) -> tuple[slice, int]:
        """Resolve ``within`` and check its slots tile blocks of ``k``; returns the slice and
        the block count."""
        s = _span(within)
        n = self.status[s].shape[0]
        if k < 1 or n % k:
            raise ValueError(f"{n} slots do not tile blocks of {k}")
        return s, n // k

    def complete_blocks(self, k: int, within: Optional[slice] = None) -> np.ndarray:
        """Blocks whose slots are all COMPLETE, oldest claim first."""
        if self._block_index is not None and within is None and k == self._block_index.block_size:
            return self._block_index.complete_blocks().numpy()
        s, nb = self._blocks(k, within)
        status = self.status[s].reshape(nb, k)
        full = np.flatnonzero((status == Status.COMPLETE).all(axis=1))
        seq = self.claim_seq[s].reshape(nb, k)[:, 0]
        return full[np.argsort(seq[full], kind="stable")]

    def block_view(self, k: int, within: Optional[slice] = None) -> SlotView:
        """The table at block granularity, for a slot-granular strategy that
        picks whole blocks. A block is drawable when every slot is COMPLETE;
        version and age take the block's oldest slot, training its most-drawn,
        priority the mean."""
        s, nb = self._blocks(k, within)

        def by_block(col: np.ndarray) -> np.ndarray:
            """``col`` over the resolved span as a ``(blocks, k)`` view, one row per block."""
            return col[s].reshape(nb, k)

        return SlotView(
            complete=(by_block(self.status) == Status.COMPLETE).all(axis=1),
            version=by_block(self.version).min(axis=1),
            claim_seq=by_block(self.claim_seq).min(axis=1),
            times_trained=by_block(self.times_trained).max(axis=1),
            transitions_drawn=by_block(self.transitions_drawn).sum(axis=1),
            priority=by_block(self.priority).mean(axis=1, dtype=np.float32),
            leased=(by_block(self.lease) != 0).any(axis=1))

    def bind_strategy(self, strategy) -> None:
        """Record the consumer's :class:`~dex_rl.core.replay_sampler.ReplaySampler` so the
        victim rules can tell dead data (complete, unread, and no longer
        selectable — too many versions behind a ``VersionWindow``) from data
        the learner is still going to read. ``None`` protects every unread block."""
        self.strategy = strategy

    def recyclable_blocks(self, k: int) -> np.ndarray:
        """Mask of blocks a claim may overwrite: all COMPLETE, unleased, and
        either read or dead — no slot in the block is still selectable by the
        bound strategy. "Read" is judged per block: iid window draws touch
        slots unevenly, so requiring every slot trained would starve the
        writer. An unread block the strategy could still select is never
        sacrificed for space: the learner's own progress unblocks the writer."""
        _, nb = self._blocks(k, None)
        if self._block_index is not None and k == self._block_index.block_size:
            complete = (self._block_index.counts[int(Status.COMPLETE)] == k).numpy()
            unleased = (self._block_index.drawable == k).numpy()
            read = self._block_index.read.numpy()
        else:
            complete = (self.status.reshape(nb, k) == Status.COMPLETE).all(axis=1)
            unleased = (self.lease.reshape(nb, k) == 0).all(axis=1)
            read = self.times_trained.reshape(nb, k).max(axis=1) > 0
        if self.strategy is None or not self.strategy.requirements.expires_units:
            return complete & unleased & read
        dead = ~self.strategy.selectable(self.view()).reshape(nb, k).any(axis=1)
        return complete & unleased & (read | dead)

    def oldest_recyclable_block(self, k: int) -> Optional[int]:
        """Natural eviction: the recyclable block with the oldest claim, or
        None meaning "no claimable unit NOW" — a fact about the table, not a
        decision. What follows is the host's: the single-process
        :class:`~dex_rl.buffers.slot_buffer.SlotBuffer` RAISES ``NotEnoughUnits``
        (a blocking wait in one thread would deadlock the very learner whose
        read must release the block); dex_scale's multi-process host WAITS in
        its poll loop with a timeout and stale-lease reclaim. Neither may be
        "fixed" into the other."""
        recyclable = np.flatnonzero(self.recyclable_blocks(k))
        if not recyclable.size:
            return None
        seq = self.claim_seq.reshape(-1, k)[:, 0]
        return int(recyclable[np.argmin(seq[recyclable])])

    def cursor_block_if_recyclable(self, k: int) -> Optional[int]:
        """Ring allocation: the block at the cursor if it is COMPLETE and
        unleased — read or not. A claim waits on its own block rather than
        skipping ahead, so age order stays address order, and the wait is
        bounded by one copy; unread data the cursor reaches is sacrificed
        (counted in ``counters.discarded_unread`` by :meth:`claim`). This is
        the ``copy_out`` contract; never-evict-unread is the zero_copy natural
        variant's. Advances the cursor when it hands the block out."""
        _, nb = self._blocks(k, None)
        b = int(self.counters.cursor) % nb
        block = slice(b * k, (b + 1) * k)
        complete = (self.status[block] == Status.COMPLETE).all()
        if not complete or (self.lease[block] != 0).any():
            return None
        self.counters.cursor = (b + 1) % nb
        return b

    # -- the one transition -------------------------------------------------

    def _transition(self, slots: np.ndarray, new: Status) -> None:
        """The only writer of the ``status`` column: refuse an edge the machine forbids,
        then refresh the block index for the touched blocks."""
        old = self.status[slots]
        for o in np.unique(old):
            if (Status(int(o)), new) not in _ALLOWED:
                raise RuntimeError(
                    f"illegal slot transition {Status(int(o)).name} -> {new.name} on "
                    f"slot(s) {slots[old == o].tolist()}")
        self.status[slots] = new
        if self._block_index is not None:
            self._block_index.refresh_status(slots)

    # -- write side -----------------------------------------------------------

    def claim_block(self, num_slots: int, policy_version: int, *, worker_id: int = 0,
                    order: np.ndarray | None = None) -> tuple[np.ndarray, int]:
        """Select and claim one aligned writer range; the host supplies its lock or pacing."""
        self._blocks(num_slots, None)
        if not self.writer_may_claim(num_slots * self.horizon):
            raise NotEnoughUnits("flow control: inserts are ahead of training")
        if self.logical is None:
            block = self.claimable_block(num_slots, order)
        else:
            block = self.logical.claimable_block(num_slots)
        slots = np.arange(block * num_slots, (block + 1) * num_slots, dtype=np.int64)
        sequence = self.claim(slots, policy_version, worker_id=worker_id)
        return slots, sequence

    def first_empty_block(self, k: int, order: Optional[np.ndarray] = None) -> Optional[int]:
        """The first all-EMPTY block in ``order`` (ascending when None), or None."""
        _, nb = self._blocks(k, None)
        if self._block_index is not None and k == self._block_index.block_size:
            empty = (self._block_index.counts[int(Status.EMPTY)] == k).numpy()
        else:
            empty = (self.status.reshape(nb, k) == Status.EMPTY).all(axis=1)
        candidates = np.arange(nb) if order is None else np.asarray(order)
        hits = candidates[empty[candidates]]
        return int(hits[0]) if hits.size else None

    def cursor_block_if_empty(self, k: int) -> Optional[int]:
        """Ring allocation over EMPTY space: the block at the cursor if it is
        all EMPTY, advancing the cursor — so address order stays age order
        even before the pool has ever filled."""
        _, nb = self._blocks(k, None)
        b = int(self.counters.cursor) % nb
        if not (self.status[b * k:(b + 1) * k] == Status.EMPTY).all():
            return None
        self.counters.cursor = (b + 1) % nb
        return b

    def claimable_block(self, k: int, order: Optional[np.ndarray] = None) -> int:
        """Index of an aligned block a claim may take. The retention rule
        names the EMPTY block (:meth:`Retention.empty_block` — first in
        ``order`` by default, the cursor for a ring), else its victim rule
        names a COMPLETE block to overwrite — age beats locality because a
        recycle destroys data. Raises ``NotEnoughUnits`` when the pool cannot
        make room right now. That is the table's whole verdict; the host owns
        what happens next — the single-process SlotBuffer lets it propagate
        (one thread cannot wait on its own future read), the dex_scale host
        catches it and polls with a timeout (see :meth:`oldest_recyclable_block`)."""
        self._blocks(k, None)
        retention = self.replay_rules.retention
        block = retention.empty_block(self, k, order, self.learner_read)
        if block is not None:
            return int(block)
        if not retention.has_victim_rule:
            raise NotEnoughUnits(
                f"no EMPTY block and {type(retention).__name__} frees only at consume")
        victim = retention.victim(self, k, self.learner_read)
        if victim is None:
            raise NotEnoughUnits(
                f"{type(retention).__name__}: no block may be recycled yet (leased, filling, "
                f"or never drawn from)")
        return int(victim)

    def claim(self, slots: np.ndarray, policy_version: int, *, worker_id: int = 0) -> int:
        """Slots become FILLING for ``policy_version``; returns the claim_seq
        stamped on them (monotonic, the age key). An overwritten slot is a new
        unit: its draw history starts over."""
        if self.logical is not None:
            self.logical.validate_claim(slots)
        if (self.lease[slots] != 0).any():
            raise RuntimeError(f"claim over leased slot(s) {slots[self.lease[slots] != 0].tolist()}")
        recycled = self.status[slots] == Status.COMPLETE
        unread = int((recycled & (self.times_trained[slots] == 0)).sum())
        self._transition(slots, Status.FILLING)
        seq = self.counters.next_claim_seq
        self.counters.next_claim_seq = seq + 1
        self.claim_seq[slots] = seq
        self.version[slots] = policy_version
        self.times_trained[slots] = 0
        if self._block_index is not None:
            self._block_index.refresh_read(slots)
        self.transitions_drawn[slots] = 0
        self.priority[slots] = 1.0
        self.counters.inserted += slots.size * self.horizon
        self.counters.discarded_unread += unread
        if self.logical is not None:
            self.logical.record_claim(slots, seq, worker_id)
        return seq

    def complete(self, slots: np.ndarray, policy_version: Optional[int] = None) -> None:
        """FILLING -> COMPLETE. A writer that learns its policy version only
        after claiming (it syncs weights between claim and fill) restamps it here."""
        if self.logical is not None:
            self.logical.validate_claim(slots)
        self._transition(slots, Status.COMPLETE)
        if policy_version is not None:
            self.version[slots] = policy_version
        if self.logical is not None:
            self.logical.record_status(slots)

        if self.publications is not None:
            self.publications.publish(torch.as_tensor(slots, dtype=torch.int64, device="cpu"))

    def abandon(self, slots: np.ndarray) -> None:
        """FILLING slots back to EMPTY without data: the writer gave up."""
        if self.logical is not None:
            self.logical.validate_release(slots)
        self._transition(slots, Status.EMPTY)
        # claim() counted these transitions as inserted; the clamp covers a
        # pre-clear claim retired after reset() zeroed the counters.
        self.counters.inserted = max(0, int(self.counters.inserted) - len(slots) * self.horizon)
        if self.logical is not None:
            self.logical.record_status(slots)

    def free(self, slots: np.ndarray) -> None:
        """COMPLETE slots back to EMPTY outside any read (an administrative
        release); a leased slot is someone's read and cannot be freed."""
        if (self.lease[slots] != 0).any():
            raise RuntimeError(f"free of leased slot(s) {slots[self.lease[slots] != 0].tolist()}")
        if self.logical is not None:
            self.logical.validate_release(slots)
        self._transition(slots, Status.EMPTY)
        if self.logical is not None:
            self.logical.record_status(slots)

    def reset(self) -> np.ndarray:
        """Retire unleased residency, preserving writers' FILLING claims for host fencing."""
        retired = np.flatnonzero(self.status != Status.FILLING)
        if (self.lease[retired] != 0).any():
            raise RuntimeError("reset refused: slots are still leased")
        for name, (_, fill) in COLUMNS.items():
            self._columns[name][retired] = fill
        if self._block_index is not None:
            self._block_index.refresh_status(retired)
            self._block_index.refresh_read(retired)
        if self.logical is not None:
            self.logical.reset()
        self.counters.next_claim_seq = 0
        self.counters.inserted = 0
        self.counters.trained = 0
        self.counters.discarded_unread = 0
        self.counters.cursor = 0
        return retired

    # -- read side ------------------------------------------------------------

    def select_blocks(self, run: int, block: int, strategy: ReplaySampler | None,
                      rng: np.random.Generator, *, within: slice | None = None) -> np.ndarray:
        """Choose whole-horizon blocks without acquiring leases or accounting a draw."""
        from dex_rl.buffers.sampling import LeastTrainedFirst, OldestFirst

        if run < 1 or block < 1 or run % block:
            raise ValueError("a whole-horizon read must contain a positive whole number of blocks")
        if strategy is None:
            strategy = LeastTrainedFirst() if self.replay_rules.retaining else OldestFirst()
        if strategy.requirements.granularity != "slot":
            raise ValueError(f"{type(strategy).__name__} draws windows; a whole-horizon read needs a slot strategy")
        if not self.learner_may_draw(run * self.horizon, within):
            raise NotEnoughUnits("flow control: draws are ahead of inserts")
        start, _, step = _span(within).indices(self.n_slots)
        if step != 1:
            raise ValueError("replay selection requires a contiguous slot range")
        _, nb = self._blocks(block, within)
        chosen = validate_slot_ids(strategy.select(self.block_view(block, within), run // block, rng), nb, strategy)
        return (chosen[:, None] * block + np.arange(block)[None, :] + start).reshape(-1)

    def select_windows(self, count: int, span: int, strategy: ReplaySampler | None,
                       rng: np.random.Generator, *, within: slice | None = None) -> np.ndarray:
        """Choose in-slot anchors; local and shared hosts use the same sampling semantics."""
        from dex_rl.buffers.sampling import UniformWindows

        if count < 1 or span < 1:
            raise ValueError("window count and span must be positive")
        if strategy is None:
            strategy = UniformWindows()
        if strategy.requirements.granularity != "window":
            raise ValueError(f"{type(strategy).__name__} draws whole slots; a window read needs a window strategy")
        if not self.learner_may_draw(count * span, within):
            raise NotEnoughUnits("flow control: draws are ahead of inserts")
        if within is None and type(strategy) is UniformWindows:
            return self.uniform_slots(count, rng)
        start, stop, step = _span(within).indices(self.n_slots)
        if step != 1:
            raise ValueError("replay selection requires a contiguous slot range")
        # Ids are checked against the sampler's own view (the shard window on a
        # shared host) before the offset; an in-table id outside the view would
        # still wrap or assert on the GPU gather.
        chosen = validate_slot_ids(strategy.select(self.view(within), count, rng), stop - start, strategy)
        return chosen + start

    def write_priorities(self, slots, priorities) -> None:
        """Validate and update CPU sampling priorities."""
        slots = np.asarray(slots, dtype=np.int64).reshape(-1)
        priorities = np.asarray(priorities, dtype=np.float32).reshape(-1)
        if priorities.shape != slots.shape:
            raise ValueError(f"write_priorities: {slots.size} slot(s) but {priorities.size} priority value(s)")
        if slots.size and (slots.min() < 0 or slots.max() >= self.n_slots):
            raise IndexError(f"write_priorities: slot index out of range for {self.n_slots} slots")
        if not np.isfinite(priorities).all() or (priorities < 0).any():
            raise ValueError("write_priorities: priorities must be finite and >= 0")
        self.priority[slots] = priorities

    def acquire(self, slots: np.ndarray) -> None:
        """Lease ``slots`` for a read in flight (one lease per occurrence)."""
        indices = torch.from_numpy(slots)
        self._lease_tensor.index_add_(0, indices, torch.ones_like(indices, dtype=torch.int32))
        if self._block_index is not None:
            self._block_index.refresh_leases(slots)
        if self.logical is not None:
            self.logical.record_leases(indices, 1)

    def release(self, slots: np.ndarray) -> None:
        """End one lease per occurrence of ``slots``: the reader's copy or update is over.

        A release below zero (a reader releasing after a host sweep) is undone and
        raised so the column and both mirrors stay consistent."""
        indices = torch.from_numpy(slots)
        delta = torch.full_like(indices, -1, dtype=torch.int32)
        self._lease_tensor.index_add_(0, indices, delta)
        # A release below zero (a reader releasing after a host sweep) must leave the
        # column and both mirrors untouched; undoing the add costs no sort, unlike
        # counting duplicates up front, and nothing reads the column outside the lock.
        short = self._lease_tensor.index_select(0, indices) < 0
        if bool(short.any()):
            self._lease_tensor.index_add_(0, indices, delta.neg())
            raise RuntimeError(
                f"lease released below zero on slot(s) {np.unique(slots[short.numpy()]).tolist()}")
        if self._block_index is not None:
            self._block_index.refresh_leases(slots)
        if self.logical is not None:
            self.logical.record_leases(indices, -1)

    def sweep_leases(self, within: Optional[slice] = None) -> np.ndarray:
        """Release every lease in ``within`` (the whole table by default): the
        reader that held them is gone. Leases carry no owner, so the host
        decides when a range has no bound reader; FILLING slots are writers'
        and are not touched. Returns the slots that were leased."""
        s = _span(within)
        start, _, step = s.indices(self.n_slots)
        if step != 1:
            raise ValueError("sweep_leases requires a contiguous slot range")
        if (self.lease[s] < 0).any():
            raise RuntimeError("lease column below zero: the slot table is corrupt")
        leased = np.flatnonzero(self.lease[s] != 0) + start
        if leased.size:
            # One occurrence per outstanding lease so release() keeps the block
            # and logical mirrors consistent through their existing bookkeeping.
            self.release(np.repeat(leased, self.lease[leased]))
        return leased

    def account_draw(self, slots: np.ndarray, transitions_each: int) -> None:
        """A draw touched ``slots``; duplicates count once per occurrence."""
        np.add.at(self.times_trained, slots, 1)
        np.add.at(self.transitions_drawn, slots, transitions_each)
        self.counters.trained += slots.size * transitions_each
        if self._block_index is not None:
            self._block_index.account_draw(slots)
        if self.logical is not None:
            self.logical.record_draw(torch.from_numpy(slots))

    def consume(self, slots: np.ndarray) -> np.ndarray:
        """Post-train bookkeeping for whole-horizon reads of leased slots: the
        read drew every transition of each slot (one full pass), the lease
        ends, then retention decides what goes back to EMPTY. Returns the
        freed slots."""
        self.account_draw(slots, self.horizon)
        self.release(slots)
        freed = np.asarray(self.replay_rules.retention.frees(slots, self), dtype=np.int64)
        if freed.size:
            if (self.lease[freed] != 0).any():
                raise RuntimeError(
                    f"{type(self.replay_rules.retention).__name__}.frees named leased slot(s) "
                    f"{freed[self.lease[freed] != 0].tolist()}")
            self.counters.discarded_unread += int((self.times_trained[freed] == 0).sum())
            if self.logical is not None:
                self.logical.validate_release(freed)
            self._transition(freed, Status.EMPTY)
            if self.logical is not None:
                self.logical.record_status(freed)
        return freed

    # -- flow control ---------------------------------------------------------

    def writer_may_claim(self, claim_transitions: int) -> bool:
        """Flow control's verdict on a claim of ``claim_transitions``; the host decides
        whether a refusal waits or raises."""
        return self.replay_rules.flow.writer_may_claim(self, claim_transitions)

    def learner_may_draw(self, draw_transitions: int, within: Optional[slice] = None) -> bool:
        """Flow control's verdict on a draw of ``draw_transitions`` in ``within``; the
        ``select_*`` paths raise ``NotEnoughUnits`` on a refusal."""
        return self.replay_rules.flow.learner_may_draw(self, draw_transitions, within)


def round_ranges(slots: torch.Tensor, n: int) -> list[tuple[int, int]]:
    """Split published ``slots`` (CPU, publication order) into ``(start, stop)`` ranges that
    never cross a gap or an ``n``-grid boundary: with claims grid-aligned at multiples of
    ``n``, a range of width ``n`` is one whole round, anything narrower a partial one."""
    split = ((slots[1:] != slots[:-1] + 1) | (slots[1:] // n != slots[:-1] // n))
    starts = torch.cat((slots[:1], slots[1:][split])).tolist()
    stops = torch.cat((slots[:-1][split] + 1, slots[-1:] + 1)).tolist()
    return list(zip(starts, stops))


def _span(within: Optional[slice]) -> slice:
    """``within`` as a slice; the whole table when None."""
    return slice(None) if within is None else within


def validate_slot_ids(slots: np.ndarray, n_slots: int, sampler: ReplaySampler) -> np.ndarray:
    """Refuse slot ids a sampler returned outside its view, on the host.

    An invalid id reaches the payload gather on the GPU as an asynchronous
    device fault that whatever kernel or NCCL watchdog runs next reports, far
    from its cause. Two numpy reductions over a few thousand ints name the
    plugin instead.
    """
    if not isinstance(slots, np.ndarray) or slots.ndim != 1 or not np.issubdtype(slots.dtype, np.integer):
        raise RuntimeError(f"{type(sampler).__name__}.select must return a flat integer array of slot ids, "
                           f"got {type(slots).__name__} dtype={getattr(slots, 'dtype', None)} shape={getattr(slots, 'shape', None)}")
    if slots.size and (int(slots.min()) < 0 or int(slots.max()) >= n_slots):
        bad = slots[(slots < 0) | (slots >= n_slots)]
        raise RuntimeError(f"{type(sampler).__name__}.select returned slot ids outside [0, {n_slots}): {bad[:8].tolist()}")
    return slots
