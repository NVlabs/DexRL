"""Local implementation of the core Buffer contract.

A slot is one env's horizon of ``T`` steps. Storage is ``[T, S, *shape]`` with
``S = capacity_slots``. One *round* is one horizon from every env —
``slots_per_round`` (= ``num_envs``) slots — claimed, filled and completed as
an aligned block, so a whole-horizon read is a zero-copy slice; capacity and
per-update consumption are therefore stated in slots and must be whole rounds.

What differs between algorithms is configuration, not class: PPO is
``capacity_slots == slots_per_round`` (one round: lockstep) with
:class:`~dex_rl.buffers.retention.FreeAfterUse` — today's on-policy buffer as a
setting; SAC keeps many rounds under
:class:`~dex_rl.buffers.retention.RecycleOldest` and draws windows within
slots by default, across linked fragments with ``window_mode="logical"``,
or from per-field trailing context with ``window_mode="trailing"``.
The per-slot :class:`~dex_rl.buffers.slot_table.SlotTable` is the
same bookkeeping dex_scale hosts in shared memory for its multi-process backing.

Write path (one writer locally)::

    h = buf.begin_rollout(policy_version)             # claims one round
    buf.add_timestep(h, **every_declared_per_step_key)  # T times
    buf.set_batch_tensor(h, "terminal_obs", v)          # declared boundary fields
    buf.end_rollout(h)                                  # publish, or wait for declared tails

Read path::

    with buf.acquire() as batch:        # oldest complete rounds, released on exit
        batch.flat(extra) / batch.windows(seq_length, extra) / batch.data / batch.meta

Every write is checked: undeclared key, missing key, wrong shape or dtype,
wrong device, a step count that is not ``T``, a boundary field never written,
a policy version that goes backwards — each raises where it happens.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from dex_rl.buffers.compose import (
    check_window_retention,
    probe_window_starts,
    validate_replay_intake,
)
from dex_rl.buffers.publication_index import PublicationIndex
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.buffers.slot_table import ReplayRules, SlotTable, Status, round_ranges
from dex_rl.buffers.slot_view import SlotView
from dex_rl.core.buffer import (
    META_COLUMNS,
    Batch,
    Buffer,
    NotEnoughUnits,
    RolloutHandle,
)
from dex_rl.core.replay_sampler import ReplaySampler
from dex_rl.core.types import (
    TensorSpec,
    WindowMode,
    is_int_at_least,
    spec_dtype,
    validate_window_mode,
)

_SAMPLING_STREAM = 0x5107B0FF   # fixed mix-in so the buffer's RNG is not torch's own stream


#: The host ``buffer:`` block — mechanism only. The replay rules (sampling,
#: retention, flow control, intake threshold) is ``algo_cfg.replay``.
BUFFER_KEYS = ("capacity_slots", "batch_slots", "learner_read", "window_mode")
_MOVED_TO_REPLAY = ("retention", "flow_control", "min_complete_slots", "sampling")


def split_buffer_block(block: dict[str, int | str | None] | None) -> tuple[int | None, int | None, str, WindowMode]:
    """``(capacity_slots, batch_slots, learner_read, window_mode)`` from the host block,
    refusing keys that are not mechanism — a replay setting here names its home."""
    block = dict(block or {})
    retired = {"logical_windows", "trailing_windows"}.intersection(block)
    if retired:
        raise ValueError(f"buffer keys {sorted(retired)} were replaced by window_mode: default | logical | trailing")
    window_mode = validate_window_mode(block.get("window_mode", "default"))
    moved = [k for k in _MOVED_TO_REPLAY if k in block]
    if moved:
        raise ValueError(
            f"buffer.{moved[0]} is the algorithm's replay rules: write it under "
            f"algo_cfg.replay ({', '.join(_MOVED_TO_REPLAY)}); the buffer block is mechanism "
            f"only ({', '.join(BUFFER_KEYS)}).")
    unknown = set(block) - set(BUFFER_KEYS)
    if unknown:
        raise ValueError(f"buffer block has unknown key(s) {sorted(unknown)}; it takes {list(BUFFER_KEYS)}.")
    cap = block.get("capacity_slots")
    batch = block.get("batch_slots")
    return (None if cap is None else int(cap), None if batch is None else int(batch),
            str(block.get("learner_read", "zero_copy")), window_mode)


class SlotBuffer(Buffer):
    """Slot-based rollout/replay storage; see the module docstring.

    Args:
        horizon:          Steps per slot (``T``).
        slots_per_round:  Envs writing in lockstep (``N``); one round = N slots.
        device:           Torch device for all storage.
        capacity_slots:   Slots resident at once; a multiple of ``slots_per_round``
                          (one round = ``slots_per_round`` slots). Absent = one
                          round, the on-policy lockstep.
        batch_slots:      Slots one :meth:`acquire` hands over per update; a
                          multiple of ``slots_per_round``, at most
                          ``capacity_slots``. Absent = one round. Slot-granular
                          consumers only (a window learner's draw size is
                          ``algo_cfg.batch_size``).
        min_complete_slots: ``algo_cfg.replay.min_complete_slots`` — COMPLETE
                          slots required before the learner may draw (intake,
                          not pacing: once met, flow control paces and retention
                          decides residency). Window-granular consumers only;
                          :meth:`ready_to_draw` reads it.
        replay_rules:     Retention / flow control; default is free-after-use
                          with no flow control, today's on-policy behaviour.
        learner_read:     ``zero_copy`` — the only mode a single-process buffer
                          has (a read is a view held under lease for the update).
                          The key exists so the ``buffer:`` block reads the same
                          on every host; ``copy_out`` raises here.
        rank:             Distinguishes the sampling stream of each learner rank.
        window_mode:  default (in-slot), logical (cross-slot) or trailing (collector-filled tails).
    """

    def __init__(self, horizon: int, slots_per_round: int, device: str = "cpu",
                 *, capacity_slots: Optional[int] = None, batch_slots: Optional[int] = None,
                 min_complete_slots: Optional[int] = None,
                 replay_rules: Optional[ReplayRules] = None, learner_read: str = "zero_copy",
                 rank: int = 0, window_mode: WindowMode = "default") -> None:
        """Validate the geometry and rules, then build the empty table; payloads wait for
        ``create_from_specs``.

        Every check precedes allocation: ``learner_read`` (a local read holds a view under
        lease), the horizon and round size, ``min_complete_slots`` as window intake against
        ``capacity_slots``, whole-round capacity and batch, and ``window_mode`` against the
        retention rule. The table then gets the index the composition calls for: a
        process-private block index for a retaining non-logical ring, the logical window
        index in ``logical`` mode, and a publication index whenever an intake threshold
        (a window consumer) is configured."""
        self.window_mode = validate_window_mode(window_mode)
        self._trailing_min_span = 1
        if learner_read != "zero_copy":
            raise ValueError(
                f"learner_read={learner_read!r}: the single-process SlotBuffer hands out views "
                f"and holds its lease for the update, which is 'zero_copy'; 'copy_out' is a "
                f"multi-process host's read mode.")
        if horizon < 1:
            raise ValueError(f"horizon={horizon} must be >= 1")
        if slots_per_round < 1:
            raise ValueError(f"slots_per_round={slots_per_round} must be >= 1")
        n = int(slots_per_round)
        capacity_slots = n if capacity_slots is None else int(capacity_slots)
        # Whether the host stated batch_slots: a window-granular consumer must
        # not (its draw size is algo_cfg.batch_size); checked when it binds.
        self._batch_slots_given = batch_slots is not None
        batch_slots = n if batch_slots is None else int(batch_slots)
        if min_complete_slots is not None:
            validate_replay_intake("window", min_complete_slots, capacity_slots=capacity_slots)
        self.min_complete_slots = min_complete_slots
        if capacity_slots < n or capacity_slots % n:
            raise ValueError(
                f"capacity_slots={capacity_slots} must be a positive multiple of "
                f"slots_per_round={n} (one round = one horizon from every env = {n} slots).")
        if batch_slots < n or batch_slots % n or batch_slots > capacity_slots:
            raise ValueError(
                f"batch_slots={batch_slots} must be a multiple of slots_per_round={n} in "
                f"[{n}, capacity_slots={capacity_slots}].")
        self.T = int(horizon)
        self.N = n
        self.device = device
        self.capacity_slots = capacity_slots
        self._batch_slots = batch_slots
        # Rounds are the internal unit of claim / complete / acquire.
        self.capacity_rounds = capacity_slots // n
        self.batch_rounds = batch_slots // n
        self.replay_rules = replay_rules if replay_rules is not None else ReplayRules()
        check_window_retention(self.window_mode, self.replay_rules)
        super().__init__()
        self._closed = False
        self._pre_step_data: dict[str, Tensor] = {}
        # A local read hands out views and holds its lease for the whole update.
        self.table = SlotTable(self.capacity_rounds * self.N, self.T, self.replay_rules,
                               round_slots=self.N, learner_read="zero_copy")
        if self.replay_rules.retaining and self.window_mode != "logical":
            self.table.index_blocks(self.N)
        self._logical = None
        self._logical_draw = None
        self._logical_addresses = None
        self._logical_event = None
        self._read_event: Optional[torch.cuda.Event] = None
        self._logical_min_span = 1
        if self.window_mode == "logical":
            from dex_rl.buffers.logical_windows import LogicalStorage
            self._logical = self.table.index_logical(
                LogicalStorage.allocate(capacity_slots, self.N),
                min_complete_slots=self.min_complete_slots or 1)
        if self.min_complete_slots is not None:
            self.table.index_publications(PublicationIndex.allocate(self.n_slots))
        self._tensors: Dict[str, Tensor] = {}          # per-step  [T, S, *]
        self._snapshots: Dict[str, Tensor] = {}        # custom-time [W, S, *]
        # Write cursor: the round being filled and the next step in it.
        self._round: Optional[int] = None
        self._step = 0
        self._last_version: Optional[int] = None
        self._rounds_completed = 0
        # Rounds the learner holds under acquire(), oldest first.
        self._acquired: list[int] = []
        self._handles: Dict[int, RolloutHandle] = {}
        # Boundary fields (terminal_value, terminal_done, terminal_<obs>, …)
        # belong to the ROUND they close, not to one read: a retained round is
        # acquired more than once and needs them every time. One dict per
        # round; ``_batch_tensors`` (the base class's store) aliases the round
        # being written so the write path stays the Buffer's.
        self._boundary: Dict[int, Dict[str, Tensor]] = {}
        # The whole-horizon consumer's strategy (algo_cfg.replay.sampling at slot
        # granularity), recorded by check_composition; None until an algorithm binds.
        self._consumer_strategy: Optional[ReplaySampler] = None
        # Slot metadata and device-side row sampling have independent streams;
        # neither consumes the policy's Torch RNG. Create the device generator
        # only for a window draw, leaving whole-horizon setup unchanged.
        self._rng = np.random.default_rng([torch.initial_seed() % 2**63, _SAMPLING_STREAM, int(rank)])
        self._window_seed = (torch.initial_seed() + _SAMPLING_STREAM + int(rank)) % 2**63
        self._window_rng: torch.Generator | None = None
        # Training views reused across updates (allocate once, copy_ forever).
        self._caches: Dict[str, Dict[str, Tensor]] = {k: {} for k in ("flat", "flat_rnn", "seq", "seq_rnn")}

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    @property
    def batch_slots(self) -> int:
        """Slots one :meth:`acquire` hands over per update (the ``Buffer`` contract): a multiple of
        ``slots_per_round``, ``slots_per_round`` itself unless the host stated ``batch_slots``."""
        return self._batch_slots

    @property
    def n_slots(self) -> int:
        """``capacity_slots``: the rows this buffer holds at once, fixed at construction."""
        return self.table.n_slots

    @property
    def learner_read(self) -> str:
        """The table's read mode — always ``zero_copy`` on this backing."""
        return self.table.learner_read

    def _ensure_open(self) -> None:
        """Refuse any use after :meth:`close`."""
        if self._closed:
            raise RuntimeError("SlotBuffer is closed")

    def check_composition(self, strategy: Optional[ReplaySampler], consumer_granularity: str,
                          *, min_draw_span: int = 0, staleness_tolerant: bool = False,
                          consumer: Optional[str] = None,
                          specs: Sequence[TensorSpec] | None = None) -> None:
        """Check the pairing, hold the two intake fields to the consumer's
        granularity, and — for a whole-horizon consumer — record the
        slot-granular strategy :meth:`acquire` orders rounds with.

        ``min_complete_slots`` is REQUIRED for a window consumer (it is its
        intake threshold) and FORBIDDEN for a slot one (its intake IS its
        batch); ``batch_slots`` the reverse. ``min_draw_span`` is the algorithm's
        structural minimum in steps (``n_step + 1``, or
        ``burn_in + seq_length + n_step``): the threshold must hold at least one
        full sample, ``min_complete_slots × T >= min_draw_span``.
        ``staleness_tolerant`` is the algorithm's declaration that its loss is
        well-posed on another policy's transitions; see
        :mod:`dex_rl.buffers.compose` rule (f).
        """
        self._ensure_open()
        from dex_rl.buffers.compose import check_composition
        flow = self.replay_rules.flow
        gated: list[str] = []
        if flow.gates_learner or flow.writer_backpressure_is_contract:
            gated.append(type(flow).__name__)
        if strategy is not None and strategy.requirements.gates_learner:
            gated.append(type(strategy).__name__)
        if gated:
            raise ValueError(
                f"single-process SlotBuffer cannot pace {' and '.join(gated)}: gates require "
                "independently scheduled writers and learners. Use NoFlowControl and a "
                "non-gating sampling strategy locally, or use a multi-process host.")
        boundary_keys = self.declared_batch_keys | {
            spec.name for spec in (specs or ()) if not spec.per_timestep and not spec.time_steps}
        check_composition(strategy=strategy, replay_rules=self.replay_rules, learner_read=self.learner_read,
                          consumer_granularity=consumer_granularity,
                          staleness_tolerant=staleness_tolerant, consumer=consumer,
                          window_mode=self.window_mode, boundary_keys=boundary_keys)
        validate_replay_intake(consumer_granularity, self.min_complete_slots,
                              capacity_slots=self.n_slots, horizon=self.T,
                              min_draw_span=min_draw_span, window_mode=self.window_mode)
        if self.window_mode == "trailing":
            length = max(self.trailing_steps.values(), default=0)
            for spec in specs or ():
                length = max(length, spec.trailing_steps)
            if (specs is not None or self.trailing_steps) and length < max(1, min_draw_span - 1):
                raise ValueError("algorithm must declare sufficient TensorSpec.trailing_steps")
            self._check_trailing_capacity(max(length, min_draw_span - 1))
            self._trailing_min_span = min_draw_span
        if self.window_mode == "logical":
            if self.capacity_rounds < (min_draw_span + self.T - 2) // self.T + 1:
                raise ValueError("window_mode=logical capacity cannot hold one training window per environment")
            self._logical_min_span = min_draw_span
        if consumer_granularity == "window":
            if self._batch_slots_given:
                raise ValueError(
                    f"buffer.batch_slots={self.batch_slots} is for slot-granular (whole-horizon) "
                    f"algorithms; a window-granular one draws algo_cfg.batch_size transitions. "
                    f"Remove it.")
            if self.table.publications is None:
                self.table.index_publications(PublicationIndex.allocate(self.n_slots))
            if self._logical is None:
                probe_window_starts(strategy if strategy is not None else UniformWindows(),
                                    max_start=(self.T - 1 if self.window_mode == "trailing" else self.T - min_draw_span),
                                    device=self.device)
        else:
            self._consumer_strategy = strategy
        self.table.bind_strategy(strategy)

    def _check_trailing_capacity(self, length: int) -> None:
        """Refuse a trailing context the ring cannot hold: capacity must cover the rounds
        still receiving tails for ``length`` steps, the intake threshold, and the one
        round being collected."""
        pending = (length + self.T - 1) // self.T
        intake = ((self.min_complete_slots or self.N) + self.N - 1) // self.N
        if self.capacity_rounds < pending + 1 + intake:
            raise ValueError("capacity must hold intake, pending tails and one collecting round")

    @property
    def complete_slots(self) -> int:
        """COMPLETE slots in the table, leased or not."""
        return self.table.count(Status.COMPLETE)

    def ready_to_draw(self) -> bool:
        """COMPLETE slots have reached ``min_complete_slots`` (True when the
        consumer has no threshold, i.e. a whole-horizon one)."""
        self._ensure_open()
        if self._logical is not None:
            return self._logical.ready(self._logical_min_span)
        return self.min_complete_slots is None or self.complete_slots >= self.min_complete_slots

    def create_from_specs(self, specs: Sequence[TensorSpec]) -> None:
        """Record each spec's ``trailing_steps`` before allocating, so ``create_tensor``
        sizes a per-step field ``T + trailing`` rows; a trailing buffer first checks the
        declared context against the consumer's minimum span and the ring capacity."""
        self._ensure_open()
        specs = list(specs)
        trailing_steps = {s.name: s.trailing_steps for s in specs if s.trailing_steps}
        if self.window_mode == "trailing":
            length = max(trailing_steps.values(), default=0)
            if length < max(1, self._trailing_min_span - 1):
                raise ValueError("algorithm must declare sufficient TensorSpec.trailing_steps")
            self._check_trailing_capacity(length)
        self.trailing_steps = trailing_steps
        super().create_from_specs(specs)

    def create_tensor(self, name: str, shape: Tuple,
                      dtype: torch.dtype = torch.float32,
                      time_steps: int = 0) -> None:
        """Declare a field. ``time_steps=0`` → per-step ``[T, S, *shape]``;
        ``time_steps=W`` → ``W`` recurrent-state snapshots per slot, one every
        ``T // W`` steps, written through :meth:`add_state_snapshot`."""
        self._ensure_open()
        if name in self._tensors or name in self._snapshots:
            raise ValueError(f"field {name!r} declared twice")
        if time_steps:
            if self.T % time_steps:
                raise ValueError(
                    f"snapshot field {name!r}: time_steps={time_steps} must divide "
                    f"horizon={self.T} so every window start has a snapshot.")
            self._snapshots[name] = torch.zeros(
                (time_steps, self.n_slots) + tuple(shape), dtype=dtype, device=self.device)
            return
        self._tensors[name] = torch.zeros(
            (self.T + self.trailing_steps.get(name, 0), self.n_slots) + tuple(shape),
            dtype=dtype, device=self.device)

    @property
    def declared_keys(self) -> set:
        """Per-step and snapshot field names (boundary fields are ``declared_batch_keys``)."""
        return set(self._tensors) | set(self._snapshots)

    @property
    def timestep_keys(self) -> set[str]:
        """Per-step field names: what ``add_timestep`` must write and ``gather`` can return."""
        return set(self._tensors)

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def _round_slots(self, round_idx: int) -> slice:
        """The slot slice of round ``round_idx``; rounds are contiguous and aligned to ``N``."""
        return slice(round_idx * self.N, (round_idx + 1) * self.N)

    @property
    def filling(self) -> bool:
        """True while a round has been begun and not yet ended."""
        return self._round is not None

    def begin_rollout(self, policy_version: int) -> RolloutHandle:
        """Claim one round. Raises ``NotEnoughUnits`` — never blocks — when the
        table has no claimable round now: in one process the read that would
        free a round is this same thread's next update, so a wait here is a
        deadlock. A multi-process host waits instead; see
        :meth:`SlotTable.oldest_recyclable_block`."""
        self._ensure_open()
        if self._round is not None:
            raise RuntimeError(
                f"begin_rollout while round {self._round} is still filling "
                f"(step {self._step}/{self.T}); call end_rollout first.")
        if self._last_version is not None and policy_version < self._last_version:
            raise ValueError(
                f"policy_version went backwards: {self._last_version} -> {policy_version}")
        if self._logical_event is not None:
            torch.cuda.current_stream(self.device).wait_event(self._logical_event)
        if self._read_event is not None:
            torch.cuda.current_stream(self.device).wait_event(self._read_event)
        claimed, seq = self.table.claim_block(self.N, int(policy_version))
        round_idx = int(claimed[0]) // self.N
        slots = self._round_slots(round_idx)
        self._round, self._step, self._last_version = round_idx, 0, int(policy_version)
        self._boundary[round_idx] = {}
        self._batch_tensors = self._boundary[round_idx]
        handle = RolloutHandle(slots=slots, claim_seq=seq, owner=0)
        self._handles[round_idx] = handle
        return handle

    def _check_handle(self, handle: RolloutHandle, what: str) -> None:
        """Refuse ``what`` on a closed buffer, outside a round, or under a handle that does
        not name the round being filled."""
        if self._closed:
            raise RuntimeError("SlotBuffer is closed")
        if self._round is None:
            raise RuntimeError(f"{what} before begin_rollout(policy_version)")
        if self._handles.get(self._round) != handle:
            raise RuntimeError(f"{what}: handle {handle} does not name the round being written")

    def pre_step(self, handle: RolloutHandle, observations: dict[str, Tensor] | None = None,
                 dones: Tensor | None = None, **extra: Tensor) -> None:
        """Copy decision inputs before their producers can advance."""
        self._check_handle(handle, "pre_step")
        if self._pre_step_data:
            raise RuntimeError("pre_step called before completing the previous row")
        if self._step >= self.T:
            raise RuntimeError(f"round already holds {self.T} steps; call end_rollout")
        fields = dict(extra)
        if observations is not None:
            fields.update(observations)
        if dones is not None:
            fields["done"] = dones
        self._write_current_step(fields)
        self._pre_step_data = fields

    def post_step(
        self,
        handle: RolloutHandle,
        action: Tensor | None = None,
        reward: Tensor | None = None,
        **extra: Tensor,
    ) -> None:
        """Finish a two-phase row, validating its complete declared field set."""
        self._check_handle(handle, "post_step")
        fields = dict(extra)
        if action is not None:
            fields["action"] = action
        if reward is not None:
            fields["reward"] = reward
        pre_keys, post_keys = set(self._pre_step_data), set(fields)
        missing = self.timestep_keys - (pre_keys | post_keys)
        undeclared = (pre_keys | post_keys) - self.timestep_keys
        duplicate = pre_keys & post_keys
        if missing or undeclared or duplicate:
            raise KeyError(
                f"post_step: missing={sorted(missing)} undeclared={sorted(undeclared)} duplicate={sorted(duplicate)}"
            )
        self._write_current_step(fields)
        self._pre_step_data.clear()
        self._step += 1

    def _write_current_step(self, fields: dict[str, Tensor]) -> None:
        """Copy fields under the already validated current writer handle."""
        slots = self._round_slots(self._round)
        for name, value in fields.items():
            dst = self._tensors[name][self._step, slots]
            self._check_write(name, value, dst)
            dst.copy_(value.detach().reshape(dst.shape).to(dst.dtype))

    def add_timestep(self, handle: RolloutHandle, **tensors: Tensor) -> None:
        """Write step ``t`` of the round ``handle`` names. Must carry exactly the
        declared per-step keys — a missing one would stay zero forever."""
        self._check_handle(handle, "add_timestep")
        if self._pre_step_data:
            raise RuntimeError("add_timestep cannot overwrite an unfinished pre_step row")
        if self._step >= self.T:
            raise RuntimeError(f"round already holds {self.T} steps; call end_rollout")
        missing = self.timestep_keys - set(tensors)
        extra = set(tensors) - self.timestep_keys
        if missing or extra:
            raise KeyError(
                f"add_timestep must write exactly the declared per-step keys; "
                f"missing={sorted(missing)} undeclared={sorted(extra)}")
        slots = self._round_slots(self._round)
        for name, value in tensors.items():
            dst = self._tensors[name][self._step, slots]
            self._check_write(name, value, dst)
            dst.copy_(value.detach().reshape(dst.shape).to(dst.dtype))
        self._step += 1

    def _claim_is_filling(self, handle: RolloutHandle) -> bool:
        """True while every slot of ``handle`` still carries its claim sequence in FILLING,
        i.e. the trailing collector's claim was neither reclaimed nor already completed."""
        if self._closed:
            raise RuntimeError("SlotBuffer is closed")
        slots = handle.slots
        return bool(((torch.as_tensor(self.table.claim_seq)[slots] == handle.claim_seq) &
                     (torch.as_tensor(self.table.status)[slots] == int(Status.FILLING))).all())

    def write_timestep(self, handle: RolloutHandle, timestep: int, **fields: Tensor) -> None:
        """Write ``fields`` at row ``timestep`` (nominal or trailing) of a claim still FILLING.

        The trailing collector fills rows ``T..`` field by field after ``end_rollout``
        while newer rounds are begun, so this checks the claim rather than the write
        cursor, accepts a subset of the per-step keys, and validates every field
        before copying any."""
        if not self._claim_is_filling(handle):
            raise RuntimeError("rollout claim was reclaimed or already completed")
        for name, value in fields.items():
            tensor = self._tensors[name]
            if not 0 <= timestep < tensor.shape[0]:
                raise ValueError(f"{name!r}: row {timestep} exceeds its TensorSpec allocation")
            dst = tensor[timestep, handle.slots]
            self._check_write(name, value, dst)
        for name, value in fields.items():
            dst = self._tensors[name][timestep, handle.slots]
            dst.copy_(value.detach().reshape(dst.shape).to(dst.dtype))

    def complete_rollout(self, handle: RolloutHandle) -> None:
        """Publish a trailing round once the collector has written its last declared tail;
        the claim must still be FILLING."""
        if not self._claim_is_filling(handle):
            raise RuntimeError("rollout claim was reclaimed or already completed")
        self.table.complete(torch.arange(handle.slots.start, handle.slots.stop))
        self._rounds_completed += 1

    def abandon_rollout(self, handle: RolloutHandle) -> None:
        """Return a still-FILLING trailing claim to EMPTY without publishing; a no-op once
        it was completed or reclaimed."""
        if self._claim_is_filling(handle):
            self.table.abandon(torch.arange(handle.slots.start, handle.slots.stop))

    def add_state_snapshot(self, handle: RolloutHandle, name: str, value: Tensor) -> None:
        """Store the recurrent state for the window that starts at the next
        write; raises off the snapshot grid rather than misfiling it."""
        self._check_handle(handle, "add_state_snapshot")
        snapshots = self._snapshots[name]
        stride = self.T // snapshots.shape[0]
        if self._step % stride:
            raise ValueError(
                f"snapshot {name!r} offered at step {self._step}, {self._step % stride} "
                f"step(s) off the {stride}-step grid; snapshots land on window starts.")
        dst = snapshots[self._step // stride, self._round_slots(self._round)]
        self._check_write(name, value, dst)
        dst.copy_(value.detach().reshape(dst.shape))

    def _check_write(self, name: str, value: Tensor, dst: Tensor) -> None:
        """Validate a per-step or snapshot write against its destination view ``dst``
        (:meth:`_check_value` with ``dst``'s device, dtype and shape)."""
        self._check_value(name, value, dst.device, dst.dtype, tuple(dst.shape))

    def _check_value(self, name: str, value: Tensor, device: torch.device, dtype: torch.dtype,
                     declared: tuple) -> None:
        """The one write contract, for per-step rows and boundary fields alike: same device,
        same dtype (a bool value may be declared float -- boundary flags feed GAE math -- and
        that 0/1 promotion is the only cast a write may make), the env axis leading when
        N > 1, and exactly the declared number of elements."""
        if value.device != device:
            raise ValueError(f"{name!r}: write from {value.device} into a {device} buffer")
        if value.dtype != dtype and not (value.dtype == torch.bool and dtype.is_floating_point):
            raise TypeError(f"{name!r}: dtype {value.dtype} does not match declared {dtype}")
        expected = 1
        for d in declared:
            expected *= d
        if value.numel() != expected or (self.N > 1 and value.shape[0] != self.N):
            raise ValueError(
                f"{name!r}: shape {tuple(value.shape)} does not match declared "
                f"{tuple(declared)} (N={self.N})")

    def set_batch_tensor(self, handle: RolloutHandle, name: str, value: Tensor) -> None:
        """Store a boundary field env-major, ``(N, *shape)`` at any N -- a single env is a
        size-1 slot axis, exactly as the per-step writes store ``[S, *shape]`` rows -- under
        the per-step write contract (``_check_value``: device, dtype with the bool -> float
        promotion, leading env axis when N > 1, declared size). A 0-dim scalar at one env is
        the one shape that is not already env-major and is accepted. The whole-horizon read
        (``peek`` / ``acquire``) drops the size-1 axis of a single-env single round like every
        per-step field (``_boundary_of``); the per-draw ``gather_boundary`` indexes the slot
        axis and returns ``(k, *shape)``."""
        self._check_handle(handle, "set_batch_tensor")
        spec = self._batch_specs.get(name)
        if spec is None:
            raise KeyError(f"boundary field {name!r} is not declared; declared: "
                           f"{sorted(self.declared_batch_keys)}")
        target = (self.N, *spec.shape)
        dtype = spec_dtype(spec)
        self._check_value(name, value, self._payload_device(), dtype, target)
        self._batch_tensors[name] = value.detach().to(dtype).reshape(target)

    def _payload_device(self) -> torch.device:
        """The device the payload tensors live on, in the canonical form tensors report."""
        if self._tensors:
            return next(iter(self._tensors.values())).device
        return torch.empty(0, device=self.device).device

    def get_batch_tensor(self, name: str) -> Tensor:
        """Read a boundary field of the most recently begun round, refusing after close."""
        self._ensure_open()
        return super().get_batch_tensor(name)

    def end_rollout(self, handle: RolloutHandle) -> None:
        """Publish the round once all ``T`` steps and every declared boundary field are
        written. In trailing mode the round stays FILLING until ``complete_rollout``
        supplies its tails."""
        self._check_handle(handle, "end_rollout")
        if self._step != self.T:
            raise RuntimeError(f"end_rollout after {self._step} step(s); horizon is {self.T}")
        unset = self.declared_batch_keys - set(self._batch_tensors)
        if unset:
            raise RuntimeError(
                f"end_rollout with declared boundary field(s) never written: {sorted(unset)}")
        if self.window_mode != "trailing":
            self.table.complete(np.arange(*self._round_slots(self._round).indices(self.n_slots)))
            self._rounds_completed += 1
        del self._handles[self._round]
        self._round = None

    # ------------------------------------------------------------------
    # Whole-horizon read path (PPO / DAgger): acquire the oldest complete rounds
    # ------------------------------------------------------------------

    def _complete_rounds(self) -> list[int]:
        """Round indices whose slots are all COMPLETE, oldest claim first."""
        if self._logical is not None:
            return self._logical.complete_blocks().tolist()
        return self.table.complete_blocks(self.N).tolist()

    def _slots_of(self, rounds: list[int]) -> np.ndarray:
        """Slot indices of ``rounds``, concatenated in the given order."""
        return np.concatenate([np.arange(*self._round_slots(r).indices(self.n_slots)) for r in rounds])

    def _over_rounds(self, tensor: Tensor, rounds: list[int]) -> Tensor:
        """``tensor`` restricted to ``rounds``: a view for one round, a
        concatenation along the slot axis for several; the slot axis is
        dropped for a single-env single round, matching the N == 1 layout."""
        if len(rounds) == 1:
            out = tensor[:, self._round_slots(rounds[0])]
            return out.squeeze(1) if self.N == 1 else out
        return torch.cat([tensor[:, self._round_slots(r)] for r in rounds], dim=1)

    def peek(self) -> Batch:
        """Every complete round as a ``Batch`` without leasing or consuming it; tests and
        diagnostics only."""
        self._ensure_open()
        complete = self._complete_rounds()
        if not complete:
            raise NotEnoughUnits("no complete round to peek at")
        return self._batch(complete)

    @contextmanager
    def acquire(self):
        """Lease ``batch_slots`` worth of complete rounds, chosen by the bound consumer
        strategy, for one update.

        One read in flight per buffer. On exit the read is recorded on the stream, the
        rounds are consumed through the retention rule, and a freed round's boundary
        fields go with it."""
        self._ensure_open()
        if self._acquired:
            raise RuntimeError("acquire while a previous batch is still held")
        selected = self.table.select_blocks(self.batch_slots, self.N, self._consumer_strategy, self._rng)
        held = (selected[::self.N] // self.N).tolist()
        self._acquired = held
        self.table.acquire(selected)
        try:
            yield self._batch(held)
        finally:
            # The next begin_rollout re-claims a freed round: order its write after these reads.
            self._mark_read()
            freed = self.table.consume(selected)
            self._acquired = []
            # A freed round's boundary fields go with it; a retained round keeps
            # them for its next read.
            for r in {int(slot) // self.N for slot in freed.tolist()}:
                self._boundary.pop(r, None)

    def _upload_column(self, values: np.ndarray) -> Tensor:
        """Metadata column to the payload device on the pinned asynchronous path
        ``draw_anchors`` uses, instead of a pageable synchronous copy."""
        column = torch.from_numpy(values)
        target = torch.device(self.device)
        if target.type == "cuda":
            column = column.pin_memory()
        return column.to(target, non_blocking=True)

    def _boundary_of(self, rounds: list[int]) -> Dict[str, Tensor]:
        """The acquired rounds' boundary fields, laid out like ``_over_rounds``:
        stored ``(N, *shape)`` per round, one round drops the slot axis for a
        single-env buffer, several rounds concatenate along it."""
        if len(rounds) == 1:
            part = self._boundary.get(rounds[0], {})
            return {k: v.squeeze(0) for k, v in part.items()} if self.N == 1 else dict(part)
        parts = [self._boundary.get(r, {}) for r in rounds]
        keys = set().union(*parts)
        return {k: torch.cat([part[k] for part in parts], dim=0) for k in keys}

    def _batch(self, rounds: list[int]) -> Batch:
        """Assemble the ``Batch`` over ``rounds``: per-step and snapshot fields as views,
        the rounds' boundary fields, and the ``META_COLUMNS`` broadcast over ``T`` so
        they flatten and window like data."""
        n = self.N * len(rounds)
        data: Dict[str, Tensor] = {name: self._over_rounds(v, rounds) for name, v in self._tensors.items()}
        data.update({name: self._over_rounds(v, rounds) for name, v in self._snapshots.items()})
        data.update(self._boundary_of(rounds))
        # Per-sample metadata columns: one value per slot, repeated over its T
        # steps, so they flatten and window like any other per-step tensor.
        slots = self._slots_of(rounds)
        cols = {
            "_version": self._upload_column(self.table.version[slots]),
            "_times_trained": self._upload_column(self.table.times_trained[slots]),
            "_usage": self._upload_column(
                (self.table.transitions_drawn[slots] / float(self.T)).astype(np.float32)),
        }
        for name, col in cols.items():
            assert name in META_COLUMNS
            data[name] = col.unsqueeze(0).expand(self.T, -1).contiguous()
            if n == 1:
                data[name] = data[name].squeeze(1)
        data["T"], data["N"] = self.T, n
        return Batch(data, self.T, n, self.device, self._caches, slots)

    # ------------------------------------------------------------------
    # Per-draw read path (SAC / TD3): the primitives algos.off_policy.replay.draw_nstep /
    # draw_sequences build on
    # ------------------------------------------------------------------

    @property
    def num_transitions(self) -> int:
        """Transitions in COMPLETE slots (their count times ``T``): the intake figure
        ``ready_to_draw`` compares against, counted from the table on every read."""
        return self.table.count(Status.COMPLETE) * self.T

    @property
    def total_writes(self) -> int:
        """Completed nominal time rows; read_since identifies unseen publications."""
        return self._rounds_completed * self.T

    @property
    def size(self) -> int:
        """Rows retained: completed rounds' steps."""
        return len(self._complete_rounds()) * self.T

    def metadata(self) -> SlotView:
        """A detached copy of the table's ``SlotView``; selection keeps using the live view."""
        self._ensure_open()
        return self.table.view().copy()

    def storage_description(self) -> list[dict[str, Any]]:
        """Describe every payload tensor this buffer holds, without returning a tensor.

        One entry per tensor: ``kind`` (``"per_step"``, ``"snapshot"`` or ``"boundary"``),
        ``name``, ``round`` (the retained round of a boundary entry, else ``None``), ``shape``,
        ``dtype`` (``torch.dtype``), ``device`` and ``storage`` = ``(data_ptr, nbytes)`` of the
        backing storage, so a reader counts aliased storage once. Training-view caches and
        slot metadata are not payload and are not listed.
        """
        self._ensure_open()

        def entry(kind: str, name: str, round_idx: Optional[int], tensor: Tensor) -> dict[str, Any]:
            storage = tensor.untyped_storage()
            return {"kind": kind, "name": name, "round": round_idx, "shape": tuple(tensor.shape),
                    "dtype": tensor.dtype, "device": tensor.device,
                    "storage": (int(storage.data_ptr()), int(storage.nbytes()))}

        out = [entry("per_step", name, None, t) for name, t in sorted(self._tensors.items())]
        out += [entry("snapshot", name, None, t) for name, t in sorted(self._snapshots.items())]
        for round_idx in sorted(self._boundary):
            out += [entry("boundary", name, round_idx, t) for name, t in sorted(self._boundary[round_idx].items())]
        return out

    def sampling_rng_state(self) -> dict[str, Any]:
        """The replay-sampling streams, without any payload.

        ``slot`` is the numpy stream behind slot, block and logical selection; ``window`` is the
        payload-device stream behind window starts, ``None`` until the first window draw creates it
        from ``window_seed``. :meth:`load_sampling_rng_state` continues the same draw sequence; the
        draws themselves also depend on the table contents, which this state does not carry.
        """
        window = None
        if self._window_rng is not None:
            window = {"device_type": self._window_rng.device.type, "state": self._window_rng.get_state()}
        return {"slot": copy.deepcopy(self._rng.bit_generator.state), "window_seed": self._window_seed,
                "window": window}

    def validate_sampling_rng_state(self, state: Mapping[str, Any]) -> None:
        """Raise ``ValueError`` unless :meth:`load_sampling_rng_state` would adopt ``state``; changes nothing."""
        self._prepare_sampling_rng_state(state)

    def load_sampling_rng_state(self, state: Mapping[str, Any]) -> None:
        """Adopt a :meth:`sampling_rng_state`. Every part is validated before any stream changes."""
        self._rng, self._window_seed, self._window_rng = self._prepare_sampling_rng_state(state)

    def _prepare_sampling_rng_state(
        self, state: Mapping[str, Any]
    ) -> tuple[np.random.Generator, int, torch.Generator | None]:
        if not isinstance(state, Mapping) or set(state) != {"slot", "window_seed", "window"}:
            raise ValueError("sampling RNG state must have exactly the keys 'slot', 'window_seed' and 'window'")
        slot_rng = np.random.Generator(type(self._rng.bit_generator)())
        try:
            slot_rng.bit_generator.state = copy.deepcopy(state["slot"])
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"sampling RNG state 'slot' is not a {type(self._rng.bit_generator).__name__} state: {exc}") from exc
        if not is_int_at_least(state["window_seed"], 0) or state["window_seed"] >= 2**63:
            raise ValueError(f"sampling RNG state 'window_seed' must be an int in [0, 2**63), got {state['window_seed']!r}")
        window_rng = None
        window = state["window"]
        if window is not None:
            target = torch.device(self.device)
            if not isinstance(window, Mapping) or set(window) != {"device_type", "state"}:
                raise ValueError("sampling RNG state 'window' must be None or have the keys 'device_type' and 'state'")
            if window["device_type"] != target.type:
                raise ValueError(f"sampling RNG window stream was saved on {window['device_type']!r}; "
                                 f"this buffer draws on {target.type!r}")
            window_rng = torch.Generator(device=target)
            try:
                window_rng.set_state(window["state"])
            except (TypeError, RuntimeError) as exc:
                raise ValueError(f"sampling RNG state 'window' does not fit a {target.type} generator: {exc}") from exc
        return slot_rng, state["window_seed"], window_rng

    def write_priorities(self, slots, priorities) -> None:
        """Forward the learner's priorities to the table column prioritized samplers read."""
        self._ensure_open()
        self.table.write_priorities(slots, priorities)

    def draw_anchors(self, strategy: ReplaySampler, count: int, *, span: int,
                     stride: int = 1) -> Tuple[Tensor, Optional[Tensor]]:
        """Draw slot IDs and window starts through the sampler contract.

        Storage supplies valid row bounds. Logical mode selects eligible
        linked windows; default/trailing row choices run on the payload device.
        """
        self._ensure_open()
        check_window_retention(self.window_mode, self.replay_rules, consumer_granularity="window")
        if self._logical is not None:
            if self._logical_draw is not None or self._acquired:
                raise RuntimeError("logical draw while another read is held")
            plan = self._logical.draw(count, span, stride, strategy, self._rng)
            if plan is None:
                raise NotEnoughUnits("logical replay needs available contiguous context and flow credit")
            self._logical_draw = plan
            try:
                starts, anchors, columns = plan.device_tables(self.device)
                self._logical_addresses = (anchors, columns, None)
                return starts, anchors
            except BaseException:
                self.end_draw()
                raise
        if self.window_mode == "trailing":
            if span > max(self.trailing_steps.values()) + 1:
                raise ValueError("draw exceeds the declared trailing context")
        elif span > self.T:
            raise ValueError(f"a {span}-step window does not fit horizon T={self.T}")
        if self._acquired:
            raise RuntimeError("draw_anchors while a whole-horizon batch is still held: one read in "
                               "flight per buffer, whichever path took it")
        sampler = strategy if strategy is not None else UniformWindows()
        slots = self.table.select_windows(count, span, sampler, self._rng)
        max_start = self.T - 1 if self.window_mode == "trailing" else self.T - span
        target = torch.device(self.device)
        if self._window_rng is None:
            self._window_rng = torch.Generator(device=target).manual_seed(self._window_seed)
        starts = sampler.window_starts(count, max_start=max_start, stride=stride,
                                       device=target, generator=self._window_rng)
        columns = torch.from_numpy(slots)
        if target.type == "cuda":
            columns = columns.pin_memory()
        # Only metadata addresses cross to the device; row choices stay there.
        columns = columns.to(target, non_blocking=True)
        self.table.account_draw(slots, span)
        return starts, columns

    def gather(self, rows: Tensor, cols: Optional[Tensor],
               keys: Sequence[str]) -> Dict[str, Tensor]:
        """Index per-step storage: ``rows`` ``[M]`` or ``[M, k]`` against ``cols`` ``[M]`` slots.

        Default/trailing rows are storage rows. A logical draw's rows may run past ``T``:
        the row's slot depth is resolved through the draw's linked columns — by position
        for the exact anchor tensor ``draw_anchors`` returned, by value otherwise — and
        the row wraps to ``rows % T``."""
        self._ensure_open()
        out: Dict[str, Tensor] = {}
        if self._logical is not None:
            if self._logical_draw is None:
                raise RuntimeError("logical gather outside a draw")
            anchors, columns, searched = self._logical_addresses
            depth = rows // self.T
            if cols is anchors:
                # The anchor tensor draw_anchors returned maps onto ``columns`` by
                # row, so this path reads position, not value: it serves only that
                # exact tensor paired with one row per drawn anchor in draw order.
                # A copy, permutation or subset resolves its values below.
                if depth.shape[0] != columns.shape[0]:
                    raise ValueError(
                        f"gather over the drawn anchors needs one row per anchor "
                        f"({columns.shape[0]}), got {depth.shape[0]}")
                cols = columns.gather(1, depth.reshape(depth.shape[0], -1)).reshape(depth.shape)
            else:
                # A reordered or subset selection resolves through sorted unique anchors.
                if searched is None:
                    unique, table = self._logical_draw.unique_tables
                    searched = (torch.from_numpy(unique).to(self.device),
                                torch.from_numpy(table).to(self.device))
                    self._logical_addresses = (anchors, columns, searched)
                batch = torch.searchsorted(searched[0], cols)
                if rows.ndim == 2:
                    batch = batch[:, None]
                cols = searched[1][batch, depth]
            rows = rows % self.T
        elif rows.dim() == 2:
            cols = cols.unsqueeze(1)
        for key in keys:
            if key not in self._tensors:
                raise KeyError(f"{key!r} is not a per-step field. Declared: {sorted(self._tensors)}")
            out[key] = self._tensors[key][rows, cols]
        return out

    def _mark_read(self) -> None:
        """Record that storage was read on the current stream; ``begin_rollout`` waits on it.

        Window draws take no lease, so the next claim may recycle a block a gather
        just read from. The writer's copies are ordered after the read by this
        event rather than by the incidental fact that both run on one stream
        today. One record per read, one wait per rollout, no host sync.
        """
        if torch.device(self.device).type != "cuda":
            return
        if self._read_event is None:
            self._read_event = torch.cuda.Event()
        self._read_event.record(torch.cuda.current_stream(self.device))

    def end_draw(self) -> None:
        """Finish the per-draw read: record the read event the next claim waits on and, for
        a logical draw, account it and release its leases behind an event of their own.
        Without a held logical draw only the event is recorded."""
        self._mark_read()
        if self._logical_draw is None:
            return
        if torch.device(self.device).type == "cuda":
            self._logical_event = torch.cuda.Event()
            self._logical_event.record(torch.cuda.current_stream(self.device))
        self._logical.account(self._logical_draw)
        self._logical.release(self._logical_draw)
        self._logical_draw = None
        self._logical_addresses = None

    def gather_boundary(self, cols: Optional[Tensor],
                        keys: Sequence[str]) -> Dict[str, Tensor]:
        """Per-slot boundary fields (declared ``per_timestep=False``) for the
        given slots, each read from its round's boundary store. Generic — a
        field is looked up by name; the buffer attaches no meaning to it."""
        self._ensure_open()
        slots_np = cols.detach().cpu().numpy() if isinstance(cols, Tensor) else np.asarray(cols)
        out: Dict[str, Tensor] = {}
        for key in keys:
            if key not in self.declared_batch_keys:
                raise KeyError(
                    f"{key!r} is not a declared per-slot field. Declared: "
                    f"{sorted(self.declared_batch_keys)}")
            vals = []
            for s in slots_np:
                boundary = self._boundary.get(int(s) // self.N)
                if boundary is None or key not in boundary:
                    raise KeyError(
                        f"boundary field {key!r} unavailable for slot {int(s)} "
                        f"(its round was evicted or the field was never written).")
                vals.append(boundary[key][int(s) % self.N])
            out[key] = torch.stack(vals, dim=0)
        return out

    def snapshot_at(self, starts: Tensor, cols: Optional[Tensor]) -> Dict[str, Tensor]:
        """Recurrent-state snapshots for windows starting at ``starts``; grid alignment was
        probed at bind so this path stays sync-free."""
        self._ensure_open()
        out: Dict[str, Tensor] = {}
        for name, snaps in self._snapshots.items():
            # On the grid by the sampler contract, probed at bind; a check here syncs every draw.
            out[name] = snaps[starts // (self.T // snaps.shape[0]), cols]
        return out

    def recent(self, num_steps: int, keys: Sequence[str]) -> Dict[str, Tensor]:
        """Newest nominal rows in claim order, shaped ``(num_steps, N, *)``."""
        self._ensure_open()
        rounds = self._complete_rounds()
        need = -(-num_steps // self.T)
        if need > len(rounds):
            raise ValueError(f"recent({num_steps}) needs {need} complete round(s), have {len(rounds)}")
        chosen = rounds[len(rounds) - need:]
        out: Dict[str, Tensor] = {}
        for key in keys:
            rows = torch.cat([self._tensors[key][:self.T, self._round_slots(r)] for r in chosen], dim=0)
            out[key] = rows[rows.shape[0] - num_steps:]
        self._mark_read()
        return out

    def read_since(self, cursor: int, keys: Sequence[str], *,
                   rounds: bool = False) -> tuple[int, Dict[str, Tensor]]:
        """Copy newly published nominal rows, preserving local round order."""
        self._ensure_open()
        # The table refuses a fold over partial rounds (``whole_rounds``), the one
        # definition of a whole round both hosts read.
        next_cursor, slots = self.table.read_publications(
            cursor, whole_rounds=self.N if rounds else None)
        if not slots.numel():
            return next_cursor, {}
        # These are CPU metadata indices. Coalesce within each collection round
        # to keep the existing time/environment order without GPU index uploads.
        ranges = round_ranges(slots, self.N)
        widths = [stop - start for start, stop in ranges]
        same_width = all(width == widths[0] for width in widths)
        out: Dict[str, Tensor] = {}
        for key in keys:
            tensor = self._tensors[key]
            pieces = [tensor[:self.T, start:stop] for start, stop in ranges]
            shape = (-1, *tensor.shape[2:])
            if rounds:
                out[key] = torch.cat(pieces, dim=0)
            elif same_width:
                out[key] = torch.cat(pieces, dim=0).reshape(shape)
            else:
                # A retention plugin may remove part of an unvisited round.
                out[key] = torch.cat([piece.reshape(shape) for piece in pieces], dim=0)
        self._mark_read()
        return next_cursor, out

    def close(self) -> None:
        """Terminal, idempotent teardown: refused while a batch is acquired; ends any
        logical draw, waits for outstanding read events, then drops payloads, boundary
        fields and caches."""
        if self._closed:
            return
        if self._acquired:
            raise RuntimeError("cannot close SlotBuffer while a batch is acquired")
        self.end_draw()
        if self._logical_event is not None:
            self._logical_event.synchronize()
        if self._read_event is not None:
            self._read_event.synchronize()
        self._tensors.clear()
        self._snapshots.clear()
        self._boundary.clear()
        self._handles.clear()
        self._pre_step_data.clear()
        self._batch_tensors = {}
        for cache in self._caches.values():
            cache.clear()
        self._acquired = []
        self._round = None
        self._step = 0
        self._closed = True
