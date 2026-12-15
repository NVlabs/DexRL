"""Buffer ABC — the data interface between collectors and algorithms.

A buffer stores rollout data written by a collector and serves it to
an algorithm through whole-horizon batches or window draws. Local and shared
hosts implement the same supported operations; algorithms own their targets.

Setup:
    buffer.create_from_specs([TensorSpec("obs", (D,)), ...])

Write path (collector) — a handle names the round being written:
    h = buffer.begin_rollout(policy_version)
    buffer.add_timestep(h, obs=..., action=..., reward=..., done=..., **extras)
    buffer.set_batch_tensor(h, "terminal_obs", value)
    buffer.end_rollout(h)

Read path (algorithm) — one context-managed acquire; release on exit:
    with buffer.acquire() as batch:
        batch.data / batch.flat(extra) / batch.windows(seq_length, extra) / batch.meta

Per-draw read path — the algorithm draws a window and assembles its own target
(n-step / bootstrap live in the algorithm, never here):
    rows, cols = buffer.draw_anchors(strategy, count, span=span)
    try:
        fields = buffer.gather(rows, cols, per_step_keys)
        boundary = buffer.gather_boundary(cols, boundary_keys)
    finally:
        buffer.end_draw()  # host keeps shared sources leased until CUDA completes

Episode-boundary field conventions — algorithms declare the fields they need;
hosts store them without interpreting termination or bootstrap semantics:

    done[t]        Episode-START flag for obs_t: 1 iff the transition out of
                   obs_{t-1} ended the episode. Read by GAE masks and RNN
                   resets. NEVER read by an off-policy target.
    terminated[t]  The transition out of obs_t (with a_t, r_t) ended the
    truncated[t]   episode by termination / by time limit. Read by the
                   n-step / bootstrap composers. ``done`` is never read there.
    terminal_done  ``done`` for step T, the step after the horizon
    (last_done)    (per-batch tensor).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor

from dex_rl.core.types import TensorSpec, WindowMode, is_rnn_state_key, spec_dtype

if TYPE_CHECKING:
    from dex_rl.buffers.slot_view import SlotView
    from dex_rl.core.replay_sampler import ReplaySampler

#: Per-sample columns every acquired batch broadcasts from its slot metadata.
#: _usage is transitions_drawn / horizon: 1.0 means one expected full pass.
#: It is a float32 diagnostic; eviction reads the exact int64 training counter.
META_COLUMNS: dict[str, str] = {
    "_version": "int64",
    "_times_trained": "int64",
    "_usage": "float32",
}


class NotEnoughUnits(RuntimeError):
    """A claim or draw cannot proceed yet; the host decides whether to wait."""


def fresh_rows(batch: Dict[str, Tensor]) -> Optional[Tensor]:
    """Bool mask of the rows in ``batch`` no update has trained on yet —
    ``_times_trained == 0`` — or ``None`` when the batch carries no such column
    (every row is then fresh). Replayed rows contribute to the loss but never
    to statistics: every normalizer (observation, value target, intrinsic
    reward) advances only over this mask, so a round read twice under a
    retaining replay rule weighs once in the running means. Shaped like the batch's
    leading dims: ``(T, N)`` on the whole rollout, ``(B,)`` on a flat minibatch,
    ``(B, L)`` on a sequence minibatch."""
    col = batch.get("_times_trained")
    return None if col is None else (col == 0)


@dataclass(frozen=True)
class RolloutHandle:
    """Names one claimed round. Every write names its handle, so a backing can
    refuse a writer that is not the claimant."""

    slots: slice
    claim_seq: int
    owner: int


class Batch:
    """The rounds a learner acquired, as one ``(T, N, *)`` dict plus the views
    algorithms train on. Built by every backing the same way; the caches make
    the views allocate-once across updates."""

    def __init__(self, data: Dict[str, Tensor], T: int, N: int, device,
                 caches: Dict[str, Dict[str, Tensor]], slots) -> None:
        """Bind the acquired ``(T, N, *)`` ``data``, its device, the backing's persistent view
        ``caches`` (``flat``, ``flat_rnn``, ``seq``, ``seq_rnn``) and the column-to-slot map."""
        self.data = data
        self.T, self.N, self.device = T, N, device
        self._caches = caches
        #: Column c of this batch is storage slot ``slots[c]`` — the map a
        #: backing broadcasts per-slot metadata through. Fixed for the batch's life.
        self.slots = slots

    @property
    def meta(self) -> Dict[str, Tensor]:
        """Per-sample metadata columns (``_version`` …) when the backing stamps them."""
        return {k: v for k, v in self.data.items() if k in META_COLUMNS}

    def _tn(self, v, n: int) -> bool:
        """Whether ``v`` is a per-step tensor of this batch: leading ``(T, n)``, or ``(T,)`` when
        ``n == 1``."""
        if not isinstance(v, Tensor) or v.dim() == 0:
            return False
        if n > 1:
            return v.dim() >= 2 and v.shape[0] == self.T and v.shape[1] == n
        return v.dim() >= 1 and v.shape[0] == self.T

    def _slot(self, cache: Dict[str, Tensor], name: str, shape, dtype) -> Tensor:
        """Return ``cache[name]``, reallocated only when its shape or dtype changed, so views
        reuse memory across updates."""
        cached = cache.get(name)
        if cached is None or cached.shape != shape or cached.dtype != dtype:
            cache[name] = torch.empty(shape, dtype=dtype, device=self.device)
        return cache[name]

    @staticmethod
    def _prune(cache: Dict[str, Tensor], keep: set) -> None:
        """Drop cached views whose source is absent from this batch, so a stale field cannot
        leak into the next view."""
        for k in list(cache):
            if k not in keep:
                del cache[k]

    def flat(self, extra: Optional[Dict[str, Tensor]] = None
             ) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """``(view, rnn_initials)``: env-major ``(T*N, *)`` per-step tensors and
        per-(env, step) recurrent initials, copied into reused memory."""
        n, total = self.N, self.T * self.N
        sources = {k: v for k, v in self.data.items() if isinstance(v, Tensor)}
        if extra:
            sources.update(extra)
        flat_cache, rnn_cache = self._caches["flat"], self._caches["flat_rnn"]
        seen, seen_rnn = set(), set()
        for name, v in sources.items():
            if is_rnn_state_key(name):
                if n > 1:
                    if not (v.dim() >= 3 and v.shape[0] == self.T and v.shape[1] == n):
                        continue
                    shape = (total,) + v.shape[2:]
                else:
                    if not (v.dim() >= 2 and v.shape[0] == self.T):
                        continue
                    shape = v.shape
                seen_rnn.add(name)
                self._slot(rnn_cache, name, shape, v.dtype).copy_(
                    v.transpose(0, 1).reshape(shape) if n > 1 else v)
                continue
            if not self._tn(v, n):
                continue
            shape = ((total,) + v.shape[2:]) if n > 1 else v.shape
            seen.add(name)
            self._slot(flat_cache, name, shape, v.dtype).copy_(
                v.transpose(0, 1).reshape(shape) if n > 1 else v)
        self._prune(flat_cache, seen)
        self._prune(rnn_cache, seen_rnn)
        return flat_cache, rnn_cache

    def windows(self, seq_length: int, extra: Optional[Dict[str, Tensor]] = None
                ) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """``(num_windows, seq_length, *)`` windows plus recurrent initials at
        window starts; window ``w`` is chunk ``w % windows_per_env`` of env
        ``w // windows_per_env``."""
        if self.T % seq_length:
            raise ValueError(f"T={self.T} must be divisible by seq_length={seq_length}")
        n = self.N
        per_env = self.T // seq_length
        num_windows = per_env * n
        sources = {k: v for k, v in self.data.items() if isinstance(v, Tensor)}
        if extra:
            sources.update(extra)
        seq_cache, rnn_cache = self._caches["seq"], self._caches["seq_rnn"]
        seen_seq, seen_rnn = set(), set()
        for name, v in sources.items():
            if is_rnn_state_key(name) or not self._tn(v, n):
                continue
            seen_seq.add(name)
            if n > 1:
                shape = (num_windows, seq_length) + v.shape[2:]
                perm = v.permute(1, 0, *range(2, v.dim()))
                src = perm.reshape(n, per_env, seq_length, *perm.shape[2:]).reshape(shape)
            else:
                shape = (per_env, seq_length) + v.shape[1:]
                src = v.reshape(shape)
            self._slot(seq_cache, name, shape, v.dtype).copy_(src)
        for name, v in sources.items():
            if not is_rnn_state_key(name):
                continue
            if v.shape[0] not in (self.T, per_env):
                raise ValueError(
                    f"snapshot field {name!r} holds {v.shape[0]} windows per env; seq_length="
                    f"{seq_length} needs {per_env} (or one per step, {self.T}).")
            seen_rnn.add(name)
            if n > 1:
                perm = v.permute(1, 0, *range(2, v.dim()))
                sliced = perm[:, ::seq_length] if v.shape[0] == self.T else perm
                shape = (num_windows,) + sliced.shape[2:]
                src = sliced.reshape(shape)
            else:
                src = v[::seq_length] if v.shape[0] == self.T else v
                shape = src.shape
            self._slot(rnn_cache, name, shape, v.dtype).copy_(src)
        self._prune(seq_cache, seen_seq)
        self._prune(rnn_cache, seen_rnn)
        return seq_cache, rnn_cache


class Buffer(ABC):
    """Abstract rollout buffer interface.

    Concrete implementations:
        ``SlotBuffer``          — single-process, local tensors (dex_rl built-in)
        ``SharedSlotBuffer``      — distributed GPU shared slots (dex_scale)
    """
    window_mode: WindowMode = "default"

    #: Concrete backings supply ReplayRules before Algorithm.bind_buffer.
    #: Algorithms can declare TensorSpecs without a buffer; a backing no longer
    #: records configuration for a later storage attachment.
    replay_rules = None

    @property
    def batch_slots(self) -> int:
        """Slots one :meth:`acquire` hands over per update -- the whole-horizon batch's width.
        A slot-granular consumer reads it at the bind: under a recording the minibatch must cut
        that batch into whole minibatches. Every backing that
        acquires whole horizons must declare it -- the local ``SlotBuffer`` returns its
        ``batch_slots`` argument, a multi-process backing the slot count its learner acquires; a
        backing that only serves window draws has no such width and says so here rather than
        leaving the caller an ``AttributeError``."""
        raise NotImplementedError(
            f"{type(self).__name__} declares no batch_slots: a slot-granular (whole-horizon) consumer "
            f"reads the number of slots one acquire() hands over. Implement the property on the backing."
        )

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def __init__(self) -> None:
        """Initialize what every backing shares: the boundary (per-slot) tensor store, its
        declared specs keyed by name, and the trailing-step declarations; per-timestep
        storage is the backing's own."""
        # Per-batch tensors (written once per rollout, not per step) are the
        # one store every backing shares; the per-timestep store is not.
        self.trailing_steps: dict[str, int] = {}
        self._batch_tensors: dict[str, Tensor] = {}
        # The batch-level declarations, keyed by name: the one record of what the algorithm
        # declared per slot (``declared_batch_keys`` is its key set).
        self._batch_specs: dict[str, TensorSpec] = {}

    def create_from_specs(self, specs: List[TensorSpec]) -> None:
        """Initialize storage from ``TensorSpec`` declarations.

        Local backings allocate fields here. An attached shared backing validates
        that its existing schema matches, without reallocating payloads.

        ``per_timestep=False`` specs are NOT pre-allocated here —
        :meth:`set_batch_tensor` populates them on first write. Pre-
        allocating them with shape ``(T, N, *)`` (the default
        :meth:`create_tensor` layout) would mean ``get_data`` returns a
        zero-shaped per-step tensor when the batch tensor hasn't been
        written, which masks "forgot to write the slot" bugs. They are
        recorded in :attr:`declared_batch_keys` so collectors can ask
        the buffer which batch-level slots the algo declared without
        re-parsing specs.
        """
        for spec in specs:
            if spec.trailing_steps and self.window_mode != "trailing":
                raise ValueError("TensorSpec.trailing_steps requires window_mode=trailing to be enabled")
            dtype = spec_dtype(spec)
            if not spec.per_timestep and spec.time_steps == 0:
                # Batch-level spec — write-only, allocated lazily by set_batch_tensor.
                # Recording the spec lets collectors discover the declaration and lets the
                # write check device, dtype and env-major (N, *shape) layout against it.
                self._batch_specs[spec.name] = spec
                continue
            self.create_tensor(spec.name, spec.shape, dtype=dtype,
                               time_steps=spec.time_steps)

    @abstractmethod
    def create_tensor(self, name: str, shape: Tuple,
                      dtype: torch.dtype = torch.float32,
                      time_steps: int = 0) -> None:
        """Declare a named field.

        ``time_steps=0`` (default) → a per-timestep field ``(T, N, *shape)``
        (or ``(T, *shape)`` when ``N==1``), written via :meth:`add_timestep`.
        ``time_steps>0`` → a custom leading time dim (e.g. reduced RNN-state
        windows), written via ``add_batch_data(name, idx, value)``.
        """

    # ------------------------------------------------------------------
    # Write path (collector / rollout worker)
    # ------------------------------------------------------------------

    @abstractmethod
    def begin_rollout(self, policy_version: int) -> RolloutHandle:
        """Claim one round for the behaviour policy ``policy_version`` and
        return the handle every write of that round must name. A backing
        stamps the version onto the round's slots, which is what
        version-aware sampling and staleness metrics read back."""

    @abstractmethod
    def add_timestep(self, handle: RolloutHandle, **tensors: Tensor) -> None:
        """Store one full timestep of the round ``handle`` names."""

    def write_timestep(self, handle: RolloutHandle, timestep: int, **fields: Tensor) -> None:
        """Write declared fields at an explicit row, including TensorSpec trailing rows."""
        raise NotImplementedError("this backing has no collector write interface")

    def complete_rollout(self, handle: RolloutHandle) -> None:
        """Publish a collected horizon after the collector has supplied its trailing rows."""
        raise NotImplementedError("this backing has no collector publication interface")

    def abandon_rollout(self, handle: RolloutHandle) -> None:
        """Release an unpublished claim when its collector ends continuity."""
        raise NotImplementedError("this backing has no collector claim interface")

    def pre_step(self, handle: RolloutHandle, observations: Dict[str, Tensor] = None,
                 dones: Tensor = None, **extra) -> None:
        """Own pre-step values before producers advance.

        This compatibility implementation stages owned copies for full-row-only
        backings. Collection backings should override it with direct storage
        writes, as SlotBuffer does, to avoid temporary tensor allocations.
        """
        self._pre_step_data = {}
        if observations is not None:
            self._pre_step_data.update(observations)
        if dones is not None:
            self._pre_step_data['done'] = dones
        self._pre_step_data.update(extra)
        self._pre_step_data = {
            key: value.detach().clone() for key, value in self._pre_step_data.items()
        }

    def post_step(self, handle: RolloutHandle, action: Tensor = None,
                  reward: Tensor = None, **extra) -> None:
        """Complete the staged step with post-step data and write it."""
        data = self._pre_step_data
        if action is not None:
            data['action'] = action
        if reward is not None:
            data['reward'] = reward
        data.update(extra)
        self.add_timestep(handle, **data)
        self._pre_step_data = {}

    def add_state_snapshot(self, handle: RolloutHandle, name: str, value: Tensor) -> None:
        """Store a recurrent-state snapshot for the window holding the next write.

        Placement belongs to the buffer, not the collector: a rollout buffer's
        windows tile one horizon and restart with it, while a replay ring's tile
        the ring and never restart, so the same step counter means different
        things to each.
        """
        raise NotImplementedError(
            f"{type(self).__name__} stores no recurrent-state snapshots.")

    def set_batch_tensor(self, handle: RolloutHandle, name: str, value: Tensor) -> None:
        """Write a boundary field of the round ``handle`` names (written once
        per rollout, not per step): terminal observation, terminal value…"""
        self._batch_tensors[name] = value.detach()

    @abstractmethod
    def end_rollout(self, handle: RolloutHandle) -> None:
        """The round is complete — raises if any step or declared boundary
        field of it was never written."""

    def get_batch_tensor(self, name: str) -> Tensor:
        """Read a per-batch tensor."""
        if name not in self._batch_tensors:
            raise KeyError(f"Batch tensor '{name}' not in buffer")
        return self._batch_tensors[name]

    @property
    @abstractmethod
    def declared_keys(self) -> set:
        """Return the set of tensor names declared via create_tensor/create_from_specs."""

    @property
    def declared_batch_keys(self) -> set:
        """Names of per-batch (``per_timestep=False``) specs declared.

        Distinct from :attr:`declared_keys` (which covers per-timestep
        tensors): batch-level slots are populated lazily via
        :meth:`set_batch_tensor`, so they're not in :attr:`declared_keys`
        until written. Collectors use this to know which ``last_<key>``
        / ``terminal_<key>`` slots the algo declared without having to
        peek at :class:`TensorSpec` lists.
        """
        return set(self._batch_specs)

    # ------------------------------------------------------------------
    # Read path (algorithm / learner)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Per-draw read path (off-policy) — optional capability
    #
    # A backing implements the storage primitives; the composition on
    # top of them (n-step targets, sequence windows) lives here once and is
    # identical over a local slot buffer and dex_scale's GPU slots.
    # ------------------------------------------------------------------

    def _no_per_draw(self, what: str) -> NotImplementedError:
        """Build the ``NotImplementedError`` a non-replay backing raises from every per-draw
        entry point, naming ``what`` was requested."""
        return NotImplementedError(
            f"{type(self).__name__} has no per-draw read path ({what}); "
            "off-policy sampling needs a replay-capable backing.")

    @property
    def timestep_keys(self) -> set[str]:
        """Names of the per-timestep fields :meth:`gather` can return."""
        raise self._no_per_draw("timestep_keys")

    @property
    def num_transitions(self) -> int:
        """Transitions currently stored."""
        raise self._no_per_draw("num_transitions")

    @property
    def total_writes(self) -> int:
        """Monotonic collection progress in nominal time rows, matching ``recent``.

        Each row covers one parallel collection group; it is not one transition
        per environment. Trailing bootstrap context does not advance this count.
        """
        raise self._no_per_draw("total_writes")

    @property
    def size(self) -> int:
        """Retained nominal time rows available to :meth:`recent`.

        Unlike ``num_transitions``, this counts time rows per collection group,
        without multiplying by its parallel environments. It caps how much
        collection progress a consumer can still read after eviction.
        """
        raise self._no_per_draw("size")

    @property
    def complete_slots(self) -> int:
        """Published slots in this reader's pool, including leased slots."""
        raise self._no_per_draw("complete_slots")

    def metadata(self) -> SlotView:
        """Detached CPU snapshot for inspection or external sampling.

        Shared hosts copy under their allocator lock. Internal selection uses
        the live table under that lock so claims cannot invalidate a draw.
        """
        raise self._no_per_draw("metadata")

    def write_priorities(self, slots, priorities) -> None:
        """Write the learner's sampling priorities for ``slots`` (the units a
        :class:`Batch` names in ``.slots``); read by ``Prioritized`` /
        ``PrioritizedWindows`` as ``priority ** alpha``."""
        raise self._no_per_draw("write_priorities")

    def ready_to_draw(self) -> bool:
        """COMPLETE slots have reached ``algo_cfg.replay.min_complete_slots``.
        A per-draw algorithm returns from ``update()`` without a gradient step
        until this is true; a multi-process host waits on the same predicate."""
        raise self._no_per_draw("ready_to_draw")

    def draw_anchors(self, strategy: ReplaySampler, count: int, *, span: int,
                     stride: int = 1) -> Tuple[Tensor, Optional[Tensor]]:
        """Run ``strategy`` over the units that can start a ``span``-step window
        on the ``stride`` grid; return device ``(rows, cols)`` — time index and
        unit column (``None`` when there is a single column). Logical-window
        backings allow rows to extend past a slot: add temporal offsets and pass them
        back to ``gather`` rather than interpreting them as storage addresses.
        Raises when no unit qualifies yet."""
        raise self._no_per_draw("draw_anchors")

    def gather(self, rows: Tensor, cols: Optional[Tensor],
               keys: Sequence[str]) -> Dict[str, Tensor]:
        """Index storage: ``rows`` is ``[M]`` or ``[M, k]``, ``cols`` ``[M]``;
        returns ``{key: [M, (k,) *field]}`` for the requested per-step fields."""
        raise self._no_per_draw("gather")

    def gather_boundary(self, cols: Optional[Tensor],
                        keys: Sequence[str]) -> Dict[str, Tensor]:
        """Per-slot boundary fields (declared ``per_timestep=False``) for
        ``cols`` slots — ``{key: [M, *field]}``. Generic: the buffer neither
        knows nor cares what a boundary field means to the algorithm."""
        raise self._no_per_draw("gather_boundary")

    def end_draw(self) -> None:
        """Release any resources a per-draw window held (e.g. a multi-process
        backing's anchor lease). Called by the algorithm when it has finished
        gathering a drawn window; a no-op for a backing that leases nothing."""

    def snapshot_at(self, starts: Tensor, cols: Optional[Tensor]) -> Dict[str, Tensor]:
        """Stored recurrent state for windows starting at ``starts``; ``{}``
        when the backing stores none."""
        return {}

    def recent(self, num_steps: int, keys: Sequence[str]) -> Dict[str, Tensor]:
        """The newest rows in host write order; use read_since for freshness."""
        raise self._no_per_draw("recent")

    def read_since(self, cursor: int, keys: Sequence[str], *,
                   rounds: bool = False) -> tuple[int, Dict[str, Tensor]]:
        """Read surviving nominal transitions published after ``cursor``.

        Return a publication cursor and private tensors shaped
        ``[num_transitions, *field_shape]`` for the requested fields, or ``{}``
        when none remain. Publication follows completed payload writes; claims,
        trailing context and other shards' payloads are not fresh data here.
        Evicted publications are skipped. Hosts protect sources until copies
        finish without changing training or sampling accounting.

        ``rounds`` asks for the rows folded into whole collection rounds,
        ``[num_rounds * horizon, num_envs, *field_shape]`` in time-major
        per-env order — what a consumer of per-env time series (a return
        filter) needs. A round that only partially survived has no per-env order
        left to restore, so such a read raises ``ValueError`` instead of folding.
        Consecutive folded rounds need not be the same environments in the same
        order -- a shared host folds different writers' claims in publication
        order -- so a per-env accumulator over the fold is exact within a round
        and approximate across rounds.

        Start at zero on a newly bound buffer. Cursors belong to one storage
        lifetime and must not be restored onto new storage. Callers advance
        their cursor after successfully processing the returned data.
        """
        raise self._no_per_draw("read_since")

    def sampling_rng_state(self) -> dict[str, Any]:
        """The streams this buffer draws its samples with, without any payload.

        What a rank-shard checkpoint stores so a resume continues the same draw
        sequence. :meth:`load_sampling_rng_state` adopts it; the draws also
        depend on the table contents, which this state does not carry. Buffers
        that cannot export their sampling streams raise ``NotImplementedError``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not export its sampling RNG state")

    def validate_sampling_rng_state(self, state: Mapping[str, Any]) -> None:
        """Raise ``ValueError`` unless :meth:`load_sampling_rng_state` would adopt ``state``; changes nothing."""
        raise NotImplementedError(f"{type(self).__name__} does not export its sampling RNG state")

    def load_sampling_rng_state(self, state: Mapping[str, Any]) -> None:
        """Adopt a :meth:`sampling_rng_state`, validating every part before any stream changes."""
        raise NotImplementedError(f"{type(self).__name__} does not export its sampling RNG state")

    def peek(self) -> "Batch":
        """The complete rounds as a :class:`Batch`, WITHOUT acquiring them: no
        lease, nothing consumed, so the next :meth:`acquire` may free what was
        seen. Tests and diagnostics only; production code never calls this,
        and a multi-process backing raises."""
        raise NotImplementedError(f"{type(self).__name__} cannot be peeked")

    @abstractmethod
    def acquire(self) -> AbstractContextManager["Batch"]:
        """Take the oldest complete rounds for one update. How many is fixed
        when the buffer is built (``batch_slots`` locally, the learner's slot
        count under dex_scale), never per call, so an algorithm runs the same
        on either backing. The block owns them; on exit — normal or
        exceptional — they are released through the retention rule and
        their boundary fields drop. Raises when fewer rounds are complete."""

    def check_composition(self, strategy: Optional[ReplaySampler], consumer_granularity: str,
                          *, min_draw_span: int = 0, staleness_tolerant: bool = False,
                          consumer: Optional[str] = None,
                          specs: Sequence[TensorSpec] | None = None) -> None:
        """Check that ``strategy`` composes with this backing's retention,
        flow control and read mode (:func:`dex_rl.buffers.compose.check_composition`),
        that the intake fields match the consumer (``min_complete_slots`` for a
        window consumer, ``batch_slots`` for a slot one — each required on its
        side and forbidden on the other), and that ``min_complete_slots × T``
        covers ``min_draw_span``, the algorithm's structural minimum in steps.
        ``staleness_tolerant`` is the algorithm's own declaration that its loss
        stays well-posed on transitions an older policy produced (a
        target-anchored or decoupled surrogate, or pure behaviour cloning),
        which is what makes a retaining retention legal for a whole-horizon
        consumer without a replay-ratio bound. ``consumer`` names the algorithm
        in the two lines a whole-horizon consumer over a retaining replay rule earns
        (accepted staleness; unbounded replay ratio), which the composition
        check prints once every rule has passed. Algorithm.bind_buffer calls this
        against the backing's resolved rules before exposing it for training.
        ``specs`` supplies the proposed declarations before local allocation;
        hosts validate these together with any existing schema so window-mode
        restrictions do not depend on whether storage has been created yet."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement check_composition; every Buffer "
            f"backing must, so an impossible plugin pairing fails before data is collected.")

    def close(self) -> None:
        """Release resources (shared memory, CUDA IPC handles, etc.).

        Resource-owning backings make this idempotent and reject further data
        access after closing. Finish acquired read contexts before closing;
        a backing may refuse to close while a batch is still acquired.
        The default owns no resources and does nothing.
        """

    # ------------------------------------------------------------------
    # Properties (set as instance attributes by concrete implementations)
    # ------------------------------------------------------------------

    T: int  # Rollout horizon (timesteps per rollout)
    N: int  # Number of parallel environments
    #: COMPLETE-slot intake threshold for window consumers; None for whole-horizon reads.
    min_complete_slots: int | None
