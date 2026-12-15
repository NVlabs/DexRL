"""Flow control — what paces writers against learners.

A :class:`FlowControl` answers two questions over a
:class:`~dex_rl.buffers.slot_table.SlotTable`, in TRANSITION units so slot
draws and window draws share one currency: may a writer claim now, may the
learner draw now. It declares what the composition check needs: whether it
can hold the learner back, and whether holding the writer back is the
contract (so a gated learner can never deadlock a full pool).

Configured as ``flow_control: {type: dex_rl.buffers.flow.ReplayRatio, target: 1.0,
tolerance_rounds: 1}`` (absent = :class:`NoFlowControl`).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

from dex_rl.core.flow_control import FlowControl

if TYPE_CHECKING:
    from dex_rl.buffers.slot_table import SlotTable
    from dex_rl.core.retention import Retention


class NoFlowControl(FlowControl):
    """Neither side waits on the other."""

    gates_learner = False
    writer_backpressure_is_contract = False
    bounds_replay_ratio = False

    def writer_may_claim(self, table: SlotTable, claim_transitions: int) -> bool:
        """Always True: a writer claims whenever the retention rule can make room."""
        return True

    def learner_may_draw(self, table: SlotTable, draw_transitions: int,
                         within: Optional[slice]) -> bool:
        """Always True: intake (``min_complete_slots``) is the only wait a draw sees."""
        return True


class ReplayRatio(FlowControl):
    """Pin ``trained / inserted`` to ``target`` (the samples-per-insert
    contract), with ``tolerance_rounds`` rounds of slack on either side; the
    two gates overlap for any slack of one round or more (see
    :meth:`writer_may_claim`). The writer is ungated until ``ceil(target)`` rounds have been inserted (the
    seed phase, Reverb's ``min_size_to_sample``): the ratio cannot be sustained
    before that many rounds are resident. A whole-horizon consumer that frees
    each round after one read can never train a round more than once, so
    ``target > 1`` needs a retaining retention — the composition check refuses
    the pairing otherwise."""

    gates_learner = True
    writer_backpressure_is_contract = True
    bounds_replay_ratio = True

    def __init__(self, target: float, tolerance_rounds: int) -> None:
        """Bind ``target`` (> 0, samples per insert) and ``tolerance_rounds`` (int >= 1) of
        steady-state slack."""
        if not target > 0:
            raise ValueError(f"target must be > 0, got {target!r}")
        if int(tolerance_rounds) != tolerance_rounds or tolerance_rounds < 1:
            raise ValueError(f"tolerance_rounds must be an int >= 1, got {tolerance_rounds!r}")
        self.target = float(target)
        self.tolerance_rounds = int(tolerance_rounds)

    def validate_composition(self, *, consumer_granularity: str | None,
                             retention: Retention) -> None:
        """Refuse ``target > 1`` for a whole-horizon consumer over a non-retaining retention:
        reading each round once caps ``trained / inserted`` at 1, so the writer would wait
        forever.
        """
        if consumer_granularity == "slot" and not retention.retains and self.target > 1:
            raise ValueError(
                f"buffer composition: ReplayRatio with target={self.target} asks the learner to "
                f"train each round {self.target}x, but a whole-horizon algorithm over "
                f"{type(retention).__name__} (retains=False) reads a round once and frees it, "
                "so trained/inserted can never exceed 1 and the writer would wait forever. "
                "Use target: 1.0, or a retaining retention (RecycleOldest, KeepKUses(k=...)) "
                "so rounds can be re-read.")
        max_reads = retention.max_slot_reads
        if consumer_granularity == "slot" and max_reads is not None and self.target > max_reads:
            raise ValueError(
                f"buffer composition: ReplayRatio target={self.target} requires more training "
                f"than {type(retention).__name__} allows: at most {max_reads} whole-horizon reads "
                "per slot. Lower target or increase the retention read limit; increasing "
                "tolerance only delays the eventual writer stall.")

    def seed_transitions(self, table: SlotTable) -> int:
        """The seed phase: until ``ceil(target)`` rounds have been inserted the
        writer is never gated — the ratio cannot be sustained before that many
        rounds are resident, and gating the first claim would leave the pool
        empty forever. ``tolerance_rounds`` stays pure steady-state slack."""
        return math.ceil(self.target) * table.round_slots * table.horizon

    def validate_intake(self, *, required_slots: int, round_slots: int) -> None:
        """Reject intake that needs writer progress beyond the guaranteed seed.

        The host includes delayed publication, contiguous context and shard
        placement in required_slots. Draw-size bounds alone cannot release a
        writer while the learner is still waiting for its first legal sample.
        """
        seed_slots = math.ceil(self.target) * round_slots
        if required_slots > seed_slots:
            raise ValueError(
                f"ReplayRatio seed cannot reach intake: requires {required_slots} slots, "
                f"but ceil(target={self.target}) × round_slots={round_slots} guarantees only "
                f"{seed_slots} before writer gating. Reduce intake/context requirements or "
                "use NoFlowControl. Increasing tolerance does not extend the guaranteed seed.")

    def validate_refill(self, *, required_slots: int, round_slots: int,
                        retention: Retention) -> None:
        """Refuse slack that can stop refill before the next whole batch exists.

        After fully trained slots retire, the remaining resident/in-flight
        slots can owe ``target * required_slots`` slot-equivalents of training.
        Reserve that much configured slack without relying on claim overshoot:
        writers can then reach intake even when they claim smaller blocks than
        the learner consumes. A rule that does not retire at consume keeps its
        pool available and needs no such refill allowance.
        """
        if not retention.frees_at_consume:
            return
        required_slack = self.target * required_slots
        if self.tolerance_rounds * round_slots < required_slack:
            minimum = math.ceil(required_slack / round_slots)
            raise ValueError(
                f"ReplayRatio steady-state refill cannot guarantee an intake of {required_slots} "
                f"slots after {type(retention).__name__} retires data: target={self.target} "
                f"requires {required_slack:g} slots of slack, but tolerance_rounds="
                f"{self.tolerance_rounds} x round_slots={round_slots} supplies "
                f"{self.tolerance_rounds * round_slots}. Raise tolerance_rounds to at least "
                f"{minimum}, reduce learner intake, or use retention that does not retire "
                "at consume. Seed coverage alone does not guarantee steady-state progress.")

    def _slack(self, table: SlotTable) -> float:
        """Steady-state slack in transitions: ``tolerance_rounds`` rounds of
        ``round_slots × horizon``."""
        return self.tolerance_rounds * table.round_slots * table.horizon

    def writer_may_claim(self, table: SlotTable, claim_transitions: int) -> bool:
        """Gate on the CURRENT training debt, ``inserted·target − trained``, not
        on the debt the claim would create: the claim's own debt is always
        allowed on top of the slack. That is what makes the two gates overlap
        for every ``tolerance_rounds >= 1`` — the writer admits at
        ``trained >= inserted·target − slack`` and the learner at
        ``trained <= inserted·target + slack − draw`` — so the numerical gates
        overlap. Startup and post-retirement intake need their separate bind-time
        checks; gating on the post-claim debt overlapped only when
        ``tolerance_rounds >= ceil(target / 2)``. A host evaluates this and
        reserves the claim under one lock, so racing writers stay exact."""
        c = table.counters
        if c.inserted < self.seed_transitions(table):
            return True
        return c.inserted * self.target - c.trained <= self._slack(table)

    def learner_may_draw(self, table: SlotTable, draw_transitions: int,
                         within: Optional[slice]) -> bool:
        """Admit a draw while ``trained + draw <= inserted·target + slack``.

        Raises at the first draw larger than ``2·slack``: both gates could then block
        at once (derivation below), which is a wedge, not a wait.
        """
        # The two gates overlap only while one draw fits inside two slacks:
        # writer blocked <=> inserted·t − trained > slack; learner blocked <=>
        # trained > inserted·t + slack − draw; both at once <=> draw > 2·slack.
        # A draw that large would not wait, it would wedge — so it fails here,
        # at the first draw, naming the two knobs that fix it.
        bound = 2 * self._slack(table)
        if draw_transitions > bound:
            round_t = table.round_slots * table.horizon
            raise ValueError(
                f"ReplayRatio(target={self.target}, tolerance_rounds={self.tolerance_rounds}) cannot "
                f"admit a draw of {draw_transitions} transitions: the writer and learner gates "
                f"overlap only for draws of at most 2·tolerance_rounds·round = {bound:.0f} "
                f"transitions (one round = {table.round_slots} slots × {table.horizon} steps = "
                f"{round_t}); a larger draw lets both gates block at once and the pair wedges. "
                f"Raise tolerance_rounds to at least {math.ceil(draw_transitions / (2 * round_t))}, "
                f"or lower the draw (batch_size × window span).")
        c = table.counters
        return c.trained + draw_transitions <= c.inserted * self.target + self._slack(table)


class MinFreshFraction(FlowControl):
    """The learner waits until at least ``fraction`` of the complete pool is
    fresh (within one version of the newest).

    Requires independently scheduled writers and learners, plus a release path
    that can replace stale data without a learner read: e.g. ``RecycleOldest``
    with ``learner_read: copy_out``. ``FreeAfterUse`` is rejected at composition:
    a full stale pool blocks the writer while this gate blocks the only reader
    that could free it. A retaining rule alone is insufficient under
    ``zero_copy``; a sampler that expires units plus a retention victim rule is
    another supported release path.
    """

    gates_learner = True
    writer_backpressure_is_contract = False
    bounds_replay_ratio = False

    def __init__(self, fraction: float) -> None:
        """Bind ``fraction`` in ``(0, 1]``, the minimum share of the complete pool that must
        be within one version of the newest."""
        if not 0 < fraction <= 1:
            raise ValueError(f"fraction must be in (0, 1], got {fraction!r}")
        self.fraction = float(fraction)

    def writer_may_claim(self, table: SlotTable, claim_transitions: int) -> bool:
        """Writers are never gated; this control only holds the learner."""
        return True

    def learner_may_draw(self, table: SlotTable, draw_transitions: int,
                         within: Optional[slice]) -> bool:
        """True once at least ``fraction`` of the complete slots in ``within`` are within one
        version of their newest; False on an empty pool."""
        complete = table.complete_mask(within)
        n = int(complete.sum())
        if n == 0:
            return False
        version = table.version[within if within is not None else slice(None)][complete]
        fresh = int((version >= int(version.max()) - 1).sum())
        return fresh / n >= self.fraction


BUILTIN_FLOWS = (NoFlowControl, ReplayRatio, MinFreshFraction)
