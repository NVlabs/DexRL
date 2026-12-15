"""Check whether sampling, retention, flow control and buffer layout compose.

Each plugin declares what it promises and what it needs (class attributes the
family's ABC enforces at definition time); this module is the one place those
declarations meet. It runs where a buffer is built for an algorithm, so
incompatible declared capabilities fail before the first draw. Hosts also
validate intake geometry and scheduling constraints; plugin declarations do
not prove liveness for arbitrary implementations or runtime failures.

The rules, each a one-line consequence of the declarations:

(a) ``learner_read`` must be one of the retention rule's ``legal_reads`` —
    a zero-copy read leases its slots for the whole update, and a rule whose
    eviction waits on leases would stall writers update-lengths under it.
(b) the strategy draws at the granularity the algorithm consumes — a window
    learner cannot be handed whole slots, nor the reverse.
(c) a strategy that re-draws trained units (``needs_retained_pool``) needs a
    retention rule that ``retains`` — under free-after-use its pool is empty
    by the second update.
(d) if anything can hold the learner back (a gating strategy or flow control),
    something must be guaranteed to release it: writer back-pressure as the flow
    control's contract (training is what admits the next claim), a retention
    that ``frees_without_read`` under this read mode, or a victim rule together
    with a strategy that ``expires_units`` (the blocks the gate refuses become
    dead data the writer may recycle unread). A victim rule alone is not
    enough: it frees only READ blocks, and the unread ones are unread because
    the gate is stopping the learner — never-evict-unread then stops the writer
    too, and the pool wedges at 100% blocked. A gate must never wait on a read
    it is itself preventing.
(e) over a pool nothing frees, the strategy must ``rotates_pool`` — storage-order
    FIFO re-selects the same oldest unit forever while fresh rounds go unread
    (the learner runs at replay speed on one stale round and the policy walks
    away from the data).
(g) a replay-ratio target above 1 asks the learner to train each transition
    more than once; a whole-horizon consumer that frees a round after its one
    read cannot, so the ratio can never be met and the writer waits forever.
    Such a flow control needs a retaining retention (or a window learner,
    which draws many batches per round).
(h) a retention whose residency is decided at consume (``frees_at_consume``)
    and not on the draw path (``frees_on_draw``) never frees under a
    per-draw learner, which never consumes; it would silently behave as
    RecycleOldest. Refused until per-draw use-count eviction exists.
(f) a whole-horizon (on-policy) algorithm over a retaining replay rule is training
    on transitions the behaviour policy did not produce; that is legal only
    when the flow control ``bounds_replay_ratio`` (the learner cannot outrun
    the writer) or the algorithm's loss is staleness-tolerant, which is derived
    from the surrogate alone (target-anchored or decoupled; DAgger's pure
    behaviour cloning) and never a config key of its own. Vanilla PPO over
    uniform replay trained nothing — the clip muted 97% of the batch.
"""
from __future__ import annotations

from collections.abc import Collection
from typing import Optional

from dex_rl.buffers.slot_table import ReplayRules
import torch

from dex_rl.core.replay_sampler import ReplaySampler
from dex_rl.core.types import WindowMode, validate_window_mode


def check_window_retention(window_mode: WindowMode, replay_rules: ReplayRules, *,
                           consumer_granularity: str | None = None) -> None:
    """Check residency for layouts and consumers that never consume whole slots."""
    if window_mode in ("logical", "trailing") and not replay_rules.retaining:
        raise ValueError(f"window_mode={window_mode} requires retaining replay")
    if consumer_granularity == "window" and not replay_rules.retaining:
        raise ValueError(
            f"buffer composition: a window consumer requires retaining replay, but "
            f"{type(replay_rules.retention).__name__} declares retains=False. "
            f"Window draws do not consume slots; use a retaining replay rule such as RecycleOldest.")


def validate_replay_intake(consumer_granularity: str, min_complete_slots: int | None, *,
                           capacity_slots: int | None = None, horizon: int | None = None,
                           min_draw_span: int = 0, window_mode: WindowMode = "default") -> None:
    """Validate intake when planning a read, then against its host geometry.

    Args:
        consumer_granularity: ``window`` requires a threshold; ``slot`` forbids it.
        min_complete_slots: COMPLETE slots required before window training starts.
        capacity_slots: Available local or shard slots, once storage is known.
        horizon: Nominal steps per slot, once storage is known.
        min_draw_span: Minimum number of steps in one training sample.
        window_mode: Trailing context extends samples beyond nominal intake rows.
    """
    if consumer_granularity == "slot":
        if min_complete_slots is not None:
            raise ValueError("algo_cfg.replay.min_complete_slots does not apply to a whole-horizon algorithm")
        return
    if consumer_granularity != "window":
        raise ValueError(f"unknown consumer granularity: {consumer_granularity!r}")
    if min_complete_slots is None:
        raise ValueError("algo_cfg.replay.min_complete_slots is required for a per-draw algorithm")
    if type(min_complete_slots) is not int or min_complete_slots < 1:
        raise ValueError(
            f"algo_cfg.replay.min_complete_slots={min_complete_slots!r} must be a positive integer")
    if capacity_slots is not None and min_complete_slots > capacity_slots:
        raise ValueError(
            f"algo_cfg.replay.min_complete_slots={min_complete_slots} exceeds the available "
            f"capacity of {capacity_slots} slots")
    if horizon is not None and window_mode != "trailing" and min_complete_slots * horizon < min_draw_span:
        raise ValueError(
            f"algo_cfg.replay.min_complete_slots={min_complete_slots} x T={horizon} "
            f"holds {min_complete_slots * horizon} steps, fewer than the {min_draw_span} one sample spans "
            f"(the algorithm's minimum draw span)")
    if horizon is not None and window_mode == "default" and min_draw_span > horizon:
        raise ValueError(
            f"the algorithm's minimum draw span of {min_draw_span} steps (n_step + 1, or "
            f"burn_in + seq_length + n_step) exceeds rollout_horizon T={horizon}; under "
            f"window_mode=default a window never leaves its slot")


def check_composition(*, strategy: Optional[ReplaySampler], replay_rules: ReplayRules, learner_read: str,
                      consumer_granularity: Optional[str],
                      staleness_tolerant: bool = False,
                      consumer: Optional[str] = None,
                      window_mode: WindowMode = "default",
                      boundary_keys: Collection[str] = ()) -> None:
    """Raise ``ValueError`` naming both sides of the first rule violated.

    When every rule passes for a whole-horizon (``"slot"``) consumer, the two
    construction-time lines a retaining replay rule earns are printed here, so the
    bind site is one call: accepted staleness (a tolerant surrogate over a
    retaining replay rule) and an unbounded replay ratio (a retaining replay rule with
    nothing pacing the learner). A window consumer earns neither — a replay
    learner re-reads by design.

    Args:
        strategy:             The algorithm's sampling strategy, or None for a
                              whole-horizon consumer with no per-draw path.
        replay_rules:         The buffer's retention + flow control.
        learner_read:         The buffer's read mode (``zero_copy`` / ``copy_out``).
        consumer_granularity: ``"window"`` / ``"slot"`` — what the algorithm
                              consumes; None skips the granularity rule.
        staleness_tolerant:   The algorithm's declaration, derived from its
                              surrogate (target-anchored or decoupled PPO; pure
                              behaviour cloning), that its loss stays well-posed
                              on transitions an older policy produced. Read by
                              rule (f) for whole-horizon consumers only.
        consumer:             The algorithm's name for the two printed lines
                              (``"PPO"`` / ``"DAgger"``); a generic noun when
                              a caller has none.
        window_mode:          Buffer layout. Logical/trailing context requires
                              retaining replay and a window consumer; default
                              supports either granularity.
        boundary_keys:        Declared per-slot fields without a time axis.
                              Logical/trailing windows require per-step context.
    """
    mode = validate_window_mode(window_mode)
    check_window_retention(mode, replay_rules)
    if mode in ("logical", "trailing"):
        if consumer_granularity != "window":
            raise ValueError(f"window_mode={mode} requires a window consumer")
        if boundary_keys:
            raise ValueError(
                f"window_mode={mode} requires per-step context, not per-slot boundary fields: "
                f"{sorted(boundary_keys)}")

    retention, flow = replay_rules.retention, replay_rules.flow
    r_name, f_name = type(retention).__name__, type(flow).__name__

    if learner_read not in retention.legal_reads:                                   # (a)
        raise ValueError(
            f"buffer composition: {r_name} declares legal_reads={sorted(retention.legal_reads)}, "
            f"but the buffer reads {learner_read!r}.")

    gated_by = [f_name] if flow.gates_learner else []
    if strategy is not None:
        req = strategy.requirements
        s_name = type(strategy).__name__
        if consumer_granularity is not None and req.granularity != consumer_granularity:  # (b)
            raise ValueError(
                f"buffer composition: {s_name} draws at {req.granularity!r} granularity "
                f"but the algorithm consumes {consumer_granularity!r} draws.")
        if req.needs_retained_pool and not retention.retains:                           # (c)
            raise ValueError(
                f"buffer composition: {s_name} re-draws units after they were trained on "
                f"(needs_retained_pool), but {r_name} frees them at their first read "
                f"(retains=False). Use a retaining replay rule such as RecycleOldest.")
        if req.gates_learner:
            gated_by.append(s_name)
        if retention.retains and not req.rotates_pool:                                   # (e)
            raise ValueError(
                f"buffer composition: {s_name} re-selects the same oldest unit while it stays "
                f"complete (rotates_pool=False), and {r_name} never frees it (retains=True): "
                f"the learner would re-read one stale round forever while fresh rounds go "
                f"unread. Use LeastTrainedFirst (the whole-horizon strategy under retention) "
                f"or another rotating strategy, or FreeAfterUse.")
    check_window_retention(mode, replay_rules, consumer_granularity=consumer_granularity)
    if consumer_granularity == "window" and retention.retains \
            and retention.frees_at_consume and not retention.frees_on_draw:                  # (h)
        raise ValueError(
            f"buffer composition: {r_name} decides residency at consume (frees_at_consume) and "
            f"not on the draw path (frees_on_draw=False); a per-draw learner never consumes, so "
            f"under it {r_name} would never free a slot and silently behave as RecycleOldest. "
            f"Use RecycleOldest for the ring (or FreeAfterUse for lockstep). Per-draw use-count "
            f"eviction is a planned follow-up, not yet implemented.")
    flow.validate_composition(consumer_granularity=consumer_granularity, retention=retention)
    if consumer_granularity == "slot" and retention.retains \
            and not (flow.bounds_replay_ratio or staleness_tolerant):                     # (f)
        raise ValueError(
            f"buffer composition: a whole-horizon (on-policy) algorithm over {r_name} "
            f"(retains=True) trains on transitions its behaviour policy did not produce, and "
            f"neither {f_name} bounds the replay ratio nor does the algorithm declare its loss "
            f"staleness-tolerant. Make it legal one of two ways: flow_control: ReplayRatio "
            f"{{target, tolerance_rounds}}, or a target-anchored / decoupled surrogate "
            f"(policy_surrogate: ppo_with_target | decoupled). "
            f"ReplayRatio requires independently scheduled writers and learners; a serial host "
            f"must use the staleness-tolerant surrogate option.")

    expires = strategy is not None and strategy.requirements.expires_units
    released = (flow.writer_backpressure_is_contract
                or retention.frees_without_read(learner_read)
                or (retention.has_victim_rule and expires))
    if gated_by and not released:                                                        # (d)
        raise ValueError(
            f"buffer composition: {' and '.join(gated_by)} can hold the learner back "
            f"(gates_learner), and nothing is guaranteed to release it: {f_name} does not make "
            f"writer back-pressure its contract, {r_name} frees nothing without a learner read "
            f"under learner_read={learner_read!r}, and the strategy does not expire units — the "
            f"blocks the gate refuses stay unread, never-evict-unread stops the writer, and the "
            f"pool wedges at 100% blocked. Make it legal with flow_control: ReplayRatio "
            f"{{target, tolerance_rounds}}, retention: RecycleOldest under learner_read: copy_out, "
            f"or a strategy that expires units (VersionWindow {{max_version_gap}}) with a "
            f"retention that has a victim rule.")

    if consumer_granularity == "slot":
        algo = consumer or "the whole-horizon consumer"
        _announce_accepted_staleness(algo, replay_rules, staleness_tolerant)
        _warn_unbounded_reread(algo, replay_rules)


def _announce_accepted_staleness(algo: str, replay_rules: ReplayRules, tolerant: bool) -> None:
    """Accepted staleness is visible, never silent: one line at construction
    when the surrogate makes the loss staleness-tolerant over a retaining replay rule."""
    if tolerant and replay_rules.retaining:
        print(f"[replay] {algo} trains on a retained pool ({type(replay_rules.retention).__name__}); its "
              f"surrogate tolerates stale rounds, so the pairing is legal — watch the "
              f"stale / reads / fresh metrics: batches may be several policy versions old.")


def _warn_unbounded_reread(algo: str, replay_rules: ReplayRules) -> None:
    """One line at construction when a whole-horizon learner sits on a
    retaining replay rule with nothing bounding its replay ratio: it will re-read
    the freshest round as often as it is faster than the writer. A tolerant
    surrogate bounds the correction, not the compute or the re-reads;
    ``flow_control: ReplayRatio`` is what paces the learner to the data."""
    if replay_rules.retaining and not replay_rules.flow.bounds_replay_ratio:
        print(f"[replay] {algo} over {type(replay_rules.retention).__name__} with "
              f"{type(replay_rules.flow).__name__}: nothing bounds the replay ratio, so the learner "
              f"re-reads the freshest round as many times as it outpaces the writer (reads "
              f"cycles 0, 1, 2, … while reward stalls). A concurrent host can use "
              f"flow_control: ReplayRatio {{target: 1.0, tolerance_rounds: 1}} to pace the "
              f"learner to fresh data.")


def probe_window_starts(sampler: ReplaySampler, *, max_start: int, device, stride: int = 1) -> None:
    """Call the sampler's ``window_starts`` once at bind and check it on the host.

    Row starts index the payload and the stored-state snapshots on the GPU
    without a per-draw check (each would cost a device sync every draw), so a
    plugin returning starts outside ``[0, max_start]`` would surface as an
    asynchronous CUDA fault and one off the ``stride`` grid would silently read
    the preceding window's stored state. One probe at bind time names the plugin
    instead; both hosts call it at stride 1, and a recurrent algorithm probes
    again at its configured stride.
    """
    dev = torch.device(device)
    count = 64
    generator = torch.Generator(device=dev).manual_seed(0)
    starts = sampler.window_starts(count, max_start=max_start, stride=stride, device=dev, generator=generator)
    name = type(sampler).__name__
    if not isinstance(starts, torch.Tensor) or starts.dtype != torch.int64 or tuple(starts.shape) != (count,):
        raise ValueError(f"{name}.window_starts must return an int64 [count] tensor, got "
                         f"{getattr(starts, 'dtype', type(starts).__name__)} shape={tuple(getattr(starts, 'shape', ()))}")
    if starts.device.type != dev.type:
        raise ValueError(f"{name}.window_starts returned starts on {starts.device}; storage is on {dev}")
    host = starts.cpu()                                    # one host sync, at bind only
    lo, hi = int(host.min()), int(host.max())
    if lo < 0 or hi > max_start:
        raise ValueError(f"{name}.window_starts returned starts in [{lo}, {hi}], outside [0, {max_start}]")
    if bool((host % stride).any()):
        raise ValueError(f"{name}.window_starts returned starts off the {stride}-step stride grid "
                         f"that stored-state snapshots are indexed on")
