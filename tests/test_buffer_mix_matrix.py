"""Full ReplaySampler x Retention x FlowControl mix coverage, no dex_scale machinery.

Complements the two existing layers:
  * test_buffer_plugins.py enumerates every triple through ``check_composition``
    but only asserts pass/raise, against an oracle that re-implements the rules;
  * the curated ``PAIRS`` table drives ~30 representative mixes through real ops.

This file adds what neither does:
  1. Every generically legal mix either runs on SlotBuffer or is explicitly
     refused at bind because its gates need independently scheduled actors.
  2. Supported slot mixes sustain fill -> draw -> refill; supported window
     mixes hand a per-draw learner a non-empty draw.
  3. EACH composition rule (a)-(h) is fired by an explicit triple whose error
     message must name that rule — an independent hand-written spec, so a bug
     shared by production and the oracle in test_buffer_plugins cannot hide.

Tiny geometry (T=4, N=2) keeps these CPU checks inexpensive.
"""

import numpy as np
import pytest
import torch

from dex_rl.buffers import (
    ZERO_COPY,
    FreeAfterUse,
    KeepKUses,
    KeepUntilStale,
    MinFreshFraction,
    NoFlowControl,
    RecycleOldest,
    ReplayRatio,
    ReplayRules,
    SlotBuffer,
    Status,
    build_strategy,
    check_composition,
)
from dex_rl.core.buffer import NotEnoughUnits
from dex_rl.core.types import TensorSpec

pytestmark = pytest.mark.replay_buffer

T, N, CAP = 4, 2, 4  # horizon, slots per round, capacity in rounds
SPECS = [
    TensorSpec("obs", (2,)), TensorSpec("action", (1,)), TensorSpec("reward", ()),
    TensorSpec("done", (), dtype="bool"), TensorSpec("terminated", (), dtype="bool"),
    TensorSpec("truncated", (), dtype="bool"), TensorSpec("terminal_value", (), per_timestep=False),
]

# name -> build_strategy cfg, at slot granularity (whole-horizon consumers)
SLOT_STRATS = {
    "OldestFirst": "OldestFirst",
    "LeastTrainedFirst": "LeastTrainedFirst",
    "UniformReplay": "UniformReplay",
    "Prioritized": {"type": "Prioritized", "alpha": 1.0},
    "VersionWindow": {"type": "VersionWindow", "max_version_gap": 8},
    "MixedFreshReplay": {"type": "MixedFreshReplay", "fresh_fraction": 0.5},
}
WINDOW_STRATS = {
    "UniformWindows": "UniformWindows",
    "PrioritizedWindows": {"type": "PrioritizedWindows", "alpha": 1.0},
}
RETENTIONS = {
    "FreeAfterUse": FreeAfterUse,
    "KeepKUses": lambda: KeepKUses(2),
    "KeepUntilStale": lambda: KeepUntilStale(8),
    "RecycleOldest": RecycleOldest,
}
FLOWS = {
    "NoFlowControl": NoFlowControl,
    "ReplayRatio": lambda: ReplayRatio(target=1.0, tolerance_rounds=2),
    "MinFreshFraction": lambda: MinFreshFraction(fraction=0.5),
}

# Independent host expectations for the built-ins above. Generic composition
# legality alone does not promise a serial collector/learner can pace a gate.
CONCURRENT_SAMPLERS = {"VersionWindow", "MixedFreshReplay"}
CONCURRENT_FLOWS = {"ReplayRatio", "MinFreshFraction"}


def _fill(buf, version):
    h = buf.begin_rollout(policy_version=version)
    for t in range(T):
        buf.add_timestep(
            h, obs=torch.full((N, 2), float(version)), action=torch.zeros(N, 1),
            reward=torch.zeros(N), done=torch.zeros(N, dtype=torch.bool),
            terminated=torch.zeros(N, dtype=torch.bool), truncated=torch.zeros(N, dtype=torch.bool))
    buf.set_batch_tensor(h, "terminal_value", torch.full((N,), float(version)))
    buf.end_rollout(h)


def _legal(strategy, retention, flow, *, granularity, learner_read=ZERO_COPY, tolerant=True):
    """The composition passes (no raise). Behavioral tests skip illegal mixes —
    their rejection is this file's rule tests + the static matrix."""
    try:
        check_composition(strategy=strategy, replay_rules=ReplayRules(retention=retention, flow=flow),
                          learner_read=learner_read, consumer_granularity=granularity,
                          staleness_tolerant=tolerant)
        return True
    except ValueError:
        return False


def _bind_local(buf, strategy, sname, fname, granularity, **kwargs):
    """Assert the local host contract; return whether this mix can be driven."""
    gates = ([fname] if fname in CONCURRENT_FLOWS else [])
    if sname in CONCURRENT_SAMPLERS:
        gates.append(sname)
    if gates:
        with pytest.raises(ValueError, match="single-process SlotBuffer cannot pace") as exc:
            buf.check_composition(strategy, granularity, staleness_tolerant=True, **kwargs)
        assert "independently scheduled writers and learners" in str(exc.value)
        for name in gates:
            assert name in str(exc.value)
        return False
    buf.check_composition(strategy, granularity, staleness_tolerant=True, **kwargs)
    return True


# ── 1. legal slot mixes run locally or explicitly require another host ──────

@pytest.mark.parametrize("fname", FLOWS)
@pytest.mark.parametrize("rname", RETENTIONS)
@pytest.mark.parametrize("sname", SLOT_STRATS)
def test_legal_slot_mix_is_live_or_rejected_by_local_host(sname, rname, fname):
    """Serial-compatible mixes sustain fills and draws; gated mixes fail at bind."""
    strat = build_strategy(SLOT_STRATS[sname], granularity="slot")
    retention, flow = RETENTIONS[rname](), FLOWS[fname]()
    if not _legal(strat, retention, flow, granularity="slot"):
        pytest.skip("illegal at slot/zero_copy — its rejection is covered elsewhere")

    buf = SlotBuffer(T, N, capacity_slots=CAP * N, replay_rules=ReplayRules(retention=retention, flow=flow))
    buf.create_from_specs(SPECS)
    if not _bind_local(buf, strat, sname, fname, "slot"):
        return

    # Interleave collection and training. A full retained pool can refuse a
    # claim until the learner consumes data, even without a pacing gate.
    draws = refills = 0
    for step in range(6 * CAP):
        try:
            _fill(buf, step)
            refills += 1
        except NotEnoughUnits:
            pass  # no room this step — a draw will free or make a slot recyclable
        if buf.ready_to_draw():
            with buf.acquire() as b:
                assert b.data["_version"].numel() > 0, (sname, rname, fname, "empty batch")
            draws += 1

    assert draws >= 2, (sname, rname, fname, f"learner drew {draws}x — starved/wedged")
    assert refills >= 2, (sname, rname, fname, f"writer filled {refills}x — back-pressure wedged")
    assert buf.table.counters.trained > 0, (sname, rname, fname, "nothing was ever trained on")


# ── 2. legal window mixes draw locally or require another host ──────────────

@pytest.mark.parametrize("fname", FLOWS)
@pytest.mark.parametrize("rname", RETENTIONS)
@pytest.mark.parametrize("sname", WINDOW_STRATS)
def test_legal_window_mix_draws_or_is_rejected_by_local_host(sname, rname, fname):
    """Serial-compatible replay draws anchors; paced replay is refused at bind."""
    strat = build_strategy(WINDOW_STRATS[sname], granularity="window")
    retention, flow = RETENTIONS[rname](), FLOWS[fname]()
    if not _legal(strat, retention, flow, granularity="window"):
        pytest.skip("illegal at window/zero_copy — its rejection is covered elsewhere")

    buf = SlotBuffer(T, N, capacity_slots=CAP * N, min_complete_slots=N,
                     replay_rules=ReplayRules(retention=retention, flow=flow))
    buf.create_from_specs(SPECS)
    if not _bind_local(buf, strat, sname, fname, "window", min_draw_span=1):
        return
    for v in range(CAP):
        _fill(buf, v)

    # Each anchor spans one transition from the completed pool.
    _, cols = buf.draw_anchors(strat, 6, span=1)
    assert len(cols) > 0, (sname, rname, fname, "window learner drew nothing")
    resident = np.flatnonzero(buf.table.status == Status.COMPLETE)
    assert set(cols.tolist()) <= set(resident.tolist()), (sname, rname, fname, "drew a non-complete slot")


# ── 3. each rule (a)-(h) fires, named, on an explicit trigger ────────────────
# An independent hand-written spec: config chosen so the named rule is the FIRST
# violated, and a token unique to its message. Not derived from production logic.

RULE_TRIGGERS = [
    # rule, strategy cfg, build gran, consumer gran, retention, flow, read, tolerant, message token
    ("a", "OldestFirst", "slot", "slot", KeepUntilStale(8), NoFlowControl(), ZERO_COPY, True, "legal_reads"),
    ("b", "UniformWindows", "window", "slot", RecycleOldest(), NoFlowControl(), ZERO_COPY, True, "granularity"),
    ("c", "UniformReplay", "slot", "slot", FreeAfterUse(), NoFlowControl(), ZERO_COPY, True, "needs_retained_pool"),
    ("e", "OldestFirst", "slot", "slot", RecycleOldest(), NoFlowControl(), ZERO_COPY, True, "rotates_pool"),
    ("g", "OldestFirst", "slot", "slot", FreeAfterUse(), ReplayRatio(target=3.0, tolerance_rounds=3), ZERO_COPY, True, "train each round"),
    ("f", "LeastTrainedFirst", "slot", "slot", RecycleOldest(), NoFlowControl(), ZERO_COPY, False, "did not produce"),
    ("h", "UniformWindows", "window", "window", KeepKUses(2), NoFlowControl(), ZERO_COPY, True, "frees_at_consume"),
    ("d", "OldestFirst", "slot", "slot", FreeAfterUse(), MinFreshFraction(0.5), ZERO_COPY, True, "hold the learner back"),
]


@pytest.mark.parametrize("rule,cfg,build_gran,consumer_gran,retention,flow,read,tolerant,token",
                         RULE_TRIGGERS, ids=[c[0] for c in RULE_TRIGGERS])
def test_rule_fires_and_names_itself(rule, cfg, build_gran, consumer_gran, retention, flow, read, tolerant, token):
    strategy = build_strategy(cfg, granularity=build_gran)
    with pytest.raises(ValueError, match="buffer composition") as exc:
        check_composition(strategy=strategy, replay_rules=ReplayRules(retention=retention, flow=flow),
                          learner_read=read, consumer_granularity=consumer_gran, staleness_tolerant=tolerant)
    assert token in str(exc.value), (rule, token, str(exc.value))


def test_every_rule_has_a_trigger():
    """The trigger table exercises all eight composition rules (a)-(h)."""
    assert {t[0] for t in RULE_TRIGGERS} == set("abcdefgh")


# ── 4. generic legality and local execution both retain coverage ────────────

def test_some_slot_and_window_mixes_are_legal():
    """Guard both generic legality and actual local execution against empty sets."""
    slot = [(s, r, f) for s in SLOT_STRATS for r in RETENTIONS for f in FLOWS
            if _legal(build_strategy(SLOT_STRATS[s], granularity="slot"), RETENTIONS[r](), FLOWS[f](),
                      granularity="slot")]
    window = [(s, r, f) for s in WINDOW_STRATS for r in RETENTIONS for f in FLOWS
              if _legal(build_strategy(WINDOW_STRATS[s], granularity="window"), RETENTIONS[r](), FLOWS[f](),
                        granularity="window")]
    assert len(slot) >= 3 and len(window) >= 2, (len(slot), len(window))
    for mixes in (slot, window):
        assert any(s not in CONCURRENT_SAMPLERS and f not in CONCURRENT_FLOWS
                   for s, _, f in mixes), "no legal mix exercises local collection and drawing"
        assert any(s in CONCURRENT_SAMPLERS or f in CONCURRENT_FLOWS
                   for s, _, f in mixes), "no legal mix exercises the local gate rejection"
