"""The buffer knob-interaction table — plain data, shared by every host's tests.

Test scaffolding, not framework: it lives under the repo-root ``tests/``, outside
the ``dex_rl`` package (``setup.py`` packages ``src/`` only), and each host's tests
read it from the checkout. dex-rl's own runner imports it as a sibling module
(``from buffer_knob_table import PAIRS``); dex_scale's GPU-backing runner
loads this file by path from the editable dex-rl checkout,
``dex_rl.config_data.config_root().parent / "tests" / "buffer_knob_table.py"``
via ``importlib.util``, and skips with a reason when the checkout has no
``tests/``. One table, both hosts, no copy.

Every row pairs a configuration with a scripted operation sequence and the
observable it must produce; refused pairings are rows too, with the regex the
composition error must match. dex-rl runs the rows against the single-process
SlotBuffer (tests/test_buffer_knobs_pairwise.py); dex_scale runs the same rows
against its GPU backing, so the two hosts are held to one contract.

Row fields: ``name``; ``replay`` (the algo_cfg.replay block, bare names or
``{type, params}``); ``consumer`` ("slot" | "window"); ``learner_read``;
``tolerant`` (whether the algorithm's surrogate tolerates stale rounds); ``rounds``
(capacity in rounds); ``min_complete_slots``; ``level`` ("buffer" | "table");
``script`` (list of ops, below); ``refused`` (regex the raise must match, or None).

Buffer-level ops:  ("fill", version) | ("read", [versions]) | ("fill_raises",)
                   | ("complete_versions", [versions]) | ("empty_rounds", [round idx])
                   | ("draw_cols_within", [round idx]) | ("ready", bool)
                   | ("boundary_reads_sT", terminal_key) — a window draw reads each anchor slot's
                     per-slot boundary field (the s_T bootstrap) and it equals what the slot was filled with
                   | ("rows_are", n_rounds) — total_writes and size both == n_rounds x T (rows, i.e.
                     rounds x T), the unit the off-policy normalizer advance counts in; NOT transitions
Table-level ops:   ("claim", block, version) — honest: asserts writer_may_claim and that the
                   allocator names that block, as a host's writer does | ("draw", block)
                   | ("claimable", block) | ("discarded_unread", n)
                   | ("claimable_raises",) | ("learner_may_draw", bool) | ("consume_frees", block, [blocks])

The ops are host-neutral vocabulary, never method names: a host maps each op
onto its own API. Buffer-level rows drive a whole buffer; table-level rows
drive the slot table directly (the copy_out read mode has no single-process
buffer).
"""
from __future__ import annotations

from dex_rl.core.retention import COPY_OUT, ZERO_COPY

T, N = 4, 2   # the tiny geometry every row assumes: horizon 4, two slots per round

RR = {"type": "ReplayRatio", "target": 1.0, "tolerance_rounds": 2}


def row(name, replay, *, consumer="slot", learner_read=ZERO_COPY, tolerant=True, rounds=3,
        min_complete_slots=None, level="buffer", script=(), refused=None):
    return dict(name=name, replay=replay, consumer=consumer, learner_read=learner_read, tolerant=tolerant,
                rounds=rounds, min_complete_slots=min_complete_slots, level=level, script=list(script),
                refused=refused)


PAIRS = [
    # ── sampling × retention ────────────────────────────────────────────────
    row("OldestFirst x FreeAfterUse: FIFO, each round freed after its read",
        {"sampling": "OldestFirst", "retention": "FreeAfterUse"},
        script=[("fill", 0), ("fill", 1), ("fill", 2), ("read", [0]), ("empty_rounds", [0]),
                ("read", [1]), ("read", [2]), ("complete_versions", [])]),
    row("LeastTrainedFirst x KeepKUses(2): reads 0,1,0,1; a round is freed at its 2nd read",
        {"sampling": "LeastTrainedFirst", "retention": {"type": "KeepKUses", "k": 2}}, rounds=2,
        script=[("fill", 0), ("fill", 1), ("read", [0]), ("read", [1]), ("read", [0]), ("empty_rounds", [0]),
                ("read", [1]), ("complete_versions", [])]),
    row("LeastTrainedFirst x RecycleOldest: the walked pool never frees; a claim recycles the oldest read round",
        {"sampling": "LeastTrainedFirst", "retention": "RecycleOldest", "flow_control": RR}, rounds=2,
        script=[("fill", 0), ("fill", 1), ("read", [0]), ("complete_versions", [0, 1]), ("fill", 2),
                ("complete_versions", [1, 2]), ("read", [1]), ("read", [2])]),   # both untrained: oldest first
    row("LeastTrainedFirst x RecycleOldest x NoFlowControl x a tolerant surrogate: the stale pool is legal and rotates",
        {"sampling": "LeastTrainedFirst", "retention": "RecycleOldest"}, tolerant=True, rounds=2,
        script=[("fill", 0), ("fill", 1), ("read", [0]), ("read", [1]), ("read", [0])]),
    row("UniformReplay x KeepKUses(1): each round read once in some order, then gone",
        {"sampling": "UniformReplay", "retention": {"type": "KeepKUses", "k": 1}, "flow_control": RR}, rounds=2,
        script=[("fill", 0), ("fill", 1), ("read", None), ("read", None), ("complete_versions", [])]),
    row("MixedFreshReplay(0.5) x RecycleOldest: bootstraps all-fresh, then half fresh half replay",
        {"sampling": {"type": "MixedFreshReplay", "fresh_fraction": 0.5}, "retention": "RecycleOldest",
         "flow_control": {"type": "ReplayRatio", "target": 1.0, "tolerance_rounds": 4}}, rounds=4,
        script=[("fill", 0), ("fill", 1), ("fill", 2), ("fill", 3), ("read2", [0, 1]), ("read2_has", 2)]),
    row("VersionWindow(0) x RecycleOldest: only the newest is read; stale unread rounds are dead and recycled first",
        {"sampling": {"type": "VersionWindow", "max_version_gap": 0}, "retention": "RecycleOldest"},
        script=[("fill", 0), ("fill", 1), ("fill", 2), ("read", [2]), ("fill", 3),
                ("complete_versions", [1, 2, 3])]),
    row("UniformWindows x RecycleOldest: a claim needs a read block; a draw supplies it",
        {"sampling": "UniformWindows", "retention": "RecycleOldest"}, consumer="window", min_complete_slots=N,
        script=[("fill", 0), ("fill", 1), ("fill", 2), ("fill_raises",), ("draw_cols_within", [0, 1, 2]),
                ("fill", 3)]),
    row("rows unit: total_writes and size count rounds x T (rows), not transitions — one contract on both hosts",
        {"sampling": "UniformWindows", "retention": "RecycleOldest"}, consumer="window", min_complete_slots=N, rounds=3,
        script=[("fill", 0), ("fill", 1), ("fill", 2), ("rows_are", 3)]),
    row("UniformWindows x RecycleOldest: a boundary draw reads each slot's s_T (terminal_obs), identically on both hosts",
        {"sampling": "UniformWindows", "retention": "RecycleOldest"}, consumer="window", min_complete_slots=N, rounds=3,
        script=[("fill", 0), ("fill", 1), ("fill", 2), ("boundary_reads_sT", "terminal_obs")]),
    row("PrioritizedWindows x RecycleOldest: priority steers the anchors",
        {"sampling": {"type": "PrioritizedWindows", "alpha": 1.0}, "retention": "RecycleOldest"},
        consumer="window", min_complete_slots=N,
        script=[("fill", 0), ("fill", 1), ("fill", 2), ("prioritize_round", 1), ("draw_cols_within", [1])]),
    # ── retention × flow_control ────────────────────────────────────────────
    row("FreeAfterUse x ReplayRatio(1,1): the writer waits once its training debt exceeds one round",
        {"sampling": "OldestFirst", "retention": "FreeAfterUse",
         "flow_control": {"type": "ReplayRatio", "target": 1.0, "tolerance_rounds": 1}},
        script=[("fill", 0), ("fill", 1), ("fill_raises",), ("read", [0]), ("fill", 2)]),
    row("KeepKUses(5) x ReplayRatio: under pressure the claim waits instead of recycling a read round",
        {"sampling": "LeastTrainedFirst", "retention": {"type": "KeepKUses", "k": 5},
         "flow_control": {"type": "ReplayRatio", "target": 1.0, "tolerance_rounds": 1}}, rounds=2, level="table",
        script=[("claim", 0, 0), ("draw", 0), ("claim", 1, 1), ("draw", 1), ("claimable_raises",)]),
    row("RecycleOldest x MinFreshFraction(1.0) x copy_out: the gate waits for freshness while the cursor overwrites stale unread",
        {"sampling": "UniformWindows", "retention": "RecycleOldest",
         "flow_control": {"type": "MinFreshFraction", "fraction": 1.0}}, consumer="window",
        learner_read=COPY_OUT, min_complete_slots=N, rounds=2, level="table",
        script=[("claim", 0, 0), ("claim", 1, 5), ("learner_may_draw", False), ("claimable", 0),
                ("claim", 0, 6), ("discarded_unread", N), ("learner_may_draw", True)]),
    # ── retention × learner_read ────────────────────────────────────────────
    row("RecycleOldest x copy_out: claims walk the address cursor; a wrapped cursor overwrites its block, read or not",
        {"sampling": "UniformWindows", "retention": "RecycleOldest"}, consumer="window", learner_read=COPY_OUT,
        min_complete_slots=N, level="table",
        script=[("claimable", 0), ("claim", 0, 0), ("claimable", 1), ("claim", 1, 1), ("claimable", 2),
                ("claim", 2, 2), ("claimable", 0), ("claim", 0, 3), ("discarded_unread", N)]),
    row("KeepUntilStale(1) x VersionWindow(1) x copy_out: a unit two versions old is never read and is recycled",
        {"sampling": {"type": "VersionWindow", "max_version_gap": 1},
         "retention": {"type": "KeepUntilStale", "max_version_gap": 1}}, learner_read=COPY_OUT, level="table",
        script=[("claim", 0, 0), ("claim", 1, 1), ("claim", 2, 2), ("select_excludes", 0), ("claimable", 0)]),
    row("KeepUntilStale(0) x copy_out: consume sweeps every unleased stale unit",
        {"sampling": "LeastTrainedFirst", "retention": {"type": "KeepUntilStale", "max_version_gap": 0}},
        learner_read=COPY_OUT, level="table",
        script=[("claim", 0, 0), ("claim", 1, 1), ("claim", 2, 5), ("consume_frees", 2, [0, 1])]),
    # ── gated strategies and the slot-granular PER path ─────────────────────
    row("MixedFreshReplay(0.5) x KeepKUses(2) x ReplayRatio: fresh-first, then a mix; a round leaves at its 2nd read",
        {"sampling": {"type": "MixedFreshReplay", "fresh_fraction": 0.5}, "retention": {"type": "KeepKUses", "k": 2},
         "flow_control": {"type": "ReplayRatio", "target": 1.0, "tolerance_rounds": 4}}, rounds=4,
        script=[("fill", 0), ("fill", 1), ("fill", 2), ("fill", 3), ("read2", [0, 1]),   # all fresh: oldest two
                ("read2_has", 2),                                                          # half fresh (2), half replay
                ("complete_rounds", 3)]),                                                  # the replayed round hit k=2: gone
    row("Prioritized(1.0) x RecycleOldest x ReplayRatio: zero-priority rounds are never drawn; the weighted one is",
        {"sampling": {"type": "Prioritized", "alpha": 1.0}, "retention": "RecycleOldest",
         "flow_control": {"type": "ReplayRatio", "target": 1.0, "tolerance_rounds": 4}}, rounds=3,
        script=[("fill", 0), ("fill", 1), ("fill", 2), ("set_priority", 0, 0.0), ("set_priority", 1, 0.0),
                ("read", [2]), ("read", [2]),                                              # weight 0 is never selected
                ("set_priority", 2, 0.0), ("set_priority", 0, 1.0), ("read", [0])]),
    # ── leases: one read in flight per unit; a leased unit is never re-selected ──
    row("LeastTrainedFirst x RecycleOldest: a round held by an in-flight read is not selected until released",
        {"sampling": "LeastTrainedFirst", "retention": "RecycleOldest"}, level="table", rounds=3,
        script=[("claim", 0, 0), ("claim", 1, 1), ("claim", 2, 2), ("acquire", 0), ("select_excludes", 0),
                ("release", 0), ("select_includes", 0)]),
    row("UniformWindows x RecycleOldest: window anchors never land in a leased round",
        {"sampling": "UniformWindows", "retention": "RecycleOldest"}, consumer="window", level="table",
        min_complete_slots=N, rounds=3,
        script=[("claim", 0, 0), ("claim", 1, 1), ("claim", 2, 2), ("acquire", 1), ("select_excludes", 1),
                ("release", 1), ("select_includes", 1)]),
    # ── refused pairings (the raise names the fix) ──────────────────────────
    row("OldestFirst x RecycleOldest: FIFO over a retained pool re-reads one round forever",
        {"sampling": "OldestFirst", "retention": "RecycleOldest"}, refused=r"rotates_pool=False.*LeastTrainedFirst"),
    row("LeastTrainedFirst x RecycleOldest x vanilla PPO: on-policy over retention needs a bound or a tolerant surrogate",
        {"sampling": "LeastTrainedFirst", "retention": "RecycleOldest"}, tolerant=False,
        refused=r"ReplayRatio.*ppo_with_target"),
    row("UniformWindows x FreeAfterUse: a replay draw needs a retained pool",
        {"sampling": "UniformWindows", "retention": "FreeAfterUse"}, consumer="window", min_complete_slots=N,
        refused=r"needs_retained_pool.*RecycleOldest"),
    row("UniformWindows x RecycleOldest x MinFreshFraction x zero_copy: the gate waits on a read it prevents",
        {"sampling": "UniformWindows", "retention": "RecycleOldest",
         "flow_control": {"type": "MinFreshFraction", "fraction": 0.5}}, consumer="window", min_complete_slots=N,
        refused=r"wedges.*ReplayRatio.*copy_out.*VersionWindow"),
    row("MixedFreshReplay x RecycleOldest x zero_copy x NoFlowControl: a gating strategy with nothing to release it",
        {"sampling": {"type": "MixedFreshReplay", "fresh_fraction": 0.5}, "retention": "RecycleOldest"},
        refused=r"MixedFreshReplay can hold the learner back.*wedges.*ReplayRatio"),
    row("OldestFirst x FreeAfterUse x MinFreshFraction: nothing releases the gated learner",
        {"sampling": "OldestFirst", "retention": "FreeAfterUse",
         "flow_control": {"type": "MinFreshFraction", "fraction": 0.5}}, refused=r"wedges.*ReplayRatio"),
    row("UniformWindows x KeepKUses(2): consume-driven residency never frees under a per-draw learner",
        {"sampling": "UniformWindows", "retention": {"type": "KeepKUses", "k": 2}}, consumer="window",
        min_complete_slots=N, refused=r"never consumes.*RecycleOldest.*not yet implemented"),
    row("UniformReplay as a window consumer: slot draws cannot feed a window learner",
        {"sampling": "UniformReplay", "retention": "RecycleOldest"}, consumer="window", min_complete_slots=N,
        refused=r"'slot' granularity.*'window'"),
    row("KeepUntilStale x zero_copy: a lease-waiting eviction stalls writers update-lengths",
        {"sampling": "LeastTrainedFirst", "retention": {"type": "KeepUntilStale", "max_version_gap": 1}},
        refused=r"legal_reads"),
    row("window consumer without min_complete_slots: the intake threshold is required",
        {"sampling": "UniformWindows", "retention": "RecycleOldest"}, consumer="window",
        refused=r"min_complete_slots is required"),
    row("slot consumer with min_complete_slots: a whole-horizon intake is its batch",
        {"sampling": "OldestFirst", "retention": "FreeAfterUse"}, min_complete_slots=N,
        refused=r"min_complete_slots.*whole-horizon"),
]


__all__ = ["PAIRS", "row", "T", "N", "RR", "COPY_OUT", "ZERO_COPY"]
