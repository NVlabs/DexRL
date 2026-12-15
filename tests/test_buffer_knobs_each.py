"""One test per buffer knob, asserting its DEFINING property on a tiny SlotBuffer.

Each test's first docstring sentence is the plugin's own first docstring
sentence, so the test is the spec. Legality of pairings is not tested here —
see test_buffer_knobs_pairwise.py for how the knobs interact.
"""
import numpy as np
import pytest
import torch

from dex_rl.buffers import FreeAfterUse, KeepKUses, KeepUntilStale, MinFreshFraction, NoFlowControl, RecycleOldest, ReplayRatio, ReplayRules, SlotBuffer, Status
from dex_rl.core.retention import COPY_OUT, ZERO_COPY
from dex_rl.buffers import sampling as S
from dex_rl.buffers.slot_table import SlotTable
from dex_rl.core.buffer import NotEnoughUnits
from dex_rl.core.planner import EpochPermutation
from dex_rl.core.types import TensorSpec

pytestmark = pytest.mark.replay_buffer

T, N = 4, 2
SPECS = [TensorSpec("obs", (2,)), TensorSpec("action", (1,)), TensorSpec("reward", ()),
         TensorSpec("done", (), dtype="bool"), TensorSpec("terminated", (), dtype="bool"),
         TensorSpec("truncated", (), dtype="bool"),
         TensorSpec("terminal_value", (), per_timestep=False)]


def make(rounds=3, retention=None, flow=None, *, batch_rounds=None, min_complete_slots=None):
    replay_rules = ReplayRules(**{k: v for k, v in (("retention", retention), ("flow", flow)) if v is not None})
    buf = SlotBuffer(T, N, capacity_slots=rounds * N, batch_slots=None if batch_rounds is None else batch_rounds * N,
                     min_complete_slots=min_complete_slots, replay_rules=replay_rules)
    buf.create_from_specs(SPECS)
    return buf


def fill(buf, version):
    """One round whose obs[:, 0] encodes version * 10 + t."""
    h = buf.begin_rollout(policy_version=version)
    for t in range(T):
        buf.add_timestep(h, obs=torch.stack([torch.full((N,), version * 10.0 + t), torch.arange(N).float()], -1),
                         action=torch.zeros(N, 1), reward=torch.zeros(N),
                         done=torch.zeros(N, dtype=torch.bool), terminated=torch.zeros(N, dtype=torch.bool),
                         truncated=torch.zeros(N, dtype=torch.bool))
    buf.set_batch_tensor(h, "terminal_value", torch.full((N,), float(version)))
    buf.end_rollout(h)


def read(buf):
    """Acquire once; return the sorted set of versions in the batch."""
    with buf.acquire() as b:
        return sorted(b.data["_version"].unique().tolist())


def bind(buf, strategy, granularity="slot", **kw):
    kw.setdefault("staleness_tolerant", True)
    buf.check_composition(strategy, granularity, **kw)


def table(n_blocks, retention=None, flow=None, learner_read=ZERO_COPY):
    replay_rules = ReplayRules(**{k: v for k, v in (("retention", retention), ("flow", flow)) if v is not None})
    return SlotTable(n_blocks * N, horizon=T, replay_rules=replay_rules, round_slots=N, learner_read=learner_read)


def claim_complete(tab, block, version):
    slots = np.arange(block * N, (block + 1) * N)
    tab.claim(slots, version)
    tab.complete(slots)
    return slots


# ── sampling strategies ─────────────────────────────────────────────────────

def test_oldest_first():
    """Whole units in claim order, oldest first — storage-order FIFO, the
    whole-horizon default under FreeAfterUse."""
    buf = make(3, FreeAfterUse())
    bind(buf, S.OldestFirst())
    for v in (0, 1, 2):
        fill(buf, v)
    assert [read(buf) for _ in range(3)] == [[0], [1], [2]]


def test_least_trained_first():
    """Whole units, the least-trained first and the oldest claim among equals:
    coverage-driven whole-horizon reads over a retained pool."""
    buf = make(3, RecycleOldest())
    bind(buf, S.LeastTrainedFirst())
    for v in (0, 1, 2):
        fill(buf, v)
    assert [read(buf) for _ in range(4)] == [[0], [1], [2], [0]]   # once each, then the oldest again


def test_uniform_replay():
    """Uniform over complete units WITHOUT replacement — a unit appears at most
    once per batch."""
    tab = table(4, RecycleOldest())
    for b in range(4):
        claim_complete(tab, b, b)
    rng = np.random.default_rng(0)
    hits = np.zeros(4 * N)
    for _ in range(2000):
        pick = S.UniformReplay().select(tab.view(), 4, rng)
        assert len(set(pick.tolist())) == 4                     # without replacement
        hits[pick] += 1
    assert (abs(hits / 2000 - 0.5) < 0.05).all()                # each unit in half the draws


def test_prioritized():
    """Units without replacement, weighted by priority ** alpha (PER)."""
    tab = table(4, RecycleOldest())
    for b in range(4):
        claim_complete(tab, b, b)
    tab.priority[0] = 100.0                                     # the column the learner writes
    rng = np.random.default_rng(0)
    first = sum(int(S.Prioritized(alpha=1.0).select(tab.view(), 1, rng)[0] == 0) for _ in range(500))
    assert first > 450                                          # 100 / (100 + 7) of the mass


def test_version_window():
    """Only units within max_version_gap of the pool's newest version, freshest
    version first; older claim order breaks ties."""
    tab = table(4, RecycleOldest())
    for b, v in enumerate((0, 1, 2, 3)):
        claim_complete(tab, b, v)
    pick = S.VersionWindow(max_version_gap=1).select(tab.view(), 2 * N, np.random.default_rng(0))
    assert sorted(tab.version[pick].tolist()) == [2] * N + [3] * N     # v0, v1 excluded
    assert tab.version[pick[:N]].tolist() == [3] * N                    # freshest first
    with pytest.raises(NotEnoughUnits):                                  # gates when too few qualify
        S.VersionWindow(max_version_gap=0).select(tab.view(), N + 1, np.random.default_rng(0))


def test_mixed_fresh_replay():
    """A guaranteed MINIMUM fraction of never-trained units, oldest first; the
    remainder uniform from already-trained units AS AVAILABLE, with fresh units
    covering any replay shortfall."""
    tab = table(4, RecycleOldest())
    for b in range(4):
        claim_complete(tab, b, b)
    rng = np.random.default_rng(0)
    strat = S.MixedFreshReplay(fresh_fraction=0.5)
    pick = strat.select(tab.view(), 4, rng)                    # nothing trained yet: all fresh, oldest first
    assert pick.tolist() == [0, 1, 2, 3]
    tab.account_draw(np.arange(4, 8), T)                         # blocks 2, 3 trained
    pick = strat.select(tab.view(), 4, rng)
    assert sorted(pick[:2].tolist()) == [0, 1] and set(pick[2:].tolist()) <= {4, 5, 6, 7}


def test_uniform_windows():
    """iid anchors WITH replacement — a unit appears as often as chance puts it
    there."""
    buf = make(3, RecycleOldest(), min_complete_slots=N)
    bind(buf, S.UniformWindows(), "window")
    for v in (0, 1, 2):
        fill(buf, v)
    W = 2
    rows, cols = buf.draw_anchors(S.UniformWindows(), 600, span=W)
    assert rows.max() <= T - W and rows.min() >= 0
    assert set(cols.tolist()) == set(range(3 * N))              # with replacement, every slot reached
    assert len(cols.tolist()) == 600


def test_prioritized_windows():
    """Anchors with replacement, weighted by priority ** alpha (PER)."""
    buf = make(3, RecycleOldest(), min_complete_slots=N)
    bind(buf, S.PrioritizedWindows(alpha=1.0), "window")
    for v in (0, 1, 2):
        fill(buf, v)
    buf.write_priorities(np.arange(N), np.full(N, 100.0))       # the learner's write-back for round 0
    _, cols = buf.draw_anchors(S.PrioritizedWindows(alpha=1.0), 500, span=1)
    assert (cols < N).float().mean() > 0.9


# ── retention ───────────────────────────────────────────────────────────────

def test_free_after_use():
    """Free every slot as soon as its one read ends — the on-policy default."""
    buf = make(3, FreeAfterUse())
    bind(buf, S.OldestFirst())
    fill(buf, 0)
    fill(buf, 1)
    read(buf)
    assert buf.table.status[:N].tolist() == [Status.EMPTY] * N          # exactly the acquired set
    assert buf.table.status[N:2 * N].tolist() == [Status.COMPLETE] * N  # the other round untouched


def test_keep_k_uses():
    """Free a slot at its k-th training read."""
    buf = make(2, KeepKUses(k=2))
    bind(buf, S.LeastTrainedFirst())
    fill(buf, 0)
    fill(buf, 1)
    read(buf)                                                   # round 0, read once: kept
    assert buf.complete_slots == 2 * N
    fill(buf, 2)                                                # recycles the oldest READ round (0)
    assert sorted(buf.metadata().version[buf.metadata().complete].tolist()) == [1] * N + [2] * N
    assert [read(buf) for _ in range(3)] == [[1], [2], [1]]     # v1's second read is its k-th
    assert buf.table.status[N:].tolist() == [Status.EMPTY] * N  # ... and frees it
    tab = table(2, KeepKUses(k=5), ReplayRatio(target=1.0, tolerance_rounds=1))
    for b in range(2):
        claim_complete(tab, b, b)
    tab.account_draw(np.arange(2 * N), T)
    with pytest.raises(NotEnoughUnits):                         # under ReplayRatio the claim waits instead
        tab.claimable_block(N)


def test_keep_until_stale():
    """Retain until a slot's version falls more than max_version_gap below the
    pool's newest; each consume sweeps every unleased stale slot."""
    tab = table(3, KeepUntilStale(max_version_gap=0), learner_read=COPY_OUT)
    claim_complete(tab, 0, 0)
    claim_complete(tab, 1, 1)
    new = claim_complete(tab, 2, 5)
    tab.acquire(new)
    freed = tab.consume(new)                                    # sweep: everything below 5
    assert sorted(freed.tolist()) == list(range(2 * N))
    # dead-unread recycles: a bound VersionWindow marks a stale unread block dead
    tab = table(2, KeepUntilStale(max_version_gap=3), learner_read=COPY_OUT)
    claim_complete(tab, 0, 0)
    claim_complete(tab, 1, 1)
    tab.bind_strategy(S.VersionWindow(max_version_gap=0))
    assert tab.claimable_block(N) == 0                          # v0 unread but unselectable: evictable


def test_recycle_oldest():
    """Never free at consume; a claim recycles COMPLETE data instead."""
    buf = make(2, RecycleOldest())
    bind(buf, S.LeastTrainedFirst())
    fill(buf, 0)
    fill(buf, 1)
    read(buf)
    assert buf.complete_slots == 2 * N                          # nothing freed at consume
    fill(buf, 2)                                                # zero_copy: recycles the oldest READ round
    assert sorted(buf.metadata().version[buf.metadata().complete].tolist()) == [1] * N + [2] * N
    tab = table(2, RecycleOldest(), learner_read=COPY_OUT)      # copy_out: the address cursor
    for b in range(2):
        assert tab.claimable_block(N) == b
        claim_complete(tab, b, b)
    assert tab.claimable_block(N) == 0                          # wrapped: unread block 0 is overwritten


# ── flow control ────────────────────────────────────────────────────────────

def test_no_flow_control():
    """Neither side waits on the other."""
    tab = table(2, RecycleOldest(), NoFlowControl())
    assert tab.writer_may_claim(10 ** 9) and tab.learner_may_draw(10 ** 9)


def test_replay_ratio():
    """Pin trained / inserted to target (the samples-per-insert contract), with
    tolerance_rounds rounds of slack on either side."""
    tab = table(3, RecycleOldest(), ReplayRatio(target=1.0, tolerance_rounds=1))
    round_t = N * T
    assert tab.writer_may_claim(round_t)                        # seed: the first round is always admitted
    claim_complete(tab, 0, 0)
    assert tab.writer_may_claim(round_t)                        # debt one round == slack: admitted
    claim_complete(tab, 1, 1)
    assert not tab.writer_may_claim(round_t)                    # debt two rounds > slack: the writer waits
    assert tab.learner_may_draw(round_t)
    tab.account_draw(np.arange(N), T)                           # trained one round
    assert tab.writer_may_claim(round_t)
    tab.account_draw(np.arange(N), T)                           # trained two rounds == inserted
    assert not tab.learner_may_draw(2 * round_t)                # trained would lead inserts + slack
    with pytest.raises(ValueError, match="at most 2·tolerance_rounds·round"):
        tab.learner_may_draw(3 * round_t)                       # a draw > 2 slacks could wedge: refused loud


def test_min_fresh_fraction():
    """The learner waits until at least fraction of the complete pool is fresh
    (within one version of the newest)."""
    tab = table(2, RecycleOldest(), MinFreshFraction(fraction=1.0), learner_read=COPY_OUT)
    claim_complete(tab, 0, 0)
    claim_complete(tab, 1, 9)
    assert not tab.learner_may_draw(1)                          # half the pool is stale
    assert tab.learner_may_draw(1, within=slice(N, 2 * N))      # the fresh half alone qualifies


# ── host knobs ──────────────────────────────────────────────────────────────

def test_learner_read():
    """zero_copy holds the lease for the whole update; copy_out is one copy long
    and the writer walks its cursor meanwhile."""
    buf = make(2, RecycleOldest())
    bind(buf, S.LeastTrainedFirst())
    fill(buf, 0)
    with buf.acquire():
        assert (buf.table.lease[:N] == 1).all()                 # held through the update
    assert (buf.table.lease == 0).all()
    with pytest.raises(ValueError, match="copy_out"):
        SlotBuffer(T, N, learner_read=COPY_OUT)                 # not a single-process mode
    tab = table(2, RecycleOldest(), learner_read=COPY_OUT)
    assert RecycleOldest().frees_without_read(COPY_OUT) and tab.learner_read == COPY_OUT


def test_capacity_slots():
    """One round = num_envs slots; capacity of one round is lockstep."""
    buf = make(1, FreeAfterUse())
    bind(buf, S.OldestFirst())
    fill(buf, 0)
    with pytest.raises(NotEnoughUnits):                         # the round must be read before the next
        buf.begin_rollout(policy_version=1)
    read(buf)
    fill(buf, 1)
    with pytest.raises(ValueError, match="multiple of slots_per_round"):
        SlotBuffer(T, N, capacity_slots=N + 1)


def test_batch_slots():
    """Slots consumed per update — a whole-horizon consumer's intake."""
    buf = make(3, FreeAfterUse(), batch_rounds=2)
    bind(buf, S.OldestFirst())
    fill(buf, 0)
    with pytest.raises(NotEnoughUnits):
        read(buf)                                               # one round complete, two needed
    fill(buf, 1)
    with buf.acquire() as b:
        assert b.N == 2 * N and sorted(b.data["_version"].unique().tolist()) == [0, 1]


def test_min_complete_slots():
    """COMPLETE slots the buffer must hold before the learner may draw."""
    buf = make(3, RecycleOldest(), min_complete_slots=2 * N)
    bind(buf, S.UniformWindows(), "window")
    assert not buf.ready_to_draw()
    fill(buf, 0)
    assert not buf.ready_to_draw()
    fill(buf, 1)
    assert buf.ready_to_draw()


# ── planners ────────────────────────────────────────────────────────────────

def test_epoch_permutation():
    """Each epoch is one fresh permutation (or the identity order) cut into
    consecutive chunks."""
    plan = list(EpochPermutation(shuffle=True).plan(10, 4, 2, device=torch.device("cpu"),
                                                    can_slice=False, meta={}))
    for ep in range(2):
        rows = sum((idx.tolist() for e, idx in plan if e == ep), [])
        assert sorted(rows) == list(range(10))                  # covers every sample once per epoch


def test_stratified_by_version():
    """One permutation per epoch in which each minibatch's version histogram
    tracks the whole batch's: within 1 + G * share of proportional."""
    from dex_rl.algos.batch_samplers import VersionStratifiedBatchSampler
    version = torch.tensor([0] * 60 + [1] * 30 + [2] * 10)[torch.randperm(100, generator=torch.Generator().manual_seed(1))]
    torch.manual_seed(0)
    for _, idx in VersionStratifiedBatchSampler().plan(100, 20, 1, device=version.device, can_slice=False,
                                             meta={"_version": version}):
        hist = torch.bincount(version[idx], minlength=3).tolist()
        for got, want, share in zip(hist, (12, 6, 2), (0.6, 0.3, 0.1)):
            assert abs(got - want) < 1 + 3 * share
