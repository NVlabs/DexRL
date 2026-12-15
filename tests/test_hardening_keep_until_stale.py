"""KeepUntilStale frees by version, and that is its definition, not a leak.

The review asked whether ``frees`` should be intersected with the strategy's
``selectable`` mask so it never frees "still-drawable" data. It should not:
KeepUntilStale IS the staleness policy — under UniformReplay every complete
unit is selectable, and intersecting would make the policy free nothing,
silently behaving as RecycleOldest (the very class rule (h) refuses). What
must hold instead, and is pinned here: it never frees a leased unit; paired
with a VersionWindow of the same gap it frees exactly the units the window
has stopped selecting; and the pairing with a lease-blind strategy is legal
because the lease check, not the strategy, protects in-flight data.
"""
import numpy as np
import pytest

from dex_rl.buffers import sampling
from dex_rl.buffers.compose import check_composition
from dex_rl.buffers.retention import KeepUntilStale
from dex_rl.core.retention import COPY_OUT
from dex_rl.buffers.slot_table import ReplayRules, SlotTable

pytestmark = pytest.mark.replay_buffer
N, T = 4, 3


def _table(gap, versions, learner_read=COPY_OUT):
    tab = SlotTable(len(versions) * N, horizon=T, replay_rules=ReplayRules(retention=KeepUntilStale(max_version_gap=gap)),
                    round_slots=N, learner_read=learner_read)
    for r, v in enumerate(versions):
        s = np.arange(r * N, (r + 1) * N)
        tab.claim(s, v)
        tab.complete(s)
    return tab


def test_frees_exactly_the_units_below_the_version_floor():
    tab = _table(gap=1, versions=[0, 1, 3, 3])          # floor = 3 - 1 = 2: versions 0 and 1 are stale
    freed = KeepUntilStale(max_version_gap=1).frees(np.arange(N), tab)
    assert set(freed.tolist()) == set(range(2 * N))


def test_never_frees_a_leased_unit_even_when_stale():
    tab = _table(gap=0, versions=[0, 5])                 # everything below 5 is stale
    tab.acquire(np.arange(2))                             # two stale slots are held by a read
    freed = KeepUntilStale(max_version_gap=0).frees(np.arange(N), tab)
    assert set(freed.tolist()) == {2, 3}
    tab.release(np.arange(2))
    assert set(KeepUntilStale(max_version_gap=0).frees(np.arange(N), tab).tolist()) == {0, 1, 2, 3}


def test_with_a_version_window_of_the_same_gap_it_frees_exactly_the_dead_units():
    tab = _table(gap=1, versions=[0, 1, 2, 3])
    window = sampling.VersionWindow(max_version_gap=1)
    tab.bind_strategy(window)
    dead = ~window.selectable(tab.view())
    freed = KeepUntilStale(max_version_gap=1).frees(np.arange(N), tab)
    assert set(freed.tolist()) == set(np.flatnonzero(dead).tolist()) == set(range(2 * N))


def test_a_tighter_retention_than_the_window_only_tightens_never_wedges():
    """Retention gap 0 under a window gap 2: stale-by-retention units are freed
    while the window would still draw them — a smaller pool, not a fault. The
    freed slots go back to EMPTY, so the writer refills them with new versions
    and the window keeps selecting."""
    tab = _table(gap=0, versions=[0, 1, 2])
    tab.bind_strategy(sampling.VersionWindow(max_version_gap=2))
    freed = tab.consume(tab.acquire(np.arange(2 * N, 3 * N)) or np.arange(2 * N, 3 * N))
    assert set(freed.tolist()) == set(range(2 * N))
    assert tab.writer_may_claim(N * T) and tab.claimable_block(N) in (0, 1)
    assert set(sampling.VersionWindow(max_version_gap=2).select(tab.view(), N, np.random.default_rng(0)).tolist()) \
        <= set(range(2 * N, 3 * N))


def test_pairing_with_a_lease_blind_strategy_is_legal_by_design():
    # not refused: KeepUntilStale decides staleness itself; UniformReplay's
    # "everything selectable" does not make its stale units un-freeable.
    check_composition(strategy=sampling.UniformReplay(), replay_rules=ReplayRules(retention=KeepUntilStale(max_version_gap=1)),
                      learner_read=COPY_OUT, consumer_granularity="slot", staleness_tolerant=True)
    check_composition(strategy=sampling.VersionWindow(max_version_gap=1),
                      replay_rules=ReplayRules(retention=KeepUntilStale(max_version_gap=1)),
                      learner_read=COPY_OUT, consumer_granularity="slot", staleness_tolerant=True)
