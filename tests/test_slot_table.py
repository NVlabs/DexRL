"""SlotTable as a host would drive it: bound over foreign columns, leases,
block helpers, and the counters a shared-memory backing mirrors."""
import numpy as np
import pytest

from dex_rl.buffers.flow import MinFreshFraction
from dex_rl.buffers.retention import FreeAfterUse, KeepUntilStale, RecycleOldest
from dex_rl.core.retention import COPY_OUT, ZERO_COPY
from dex_rl.buffers.slot_table import COLUMNS, Counters, ReplayRules, SlotTable, Status
from dex_rl.core.buffer import NotEnoughUnits

pytestmark = pytest.mark.replay_buffer

K = 2  # slots per block


def _columns(n):
    return {name: np.full(n, fill, dtype=dtype) for name, (dtype, fill) in COLUMNS.items()}


def _table(n=6, retention=None, flow=None, learner_read=ZERO_COPY):
    retention = RecycleOldest() if retention is None else retention
    replay_rules = ReplayRules(**{k: v for k, v in (("retention", retention), ("flow", flow)) if v is not None})
    return SlotTable(n, horizon=4, replay_rules=replay_rules, round_slots=K, learner_read=learner_read)


def _claim_complete(tab, block, version):
    slots = np.arange(block * K, (block + 1) * K)
    tab.claim(slots, version)
    tab.complete(slots)
    return slots


# -- binding --------------------------------------------------------------

def test_over_uses_the_callers_arrays_in_place():
    cols, counters = _columns(4), Counters()
    tab = SlotTable.over(cols, counters, horizon=4, replay_rules=ReplayRules(retention=RecycleOldest()), round_slots=K)
    tab.claim(np.array([0, 1]), policy_version=7)
    assert cols["status"].tolist() == [1, 1, 0, 0] and cols["version"][:2].tolist() == [7, 7]
    assert counters.next_claim_seq == 1 and counters.inserted == 2 * 4


def test_over_rejects_wrong_columns():
    cols = _columns(4)
    cols["status"] = cols["status"].astype(np.int32)
    with pytest.raises(ValueError, match="status"):
        SlotTable.over(cols, Counters(), 4, ReplayRules(), round_slots=K)
    cols = _columns(4)
    del cols["lease"]
    with pytest.raises(ValueError, match="exactly"):
        SlotTable.over(cols, Counters(), 4, ReplayRules(), round_slots=K)


# -- blocks -----------------------------------------------------------------

def test_complete_blocks_oldest_first_and_within_a_span():
    tab = _table(8)
    _claim_complete(tab, 2, 0)
    _claim_complete(tab, 0, 1)
    tab.claim(np.array([2, 3]), 2)                        # block 1 still filling
    assert tab.complete_blocks(K).tolist() == [2, 0]
    assert tab.complete_blocks(K, within=slice(4, 8)).tolist() == [0]   # block 2 → local 0
    with pytest.raises(ValueError, match="tile"):
        tab.complete_blocks(3)


def test_block_view_reduces_per_block():
    tab = _table(4)
    _claim_complete(tab, 0, 5)
    tab.claim(np.array([2, 3]), 6)
    tab.account_draw(np.array([0]), 1)
    tab.priority[:2] = [0.5, 1.5]
    v = tab.block_view(K)
    assert v.complete.tolist() == [True, False]
    assert v.version.tolist() == [5, 6] and v.times_trained.tolist() == [1, 0]
    assert v.transitions_drawn.tolist() == [1, 0] and v.priority[0] == pytest.approx(1.0)


# -- leases -----------------------------------------------------------------

def test_leased_block_is_not_recycled_and_claim_over_lease_raises():
    tab = _table(4)
    a = _claim_complete(tab, 0, 0)
    b = _claim_complete(tab, 1, 1)
    tab.account_draw(a, 4)
    tab.account_draw(b, 4)
    tab.acquire(a)                                        # oldest, but leased
    assert tab.claimable_block(K) == 1
    with pytest.raises(RuntimeError, match="leased"):
        tab.claim(a, 2)
    tab.release(a)
    assert tab.claimable_block(K) == 0


def test_release_below_zero_raises():
    tab = _table(2)
    with pytest.raises(RuntimeError, match="below zero"):
        tab.release(np.array([0]))


def test_consume_releases_the_lease_it_was_read_under():
    tab = _table(2, FreeAfterUse())
    slots = _claim_complete(tab, 0, 0)
    tab.acquire(slots)
    freed = tab.consume(slots)
    assert freed.tolist() == [0, 1] and tab.lease.tolist() == [0, 0]
    assert tab.status.tolist() == [0, 0]


def test_keep_until_stale_never_sweeps_a_leased_slot():
    tab = _table(6, KeepUntilStale(0), learner_read=COPY_OUT)
    old = _claim_complete(tab, 0, 0)
    mid = _claim_complete(tab, 1, 0)
    new = _claim_complete(tab, 2, 5)
    tab.acquire(old)                                      # another reader holds block 0
    tab.acquire(new)
    freed = tab.consume(new)                              # sweep: version < 5 and unleased
    assert freed.tolist() == mid.tolist()


# -- locality order / recycle ------------------------------------------------

def test_claimable_block_honours_order_among_empty_blocks_only():
    tab = _table(6)
    assert tab.claimable_block(K, order=np.array([2, 0, 1])) == 2
    for b in range(3):
        _claim_complete(tab, b, b)
    tab.account_draw(np.arange(6), 4)
    # No EMPTY block: age decides, whatever the preference says.
    assert tab.claimable_block(K, order=np.array([2, 1, 0])) == 0


def test_recycle_skips_unread_blocks_and_counts_unread_evictions():
    tab = _table(4)
    _claim_complete(tab, 0, 0)
    b = _claim_complete(tab, 1, 1)
    with pytest.raises(NotEnoughUnits, match="drawn from"):
        tab.claimable_block(K)
    tab.account_draw(b[:1], 1)                            # one window touched block 1
    assert tab.claimable_block(K) == 1
    tab.claim(b, 2)
    # "Read" is judged per block for recycling, but unread telemetry is per
    # slot: slot 3 of the block was never drawn from.
    assert tab.counters.discarded_unread == 1


def test_abandon_returns_filling_to_empty_and_nothing_else():
    tab = _table(4)
    tab.claim(np.array([0, 1]), 0)
    assert tab.counters.inserted == 2 * 4                 # claim counts the transitions up front...
    tab.abandon(np.array([0, 1]))
    assert tab.status.tolist() == [0, 0, 0, 0]
    assert tab.counters.inserted == 0                     # ...and abandon gives them back
    with pytest.raises(RuntimeError, match="illegal"):
        tab.abandon(np.array([2]))                        # EMPTY -> EMPTY is not an edge


def test_counts_and_flow_gates_use_the_span():
    tab = _table(4, flow=MinFreshFraction(1.0))
    _claim_complete(tab, 0, 0)
    _claim_complete(tab, 1, 9)
    assert tab.count(Status.COMPLETE) == 4 and tab.count(Status.COMPLETE, within=slice(0, 2)) == 2
    assert tab.learner_may_draw(1, within=slice(0, 2))    # a span of one version is all fresh
    assert not tab.learner_may_draw(1)                    # the whole pool is not


def test_complete_may_restamp_the_version():
    tab = _table(2)
    slots = np.arange(2)
    tab.claim(slots, policy_version=0)
    tab.complete(slots, policy_version=4)
    assert tab.version.tolist() == [4, 4]


def test_keep_until_stale_recycles_as_an_escape_hatch():
    tab = _table(4, KeepUntilStale(8), learner_read=COPY_OUT)
    _claim_complete(tab, 0, 0)
    _claim_complete(tab, 1, 0)
    with pytest.raises(NotEnoughUnits, match="drawn from"):
        tab.claimable_block(K)
    tab.account_draw(np.array([0, 1]), 4)
    assert tab.claimable_block(K) == 0


def test_cursor_allocator_walks_addresses_and_overwrites_unread():
    # RecycleOldest under copy_out: claims walk the address cursor — past
    # EMPTY blocks, never skipping ahead — so age order is address order; a
    # wrapped cursor overwrites its block read or not (a classic ring) and
    # waits only on a lease.
    tab = _table(6, learner_read=COPY_OUT)
    for expect in (0, 1, 2):                                    # block indices
        b = tab.claimable_block(K)
        assert b == expect
        tab.claim(np.arange(b * K, (b + 1) * K), 0)
    tab.complete(np.arange(6))
    tab.acquire(np.array([0]))                                  # block 0 mid-copy
    with pytest.raises(NotEnoughUnits, match="recycled"):       # waits on ITS block's lease only
        tab.claimable_block(K)
    tab.release(np.array([0]))
    assert tab.claimable_block(K) == 0                          # wrapped: unread, overwritten anyway
    tab.claim(np.arange(K), 1)
    assert tab.counters.discarded_unread == K                   # the sacrifice is counted
    assert tab.counters.cursor == 1


def test_zero_copy_recycle_takes_the_oldest_read_block_not_the_cursor():
    tab = _table(4)                                             # RecycleOldest, zero_copy
    for b in (0, 1):
        tab.claim(np.arange(b * K, (b + 1) * K), b)
    tab.complete(np.arange(4))
    tab.account_draw(np.arange(4), 4)
    tab.acquire(np.arange(0, 2))                                # oldest block leased by a reader
    assert tab.claimable_block(K) == 1                          # natural eviction skips it
    tab.release(np.arange(0, 2))
    assert tab.claimable_block(K) == 0


def test_a_read_mode_the_retention_policy_does_not_allow_is_refused_at_binding():
    with pytest.raises(ValueError, match="legal_reads"):
        _table(4, KeepUntilStale(2), learner_read=ZERO_COPY)


def test_sweep_leases_releases_a_gone_readers_leases_within_a_range_only():
    """A crashed learner leaves lease counts behind; the host sweeps its shard's slice."""
    tab = _table(8)
    _claim_complete(tab, 0, 0)
    _claim_complete(tab, 1, 0)
    tab.acquire(np.array([0, 0, 1]))                      # two leases on 0, one on 1 (a window and a read)
    tab.acquire(np.array([4]))                            # another shard's reader
    assert tab.sweep_leases(slice(0, 4)).tolist() == [0, 1]
    assert tab.lease[:4].tolist() == [0, 0, 0, 0] and tab.lease[4] == 1
    assert tab.claimable_block(K) is not None             # the block index sees the block unleased again
    assert tab.sweep_leases(slice(0, 4)).size == 0        # idempotent
    assert tab.sweep_leases().tolist() == [4]             # whole table
    assert not tab.lease.any()


def test_release_below_zero_is_refused_before_anything_moves():
    """A reader releasing after a host sweep must not corrupt the column or the mirrors."""
    tab = _table(8)
    _claim_complete(tab, 0, 0)
    tab.acquire(np.array([0, 1]))
    assert tab.sweep_leases(slice(0, 4)).tolist() == [0, 1]
    with pytest.raises(RuntimeError, match="below zero on slot"):
        tab.release(np.array([0, 1]))                          # the swept reader's late release
    assert tab.lease[:4].tolist() == [0, 0, 0, 0]             # nothing moved
    with pytest.raises(ValueError, match="contiguous"):
        tab.sweep_leases(slice(0, 8, 2))
