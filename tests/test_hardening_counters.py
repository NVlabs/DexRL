"""Per-slot counters cannot wrap: a wrapped read count wedged the writer.

``times_trained`` was int32. Under RecycleOldest / KeepUntilStale with heavy
replay a slot is read without bound; past 2^31 the count wrapped negative,
``recyclable_blocks`` (``read = max > 0``) stopped seeing the block as read, and
the writer waited forever for a block it could never recycle. KeepKUses(k)
likewise stopped freeing (``times_trained >= k`` false). int64 now.
"""
import numpy as np
import pytest

from dex_rl.buffers.retention import KeepKUses, RecycleOldest
from dex_rl.buffers.slot_table import COLUMNS, ReplayRules, SlotTable
from dex_rl.core.buffer import META_COLUMNS

pytestmark = pytest.mark.replay_buffer
N, T = 4, 3
INT32_MAX = np.iinfo(np.int32).max


def _table(retention, rounds=2):
    tab = SlotTable(rounds * N, horizon=T, replay_rules=ReplayRules(retention=retention), round_slots=N)
    for r in range(rounds):
        slots = np.arange(r * N, (r + 1) * N)
        tab.claim(slots, r)
        tab.complete(slots)
    return tab


def test_times_trained_is_int64_end_to_end():
    assert COLUMNS["times_trained"][0] is np.int64
    assert META_COLUMNS["_times_trained"] == "int64"
    tab = _table(RecycleOldest())
    assert tab.times_trained.dtype == np.int64


def test_a_slot_read_past_int32_max_stays_read_and_recyclable():
    tab = _table(RecycleOldest())
    block0 = np.arange(N)
    tab.times_trained[block0] = INT32_MAX          # the count an int32 would wrap on the next read
    tab.account_draw(block0, T)
    assert (tab.times_trained[block0] == INT32_MAX + 1).all(), "wrapped"
    assert (tab.times_trained[block0] > 0).all()
    assert bool(tab.recyclable_blocks(N)[0]), "a block read 2^31 times must still count as read"


def test_keep_k_uses_still_frees_past_int32_max():
    tab = _table(KeepKUses(k=2))
    block0 = np.arange(N)
    tab.times_trained[block0] = INT32_MAX
    tab.acquire(block0)
    freed = tab.consume(block0)                    # times_trained -> 2^31: >= k, so it frees
    assert set(freed.tolist()) == set(block0.tolist())
