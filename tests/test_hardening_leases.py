"""One read in flight per unit: a leased unit is complete but not drawable.

Until now the metadata view carried no lease information, so a strategy's
``select`` could return units an in-flight read held; in one process the
invariant held only because ``SlotBuffer.acquire`` refuses a second acquire.
Now ``SlotView.leased`` is populated by the table and ``drawable()``
excludes it — a second concurrent draw (a multi-reader host) never re-selects
a leased unit — and both single-process read paths refuse to overlap.
"""
import numpy as np
import pytest
import torch

from dex_rl.buffers import sampling
from dex_rl.buffers.retention import RecycleOldest
from dex_rl.buffers.slot_buffer import SlotBuffer
from dex_rl.buffers.slot_table import ReplayRules, SlotTable
from dex_rl.buffers.slot_view import SlotView
from dex_rl.core.types import TensorSpec

pytestmark = pytest.mark.replay_buffer
N, T = 4, 3
SLOT_STRATEGIES = [sampling.OldestFirst(), sampling.LeastTrainedFirst(), sampling.UniformReplay(),
                   sampling.Prioritized(alpha=1.0), sampling.MixedFreshReplay(fresh_fraction=0.5)]
WINDOW_STRATEGIES = [sampling.UniformWindows(), sampling.PrioritizedWindows(alpha=1.0),
                     sampling.VersionWindow(max_version_gap=5)]


def _table(rounds=3):
    tab = SlotTable(rounds * N, horizon=T, replay_rules=ReplayRules(retention=RecycleOldest()), round_slots=N)
    for r in range(rounds):
        s = np.arange(r * N, (r + 1) * N)
        tab.claim(s, r)
        tab.complete(s)
    return tab


@pytest.mark.parametrize("strategy", SLOT_STRATEGIES + WINDOW_STRATEGIES, ids=lambda s: type(s).__name__)
def test_no_strategy_selects_a_leased_unit_and_release_restores_it(strategy):
    tab = _table()
    leased = np.arange(N)                        # round 0 is held by an in-flight read
    tab.acquire(leased)
    rng = np.random.default_rng(0)
    for _ in range(50):
        picked = strategy.select(tab.view(), 2 * N, rng)      # more than the free pool minus one round
        assert not set(picked.tolist()) & set(leased.tolist()), type(strategy).__name__
    tab.release(leased)
    # a draw of the whole pool must now include the released round (VersionWindow
    # prefers the newest units, so anything smaller than the pool could legitimately skip it)
    seen = set()
    for _ in range(50):                                        # window strategies draw with replacement
        seen |= set(strategy.select(tab.view(), 3 * N, rng).tolist())
    assert set(leased.tolist()) <= seen, "released units must be selectable again"


def test_block_view_marks_a_block_leased_if_any_slot_is():
    tab = _table()
    tab.acquire(np.array([N + 1]))               # one slot of round 1
    bv = tab.block_view(N)
    assert bv.leased.tolist() == [False, True, False]
    assert bv.drawable().tolist() == [0, 2]
    assert bv.complete.all()                     # complete keeps its meaning


def test_version_now_still_sees_the_newest_round_while_it_is_leased():
    tab = _table()
    tab.acquire(np.arange(2 * N, 3 * N))         # the newest round is being trained on
    assert tab.view().version_now() == 2         # the floor does not move backwards
    assert set(tab.view().drawable().tolist()) == set(range(2 * N))


def test_a_view_without_lease_information_keeps_the_old_meaning():
    v = SlotView(complete=np.array([True, True]), version=np.zeros(2, np.int64),
                     claim_seq=np.arange(2), times_trained=np.zeros(2, np.int64),
                     transitions_drawn=np.zeros(2, np.int64), priority=np.ones(2, np.float32))
    assert v.leased is None and v.drawable().tolist() == [0, 1]
    with pytest.raises(ValueError, match="leased must be bool"):
        SlotView(complete=np.array([True, True]), version=np.zeros(2, np.int64),
                     claim_seq=np.arange(2), times_trained=np.zeros(2, np.int64),
                     transitions_drawn=np.zeros(2, np.int64), priority=np.ones(2, np.float32),
                     leased=np.zeros(2, np.int32))


def _buffer():
    buf = SlotBuffer(T, N, capacity_slots=3 * N, replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs([TensorSpec("obs", (2,)), TensorSpec("done", (), dtype="bool"),
                           TensorSpec("terminal_value", (), per_timestep=False)])
    buf.check_composition(sampling.LeastTrainedFirst(), "slot", staleness_tolerant=True)
    for v in range(3):
        h = buf.begin_rollout(policy_version=v)
        for _ in range(T):
            buf.add_timestep(h, obs=torch.zeros(N, 2), done=torch.zeros(N, dtype=torch.bool))
        buf.set_batch_tensor(h, "terminal_value", torch.zeros(N))
        buf.end_rollout(h)
    return buf


def test_both_single_process_read_paths_refuse_to_overlap():
    buf = _buffer()
    with buf.acquire():
        with pytest.raises(RuntimeError, match="previous batch is still held"):
            with buf.acquire():
                pass
        with pytest.raises(RuntimeError, match="whole-horizon batch is still held"):
            buf.draw_anchors(sampling.UniformWindows(), 4, span=2)
    buf.draw_anchors(sampling.UniformWindows(), 4, span=2)      # released: a draw is fine again
