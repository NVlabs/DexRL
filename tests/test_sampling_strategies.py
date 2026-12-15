"""The ported selection strategies, pinned against synthetic metadata."""
import numpy as np
import pytest

from dex_rl.buffers.sampling import (
    MixedFreshReplay,
    Prioritized,
    PrioritizedWindows,
    UniformReplay,
    UniformWindows,
    VersionWindow,
    build_strategy,
)
from dex_rl.buffers.slot_view import SlotView
from dex_rl.core.buffer import NotEnoughUnits

pytestmark = pytest.mark.replay_buffer

RNG = np.random.default_rng(0)


def view(*, n=8, complete=None, version=None, claim_seq=None, times_trained=None, priority=None):
    return SlotView(
        complete=np.ones(n, bool) if complete is None else np.asarray(complete, bool),
        version=np.zeros(n, np.int64) if version is None else np.asarray(version, np.int64),
        claim_seq=np.arange(n, dtype=np.int64) if claim_seq is None else np.asarray(claim_seq, np.int64),
        times_trained=np.zeros(n, np.int32) if times_trained is None else np.asarray(times_trained, np.int32),
        transitions_drawn=np.zeros(n, np.int64),
        priority=np.ones(n, np.float32) if priority is None else np.asarray(priority, np.float32),
    )


def test_uniform_replay_is_without_replacement_and_only_complete():
    v = view(complete=[1, 1, 1, 0, 0, 1, 1, 1])
    picked = UniformReplay().select(v, 6, RNG)
    assert len(set(picked.tolist())) == 6 and not {3, 4} & set(picked.tolist())
    with pytest.raises(NotEnoughUnits):
        UniformReplay().select(v, 7, RNG)


def test_uniform_windows_draws_with_replacement():
    v = view(complete=[1, 0, 0, 0, 0, 0, 0, 0])
    assert set(UniformWindows().select(v, 16, RNG).tolist()) == {0}


def test_version_window_excludes_stale_and_orders_freshest_then_oldest_claim():
    v = view(version=[9, 10, 6, 10, 9, 10, 7, 8], claim_seq=[5, 3, 0, 1, 4, 2, 6, 7])
    picked = VersionWindow(max_version_gap=1).select(v, 4, RNG)
    # v_now=10, floor=9: units {0,1,3,4,5}; freshest first, older claim breaks ties.
    assert picked.tolist() == [3, 5, 1, 4]
    with pytest.raises(NotEnoughUnits):
        VersionWindow(max_version_gap=0).select(v, 4, RNG)
    with pytest.raises(ValueError):
        VersionWindow(max_version_gap=-1)


def test_prioritized_follows_priority_and_never_repeats():
    prio = np.array([0, 0, 0, 0, 100, 100, 0, 0], np.float32)
    picked = Prioritized(alpha=1.0).select(view(priority=prio), 2, RNG)
    assert set(picked.tolist()) == {4, 5}
    with pytest.raises(ValueError):
        Prioritized(alpha=0.0)


def test_prioritized_windows_weights_anchors():
    prio = np.array([1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e3], np.float32)
    picked = PrioritizedWindows(alpha=1.0).select(view(priority=prio), 64, RNG)
    assert (picked == 7).mean() > 0.9


def test_mixed_fresh_replay_guarantees_the_fresh_minimum_and_fills_shortfall():
    trained = np.array([1, 1, 0, 0, 0, 0, 0, 0], np.int32)
    v = view(times_trained=trained, claim_seq=[0, 1, 7, 6, 5, 4, 3, 2])
    picked = MixedFreshReplay(fresh_fraction=0.5).select(v, 4, RNG)
    assert set(picked[:2].tolist()) == {7, 6}          # oldest fresh (claim 2, 3)
    assert set(picked[2:].tolist()) == {0, 1}          # the whole replay pool
    picked = MixedFreshReplay(fresh_fraction=0.5).select(view(), 4, RNG)  # nothing trained
    assert picked.tolist() == [0, 1, 2, 3]             # fresh substitutes, FIFO
    with pytest.raises(NotEnoughUnits):
        MixedFreshReplay(fresh_fraction=1.0).select(view(complete=[1, 1, 0, 0, 0, 0, 0, 0]), 4, RNG)
    with pytest.raises(ValueError):
        MixedFreshReplay(fresh_fraction=1.5)


@pytest.mark.parametrize("path,kwargs,granularity", [
    ("UniformReplay", {}, "slot"),
    ("VersionWindow", {"max_version_gap": 3}, "slot"),
    ("Prioritized", {"alpha": 0.6}, "slot"),
    ("MixedFreshReplay", {"fresh_fraction": 0.25}, "slot"),
    ("UniformWindows", {}, "window"),
    ("PrioritizedWindows", {"alpha": 0.6}, "window"),
])
def test_every_strategy_builds_from_its_dotted_path(path, kwargs, granularity):
    s = build_strategy({"type": f"dex_rl.buffers.sampling.{path}", **kwargs}, granularity=granularity)
    assert type(s).__name__ == path
    other = "window" if granularity == "slot" else "slot"
    with pytest.raises(ValueError, match="granularity"):
        build_strategy({"type": f"dex_rl.buffers.sampling.{path}", **kwargs}, granularity=other)


def test_least_trained_first_walks_the_pool_instead_of_rereading_the_oldest():
    from dex_rl.buffers.sampling import LeastTrainedFirst
    from dex_rl.buffers.slot_view import SlotView
    n = 4
    view = SlotView(complete=np.ones(n, bool), version=np.zeros(n, np.int64),
                        claim_seq=np.arange(n, dtype=np.int64),
                        times_trained=np.array([1, 0, 0, 2], np.int32),
                        transitions_drawn=np.zeros(n, np.int64), priority=np.ones(n, np.float32))
    picked = LeastTrainedFirst().select(view, 2, np.random.default_rng(0))
    assert picked.tolist() == [1, 2]          # untrained first, oldest claim among equals
