"""Whole-horizon sampling defaults and buffer composition checks."""
from __future__ import annotations

import pytest

from dex_rl.algos.ppo.algo import PPO
from dex_rl.buffers import SlotBuffer, sampling
from dex_rl.buffers.compose import check_composition
from dex_rl.buffers.flow import ReplayRatio
from dex_rl.buffers.retention import RecycleOldest
from dex_rl.buffers.slot_table import ReplayRules
from dex_rl.utils.distributed import DistributedContext

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize("retaining", [False, True])
def test_default_sampling_matches_buffer_retention(retaining):
    rules = ReplayRules(retention=RecycleOldest()) if retaining else ReplayRules()
    algo = PPO.__new__(PPO)
    # Both hosts build the buffer from the same algo_cfg.replay the algorithm resolved,
    # so the sampling default follows the retention the config states.
    algo._cfg = {"replay": PPO.resolve_replay_config({"retention": "RecycleOldest"} if retaining else None)}
    algo.rollout_horizon = 4
    algo.decision_horizon = 4
    algo._tensor_specs = ()
    algo.staleness_tolerant = True
    algo.dist = DistributedContext()
    algo.critic = None
    algo.minibatch_size = 512
    algo.num_epochs = 4
    algo.bind_buffer(SlotBuffer(4, 2, replay_rules=rules))
    expected = sampling.LeastTrainedFirst if retaining else sampling.OldestFirst
    assert isinstance(algo.sampling, expected)
    assert algo.buffer.table.strategy is algo.sampling


def _retaining(flow=None):
    return ReplayRules(retention=RecycleOldest(), flow=flow) if flow else ReplayRules(retention=RecycleOldest())


def test_retained_horizon_logs_staleness_and_unbounded_replay(capsys):
    check_composition(strategy=sampling.LeastTrainedFirst(), replay_rules=_retaining(), learner_read="zero_copy",
                      consumer_granularity="slot", staleness_tolerant=True, consumer="PPO")
    out = capsys.readouterr().out
    assert "[replay] PPO trains on a retained pool (RecycleOldest); its surrogate tolerates stale rounds" in out
    assert "[replay] PPO over RecycleOldest with NoFlowControl: nothing bounds the replay ratio" in out
    # a bound removes the warning, the announce stays
    check_composition(strategy=sampling.LeastTrainedFirst(),
                      replay_rules=_retaining(ReplayRatio(target=1.0, tolerance_rounds=1)),
                      learner_read="zero_copy", consumer_granularity="slot", staleness_tolerant=True,
                      consumer="DAgger")
    out = capsys.readouterr().out
    assert "DAgger trains on a retained pool" in out and "nothing bounds" not in out
    # Free-after-use retention emits neither line.
    check_composition(strategy=sampling.OldestFirst(), replay_rules=ReplayRules(), learner_read="zero_copy",
                      consumer_granularity="slot", staleness_tolerant=True, consumer="PPO")
    assert capsys.readouterr().out == ""


def test_window_binding_is_silent_for_retaining_replay(capsys):
    check_composition(strategy=sampling.UniformWindows(), replay_rules=_retaining(), learner_read="zero_copy",
                      consumer_granularity="window", staleness_tolerant=True, consumer="OffPolicy")
    assert capsys.readouterr().out == ""


def test_nothing_prints_when_a_rule_fails_first(capsys):
    with pytest.raises(ValueError, match="rotates_pool=False"):
        check_composition(strategy=sampling.OldestFirst(), replay_rules=_retaining(), learner_read="zero_copy",
                          consumer_granularity="slot", staleness_tolerant=True, consumer="PPO")
    assert capsys.readouterr().out == ""


def test_a_moved_sampling_key_is_no_longer_special_cased():
    """Pre-release: no back-compat shim. A top-level ``sampling`` under algo_cfg is
    simply an unknown leaf to the algorithm, not a guarded rename."""
    import inspect

    from dex_rl.algos.dagger.algo import DAgger
    for cls in (PPO, DAgger):
        assert "has moved" not in inspect.getsource(cls)
