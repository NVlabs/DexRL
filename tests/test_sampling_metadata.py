import numpy as np
import pytest
import torch

from dex_rl.buffers import RecycleOldest, ReplayRules, SlotBuffer
from dex_rl.core.replay_sampler import ReplaySampler, Requirements
from dex_rl.buffers.sampling import UniformWindows, build_strategy
from dex_rl.buffers.slot_view import SlotView
from dex_rl.core.buffer import META_COLUMNS
from dex_rl.core.types import TensorSpec

pytestmark = pytest.mark.replay_buffer

T, N = 8, 2


def _buffer(rounds=2):
    buf = SlotBuffer(T, N, capacity_slots=rounds * N, replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs([TensorSpec("obs", (1,)), TensorSpec("reward", ()),
                           TensorSpec("terminated", (), dtype="bool"),
                           TensorSpec("truncated", (), dtype="bool")])
    return buf


def _round(buf, version):
    h = buf.begin_rollout(policy_version=version)
    for step in range(T):
        buf.add_timestep(h, obs=torch.full((N, 1), float(step)), reward=torch.zeros(N),
                         terminated=torch.zeros(N, dtype=torch.bool),
                         truncated=torch.zeros(N, dtype=torch.bool))
    buf.end_rollout(h)


def test_meta_columns_are_the_documented_three():
    assert META_COLUMNS == {"_version": "int64", "_times_trained": "int64", "_usage": "float32"}


def test_requirements_reject_unknown_column_and_granularity():
    with pytest.raises(ValueError):
        Requirements(granularity="slot", rotates_pool=True, needs_columns=frozenset({"td_error"}))
    with pytest.raises(ValueError):
        Requirements(granularity="rows", rotates_pool=True)


def test_view_columns_must_align():
    with pytest.raises(ValueError):
        SlotView(complete=np.ones(3, bool), version=np.zeros(2, np.int64),
                     claim_seq=np.zeros(3, np.int64), times_trained=np.zeros(3, np.int32),
                     transitions_drawn=np.zeros(3, np.int64), priority=np.ones(3, np.float32))


def test_write_before_begin_rollout_raises():
    buf = _buffer()
    with pytest.raises(RuntimeError, match="begin_rollout"):
        buf.add_timestep(None, obs=torch.zeros(N, 1), reward=torch.zeros(N),
                         terminated=torch.zeros(N, dtype=torch.bool),
                         truncated=torch.zeros(N, dtype=torch.bool))


def test_slots_carry_the_writing_policy_version_and_claim_order():
    buf = _buffer()
    _round(buf, 3)
    _round(buf, 4)
    view = buf.metadata()
    assert view.n_units == 2 * N and view.complete.all()
    assert view.version.tolist() == [3, 3, 4, 4]
    assert view.claim_seq.tolist() == [0, 0, 1, 1]


def test_uniform_windows_anchors_stay_inside_the_slot():
    buf = _buffer()
    _round(buf, 0)
    rows, cols = buf.draw_anchors(UniformWindows(), 64, span=3)
    assert rows.max().item() <= T - 3 and cols.max().item() < N
    assert buf.metadata().times_trained[:N].sum() == 64
    with pytest.raises(ValueError, match="does not fit"):
        buf.draw_anchors(UniformWindows(), 4, span=T + 1)


def test_build_strategy_default_and_granularity_check():
    with pytest.raises(ValueError, match="REPLAY_DEFAULTS"):     # the algorithm table names the sampler
        build_strategy(None, granularity="window")
    assert isinstance(build_strategy("UniformWindows", granularity="window"), UniformWindows)
    with pytest.raises(ValueError, match="granularity"):
        build_strategy({"type": "dex_rl.buffers.sampling.UniformWindows"}, granularity="slot")
    with pytest.raises(ValueError, match="mapping .type"):
        build_strategy({"alpha": 1.0}, granularity="window")
    with pytest.raises(ValueError, match="unexpected keyword"):
        build_strategy({"type": "dex_rl.buffers.sampling.UniformWindows", "alpha": 1.0},
                       granularity="window")


def test_replay_sampler_is_an_abc():
    with pytest.raises(TypeError):
        ReplaySampler()
