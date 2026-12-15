"""Window-layout restrictions belong to the common composition contract."""

import pytest
import torch

from dex_rl.buffers.compose import check_composition
from dex_rl.buffers.retention import RecycleOldest
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.buffers.slot_buffer import SlotBuffer
from dex_rl.buffers.slot_table import ReplayRules
from dex_rl.core.algorithm import Algorithm
from dex_rl.core.replay_sampler import ReplaySampler, Requirements
from dex_rl.core.types import TensorSpec
from dex_rl.utils.distributed import DistributedContext

pytestmark = pytest.mark.replay_buffer


class _WindowSamplerWithoutRetentionRequirement(UniformWindows):
    requirements = Requirements(granularity="window", rotates_pool=True)


@pytest.mark.parametrize("mode", ["default", "logical", "trailing"])
@pytest.mark.parametrize("strategy", [None, _WindowSamplerWithoutRetentionRequirement()])
def test_window_layout_requires_retention_independently_of_sampler(
    mode: str, strategy: ReplaySampler | None
) -> None:
    with pytest.raises(ValueError, match="requires retaining replay"):
        check_composition(
            strategy=strategy,
            replay_rules=ReplayRules(),
            learner_read="zero_copy",
            consumer_granularity="window",
            window_mode=mode,
        )


def test_local_direct_window_draw_also_requires_retention() -> None:
    buffer = SlotBuffer(1, 1)
    buffer.create_from_specs([TensorSpec("obs", (1,))])
    handle = buffer.begin_rollout(0)
    buffer.add_timestep(handle, obs=torch.ones(1))
    buffer.end_rollout(handle)
    with pytest.raises(ValueError, match="requires retaining replay"):
        buffer.draw_anchors(_WindowSamplerWithoutRetentionRequirement(), 1, span=1)
    assert buffer.metadata().times_trained.tolist() == [0]


@pytest.mark.parametrize("mode", ["default", "logical", "trailing"])
@pytest.mark.parametrize("consumer", [None, "slot", "window"])
@pytest.mark.parametrize("boundary_keys", [(), ("terminal_obs",)])
def test_window_layout_and_consumer_composition(
    mode: str, consumer: str | None, boundary_keys: tuple[str, ...]
) -> None:
    arguments = {
        "strategy": None,
        "replay_rules": ReplayRules(retention=RecycleOldest()),
        "learner_read": "zero_copy",
        "consumer_granularity": consumer,
        "staleness_tolerant": True,
        "window_mode": mode,
        "boundary_keys": boundary_keys,
    }
    if mode != "default" and consumer != "window":
        with pytest.raises(ValueError, match=f"window_mode={mode} requires a window consumer"):
            check_composition(**arguments)
    elif mode != "default" and boundary_keys:
        with pytest.raises(ValueError, match="per-slot boundary fields.*terminal_obs"):
            check_composition(**arguments)
    else:
        check_composition(**arguments)


@pytest.mark.parametrize("mode", ["tailed", "", None])
def test_unknown_window_modes_are_refused_at_composition(mode: str | None) -> None:
    with pytest.raises(ValueError, match="window_mode"):
        check_composition(
            strategy=None,
            replay_rules=ReplayRules(),
            learner_read="zero_copy",
            consumer_granularity="slot",
            window_mode=mode,
        )


class _BoundaryWindowAlgorithm(Algorithm):
    consumer_granularity = "window"
    min_draw_span = 2
    rollout_horizon = 4
    decision_horizon = 4

    def __init__(self) -> None:
        self.sampling = UniformWindows()
        self.dist = DistributedContext()
        self.critic = None

    def tensor_specs(self, window_mode="default") -> list[TensorSpec]:
        return [
            TensorSpec("obs", (1,), trailing_steps=1 if window_mode == "trailing" else 0),
            TensorSpec("terminal_obs", (1,), per_timestep=False),
        ]

    def update(self) -> dict[str, float]:
        return {}


@pytest.mark.parametrize("mode", ["logical", "trailing"])
def test_algorithm_binding_validates_boundary_declarations_before_allocating(mode):
    algorithm = _BoundaryWindowAlgorithm()
    buffer = SlotBuffer(4, 2, capacity_slots=32, min_complete_slots=2,
                        replay_rules=ReplayRules(retention=RecycleOldest()), window_mode=mode)

    with pytest.raises(ValueError, match="per-slot boundary fields.*terminal_obs"):
        algorithm.bind_buffer(buffer)

    assert algorithm.buffer is None
    assert buffer.declared_keys == set()
    assert buffer.declared_batch_keys == set()


class _LongTailWindowAlgorithm(_BoundaryWindowAlgorithm):
    rollout_horizon = 1
    decision_horizon = 1

    def tensor_specs(self, window_mode="default") -> list[TensorSpec]:
        return [TensorSpec("obs", (1,), trailing_steps=4)]


def test_declared_tail_capacity_is_checked_before_allocation() -> None:
    algorithm = _LongTailWindowAlgorithm()
    buffer = SlotBuffer(1, 2, capacity_slots=6, min_complete_slots=2,
                        replay_rules=ReplayRules(retention=RecycleOldest()), window_mode="trailing")

    with pytest.raises(ValueError, match="capacity.*pending tails"):
        algorithm.bind_buffer(buffer)

    assert algorithm.buffer is None
    assert not buffer.declared_keys


def test_direct_tail_allocation_checks_capacity() -> None:
    buffer = SlotBuffer(1, 2, capacity_slots=6, min_complete_slots=2,
                        replay_rules=ReplayRules(retention=RecycleOldest()), window_mode="trailing")
    with pytest.raises(ValueError, match="capacity.*pending tails"):
        buffer.create_from_specs([TensorSpec("obs", (1,), trailing_steps=4)])
    assert not buffer.declared_keys


def test_capacity_for_declared_tail_can_publish_while_collecting() -> None:
    from dex_rl.collectors.local import LocalCollector

    algorithm = _LongTailWindowAlgorithm()
    buffer = SlotBuffer(1, 2, capacity_slots=12, min_complete_slots=2,
                        replay_rules=ReplayRules(retention=RecycleOldest()), window_mode="trailing")
    algorithm.bind_buffer(buffer)
    collector = object.__new__(LocalCollector)
    collector.buffer = buffer
    collector.rollout_horizon = 1
    collector.decision_horizon = 1
    collector._pending_rollouts = []
    for step in range(5):
        handle = buffer.begin_rollout(step)
        values = {"obs": torch.full((2, 1), float(step))}
        buffer.add_timestep(handle, **values)
        collector._write_trailing_rows(values)
        buffer.end_rollout(handle)
        collector._pending_rollouts.append((handle, 0))
    assert buffer.complete_slots == 2
    starts, columns = buffer.draw_anchors(algorithm.sampling, 4, span=2)
    torch.testing.assert_close(buffer.gather(starts + 4, columns, ["obs"])["obs"], torch.full((4, 1), 4.0))
    buffer.close()


@pytest.mark.parametrize(
    "consumer,threshold,geometry,error",
    [
        ("slot", None, {}, None),
        ("slot", 1, {}, "whole-horizon"),
        ("window", None, {}, "required"),
        ("window", 1, {}, None),
        ("window", 0, {}, "positive integer"),
        ("window", 1.5, {}, "positive integer"),
        ("window", True, {}, "positive integer"),
        ("window", 5, {"capacity_slots": 4}, "capacity"),
        ("window", 4, {"capacity_slots": 4}, None),
        ("window", 1, {"horizon": 2, "min_draw_span": 3}, "minimum draw span"),
        ("window", 1, {"horizon": 2, "min_draw_span": 3, "window_mode": "trailing"}, None),
        ("window", 2, {"horizon": 2, "min_draw_span": 3}, "exceeds rollout_horizon"),
        ("window", 2, {"horizon": 2, "min_draw_span": 3, "window_mode": "logical"}, None),
        ("invalid", None, {}, "granularity"),
    ],
)
def test_shared_intake_validation(consumer, threshold, geometry, error) -> None:
    from dex_rl.buffers.compose import validate_replay_intake

    if error is None:
        validate_replay_intake(consumer, threshold, **geometry)
    else:
        with pytest.raises(ValueError, match=error):
            validate_replay_intake(consumer, threshold, **geometry)


class _WindowOnlyBackingWithoutBatchSlots(SlotBuffer):
    """A backing that serves window draws only: the Buffer contract lets it declare no
    ``batch_slots`` (the whole-horizon width a slot-granular consumer reads at bind)."""

    @property
    def batch_slots(self) -> int:
        raise NotImplementedError("window-only backing: declares no batch_slots")


class _PlainWindowAlgorithm(_BoundaryWindowAlgorithm):
    def tensor_specs(self, window_mode="default") -> list[TensorSpec]:
        return [TensorSpec("obs", (1,))]


def test_a_window_consumer_binds_a_backing_that_declares_no_batch_slots() -> None:
    """The bind reads ``batch_slots`` for slot-granular consumers only (a recording's whole-
    minibatch check cuts the batch of ``batch_slots * T`` rows); a window consumer draws from
    the ring and has no such width, so the bind must not read the property on a backing that
    does not declare it."""
    algorithm = _PlainWindowAlgorithm()
    buffer = _WindowOnlyBackingWithoutBatchSlots(
        4, 2, capacity_slots=32, min_complete_slots=2,
        replay_rules=ReplayRules(retention=RecycleOldest()), window_mode="logical")

    algorithm.bind_buffer(buffer)

    assert algorithm.buffer is buffer
    assert "obs" in buffer.declared_keys
