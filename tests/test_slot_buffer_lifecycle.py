"""Local storage has a terminal close without invalidating an acquired batch."""

from collections.abc import Callable

import pytest
import torch

from dex_rl.buffers import ReplayRules, SlotBuffer
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.core.buffer import RolloutHandle
from dex_rl.core.types import TensorSpec

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize(
    "operation",
    [
        lambda b, h: b.begin_rollout(1),
        lambda b, h: b.add_timestep(h, obs=torch.ones(1)),
        lambda b, h: b.pre_step(h, observations={"obs": torch.ones(1)}),
        lambda b, h: b.post_step(h, reward=torch.ones(1)),
        lambda b, h: b.write_timestep(h, 0, obs=torch.ones(1)),
        lambda b, h: b.complete_rollout(h),
        lambda b, h: b.abandon_rollout(h),
        lambda b, h: b.end_rollout(h),
        lambda b, h: b.get_batch_tensor("terminal_obs"),
        lambda b, h: b.set_batch_tensor(h, "terminal_obs", torch.ones(1)),
        lambda b, h: b.create_from_specs([TensorSpec("new", (1,))]),
        lambda b, h: b.acquire().__enter__(),
        lambda b, h: b.peek(),
        lambda b, h: b.ready_to_draw(),
        lambda b, h: b.draw_anchors(UniformWindows(), 1, span=1),
        lambda b, h: b.gather(torch.tensor([0]), torch.tensor([0]), ["obs"]),
        lambda b, h: b.gather_boundary(torch.tensor([0]), ["terminal_obs"]),
        lambda b, h: b.snapshot_at(torch.tensor([0]), torch.tensor([0])),
        lambda b, h: b.recent(1, ["obs"]),
        lambda b, h: b.read_since(0, ["obs"]),
        lambda b, h: b.metadata(),
        lambda b, h: b.write_priorities([0], [1.0]),
    ],
    ids=[
        "claim",
        "step",
        "pre_step",
        "post_step",
        "tail",
        "publish",
        "abandon",
        "end",
        "read_boundary",
        "write_boundary",
        "allocate",
        "acquire",
        "peek",
        "ready",
        "draw",
        "gather",
        "gather_boundary",
        "snapshot",
        "recent",
        "publications",
        "metadata",
        "priority",
    ],
)
def test_closed_local_buffer_refuses_data_access(
    operation: Callable[[SlotBuffer, RolloutHandle], object],
) -> None:
    buffer = SlotBuffer(
        1,
        1,
        capacity_slots=2,
        min_complete_slots=1,
        replay_rules=ReplayRules.from_config({"retention": "RecycleOldest"}),
    )
    buffer.create_from_specs(
        [TensorSpec("obs", (1,)), TensorSpec("terminal_obs", (1,), per_timestep=False)]
    )
    handle = buffer.begin_rollout(0)
    buffer.pre_step(handle, observations={"obs": torch.ones(1)})
    buffer.close()
    buffer.close()

    with pytest.raises(RuntimeError, match="closed"):
        operation(buffer, handle)


def test_close_refuses_to_invalidate_an_acquired_batch() -> None:
    buffer = SlotBuffer(1, 1)
    buffer.create_from_specs([TensorSpec("obs", (1,))])
    handle = buffer.begin_rollout(0)
    buffer.add_timestep(handle, obs=torch.tensor([3.0]))
    buffer.end_rollout(handle)

    with buffer.acquire() as batch:
        with pytest.raises(RuntimeError, match="acquired"):
            buffer.close()
        torch.testing.assert_close(batch.data["obs"], torch.tensor([[3.0]]))
        assert buffer.metadata().leased.tolist() == [True]

    assert buffer.complete_slots == 0
    buffer.close()
