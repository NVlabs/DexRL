"""Window row selection belongs to the sampler, independently of the host."""

import pytest
import torch

from dex_rl.buffers import RecycleOldest, ReplayRules, SlotBuffer
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.core.types import TensorSpec


class LastLegalStart(UniformWindows):
    def window_starts(self, count, *, max_start, stride, device, generator=None):
        return torch.full((count,), max_start // stride * stride,
                          device=device, dtype=torch.int64)


@pytest.mark.parametrize("mode,expected", [("default", 2), ("trailing", 3)])
def test_local_host_uses_custom_window_starts(mode, expected):
    buffer = SlotBuffer(4, 2, capacity_slots=8, window_mode=mode,
                        replay_rules=ReplayRules(retention=RecycleOldest()))
    buffer.create_from_specs([TensorSpec("obs", (1,), trailing_steps=1 if mode == "trailing" else 0)])
    handle = buffer.begin_rollout(0)
    for step in range(4):
        buffer.add_timestep(handle, obs=torch.full((2, 1), float(step)))
    if mode == "trailing":
        buffer.write_timestep(handle, 4, obs=torch.full((2, 1), 4.))
    buffer.end_rollout(handle)
    if mode == "trailing":
        buffer.complete_rollout(handle)
    try:
        rows, cols = buffer.draw_anchors(LastLegalStart(), 128, span=2)
        assert torch.equal(rows, torch.full_like(rows, expected))
        assert torch.equal(buffer.gather(rows, cols, ["obs"])["obs"],
                           torch.full((128, 1), float(expected)))
    finally:
        buffer.end_draw()
        buffer.close()


def test_uniform_window_starts_obey_stride_and_seed():
    def sample():
        return UniformWindows().window_starts(
            256, max_start=7, stride=3, device="cpu",
            generator=torch.Generator().manual_seed(19))
    first = sample()
    assert set(first.tolist()) == {0, 3, 6}
    assert torch.equal(first, sample())
