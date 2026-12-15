"""Logical readiness stays current without rescanning resident slot metadata."""

import numpy as np
import pytest
import torch

from dex_rl.buffers.sampling import UniformWindows
from dex_rl.buffers.slot_table import Status
from tests.test_logical_windows import fill, make_buffer

pytestmark = pytest.mark.replay_buffer


def test_collection_after_a_draw_does_not_scan_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = make_buffer(horizon=1, capacity=64)
    buffer.check_composition(UniformWindows(), "window", min_draw_span=4)
    fill(buffer, 0, 4)
    starts, slots = buffer.draw_anchors(UniformWindows(), 16, span=4)
    buffer.end_draw()

    def refuse_scan(status: Status, within: slice | None = None) -> int:
        raise AssertionError("logical readiness/draw rescanned the full slot table")

    monkeypatch.setattr(buffer.table, "count", refuse_scan)
    fill(buffer, 4, 1)
    assert buffer.ready_to_draw()
    starts, slots = buffer.draw_anchors(UniformWindows(), 512, span=4)
    values = buffer.gather(starts[:, None] + torch.arange(4), slots, ["obs"])["obs"]
    assert set((values[:, 0] // 10).tolist()) == {0.0, 1.0}
    torch.testing.assert_close(values[:, -1], values[:, 0] + 30)
    buffer.end_draw()
    buffer.close()


@pytest.mark.parametrize("horizon,stride", [(1, 1), (3, 2), (4, 4)])
def test_cached_layouts_follow_completion_recycling_and_leases(horizon: int, stride: int) -> None:
    buffer = make_buffer(horizon=horizon, capacity=16)
    span = 2 * horizon + 1
    buffer.check_composition(UniformWindows(), "window", min_draw_span=span)
    for first_step in range(0, 80 * horizon, 4 * horizon):
        fill(buffer, first_step, 4)
        assert buffer.ready_to_draw()
        starts, slots = buffer.draw_anchors(UniformWindows(), 1024, span=span, stride=stride)
        values = buffer.gather(starts[:, None] + torch.arange(span), slots, ["obs"])["obs"]
        assert torch.all((values[:, 0] // 10).to(torch.int64) % stride == 0)
        end = first_step + 4 * horizon
        oldest = max(0, end - 8 * horizon)
        expected = {step for step in range(oldest, end - span + 1) if step % stride == 0}
        assert set((values[:, 0] // 10).tolist()) == expected
        torch.testing.assert_close(values[:, -1], values[:, 0] + (span - 1) * 10)
        buffer.end_draw()
    buffer.close()


def test_uniform_sampling_weights_slots_by_their_legal_starts() -> None:
    buffer = make_buffer(horizon=4, capacity=32)
    fill(buffer, 0, 8)
    starts, slots = buffer.draw_anchors(UniformWindows(), 52000, span=7)
    observations = buffer.gather(starts, slots, ["obs"])["obs"].to(torch.int64)
    # 26 legal time steps in each of two streams. The last eligible slot has
    # fewer starts, so uniform slot selection would bias this distribution.
    anchors = (observations // 10) * 2 + observations % 10
    frequencies = torch.bincount(anchors, minlength=52)
    assert frequencies.numel() == 52
    assert torch.all((frequencies > 800) & (frequencies < 1200))
    buffer.end_draw()
    buffer.close()


def _scan(buffer) -> int:
    return int((torch.as_tensor(buffer.table.status) == Status.COMPLETE).sum())


@pytest.mark.parametrize("horizon", [1, 3, 4])
def test_complete_count_matches_a_status_scan_through_fill_draw_and_recycling(horizon: int) -> None:
    buffer = make_buffer(horizon=horizon, capacity=16)
    span = 2 * horizon + 1
    buffer.check_composition(UniformWindows(), "window", min_draw_span=span)
    for first_step in range(0, 40 * horizon, 4 * horizon):
        for round_index in range(4):
            fill(buffer, first_step + round_index * horizon, 1)
            assert buffer.table.count(Status.COMPLETE) == _scan(buffer)
        starts, slots = buffer.draw_anchors(UniformWindows(), 256, span=span)
        assert buffer.table.count(Status.COMPLETE) == _scan(buffer)  # leases out, nothing recycled
        buffer.end_draw()
        assert buffer.num_transitions == _scan(buffer) * buffer.T
    assert _scan(buffer) == 16  # the ring wrapped: recycling ran and stayed in step
    buffer.close()


def test_logical_releases_must_cover_whole_fragments() -> None:
    buffer = make_buffer(horizon=1, capacity=16)
    fill(buffer, 0, 3)
    table = buffer.table
    with pytest.raises(ValueError, match="whole rollout blocks"):
        table.free(np.arange(0, 1))  # half of the 2-slot fragment 0
    assert table.count(Status.COMPLETE) == _scan(buffer) == 6
    table.free(np.array([4, 5, 0, 1]))  # two whole fragments, unordered and apart
    assert table.count(Status.COMPLETE) == _scan(buffer) == 2
    handle = buffer.begin_rollout(0)
    with pytest.raises(ValueError, match="whole rollout blocks"):
        table.abandon(np.arange(handle.slots.start, handle.slots.start + 1))
    buffer.abandon_rollout(handle)
    assert table.count(Status.COMPLETE) == _scan(buffer) == 2
    buffer.close()
