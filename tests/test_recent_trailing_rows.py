"""Fresh normalizer input excludes bootstrap context stored after a slot."""

import pytest
import torch

from dex_rl.buffers import ReplayRules, SlotBuffer
from dex_rl.core.types import TensorSpec

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize("num_steps", [1, 2, 3, 4])
def test_recent_returns_nominal_rows_for_fields_with_different_tails(num_steps: int) -> None:
    buffer = SlotBuffer(
        2,
        2,
        capacity_slots=8,
        min_complete_slots=2,
        replay_rules=ReplayRules.from_config({"retention": "RecycleOldest"}),
        window_mode="trailing",
    )
    buffer.create_from_specs(
        [TensorSpec("obs", (), trailing_steps=3), TensorSpec("reward", (), trailing_steps=2)]
    )
    try:
        for round_index in range(2):
            handle = buffer.begin_rollout(round_index)
            for row in range(2):
                values = torch.full((2,), float(2 * round_index + row))
                buffer.add_timestep(handle, obs=values, reward=values)
            buffer.end_rollout(handle)
            for offset in range(3):
                fields = {"obs": torch.full((2,), float(100 + offset))}
                if offset < 2:
                    fields["reward"] = torch.full((2,), float(200 + offset))
                buffer.write_timestep(handle, 2 + offset, **fields)
            buffer.complete_rollout(handle)
        expected = torch.arange(4 - num_steps, 4).float()[:, None].expand(-1, 2)
        fresh = buffer.recent(num_steps, ["obs", "reward"])
        for value in fresh.values():
            torch.testing.assert_close(value, expected)
    finally:
        buffer.close()
