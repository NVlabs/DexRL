"""A serial collector/learner cannot wait on its own future progress."""

import pytest

from dex_rl.buffers import ReplayRules, SlotBuffer
from dex_rl.buffers.sampling import LeastTrainedFirst, UniformWindows

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize("mode", ["default", "logical", "trailing"])
@pytest.mark.parametrize(
    "flow",
    [
        {"type": "ReplayRatio", "target": 1.0, "tolerance_rounds": 1},
        {"type": "MinFreshFraction", "fraction": 0.5},
    ],
)
def test_local_window_flow_gates_are_refused_at_bind(
    mode: str, flow: dict[str, str | float]
) -> None:
    buffer = SlotBuffer(
        4,
        256,
        capacity_slots=4096,
        min_complete_slots=1250,
        replay_rules=ReplayRules.from_config({"retention": "RecycleOldest", "flow_control": flow}),
        window_mode=mode,
    )
    with pytest.raises(ValueError, match="single-process SlotBuffer.*independently scheduled"):
        buffer.check_composition(UniformWindows(), "window", min_draw_span=4)


def test_local_whole_horizon_flow_gate_is_refused_at_bind() -> None:
    buffer = SlotBuffer(
        4,
        2,
        capacity_slots=16,
        replay_rules=ReplayRules.from_config(
            {
                "retention": "RecycleOldest",
                "flow_control": {"type": "ReplayRatio", "target": 1.0, "tolerance_rounds": 1},
            }
        ),
    )
    with pytest.raises(ValueError, match="single-process SlotBuffer.*independently scheduled"):
        buffer.check_composition(LeastTrainedFirst(), "slot")
