"""Observation widths for the role-dictionary case of the wiring tests."""

# State-based teacher
PROGRAM_STATE_KEYS = {
    "proprio": 76,
    "hand_forces": 6,
    "measured_joint_torque": 23,
    "object_state": 13,
    "object_goal": 3,
    "hand2object": 5,
    "last_actions": 11,
    "fabric_states": 69,
    "nominal_delta": 38,
}
PROGRAM_OBS_KEYS = {
    "proprio_noisy": 76,
    "object_state_noisy": 7,
    "object_goal": 3,
    "hand2object": 5,
    "last_actions": 11,
    "fabric_states": 69,
    "nominal_delta_noisy": 38,
}
PROGRAM_CRITIC_DIM = sum(PROGRAM_STATE_KEYS.values())  # 244
PROGRAM_OBS_DIM = sum(PROGRAM_OBS_KEYS.values())  # 209
PROGRAM_ACTION_DIM = 11


def channel_slices(widths: dict[str, int]) -> dict[str, slice]:
    """Map ordered channel widths to slices of the concatenated feature axis."""
    slices = {}
    offset = 0
    for key, width in widths.items():
        slices[key] = slice(offset, offset + width)
        offset += width
    return slices
