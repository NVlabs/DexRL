"""Window layout is selected once through the same explicit host setting."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from dex_rl.algos.off_policy.assembly import assemble_off_policy_buffer
from dex_rl.buffers import ReplayRules, SlotBuffer
from dex_rl.buffers.slot_buffer import split_buffer_block

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize("mode", ["default", "logical", "trailing"])
def test_window_mode_constructor_and_factory(mode: str) -> None:
    replay_rules = ReplayRules.from_config({"retention": "RecycleOldest"})
    direct = SlotBuffer(4, 2, capacity_slots=32, replay_rules=replay_rules, window_mode=mode)
    assert direct.window_mode == mode
    exp = SimpleNamespace(
        buffer={"capacity_slots": 32, "window_mode": mode},
        algo_cfg={"n_step": 3, "replay": {"retention": "RecycleOldest", "min_complete_slots": 2}},
        rollout_horizon=4,
        num_envs=2,
    )
    assembled = assemble_off_policy_buffer(exp=exp, device="cpu")
    assert assembled.window_mode == mode


def test_omission_keeps_default() -> None:
    assert SlotBuffer(4, 2).window_mode == "default"
    assert split_buffer_block({}) == (None, None, "zero_copy", "default")


@pytest.mark.parametrize("mode", ["default", "logical", "trailing"])
def test_split_returns_the_validated_mode(mode: str) -> None:
    assert split_buffer_block({"capacity_slots": 8, "window_mode": mode}) == (
        8, None, "zero_copy", mode
    )


@pytest.mark.parametrize("mode", [None, True, False, 1, "", "trailing_windows", "Logical", []])
def test_bad_window_modes_fail_at_construction(mode) -> None:
    with pytest.raises(ValueError, match="window_mode"):
        SlotBuffer(4, 2, window_mode=mode)
    with pytest.raises(ValueError, match="window_mode"):
        split_buffer_block({"capacity_slots": 8, "window_mode": mode})


@pytest.mark.parametrize("legacy", ["logical_windows", "trailing_windows"])
@pytest.mark.parametrize("value", [True, False])
def test_retired_flags_are_not_silently_ignored(legacy: str, value: bool) -> None:
    with pytest.raises(ValueError, match="window_mode"):
        split_buffer_block({"capacity_slots": 8, legacy: value})
    with pytest.raises(ValueError, match="window_mode"):
        split_buffer_block({"capacity_slots": 8, "window_mode": "default", legacy: value})


@pytest.mark.parametrize(
    "task,algorithm,mode",
    [
        ("ant", "sac", "trailing"),
        ("ant", "td3", "trailing"),
        ("shadow_hand_ff", "sac", "trailing"),
        ("shadow_hand_ff", "td3", "trailing"),
    ],
)
def test_shipped_variants_change_only_the_window_mode(task: str, algorithm: str, mode: str) -> None:
    from neural_blocks.utils.yaml_load import load_yaml

    directory = Path(__file__).resolve().parents[1] / "configs" / task
    baseline = load_yaml(directory / f"dex_rl_{algorithm}_cfg.yaml")
    variant = load_yaml(directory / f"dex_rl_{algorithm}_{mode}_cfg.yaml")
    assert baseline["buffer"]["window_mode"] == "logical"
    assert variant["buffer"]["window_mode"] == mode
    variant["buffer"]["window_mode"] = "logical"
    assert variant == baseline


def test_every_off_policy_default_uses_logical_windows_at_its_measured_horizon() -> None:
    """The shipped SAC/TD3 operating points were measured on a per-step ring; logical
    windows let the slot buffer keep those horizons, warmups and capacities exactly."""
    from neural_blocks.utils.yaml_load import load_yaml

    root = Path(__file__).resolve().parents[1] / "configs"
    expected = {                       # (rollout_horizon, min_complete_slots x T = the warm-up in transitions)
        "cartpole/dex_rl_sac_cfg": (4, 5000), "cartpole/dex_rl_td3_cfg": (4, 25000),
        "cartpole/dex_rl_sac_lstm_cfg": (16, 8448), "cartpole/dex_rl_td3_lstm_cfg": (16, 25008),
        # The Oct 2026 wall-clock tuning: the warm-up is the ring floor (the span of one draw in rounds).
        "shadow_hand_ff/dex_rl_sac_cfg": (1, 24576), "shadow_hand_ff/dex_rl_td3_cfg": (1, 24576),
        "shadow_hand_lstm/dex_rl_sac_cfg": (4, 32768), "shadow_hand_lstm/dex_rl_td3_cfg": (4, 32768),
        "shadow_hand_lstm_asym/dex_rl_sac_cfg": (16, 262144), "shadow_hand_lstm_asym/dex_rl_td3_cfg": (16, 262144),
        "ant/dex_rl_sac_cfg": (2, 24576), "ant/dex_rl_td3_cfg": (2, 24576),
    }
    for name, (horizon, warmup) in expected.items():
        cfg = load_yaml(root / f"{name}.yaml")
        assert cfg["buffer"]["window_mode"] == "logical", name
        assert cfg["rollout_horizon"] == horizon, name
        assert cfg["algo_cfg"]["replay"]["min_complete_slots"] * horizon == warmup, name
