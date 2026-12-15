"""Synthetic multiview PPO configuration for policy and gradient tests.

The local YAML composes generic block presets: a shared image encoder, a
recurrent actor, a privileged recurrent critic, and an auxiliary prediction
branch detached from the actor trunk.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

from neural_blocks.utils.yaml_load import load_yaml

JsonValue: TypeAlias = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]

STATE_KEYS = (
    "proprio",
    "fabric_states",
    "last_actions",
    "goal_pos",
    "goal_quat",
    "arm_speed_scale",
)
OBS_KEYS = ("img_left", "img_right", *STATE_KEYS)


def stereo_ppo_raw(finetune: bool = False) -> dict[str, JsonValue]:
    """Load the fixture, optionally enabling backbone fine-tuning at update 100."""
    raw = load_yaml(Path(__file__).with_suffix(".yaml"))
    if finetune:
        raw["policy"]["graph"]["stereo_resnet"]["bn_running_stats"] = "frozen"
        algo = raw["algo_cfg"]
        algo["warmup"] = {"stereo_resnet": 100}
        algo["optimizer"] = {
            "type": "torch.optim.Adam",
            "lr": 5.0e-5,
            "block_lr_scales": {"stereo_resnet": 0.2},
        }
        algo["lr_scheduler"] = {
            "type": "dex_rl.utils.lr_scheduler.AdaptiveLRScheduler",
            "kl_threshold": 0.008,
            "schedule_type": "standard",
            "lr_min": 1.0e-6,
            "lr_max": 5.0e-5,
        }
    return raw
