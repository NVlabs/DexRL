"""Foveated PPO's public surface. Importing this module registers ``foveated_ppo``."""

from __future__ import annotations

from dex_rl.algos.foveated_ppo.algo import (
    FOVEATED_PPO,
    GAZE_TEACHER_ACTION_KEY,
    GAZE_TEACHER_VALID_KEY,
    FoveatedPPO,
    assemble_foveated_ppo,
    assemble_foveated_rollout_policy,
)
from dex_rl.algos.registry import register_algorithm

register_algorithm(
    FOVEATED_PPO,
    cls=FoveatedPPO,
    assemble_algorithm=assemble_foveated_ppo,
    assemble_rollout_policy=assemble_foveated_rollout_policy,
    config_family="ppo",
)

__all__ = ["FoveatedPPO", "GAZE_TEACHER_ACTION_KEY", "GAZE_TEACHER_VALID_KEY"]
