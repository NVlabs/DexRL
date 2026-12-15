"""SAPG public surface. Importing this module registers ``sapg`` like PPO/DAgger."""

from __future__ import annotations

from dex_rl.algos.registry import register_algorithm
from dex_rl.algos.sapg.algo import SAPG, assemble_sapg
from dex_rl.algos.sapg.models import SapgPolicy
from dex_rl.algos.sapg.primitives import SapgMinibatchPlanner, SapgRunningNorm

register_algorithm(
    "sapg",
    cls=SAPG,
    assemble_algorithm=assemble_sapg,
    config_family="ppo",
)

__all__ = ["SAPG", "SapgPolicy", "SapgMinibatchPlanner", "SapgRunningNorm"]
