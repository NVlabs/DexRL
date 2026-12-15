"""PPO public surface.

Importing this module fires the unified registration in
:mod:`dex_rl.algos.registry` — class + assemblers — so

- ``setup_algorithm("ppo", ...)`` calls :meth:`PPO.setup`,
- ``assemble_algorithm("ppo", ...)`` calls :func:`assemble_ppo_algorithm`,
- ``assemble_rollout_policy("ppo", ...)`` calls :func:`assemble_ppo_rollout_policy`,
- :class:`PolicyPlayer` calls :meth:`PPO.load_policy`.

The class itself is still decoratable via ``@register_algorithm("ppo")``
for the class-only case, but the one-shot function-call registration
below is the canonical form: it captures class **and** assembler pair
in a single declaration site.
"""
from __future__ import annotations

from dex_rl.algos.ppo.algo import PPO
from dex_rl.algos.ppo.assembly import (
    assemble_ppo_algorithm,
    assemble_ppo_rollout_policy,
)
from dex_rl.algos.ppo.config import PPOConfig, CriticConfig
from dex_rl.algos.registry import register_algorithm

register_algorithm(
    "ppo",
    cls=PPO,
    assemble_algorithm=assemble_ppo_algorithm,
    assemble_rollout_policy=assemble_ppo_rollout_policy,
    config_family="ppo",
)

__all__ = ["PPO", "PPOConfig", "CriticConfig"]
