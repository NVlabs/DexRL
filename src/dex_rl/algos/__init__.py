"""Public algorithm API.

Importing this module fires registration for every shipped algorithm
(PPO, DAgger, off-policy, SAPG, foveated PPO). Re-exports the registry surface for
convenient access:

- :func:`register_algorithm` — declare an algorithm
- :func:`get_algorithm_class` — name → class
- :func:`setup_algorithm` — name + pre-built components → Algorithm
- :func:`assemble_algorithm` — name + ``exp`` → Algorithm
- :func:`assemble_rollout_policy` — name + ``exp`` → RolloutPolicy
"""
# ruff: noqa: I001
# Import order is intentional: DAgger's critic imports PPO config
# while its package initializes.
from dex_rl.algos.ppo import PPO, PPOConfig, CriticConfig
from dex_rl.algos.dagger import DAgger  # noqa: F401 — fires registration
from dex_rl.algos.off_policy import (  # noqa: F401 — fires registration
    OffPolicy, OffPolicyConfig, QCritic, QCriticConfig,
)
from dex_rl.algos.sapg import SAPG  # noqa: F401 — fires registration
from dex_rl.algos.foveated_ppo import FoveatedPPO  # noqa: F401 — fires registration
from dex_rl.models.critics.critic import Critic
from dex_rl.algos.registry import (
    ALGORITHMS,
    algorithm_requires_teacher,
    assemble_algorithm,
    assemble_buffer,
    assemble_rollout_policy,
    get_algorithm_class,
    get_algorithm_config_family,
    register_algorithm,
    setup_algorithm,
)

__all__ = [
    "PPO", "PPOConfig", "CriticConfig", "Critic",
    "DAgger",
    "OffPolicy", "OffPolicyConfig", "QCritic", "QCriticConfig",
    "SAPG",
    "FoveatedPPO",
    "ALGORITHMS",
    "register_algorithm",
    "get_algorithm_class",
    "setup_algorithm",
    "assemble_algorithm",
    "assemble_buffer",
    "assemble_rollout_policy",
    "get_algorithm_config_family",
    "algorithm_requires_teacher",
]
