"""Off-policy algorithm family (SAC / TD3) — one algorithm, config-selected losses.

Importing this module registers both names against the same
:class:`~dex_rl.algos.off_policy.algo.OffPolicy` class, so
``--algorithm sac`` and ``--algorithm td3`` each resolve their own task YAML
(``dex_rl_sac_cfg.yaml`` / ``dex_rl_td3_cfg.yaml``) while sharing the
implementation. The config still states which losses it wants; the assembler
rejects a run whose ``policy_loss`` disagrees with the name it was launched under.
"""
from dex_rl.algos.off_policy.algo import OffPolicy
from dex_rl.algos.off_policy.assembly import (
    assemble_off_policy_algorithm,
    assemble_off_policy_buffer,
    assemble_off_policy_rollout_policy,
)
from dex_rl.algos.off_policy.config import OffPolicyConfig, QCriticConfig
from dex_rl.models.critics.q_critic import QCritic
from dex_rl.algos.registry import register_algorithm

for _name in ("sac", "td3"):
    register_algorithm(
        _name,
        cls=OffPolicy,
        assemble_algorithm=assemble_off_policy_algorithm,
        assemble_rollout_policy=assemble_off_policy_rollout_policy,
        assemble_buffer=assemble_off_policy_buffer,
    )
del _name

__all__ = ["OffPolicy", "OffPolicyConfig", "QCritic", "QCriticConfig"]
