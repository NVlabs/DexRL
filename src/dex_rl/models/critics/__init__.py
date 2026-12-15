"""Critic implementations.

``Critic`` is the standalone critic (a.k.a. central value net) that
sees observations the actor doesn't (asymmetric actor-critic). It HAS-A
:class:`~neural_blocks.BlockGraph`, mirroring :class:`ComposedPolicy`.
``QCritic`` (``q_critic.py``) is its off-policy sibling — a Q ensemble with
Polyak targets — and is imported by module path, not re-exported here: it
depends on ``dex_rl.algos.off_policy.config``, whose package imports it back.
"""
from dex_rl.models.critics.critic import Critic

__all__ = ["Critic"]
