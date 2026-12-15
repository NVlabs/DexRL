"""Factory entry points for graph-backed policies and critics."""

from __future__ import annotations

from typing import Optional

from dex_rl.models.policies.composed import ComposedPolicy
from neural_blocks import BlockGraph


def build_policy_from_config(policy_cfg: dict, num_envs: int,
                             device: str) -> ComposedPolicy:
    """Build a graph-backed ComposedPolicy from a policy config.

    Expected shape::

        {
            "obs_keys": ["obs"],
            "graph": {
                "encoder":     {"type": "MLPEncoderBlock", ...},
                "action_head": {"type": "GaussianActionHeadBlock", ...},
                "value_head":  {"type": "LinearValueHeadBlock", ...},
            },
        }

    Runtime dimensions (``${obs_dim}``, ``${action_dim}``, ``${num_envs}``,
    ``${critic_obs_dim}``) must already be substituted into the graph
    by :meth:`TrainingRunConfig.resolve_env_info` before this is called.
    """
    if "graph" not in policy_cfg:
        raise ValueError(
            "Policy config must have a 'graph' key. Legacy "
            "'backbone:'+'head:' shape is no longer supported — "
            "migrate the YAML to the graph-backed shape."
        )
    return ComposedPolicy(policy_cfg, num_envs=num_envs).to(device)


def build_critic_from_config(
    pc_cfg: dict, critic_obs_dim: int, num_envs: int, device: str,
) -> Optional[BlockGraph]:
    """Build a critic ``BlockGraph`` from a graph config.

    Returns ``None`` when *pc_cfg* is ``None`` or *critic_obs_dim* <= 0.

    .. note::
        Returns a raw :class:`BlockGraph`. Callers that need training support
        wrap this in :class:`~dex_rl.models.critics.critic.Critic`
        via ``_init_critic``. The rollout path wraps it the same way
        to get ``set_obs_normalizer`` support for IPC sync.

    Expected shape::

        {
            "graph": {
                "encoder":    {"type": "MLPEncoderBlock", ...},
                "value_head": {"type": "LinearValueHeadBlock", ...},
            },
            ...
        }

    Runtime dimensions (``${critic_obs_dim}``, ``${num_envs}``) must
    already be resolved by ``TrainingRunConfig.resolve_env_info`` before
    this is called.

    ``obs_keys`` is derived from ``obs_specs`` in the config and attached to
    the returned graph for the collector's ``RolloutPolicy.critic_obs_keys``
    lookup; it is *not* used by the graph itself.
    """
    if not pc_cfg or critic_obs_dim <= 0:
        return None

    if "graph" not in pc_cfg:
        raise ValueError(
            "Asymmetric critic config must have a 'graph' key. Legacy "
            "'backbone:' shape is no longer supported — migrate the YAML "
            "to the graph-backed shape."
        )

    # Local import: pulls in dex_rl.nn.blocks registration side effects.
    from dex_rl.nn import blocks  # noqa: F401 — trigger block registration
    from neural_blocks import BlockGraph, BlockGraphConfig

    graph = BlockGraph.from_config(BlockGraphConfig.from_dict(pc_cfg["graph"], verbose=False)).to(device)
    # obs_keys drives RolloutPolicy.critic_obs_keys — what the collector extracts
    # from the env and passes as critic_obs. Derive from obs_specs when not
    # provided explicitly; obs_specs is required in the critic config.
    graph.obs_keys = list(pc_cfg.get("obs_specs", {}).keys())
    return graph


