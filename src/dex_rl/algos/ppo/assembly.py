"""PPO assemblers — build components from ``exp`` and wire them.

Two entry points: :func:`assemble_ppo_algorithm` (training) and :func:`assemble_ppo_rollout_policy`
(inference, returns a :class:`RolloutPolicy`).

Registered into :mod:`dex_rl.algos.registry` via the package's
``__init__.py``; consumers call
:func:`dex_rl.algos.registry.assemble_algorithm("ppo", ...)` rather
than importing these symbols directly.
"""
from __future__ import annotations

from typing import Any, Optional

from dex_rl.algos.ppo.algo import PPO
from dex_rl.algos.ppo.config import PPOConfig
from dex_rl.core.buffer import Buffer
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.models.factory import (
    attach_inference_normalizers,
    build_critic,
    build_policy,
)
from dex_rl.utils.action_chunks import resolve_collection_geometry
from dex_rl.utils.distributed import DistributedContext


def assemble_ppo_algorithm(
    *,
    exp: Any,
    dist_ctx: Optional[DistributedContext],
    buffer: Buffer | None = None,
    **_: Any,  # absorb algo-specific kwargs targeted at other assemblers
) -> PPO:
    """Build PPO from a resolved :class:`TrainingRunConfig`.

    ``exp.set_env_info(...)`` and ``exp.resolve_env_info()`` must have
    run; we read ``exp.env_info`` for runtime dims. Without a buffer, the
    host reads ``tensor_specs()`` to allocate storage, then calls ``bind_buffer``.
    """
    info = exp.env_info
    device = dist_ctx.device if dist_ctx is not None else exp.device

    policy = build_policy(exp.policy, num_envs=exp.num_envs, device=device)
    critic = build_critic(
        exp.critic, info.critic_obs_dim,
        num_envs=exp.num_envs, device=device,
    )
    from dex_rl.algos.losses import AuxLossConfig
    raw = exp.algo_cfg.get("aux_specs")
    aux_specs = ([AuxLossConfig(**e) for e in raw]
                 if raw is not None else None)
    if aux_specs:
        print(f"[PPO] aux_specs: {[c.prediction_key for c in aux_specs]}")
    return PPO.setup(
        exp=exp, policy=policy, buffer=buffer,
        critic=critic, aux_spec=aux_specs, dist_ctx=dist_ctx,
    )


def assemble_ppo_rollout_policy(
    *,
    exp: Any,
    env: Any = None,
    dist_ctx: Optional[DistributedContext] = None,
    **_: Any,  # absorb algo-specific kwargs targeted at other assemblers
) -> RolloutPolicy:
    """Build a :class:`RolloutPolicy` for inference (no optimizer / buffer)."""
    info = exp.env_info
    device = dist_ctx.device if dist_ctx is not None else exp.device

    policy = build_policy(exp.policy, num_envs=exp.num_envs, device=device)
    raw_aux = exp.algo_cfg.get("aux_specs") or []
    if raw_aux:
        policy.configure_auxiliary_predictions(
            tuple(c["prediction_key"] for c in raw_aux), policy.action_head.action_chunk_size
        )
    aux_target_shapes = {
        c["target_key"]: policy.predict_bus_specs[c["prediction_key"]].shape for c in raw_aux
    }
    policy.eval()
    policy.requires_grad_(False)

    critic = build_critic(
        exp.critic, info.critic_obs_dim,
        num_envs=exp.num_envs, device=device,
    )
    if critic is not None:
        # Wrap the bare BlockGraph in ``Critic`` so the
        # rollout-side critic has the same surface as the
        # learner-side one: ``set_obs_normalizer`` (used by
        # ``attach_inference_normalizers`` below) and ``estimate(…)``
        # (used by ``RolloutPolicy.act`` and ``estimate_value``).
        from dex_rl.models.critics.critic import Critic
        critic = Critic(
            graph=critic,
            cfg=exp.critic,
            device=device,
            num_envs=exp.num_envs,
            trainable=False,
        ).to(device)
        critic.eval()
        critic.requires_grad_(False)

    # Attach matching normalizer placeholders so the learner's
    # learner-trained running stats (obs / value / critic input)
    # have IPC destinations on the rollout. Without this, IPC sync
    # silently no-ops the normalizers and the rollout runs inference on
    # unnormalized obs — distribution mismatch with the learner collapses
    # training (max-entropy policy, exploding bounds_loss).
    attach_inference_normalizers(
        policy, exp.algo_cfg, device,
        critic=critic,
        critic_cfg=exp.critic,
        critic_obs_dim=info.critic_obs_dim,
    )

    obs_transform = None
    # Vision actor: rollout-side image augmentation (embedding.augmentation, the DAgger
    # student's pipeline, no teacher). The key is dataclass-sourced (PPOConfig) and recorded
    # on the run config here, since the rollout side may build before any learner filled
    # the defaults.
    exp.algo_cfg.setdefault("vision_obs_keys", list(PPOConfig().vision_obs_keys))
    vision_keys = list(exp.algo_cfg["vision_obs_keys"] or [])
    if vision_keys:
        if not exp.embedding:
            raise ValueError(
                "algo_cfg.vision_obs_keys is set but exp.embedding is missing. Add an "
                "'embedding' section with 'augmentation' (each part enabled: true/false).")
        from dex_rl.utils.env import IMAGE_LETTERBOX_ROWS
        from dex_rl.utils.image_augmentation import (
            VisionObsTransform,
            frame_rows_from_letterbox,
            parse_image_augmentation_cfg,
        )
        # Letterboxed images augment on their frame rows only, as in the DAgger path.
        letterbox_rows = exp.env_info.extras.get(IMAGE_LETTERBOX_ROWS, {})
        obs_transform = VisionObsTransform.from_config(
            parse_image_augmentation_cfg(exp.embedding), vision_keys,
            num_envs=exp.num_envs, device=device,
            frame_rows=frame_rows_from_letterbox(
                letterbox_rows, vision_keys, exp.env_info.obs_space_shapes))
    rollout_policy = RolloutPolicy(
        policy=policy,
        critic=critic,
        obs_transform=obs_transform,
        discount=exp.algo_cfg.get("gamma", PPOConfig().gamma),
        aux_target_shapes=aux_target_shapes,
    )
    _, rollout_policy.decision_horizon, rollout_policy.decision_seq_length = (
        resolve_collection_geometry(
            policy, exp.rollout_horizon, exp.algo_cfg.get("seq_length", PPOConfig().seq_length)
        )
    )
    rollout_policy.decision_snapshot_stride = rollout_policy.decision_seq_length
    return rollout_policy
