"""DAgger assemblers — same shape as PPO's, plus a frozen teacher
policy loaded from ``exp.teacher_ckpt`` and an optional vision
:class:`VisionObsTransform` for image augmentation.

Registered into :mod:`dex_rl.algos.registry` via the package's
``__init__.py``; consumers call
:func:`dex_rl.algos.registry.assemble_algorithm("dagger", ...)`.
"""

from __future__ import annotations

from copy import copy
from typing import Any, Optional

import torch

from dex_rl.algos.dagger.algo import DAgger
from dex_rl.algos.dagger.rollout_policy import (
    DAggerRolloutPolicy,
    rollout_action_mode_from_cfg,
)
from dex_rl.config import TrainingRunConfig
from dex_rl.core.buffer import Buffer
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.models.factory import (
    attach_inference_normalizers,
    build_critic,
    build_policy,
    load_policy,
)
from dex_rl.utils.action_chunks import resolve_collection_geometry
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.normalization import obs_clip_from_cfg, parse_normalization_cfg


def _parse_vision_augmentation(
    exp: TrainingRunConfig,
) -> dict[str, dict[str, Any] | None] | None:
    """Validate ``embedding.augmentation`` for a run that distills a vision student.

    Returns the parsed block (see :func:`parse_image_augmentation_cfg`), or
    ``None`` when no transform will be built: the run has no ``teacher_ckpt`` (an
    actor-only fine-tune, which builds no transform and so does not read the
    block) or no ``algo_cfg.vision_obs_keys``. Runs before any
    network is built and on every assembly path — a dex_scale learner holds no
    live teacher, but it must reject a missing or half-declared block exactly
    like its rollout workers do, instead of initializing and leaving them to
    fail.
    """
    from dex_rl.utils.image_augmentation import parse_image_augmentation_cfg

    if not exp.teacher_ckpt or not exp.algo_cfg.get("vision_obs_keys", []):
        return None
    # Parsed even when every part is disabled: a vision run must not start on a
    # missing or half-declared augmentation block.
    return parse_image_augmentation_cfg(exp.embedding)


def _build_teacher_and_transform(
    exp: TrainingRunConfig,
    device: str,
    dist_ctx: Optional[DistributedContext],
    augmentation: dict[str, dict[str, Any] | None] | None,
):
    """Build (teacher, teacher_obs_keys, obs_transform) for DAgger.

    Shared between the algorithm and rollout-policy factories; both
    need the same teacher + augmentation wiring. ``augmentation`` is
    the block :func:`_parse_vision_augmentation` returned.
    """
    from dex_rl.algos.dagger import build_teacher_cfg
    from dex_rl.utils.checkpoint import load_run_config, resolve_checkpoint
    from dex_rl.utils.env import IMAGE_LETTERBOX_ROWS
    from dex_rl.utils.image_augmentation import VisionObsTransform, frame_rows_from_letterbox

    exp = copy(exp)
    exp.teacher_ckpt = resolve_checkpoint(exp.teacher_ckpt, dist_ctx=dist_ctx)
    teacher_cfg, teacher_obs_keys = build_teacher_cfg(exp)
    # The teacher's normalizers take the clips the teacher trained with, which only its own
    # recorded run config holds; the student's normalization block describes another run.
    teacher_run_cfg = load_run_config(exp.teacher_ckpt)
    if not teacher_run_cfg:
        raise ValueError(
            f"Teacher checkpoint {exp.teacher_ckpt!r} has no recorded run config "
            f"(configs/dex_rl_exp.yaml beside its nn/ directory, or the run's wandb files); "
            f"the teacher's normalizer clips cannot be read."
        )
    if "algo_cfg" not in teacher_run_cfg:
        raise ValueError(
            f"The run config recorded beside teacher checkpoint {exp.teacher_ckpt!r} has no "
            f"algo_cfg; the teacher's normalizer clips cannot be read."
        )
    teacher = load_policy(
        exp.teacher_ckpt,
        teacher_cfg,
        num_envs=exp.num_envs,
        device=device,
        dist_ctx=dist_ctx,
        frozen=True,
        normalization=parse_normalization_cfg(
            teacher_run_cfg["algo_cfg"], scope="teacher algo_cfg"
        ),
    )
    obs_transform = None
    if augmentation is not None and any(cfg is not None for cfg in augmentation.values()):
        vision_keys = exp.algo_cfg["vision_obs_keys"]
        # The env reports its letterboxed images (an env without the method records
        # nothing); the augmentation confines itself to those keys' frame rows, checked
        # here against the images' canvas heights before anything runs.
        letterbox_rows = exp.env_info.extras.get(IMAGE_LETTERBOX_ROWS, {})
        obs_transform = VisionObsTransform.from_config(
            augmentation,
            vision_keys,
            num_envs=exp.num_envs,
            device=device,
            frame_rows=frame_rows_from_letterbox(
                letterbox_rows, vision_keys, exp.env_info.obs_space_shapes
            ),
        )
    return teacher, teacher_obs_keys, obs_transform


def assemble_dagger_algorithm(
    *,
    exp: TrainingRunConfig,
    dist_ctx: Optional[DistributedContext],
    buffer: Buffer | None = None,
    build_teacher: bool = True,
    **_: Any,  # absorb algo-specific kwargs targeted at other assemblers
) -> DAgger:
    """Build DAgger, with storage bound now or later through ``bind_buffer``.

    Same student / critic / aux_heads shape as PPO, plus the
    DAgger-specific teacher + obs_transform when ``exp.teacher_ckpt``
    is set.

    Args:
        build_teacher: When True (default) the teacher Policy is built
            and held by the algo — required for the inline-rollout path
            (dex_rl standalone, where the same process runs both
            training and rollouts via :class:`LocalCollector`). When
            False, :meth:`DAgger.setup` gets a loader of the teacher's
            *state_dict*, which its surgery reads to seed the student once
            its normalizers exist; it is not kept. This is the right setting for
            distributed setups (dex_scale) where the learner never
            queries the teacher at training time — the rollout
            process builds its own teacher independently. Saves GPU
            memory by not duplicating the teacher across devices.
    """
    info = exp.env_info
    device = dist_ctx.device if dist_ctx is not None else exp.device
    augmentation = _parse_vision_augmentation(exp)

    policy = build_policy(exp.policy, num_envs=exp.num_envs, device=device)
    critic = build_critic(
        exp.critic,
        info.critic_obs_dim,
        num_envs=exp.num_envs,
        device=device,
    )
    teacher = teacher_obs_keys = obs_transform = load_teacher_state = None
    if exp.teacher_ckpt:
        if build_teacher:
            teacher, teacher_obs_keys, obs_transform = _build_teacher_and_transform(
                exp,
                device,
                dist_ctx,
                augmentation,
            )
        else:
            # No live teacher: DAgger reads the raw state_dict only when its surgery runs,
            # once it has attached the student's normalizers, and drops it.
            # Nothing else of the teacher survives on this process.
            def load_teacher_state() -> dict[str, Any]:
                from dex_rl.utils.checkpoint import resolve_checkpoint

                ckpt_path = resolve_checkpoint(exp.teacher_ckpt, dist_ctx=dist_ctx)
                return torch.load(ckpt_path, map_location=device, weights_only=False)

    from dex_rl.algos.losses import AuxLossConfig

    raw = exp.algo_cfg.get("aux_specs")
    aux_specs = [AuxLossConfig(**e) for e in raw] if raw is not None else None
    if aux_specs:
        print(f"[DAgger] aux_specs: {[c.prediction_key for c in aux_specs]}")
    return DAgger.setup(
        exp=exp,
        policy=policy,
        buffer=buffer,
        critic=critic,
        teacher=teacher,
        teacher_obs_keys=teacher_obs_keys,
        load_teacher_state=load_teacher_state,
        obs_transform=obs_transform,
        aux_spec=aux_specs,
        dist_ctx=dist_ctx,
    )


def assemble_dagger_rollout_policy(
    *,
    exp: TrainingRunConfig,
    env: Any = None,
    dist_ctx: Optional[DistributedContext] = None,
    **_: Any,  # absorb algo-specific kwargs targeted at other assemblers
) -> RolloutPolicy:
    """Build the rollout-side wrapper.

    Returns :class:`DAggerRolloutPolicy` when ``exp.teacher_ckpt`` is
    set; otherwise plain :class:`RolloutPolicy` (an actor-only fine-tune
    without a teacher).
    """
    info = exp.env_info
    device = dist_ctx.device if dist_ctx is not None else exp.device
    augmentation = _parse_vision_augmentation(exp)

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

    _graph = build_critic(
        exp.critic,
        info.critic_obs_dim,
        num_envs=exp.num_envs,
        device=device,
    )
    if _graph is not None:
        from dex_rl.models.critics.critic import Critic

        pc_cfg = dict(exp.critic)
        critic = Critic(
            graph=_graph,
            cfg=pc_cfg,
            device=device,
            obs_clip=obs_clip_from_cfg(exp.algo_cfg),
            num_envs=exp.num_envs,
            trainable=False,
        )
        critic.eval()
        critic.requires_grad_(False)
    else:
        critic = None

    # See PPO factory note: matching normalizer placeholders are required
    # for IPC sync to land learner-trained running stats on the rollout.
    attach_inference_normalizers(
        policy,
        exp.algo_cfg,
        device,
        critic=critic,
        critic_cfg=exp.critic,
        critic_obs_dim=info.critic_obs_dim,
    )

    from dex_rl.algos.ppo.config import DAggerConfig

    discount = exp.algo_cfg.get("gamma", DAggerConfig().gamma)
    if not exp.teacher_ckpt:
        rollout_policy = RolloutPolicy(
            policy=policy, critic=critic, discount=discount, aux_target_shapes=aux_target_shapes
        )
    else:
        teacher, teacher_obs_keys, obs_transform = _build_teacher_and_transform(
            exp,
            device,
            dist_ctx,
            augmentation,
        )
        rollout_policy = DAggerRolloutPolicy(
            policy=policy,
            aux_target_shapes=aux_target_shapes,
            teacher_policy=teacher,
            teacher_obs_keys=teacher_obs_keys,
            teacher_roles=exp.algo_cfg.get("teacher_roles"),
            critic=critic,
            obs_transform=obs_transform,
            rollout_action_mode=rollout_action_mode_from_cfg(exp.algo_cfg),
            discount=discount,
            vision_obs_keys=exp.algo_cfg.get("vision_obs_keys"),
        )
    _, rollout_policy.decision_horizon, rollout_policy.decision_seq_length = (
        resolve_collection_geometry(
            policy, exp.rollout_horizon, exp.algo_cfg.get("seq_length", DAggerConfig().seq_length)
        )
    )
    rollout_policy.decision_snapshot_stride = rollout_policy.decision_seq_length
    return rollout_policy
