"""Policy and critic factory.

Consumes only dex-rl native configs (the ``policy:`` and
``critic:`` sections of the dex-rl YAML).

Entry points:

- :func:`build_policy`      — fresh policy from cfg.  Used at training start.
- :func:`load_policy`       — build + restore weights and normalizers from a
                               checkpoint.  Used for teachers (DAgger), play,
                               post-training deploy.
- :func:`build_critic` — fresh critic ``BlockGraph`` from cfg.
- :func:`load_critic`  — build + restore weights and obs normalizer from
                               a checkpoint.  No load is needed at training
                               resume (``algo.restore_checkpoint`` handles
                               that path); this is for standalone critic
                               loading (e.g. value-distillation teachers).

Normalizer shapes are inferred from the checkpoint's ``state_dict`` — the
single source of truth.  Keys absent from the state_dict (e.g. those
listed in ``ignore_keys_normalize_input`` at training time) get no
normalizer allocated, and pass through unchanged at inference.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional

import torch

from dex_rl.core.policy import OBS_NORMALIZER_MODULE, VALUE_NORMALIZER_MODULE
from dex_rl.models.build import (
    build_critic_from_config,
    build_policy_from_config,
)
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.normalization import parse_normalization_cfg
from dex_rl.utils.running_norm import RunningNorm, RunningNormDict
from neural_blocks import BlockGraph

if TYPE_CHECKING:
    from dex_rl.models.critics.critic import Critic


def build_policy(policy_cfg: dict, *, num_envs: int, device: str) -> ComposedPolicy:
    """Build a fresh policy from a dex-rl native policy config.

    ``policy_cfg`` declares ``obs_specs`` and a ``graph`` of named neural
    blocks, including their input/output mappings. Resolve runtime dimensions
    with ``TrainingRunConfig.set_env_info()`` and ``resolve_env_info()`` before
    calling this factory; it builds the resolved graph on ``device``.
    """
    return build_policy_from_config(policy_cfg, num_envs, device)


def load_policy(
    ckpt_path: str,
    policy_cfg: dict | None = None,
    *,
    num_envs: int,
    device: str,
    dist_ctx: Any | None = None,
    frozen: bool = False,
    strict: bool = True,
    normalization: Mapping[str, Any],
) -> ComposedPolicy:
    """Build a policy and restore weights + normalizers from a checkpoint.

    If *policy_cfg* is ``None``, it is loaded from the checkpoint's saved
    ``dex_rl_exp.yaml``.  Pass it explicitly when the checkpoint comes from
    a different run shape (e.g. the DAgger teacher trained with a different
    obs space than the student).

    Args:
        ckpt_path:  Local path or ``wandb:`` ref (auto-resolved internally).
        policy_cfg: dex-rl native policy cfg.  If ``None``, auto-loaded from
                    the checkpoint's ``configs/dex_rl_exp.yaml``.
                    A supplied dict is treated as a saved snapshot: preset-sourced
                    block fields it omits are filled with the values a snapshot
                    of that era built (``_migrate_snapshot_blocks``), not required
                    the way ``build_policy`` requires them — pass the run's recorded
                    ``dex_rl_exp.yaml`` section, not a hand-written config.
        num_envs:   Parallel envs (1 for deployment).
        device:     Torch device.
        dist_ctx:   Optional ``DistributedContext`` — when world_size > 1, only
                    rank 0 downloads from wandb and broadcasts the local path.
        frozen:     Set ``eval()`` and ``requires_grad_(False)`` on all params.
                    Use for teacher / inference policies.
        strict:     Passed to ``load_state_dict``.  When ``True`` (default),
                    missing keys raise.
        normalization: The checkpoint's run normalization, as
                    :func:`~dex_rl.utils.normalization.parse_normalization_cfg`
                    returns it for the run's recorded ``algo_cfg`` (not the raw
                    ``algo_cfg.normalization`` block); the restored normalizers
                    read ``normalize_obs``, ``obs_clip``, ``normalize_value`` and
                    ``value_clip`` from it (see :func:`restore_normalizers`).
    """
    from dex_rl.utils.checkpoint import resolve_checkpoint
    ckpt_path = resolve_checkpoint(ckpt_path, dist_ctx=dist_ctx)

    if policy_cfg is None:
        from dex_rl.utils.checkpoint import load_run_config
        run_cfg = load_run_config(ckpt_path)
        policy_cfg = run_cfg.get("policy")
        if not policy_cfg:
            raise ValueError(
                f"No policy config in dex_rl_exp.yaml for {ckpt_path}. "
                f"Pass policy_cfg explicitly.")
    elif isinstance(policy_cfg, dict):
        # A caller-supplied snapshot (PolicyPlayer, the algorithms' load_policy, deploy
        # scripts) bypassed load_run_config, so it gets the same idempotent migration —
        # on a copy, so the caller's dict is left alone.
        from dex_rl.utils.checkpoint import _migrate_snapshot_blocks
        policy_cfg = _migrate_snapshot_blocks(copy.deepcopy(policy_cfg))

    policy = build_policy(policy_cfg, num_envs=num_envs, device=device)

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "policy" in state:
        state_dict = state["policy"]
    else:
        state_dict = state                      # a bare policy state dict

    restore_normalizers(policy, state_dict, device, normalization=normalization)

    missing, _ = policy.load_state_dict(state_dict, strict=strict)
    if strict and missing:
        raise RuntimeError(
            f"Missing {len(missing)} keys in checkpoint: {missing[:5]}")

    if frozen:
        policy.eval()
        for p in policy.parameters():
            p.requires_grad_(False)

    return policy


def attach_inference_normalizers(
    policy: ComposedPolicy,
    algo_cfg: dict,
    device: str,
    *,
    critic: Optional[Critic] = None,
    critic_cfg: dict | None = None,
    critic_obs_dim: int = 0,
) -> None:
    """Attach matching normalizer placeholders to an inference-side policy.

    Inference and training graphs need matching normalizer submodules so
    weight sharing also transfers running statistics. Placeholders stay in
    evaluation mode: collection reads them; the learner owns their updates.

    Args:
        policy:           The inference-side policy (from
                          :func:`build_policy`, post-``.eval()``).
        algo_cfg:         Resolved ``exp.algo_cfg`` with its ``normalization``
                          block and ``obs_keys_shapes`` or ``obs_shape`` when
                          observation normalization is enabled.
        device:           Torch device string (e.g. ``"cuda:0"``).
        critic:      Optional asymmetric :class:`Critic` wrapper.
        critic_cfg:  ``exp.critic`` dict — read
                          ``normalize_input`` to decide whether to attach
                          the critic-side normalizer.
        critic_obs_dim:   Flat critic obs dim (from
                          ``exp.env_info.critic_obs_dim``).
    """
    # ``None`` disables clipping; ``RunningNorm`` / ``RunningNormDict`` are
    # None-aware.  Coerce numeric values through ``float`` for type stability.
    def _float_or_none(v):
        return None if v is None else float(v)
    norm = parse_normalization_cfg(algo_cfg)
    obs_clip = _float_or_none(norm["obs_clip"])
    value_clip = _float_or_none(norm["value_clip"])

    if norm["normalize_obs"]:
        obs_shapes = algo_cfg.get("obs_keys_shapes")
        if obs_shapes is None:
            obs_shape = algo_cfg.get("obs_shape")
            if obs_shape:
                obs_shapes = {"obs": tuple(obs_shape)}
        if obs_shapes:
            policy.set_obs_normalizer(RunningNormDict(
                obs_shapes, ignore_keys=norm["ignore_keys_normalize"],
                clip=obs_clip, initial_count=1.0,
            ).to(device))
            policy.obs_normalizer.eval()

    if norm["normalize_value"]:
        policy.set_value_normalizer(
            RunningNorm((1,), clip=value_clip, initial_count=1.0).to(device)
        )
        policy.value_normalizer.eval()

    if (critic is not None
            and critic_cfg
            and critic_cfg.get("normalize_input", False)
            and critic_obs_dim > 0):
        critic.set_obs_normalizer(RunningNorm(
            (critic_obs_dim,), clip=obs_clip, initial_count=1.0,
        ).to(device))
        critic.obs_normalizer.eval()


def build_critic(
    pc_cfg: dict,
    critic_obs_dim: int,
    *,
    num_envs: int,
    device: str,
) -> Optional[BlockGraph]:
    """Build a fresh critic ``BlockGraph`` from a graph config.

    Returns ``None`` when *pc_cfg* is falsy or *critic_obs_dim* <= 0.
    """
    return build_critic_from_config(
        pc_cfg, critic_obs_dim, num_envs, device)


def load_critic(
    ckpt_path: str,
    pc_cfg: dict | None = None,
    *,
    critic_obs_dim: int,
    num_envs: int,
    device: str,
    dist_ctx: Any | None = None,
    frozen: bool = False,
    strict: bool = True,
    obs_clip: float = 5.0,
):
    """Build a critic and restore weights + obs normalizer.

    Mirrors :func:`load_policy`.  If *pc_cfg* is ``None``, it is loaded from
    the checkpoint's saved ``dex_rl_exp.yaml``; a supplied *pc_cfg* is treated
    as a saved snapshot and gets the same block migration (see
    :func:`load_policy`).  The checkpoint state may be
    either a raw ``BlockGraph.state_dict()`` or a full algo checkpoint (in
    which case ``state['priv_critic']`` is used).

    ``ckpt_path`` may be a local path or a ``wandb:`` ref — wandb refs are
    auto-resolved (with multi-GPU broadcast when *dist_ctx* is provided).
    Use ``frozen=True`` for value-distillation teachers / inference critics.
    """
    from dex_rl.utils.checkpoint import resolve_checkpoint
    ckpt_path = resolve_checkpoint(ckpt_path, dist_ctx=dist_ctx)

    if pc_cfg is None:
        from dex_rl.utils.checkpoint import load_run_config
        run_cfg = load_run_config(ckpt_path)
        pc_cfg = run_cfg.get("critic")
        if not pc_cfg:
            legacy = [k for k in ("privileged_critic", "asymmetric_critic") if run_cfg.get(k)]
            hint = (f" The snapshot stores the block as {legacy[0]!r}: it predates the rename "
                    f"to 'critic' — pass pc_cfg explicitly (run_cfg[{legacy[0]!r}])." if legacy else "")
            raise ValueError(
                f"No critic config in dex_rl_exp.yaml for {ckpt_path}.{hint} "
                f"Pass pc_cfg explicitly.")
    elif isinstance(pc_cfg, dict):
        from dex_rl.utils.checkpoint import _migrate_snapshot_blocks
        pc_cfg = _migrate_snapshot_blocks(copy.deepcopy(pc_cfg))

    net = build_critic(pc_cfg, critic_obs_dim,
                            num_envs=num_envs, device=device)
    if net is None:
        raise ValueError(
            f"build_critic returned None for critic_obs_dim={critic_obs_dim} "
            f"— check pc_cfg and critic_obs_dim.")

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "priv_critic" in state:
        state_dict = state["priv_critic"]
    elif isinstance(state, dict) and "policy" in state:
        # Caller passed a policy-only checkpoint by accident.
        raise ValueError(
            f"Checkpoint {ckpt_path} has 'policy' but no 'priv_critic' state.")
    else:
        state_dict = state

    obs_norm_mean_key = f"{OBS_NORMALIZER_MODULE}.mean"
    if obs_norm_mean_key in state_dict:
        net.add_module(
            OBS_NORMALIZER_MODULE,
            RunningNorm(tuple(state_dict[obs_norm_mean_key].shape),
                        clip=obs_clip, initial_count=1.0).to(device))

    missing, _ = net.load_state_dict(state_dict, strict=strict)
    if strict and missing:
        raise RuntimeError(
            f"Missing {len(missing)} keys in critic checkpoint: {missing[:5]}")

    if frozen:
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)

    return net


def restore_normalizers(policy: ComposedPolicy, state_dict: dict, device: str, *,
                         normalization: Mapping[str, Any]) -> None:
    """Allocate normalizer modules on *policy* matching shapes in *state_dict*.

    Training-time PPO/DAgger attach ``_obs_norm_module`` and/or
    ``_value_norm_module`` as registered submodules; their running stats
    ride the state_dict.  Eval-time policy reconstruction must allocate
    matching slots *before* ``load_state_dict``, otherwise the saved
    normalizer keys come back as ``unexpected`` and a strict load fails.

    Keys not present in the state_dict (e.g. ignored at training time) get
    no normalizer — ``RunningNormDict.normalize`` passes them through
    unchanged.

    The clips come from ``normalization`` -- the run's ``algo_cfg`` parsed by
    :func:`~dex_rl.utils.normalization.parse_normalization_cfg`, of which this reads
    ``normalize_obs``, ``obs_clip``, ``normalize_value`` and ``value_clip`` -- because a
    normalizer's clip is configuration, not checkpoint state. Statistics for a
    normalizer the run config disables raise: the checkpoint and the config describe
    different runs, and no clip can be read for it.

    Used by :func:`load_policy` and custom algorithm policy loaders.
    """
    obs_shapes = {}
    for k, v in state_dict.items():
        if k.startswith(f"{OBS_NORMALIZER_MODULE}.norms.") and k.endswith(".mean"):
            obs_key = k.split(".")[2]
            obs_shapes[obs_key] = tuple(v.shape)

    if obs_shapes:
        if not normalization["normalize_obs"]:
            raise ValueError(
                f"The checkpoint carries observation-normalizer statistics for "
                f"{sorted(obs_shapes)}, but its run config has normalization.obs disabled; "
                f"the config does not describe the run that saved this checkpoint.")
        policy.set_obs_normalizer(
            RunningNormDict(obs_shapes, clip=normalization["obs_clip"]).to(device))

    if f"{VALUE_NORMALIZER_MODULE}.mean" in state_dict:
        if not normalization["normalize_value"]:
            raise ValueError(
                "The checkpoint carries value-normalizer statistics, but its run config has "
                "normalization.value disabled; the config does not describe the run that "
                "saved this checkpoint.")
        policy.set_value_normalizer(
            RunningNorm((1,), clip=normalization["value_clip"], initial_count=1.0).to(device))
