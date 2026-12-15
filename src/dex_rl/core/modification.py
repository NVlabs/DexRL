"""Validated learner changes, applied by the training thread between updates."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class Modification:
    """Prepared state owned by one algorithm; hosts coordinate before applying."""

    changes: dict[str, Any]
    checkpoint: dict[str, Any] | None
    restore_training_state: bool


def positive(value: Any, path: str, *, integer: bool = False, maximum: float | None = None,
             infinite: bool = False) -> None:
    """``infinite`` admits ``inf`` where the config does (``max_grad_norm``: no clipping)."""
    finite = math.isfinite(value) if type(value) in (int, float) else False
    if (type(value) not in (int, float) or math.isnan(value) or value <= 0
            or (not finite and not infinite)
            or (integer and type(value) is not int) or (maximum is not None and value > maximum)):
        raise ValueError(f"{path}: expected a positive {'integer' if integer else 'finite number'}"
                         + (f" <= {maximum}" if maximum is not None else ""))


def validate_state(current: Any, incoming: Any, path: str = "checkpoint", *,
                   resizable: frozenset[str] = frozenset()) -> None:
    """Strict state structure validation before invoking a checkpoint loader.

    Live full restores require initialized optimizer state with the same schema;
    startup checkpoints with a different optimizer layout require a restart.
    Tensor contents may differ, but shape/dtype and non-finite values are checked.
    ``resizable`` names tensor paths whose loader tolerates another size of the collector
    axis (per-env buffers; the loader's rule is ``per_env_resize_allowed``).
    """
    if isinstance(current, torch.Tensor):
        if not isinstance(incoming, torch.Tensor) or current.dtype != incoming.dtype or (
                current.shape != incoming.shape and path not in resizable):
            raise ValueError(f"{path}: tensor shape or dtype differs")
        if current.shape != incoming.shape:
            from dex_rl.utils.reward_norm import per_env_resize_allowed

            if not per_env_resize_allowed(tuple(incoming.shape), tuple(current.shape)):
                raise ValueError(
                    f"{path}: the checkpoint holds shape {tuple(incoming.shape)}, this run has shape "
                    f"{tuple(current.shape)}; a collector-sized buffer may differ in its collector "
                    f"axis (the last) alone")
        if not bool(torch.isfinite(incoming).all()):
            raise ValueError(f"{path}: checkpoint contains non-finite values")
    elif isinstance(current, dict):
        if not isinstance(incoming, dict) or current.keys() != incoming.keys():
            raise ValueError(f"{path}: state keys differ; use a compatible checkpoint or restart")
        if "state" in current and "param_groups" in current:
            for old_group, new_group in zip(current["param_groups"], incoming["param_groups"]):
                for field in ("params", "capturable", "fused", "foreach", "differentiable"):
                    if old_group.get(field) != new_group.get(field):
                        raise ValueError(f"{path}.param_groups.{field}: optimizer execution layout differs")
        for key, value in current.items():
            validate_state(value, incoming[key], f"{path}.{key}", resizable=resizable)
    elif isinstance(current, (list, tuple)):
        if type(incoming) is not type(current) or len(current) != len(incoming):
            raise ValueError(f"{path}: state sequence differs")
        for index, value in enumerate(current):
            validate_state(value, incoming[index], f"{path}[{index}]", resizable=resizable)
    elif type(incoming) is not type(current):
        raise ValueError(f"{path}: state type differs")
    elif isinstance(incoming, float) and not math.isfinite(incoming):
        raise ValueError(f"{path}: non-finite value")


def prepare_checkpoint(algorithm, checkpoint: dict[str, Any] | None,
                       full: bool) -> dict[str, Any] | None:
    if checkpoint is None:
        if full:
            raise ValueError("restore_training_state requires an explicit checkpoint")
        return None
    if full:
        current = algorithm.checkpoint_state()
        missing = current.keys() - checkpoint.keys()
        if missing:
            raise ValueError(f"checkpoint: missing training-state fields {sorted(missing)}")
        selected = {key: checkpoint[key] for key in current}
        # The reward normalizer's per-env buffers come from another collector size on a
        # cross-run restore; its loader keeps this run's, as at startup.
        from dex_rl.utils.reward_norm import RewardNormalizer

        per_env = frozenset(f"{owner}.{key}"
                            for owner in ("checkpoint.reward_normalizer",
                                          "checkpoint.exploration.reward_normalizer")
                            for key in RewardNormalizer.PER_ENV_BUFFERS)
        validate_state(current, selected, resizable=per_env)
        for field in ("update_count", "grad_steps"):
            if field in selected and (type(selected[field]) is not int or selected[field] < 0):
                raise ValueError(f"checkpoint.{field}: expected a nonnegative integer")
    else:
        from dex_rl.utils.checkpoint import validate_policy_weights
        from dex_rl.utils.distributed import unwrap_ddp

        policy = checkpoint.get("policy")
        if not isinstance(policy, dict):
            raise ValueError("checkpoint.policy: missing policy weights or observation-normalizer statistics")
        current = unwrap_ddp(algorithm.policy).state_dict()
        selected = {"policy": validate_policy_weights(unwrap_ddp(algorithm.policy), policy)}
        for name, incoming in selected["policy"].items():
            validate_state(current[name], incoming, f"checkpoint.policy.{name}")
    # CPU staging costs memory only during modification; never retain a donor graph.
    return copy.deepcopy(selected)


@torch.no_grad()
def apply_checkpoint(algorithm, change: Modification) -> None:
    if change.checkpoint is None:
        return
    if change.restore_training_state:
        algorithm.restore_checkpoint(change.checkpoint)
        return
    from dex_rl.utils.checkpoint import load_policy_weights, snap_target_policy
    from dex_rl.utils.distributed import unwrap_ddp

    load_policy_weights(unwrap_ddp(algorithm.policy), change.checkpoint["policy"])
    snap_target_policy(algorithm)


def set_config_value(config: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    for part in parts[:-1]:
        config = config[part]
    config[parts[-1]] = value
