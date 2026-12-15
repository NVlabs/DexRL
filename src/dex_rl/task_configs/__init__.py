"""Owned import namespace for bundled dex-rl task configuration packages."""

from __future__ import annotations

import importlib
import os
import pkgutil

from dex_rl.config_data import config_root

# Only this package searches the bundled config tree; a foreign top-level
# ``configs`` stays untouched.
__path__.append(str(config_root()))


# Filename → gym-spec kwarg key.  Each ``configs/<task>/`` directory may
# carry either or both; whichever YAMLs exist get attached, so one task
# package can serve both PPO and DAgger flows.
_YAML_TO_ENTRY_POINT = {
    "dex_rl_ppo_cfg.yaml": "dex_rl_entry_point_cfg",
    "dex_rl_dagger_cfg.yaml": "dex_rl_dagger_entry_point_cfg",
    "dex_rl_dagger_state_cfg.yaml": "dex_rl_dagger_state_entry_point_cfg",
    "dex_rl_sac_cfg.yaml": "dex_rl_sac_entry_point_cfg",
    "dex_rl_td3_cfg.yaml": "dex_rl_td3_entry_point_cfg",
}


def _attach_task_package(package_name: str) -> None:
    """Patch every ID in ``<package>.TASK_IDS`` with this dir's YAML(s).

    Idempotent.  Missing Isaac Lab / missing task IDs silently skip.
    """
    pkg = importlib.import_module(package_name)
    task_ids = getattr(pkg, "TASK_IDS", ())
    if not task_ids:
        return

    pkg_dir = os.path.dirname(os.path.abspath(pkg.__file__))
    entry_points = {
        key: f"{package_name}:{yaml_name}"
        for yaml_name, key in _YAML_TO_ENTRY_POINT.items()
        if os.path.isfile(os.path.join(pkg_dir, yaml_name))
    }
    if not entry_points:
        return

    import gymnasium as gym

    for task_id in task_ids:
        try:
            spec = gym.spec(task_id)
        except (gym.error.NameNotFound, gym.error.DeprecatedEnv, KeyError):
            # DeprecatedEnv, not NameNotFound, is what gymnasium raises when the
            # base name is registered but the requested version is not — the
            # shape a task ID takes after Isaac Lab drops its ``-v0`` suffix.
            # It is a sibling of NameNotFound rather than a subclass, so
            # omitting it here lets one stale ID abort the whole walk and strip
            # every *other* task of its config.
            continue
        spec.kwargs = {**(spec.kwargs or {}), **entry_points}


def register_task_configs() -> None:
    """Attach bundled YAML entries to currently registered Isaac Lab tasks.

    Call after task imports. Repeated calls also cover tasks registered since
    the previous call; importing this package does not import simulator tasks.
    """
    try:
        importlib.import_module("isaaclab_tasks")
    except ImportError:
        return
    for mod in pkgutil.iter_modules(__path__):
        if not mod.ispkg:
            continue
        try:
            _attach_task_package(f"{__name__}.{mod.name}")
        except ImportError:
            # Sub-package import failed for a reason that isn't covered
            # by the per-id NameNotFound skip — don't take down unrelated
            # task registrations.
            continue
