"""DAgger public surface.

Importing this module fires the unified registration in
:mod:`dex_rl.algos.registry` — class + assemblers — so

- ``setup_algorithm("dagger", ...)`` calls :meth:`DAgger.setup`,
- ``assemble_algorithm("dagger", ...)`` calls :func:`assemble_dagger_algorithm`,
- ``assemble_rollout_policy("dagger", ...)`` calls :func:`assemble_dagger_rollout_policy`,
- :class:`PolicyPlayer` calls :meth:`DAgger.load_policy`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from dex_rl.algos.dagger.algo import DAgger
from dex_rl.algos.dagger.assembly import (
    assemble_dagger_algorithm,
    assemble_dagger_rollout_policy,
)
from dex_rl.algos.dagger.rollout_policy import resolve_teacher_roles
from dex_rl.algos.registry import register_algorithm

register_algorithm(
    "dagger",
    cls=DAgger,
    assemble_algorithm=assemble_dagger_algorithm,
    assemble_rollout_policy=assemble_dagger_rollout_policy,
    # DAgger uses the vanilla TrainingRunConfig (default — no extra
    # fields beyond the parent's), so config_class is left unset.
    #
    # Top-level task_args that select DAgger variants (frozen teacher
    # checkpoint, vision vs state distillation YAML). Hosts union these
    # across algos to know what to lift out of config_overrides.
    variant_keys=frozenset({"teacher_ckpt", "distill_modality"}),
    config_family="dagger",
    requires_teacher=True,
)

if TYPE_CHECKING:
    import gymnasium

    from dex_rl.config import TrainingRunConfig


def build_teacher_cfg(
    exp: "TrainingRunConfig",
    obs_groups: Optional[Dict[str, List[str]]] = None,
    obs_space: Optional["gymnasium.spaces.Space"] = None,
    *,
    obs_space_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
) -> tuple[Dict[str, Any], Optional[List[str]]]:
    """Build a dex-rl policy cfg for a DAgger teacher.

    The teacher's architecture is loaded from the saved
    ``dex_rl_exp.yaml`` sibling of ``exp.teacher_ckpt`` — this is the
    only reliable source because the student's policy (vision encoder
    + LSTM) usually differs from the teacher's (plain LSTM, state-only).

    Obs keys come from ``obs_groups["teacher"]`` when that's declared
    (dextrah-style envs expose a privileged-state stream there); they
    fall back to the student's obs keys when no teacher group is
    declared (state-based DAgger where teacher and student share obs).

    Sources for ``obs_space`` info (used to compute the teacher's input
    dim from per-key shapes):

    1. ``obs_space_shapes`` kwarg — dict ``{key: shape_tuple}``.
       Cross-process callers (e.g. dex_scale's learner side) pass this
       since they have no live env. Preferred when available.
    2. ``obs_space`` arg — a gym ``Dict`` space. Used by callers that
       have the env on hand.
    3. ``exp.env_info.obs_space_shapes`` — falls back to this when
       neither of the above is given, so callers that have already
       called :meth:`set_env_info` + :meth:`resolve_env_info` don't
       need to pass anything beyond ``exp``.

    Returns ``(teacher_cfg, teacher_obs_keys)``.  ``teacher_cfg`` is a
    fully-resolved policy cfg (with ``obs_specs`` updated to match teacher
    obs keys) suitable for :func:`build_policy`.
    """
    # Default obs_groups from exp.env_info if not given.
    if obs_groups is None and exp.env_info is not None:
        obs_groups = exp.env_info.obs_groups

    # Resolve per-key shapes from the various sources, preferring the
    # explicit dict over the gym space.
    if obs_space_shapes is None:
        if obs_space is not None and hasattr(obs_space, "spaces"):
            obs_space_shapes = {
                k: tuple(sp.shape) for k, sp in obs_space.spaces.items()
            }
        elif exp.env_info is not None and exp.env_info.obs_space_shapes:
            obs_space_shapes = exp.env_info.obs_space_shapes

    # Derive student obs keys from obs_specs (new format) or obs_keys (legacy).
    raw_obs_specs = exp.policy.get("obs_specs", {})
    student_obs_keys = (list(raw_obs_specs.keys()) if raw_obs_specs
                        else list(exp.policy.get("obs_keys") or ["obs"]))
    teacher_obs_keys = obs_groups.get("teacher") if obs_groups else None
    keys = list(teacher_obs_keys) if teacher_obs_keys else student_obs_keys

    # Start from the teacher's saved cfg (next to the checkpoint).
    # That YAML has the teacher's exact architecture — which may differ
    # from the student's (vision DAgger: teacher=LSTM, student=vision+LSTM).
    from dex_rl.utils.checkpoint import load_run_config
    teacher_run_cfg = load_run_config(exp.teacher_ckpt) if exp.teacher_ckpt else {}
    teacher_policy = teacher_run_cfg.get("policy")
    if teacher_policy is not None and "backbone" in teacher_policy and "graph" not in teacher_policy:
        raise ValueError(
            f"Teacher checkpoint at {exp.teacher_ckpt!r} was trained with the legacy "
            "backbone/head format, which is no longer supported. "
            "Retrain the teacher with the blockgraph-policy branch, or migrate the "
            "saved checkpoint config using:\n"
            "  python scripts/_migration/legacy_backbone_to_graph.py <ckpt_dir>"
        )
    if teacher_policy is None:
        # Fallback: reuse the student's policy.  Correct only when
        # teacher and student share architecture (state-based DAgger
        # or DAgger from a same-shape teacher run).
        print(f"[teacher] No 'policy' block in saved cfg for "
              f"{exp.teacher_ckpt!r} — reusing student's policy shape.  "
              f"This is only correct when teacher and student share "
              f"architecture.")
        teacher_policy = exp.policy

    teacher_cfg = dict(teacher_policy)

    # Update obs_specs to reflect the actual teacher obs keys and shapes.
    # The saved config's graph already has correct input_dims — no patching needed.
    if teacher_obs_keys and obs_space_shapes:
        missing = [k for k in teacher_obs_keys if k not in obs_space_shapes]
        if missing:
            # A declared teacher key the env does not expose used to be
            # dropped silently here, leaving the teacher graph with an
            # unbound input that only failed (or, worse, mis-fed) deep in
            # the first act(). Fail at build time instead.
            raise KeyError(
                f"obs_groups['teacher'] names {missing!r} but the env exposes "
                f"only {sorted(obs_space_shapes)!r}; fix the yaml's teacher "
                f"group or the env's teacher role(s).")
        saved_specs = teacher_cfg.get("obs_specs") or {}
        # algo_cfg.teacher_roles: env role -> the saved spec name the teacher's graph binds
        # (a program-path env exposes the packed teacher obs as "teacher"; the teacher was
        # trained on "policy" [+ "goal"]); every role must land on a saved spec
        roles = resolve_teacher_roles(exp.algo_cfg.get("teacher_roles") or {}, teacher_obs_keys, list(saved_specs))
        for env_k, spec_k in roles.items():
            saved_shape = (saved_specs.get(spec_k) or {}).get("shape")
            env_shape = list(obs_space_shapes[env_k])
            # obs_space_shapes may carry a leading num_envs dim (gym Dict
            # spaces built from batched envs); compare the trailing dims.
            if saved_shape and env_shape[-len(list(saved_shape)):] != list(saved_shape):
                raise ValueError(
                    f"teacher role {env_k!r} has shape {list(obs_space_shapes[env_k])} "
                    f"but the teacher's saved spec {spec_k!r} expects {list(saved_shape)}; "
                    f"the env's teacher pack does not match this checkpoint.")
        # the SAVED spec names stay (the graph binds inputs by them) with the env roles' shapes;
        # DAggerRolloutPolicy feeds the teacher under the same names at act()
        teacher_cfg["obs_specs"] = {
            roles[k]: {"shape": list(obs_space_shapes[k]), "dtype": "float32"}
            for k in teacher_obs_keys}
    elif keys != student_obs_keys:
        # Keys differ but no shapes available — warn and carry on.
        print("[teacher] obs keys differ from student but no obs_space_shapes "
              "provided; teacher obs_specs may be incorrect.")

    return teacher_cfg, teacher_obs_keys


__all__ = [
    "DAgger",
    "build_teacher_cfg",
    "resolve_teacher_roles",
    "assemble_dagger_algorithm",
    "assemble_dagger_rollout_policy",
]
