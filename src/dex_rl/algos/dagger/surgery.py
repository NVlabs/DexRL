"""Teacher-to-student surgery for behavioral cloning.

Copies normalizer statistics and action-head sigma from a trained teacher
to the student before BC begins, giving the student a head start.

Two callable shapes:

- ``perform_surgery(student, teacher_policy)`` — original, when the
  teacher is already built as a :class:`Policy` (same process owns both
  rollouts and learning, e.g. dex_rl standalone).
- ``perform_surgery(student, teacher_state_dict)`` — accepts a raw
  state_dict so distributed setups (dex_scale's learner, which doesn't
  need a live teacher for rollouts) can skip building the full teacher
  Policy on the learner side. Saves a copy of the teacher in GPU memory.

The state_dict path resolves submodule prefixes via the student's own
``named_modules`` — ``Policy.obs_normalizer`` is a Python property
backed by a registered submodule with a different name
(``_obs_norm_module``), so we can't slice the teacher state_dict by
the property name. Looking the path up on the student keeps surgery
agnostic to whatever the actual registered name is.

A teacher that normalizes one packed input (several channels concatenated under one key) shares
no normalizer key with a per-channel student. ``obs_slices`` (the env's
``teacher_obs_slices``, see :data:`dex_rl.utils.env.TEACHER_OBS_SLICES`) names each student
channel's columns of the pack by env role, or ``None`` for a channel whose values the pack
does not hold; ``teacher_roles`` (``algo_cfg.teacher_roles``) maps that role to the
teacher's own key. Each sliced channel takes its columns' mean and var and the pack's
count; a ``None`` channel keeps its own statistics. Without ``obs_slices``, a teacher that
normalizes its inputs must hold a channel of each normalized student channel's name: one that
does not is refused rather than left at fresh statistics beside channels that took the
teacher's. A teacher without an obs normalizer seeds nothing, and the student keeps its own.
"""
from typing import Dict, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn

from dex_rl.core.policy import VALUE_NORMALIZER_MODULE
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.running_norm import RunningNormDict

#: A student obs channel's ``[teacher role, start, stop]`` columns of a packed teacher input, as
#: the env declares it (``EnvInfo.extras`` carries it as a plain list).
ObsSpan = Sequence[Union[str, int]]


def perform_surgery(
    student: ComposedPolicy,
    teacher: Union[ComposedPolicy, Dict[str, torch.Tensor]],
    *,
    copy_obs_stats: bool = True,
    copy_sigma: bool = True,
    copy_value_stats: bool = False,
    obs_slices: Mapping[str, ObsSpan | None] | None = None,
    teacher_roles: Mapping[str, str] | None = None,
) -> None:
    """Copy normalizer state and sigma from *teacher* to *student*.

    ``teacher`` may be either a built :class:`Policy` (legacy) or a
    raw state_dict (a flat ``Dict[str, Tensor]`` keyed by module-path).
    The state_dict path walks the student's submodule paths to find
    the matching slices — no teacher Policy is constructed.

    Args:
        student:          Student policy (will be modified in-place).
        teacher:          Frozen teacher policy OR teacher state_dict.
        copy_obs_stats:   Copy obs normalizer running mean/var; the student must already have
                          its obs normalizer, or this raises.
        copy_sigma:       Copy ``log_std`` from teacher action head (``algo_cfg.copy_sigma``).
        copy_value_stats: Copy value normalizer running mean/var; the student must already
                          have its value normalizer, or this raises.
        obs_slices:       Each student obs channel's ``[role, start, stop]`` columns of a
                          packed teacher input, or ``None`` when the pack does not hold its
                          values (the env's ``teacher_obs_slices``). When given, the obs stats
                          are copied by these columns, every normalized student channel must
                          be listed, and anything that does not fit raises; otherwise they
                          are matched by key name and a normalized student channel the
                          teacher's obs normalizer lacks raises.
        teacher_roles:    Env role -> the teacher's own obs key (``algo_cfg.teacher_roles``);
                          a role it does not list is its own key. Required with
                          ``obs_slices``.
    """
    if not isinstance(teacher, (nn.Module, dict)):
        raise TypeError(
            f"perform_surgery: teacher must be a Policy (nn.Module) or "
            f"a state_dict (dict[str, Tensor]); got {type(teacher).__name__}."
        )

    if copy_obs_stats and obs_slices is not None:
        if teacher_roles is None:
            raise ValueError("surgery: obs_slices name env roles, so teacher_roles "
                             "(algo_cfg.teacher_roles) must come with them.")
        _copy_obs_slices(student, teacher, obs_slices, teacher_roles)
    elif copy_obs_stats:
        _copy_attr_module(student, teacher, "obs_normalizer", "obs",
                          mapping_hint="declare the env's teacher_obs_slices ([role, start, stop] "
                                       "of a teacher input, or None to keep its own statistics)")
    if copy_sigma:
        _copy_log_std(student, teacher)
    if copy_value_stats:
        _copy_attr_module(student, teacher, "value_normalizer", "value", mapping_hint=None)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _copy_attr_module(
    student: ComposedPolicy,
    teacher: Union[ComposedPolicy, Dict[str, torch.Tensor]],
    attr: str,
    label: str,
    mapping_hint: str | None,
) -> None:
    """Copy ``student.<attr>``'s state_dict from the teacher.

    Looks up the destination submodule by Python attribute, finds its
    registered name in the student's module tree, then either:
    - reads from the teacher's matching submodule (Policy teacher), or
    - slices the teacher state_dict by the destination's registered path.

    Args:
        mapping_hint: How the caller's config maps student channels onto the teacher's, offered
                      by the refusal of a student channel the teacher lacks; ``None`` where no
                      such mapping exists.
    """
    dst = _student_normalizer(student, attr, label)
    src_sd = _teacher_module_state(student, teacher, dst, attr)
    if src_sd is None:
        # A teacher without this normalizer, or with one that ignores every key, has no
        # statistics to give. Nothing is copied, so every channel starts fresh alike and none is
        # on another scale than its neighbours: the partial copy refused below cannot arise.
        print(f"[surgery] The teacher holds no {label} statistics; the student keeps its own")
        return
    _load_channels(src_sd, dst, label, mapping_hint)


def _teacher_module_state(
    student: ComposedPolicy,
    teacher: Union[ComposedPolicy, Dict[str, torch.Tensor]],
    dst: nn.Module,
    attr: str,
) -> Dict[str, torch.Tensor] | None:
    """The teacher's state for the student's ``dst`` (its ``student.<attr>``), or ``None``
    when the teacher has no such module or it holds no channels (a state dict without its keys,
    or a normalizer whose every key is ignored)."""
    if isinstance(teacher, nn.Module):
        # Legacy path: teacher is a built Policy. Pull state_dict via
        # the same Python attribute — properties handle their own indirection.
        src = getattr(teacher, attr, None)
        return None if src is None else (src.state_dict() or None)
    else:
        # State_dict path: locate dst's registered prefix on the student
        # and slice the teacher state_dict there. The student's
        # registered name (``_obs_norm_module``, ``_value_norm_module``,
        # ...) matches the teacher's because both are built from the
        # same Policy class.
        prefix = _registered_path(student, dst)
        if prefix is None:
            return None
        return _slice_sd(teacher, prefix) or None


def _copy_obs_slices(
    student: ComposedPolicy,
    teacher: Union[ComposedPolicy, Dict[str, torch.Tensor]],
    obs_slices: Mapping[str, ObsSpan | None],
    teacher_roles: Mapping[str, str],
) -> None:
    """Seed each normalized student channel from its columns of a packed teacher input: the
    columns' ``mean`` and ``var`` and the pack's ``count``; a channel listed as ``None`` keeps
    its own. Every normalized channel must be listed and every listed channel normalized; a
    teacher with no statistics for the pack, a span outside it or of another width than the
    channel raises, before any channel is written."""
    dst = _student_normalizer(student, "obs_normalizer", "obs")
    channels = set(dst.norms) if isinstance(dst, RunningNormDict) else set()
    unsliced = sorted(channels - set(obs_slices))
    if unsliced:
        raise ValueError(f"surgery: the student normalizes {unsliced}, which the env's "
                         f"teacher_obs_slices {sorted(obs_slices)} do not cover.")
    unnormalized = sorted(set(obs_slices) - channels)
    if unnormalized:
        raise ValueError(f"surgery: teacher_obs_slices name {unnormalized}, which the student "
                         f"does not normalize (it normalizes {sorted(channels)}).")
    src_sd = _teacher_module_state(student, teacher, dst, "obs_normalizer")
    if not src_sd:
        raise ValueError("surgery: the env declares teacher_obs_slices, but the teacher has no "
                         "obs normalizer to copy them from.")
    # The teacher may be a bare state dict, whose RunningNormDict states each key's statistics
    # as ``norms.<key>.<stat>``: a pack is the whole text between that prefix and ``.mean``.
    packs = sorted(k[len("norms."):-len(".mean")] for k in src_sd
                   if k.startswith("norms.") and k.endswith(".mean"))
    sliced = {c: span for c, span in obs_slices.items() if span is not None}
    columns = {}
    for channel, (role, start, stop) in sliced.items():
        pack = teacher_roles.get(role, role)
        if pack not in packs:
            raise ValueError(f"surgery: {channel!r} reads env role {role!r}, the teacher's "
                             f"{pack!r}, which it does not normalize (it normalizes {packs}).")
        mean = src_sd[f"norms.{pack}.mean"]
        own = tuple(dst.norms[channel].mean.shape)
        if mean.dim() != 1 or stop > mean.shape[0]:
            raise ValueError(f"surgery: {channel!r} spans {[start, stop]} of the teacher's "
                             f"{pack!r} statistics {tuple(mean.shape)}.")
        if own != (stop - start,):
            raise ValueError(f"surgery: {channel!r} spans {[start, stop]}, "
                             f"{(stop - start,)} columns, but its normalizer holds {own}.")
        columns[channel] = (pack, start, stop)
    dst_sd = dst.state_dict()
    for channel, (pack, start, stop) in columns.items():
        for stat in ("mean", "var"):
            dst_sd[f"norms.{channel}.{stat}"] = src_sd[f"norms.{pack}.{stat}"][start:stop]
        dst_sd[f"norms.{channel}.count"] = src_sd[f"norms.{pack}.count"]
    # Through load_state_dict, so each normalizer rebases its cross-rank merge snapshot.
    dst.load_state_dict(dst_sd)
    counts = {c: float(dst.norms[c].count.reshape(-1)[0]) for c in sorted(sliced)}
    print(f"[surgery] Copied obs normalizer stats from the teacher's packed input by column "
          f"for {len(sliced)} channels (counts {counts}); own statistics: "
          f"{sorted(set(obs_slices) - set(sliced))}")


def has_value_normalizer(teacher: Union[ComposedPolicy, Dict[str, torch.Tensor]]) -> bool:
    """Whether the teacher, a built policy or its (checkpoint) state dict, carries a pooled
    value normalizer."""
    if isinstance(teacher, nn.Module):
        return teacher.value_normalizer is not None
    return any(k.startswith(f"{VALUE_NORMALIZER_MODULE}.") for k in _policy_state(teacher))


def _student_normalizer(student: ComposedPolicy, attr: str, label: str) -> nn.Module:
    """The student's ``<attr>`` a requested copy lands in; a student without one would make
    the copy a silent no-op, so it raises."""
    dst = getattr(student, attr, None)
    if dst is None:
        raise ValueError(f"surgery: a {label} stat copy was requested, but the student has no "
                         f"{label} normalizer (yet) to copy into.")
    return dst


def _policy_state(teacher: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """The policy state dict itself: a full checkpoint (``{"policy": sd, "optimizer": ...}``)
    holds it under ``"policy"``."""
    if "policy" in teacher and isinstance(teacher["policy"], dict):
        return teacher["policy"]
    return teacher


def _registered_path(root: nn.Module, target: nn.Module) -> Optional[str]:
    """Return *target*'s registered path under *root*, or None if not found.

    Walks ``root.named_modules()`` and returns the first matching path —
    Policy registers each submodule exactly once, so this is unambiguous.
    """
    for name, module in root.named_modules():
        if module is target and name:
            return name
    return None


def _slice_sd(
    teacher: Dict[str, torch.Tensor],
    prefix: str,
) -> Dict[str, torch.Tensor]:
    """Return ``{k[len(prefix)+1:]: v}`` for keys starting with prefix.

    Tolerates a full checkpoint (``{"policy": sd, "optimizer": ...}``)
    by descending into the ``"policy"`` slice when present.
    """
    flat = _policy_state(teacher)
    marker = prefix + "."
    return {k[len(marker):]: v
            for k, v in flat.items()
            if k.startswith(marker)}


def _load_channels(
    src_sd: Dict[str, torch.Tensor],
    dst: nn.Module,
    label: str,
    mapping_hint: str | None,
) -> None:
    """Load the teacher's ``src_sd`` into ``dst`` channel by channel, a channel being one
    normalizer module's statistics (``mean``, ``var``, ``count``).

    Every student channel must be one the teacher holds: a channel left at fresh statistics
    beside channels that took the teacher's sees inputs on another scale than it was trained
    for, so a missing one is refused, naming the teacher's channels and offering
    ``mapping_hint`` (see ``_copy_attr_module``) beside disabling surgery. A teacher
    channel the student lacks is ignored (e.g. a state teacher's channel a vision student does
    not read). Each channel is copied whole. If any of its statistics is missing or of another
    shape, the copy is refused: the count alone would anchor the student's fresh moments against
    adaptation. Everything is checked before ``load_state_dict``, which writes the keys that fit
    before it raises on the others.
    """
    dst_sd = dst.state_dict()
    channels: dict[str, list[str]] = {}
    for key in dst_sd:
        channels.setdefault(key.rpartition(".")[0], []).append(key)
    held = {c: keys for c, keys in channels.items() if any(k in src_sd for k in keys)}
    unheld = sorted(c.removeprefix("norms.") for c in channels if c not in held)
    if unheld:
        teacher_channels = sorted({k.rpartition(".")[0].removeprefix("norms.") for k in src_sd})
        raise ValueError(
            f"surgery: the student's {label} normalizer channels {unheld} have no teacher "
            f"channel of their name (the teacher normalizes {teacher_channels}); "
            + ("" if mapping_hint is None else f"{mapping_hint}, or ")
            + "set algo_cfg.perform_surgery: false to start the student from its own statistics.")
    for channel, keys in held.items():
        misfit = {k: (tuple(src_sd[k].shape) if k in src_sd else None, tuple(dst_sd[k].shape))
                  for k in keys if k not in src_sd or src_sd[k].shape != dst_sd[k].shape}
        if misfit:
            raise ValueError(
                f"surgery: the teacher's {label} normalizer channel {channel!r} does not fit the "
                f"student's (teacher and student shape per key: {misfit}); a channel is copied "
                f"whole or not at all. Set algo_cfg.perform_surgery: false to start the student "
                f"from its own statistics.")
    # Through load_state_dict, so each normalizer rebases its cross-rank merge snapshot.
    dst.load_state_dict({**dst_sd, **{k: src_sd[k] for keys in held.values() for k in keys}})
    print(f"[surgery] Copied {len(held)} {label} normalizer channels from teacher to student")


def _copy_log_std(
    student: ComposedPolicy,
    teacher: Union[ComposedPolicy, Dict[str, torch.Tensor]],
) -> None:
    dst_head = getattr(student, "action_head", None)
    if dst_head is None or not hasattr(dst_head, "log_std"):
        return

    if isinstance(teacher, nn.Module):
        src_head = getattr(teacher, "action_head", None)
        if src_head is None or not hasattr(src_head, "log_std"):
            return
        sigma_state = {key: value for key, value in src_head.state_dict().items()
                       if key in ("log_std", "_free_log_std_space", "_free_log_std_bounds")}
    else:
        # Resolve the student's registered path for action_head and look
        # up "<path>.log_std" in the teacher state_dict.
        path = _registered_path(student, dst_head)
        if path is None:
            return
        flat = _policy_state(teacher)
        if f"{path}.log_std" not in flat:
            return
        sigma_state = {"log_std": flat[f"{path}.log_std"]}
        for suffix in ("_free_log_std_space", "_free_log_std_bounds"):
            if f"{path}.{suffix}" in flat:
                sigma_state[suffix] = flat[f"{path}.{suffix}"]

    dst_log_std = dst_head.log_std.data
    src_log_std = sigma_state["log_std"].to(dst_log_std.device)
    if src_log_std.shape == dst_log_std.shape:
        dst_head.load_state_dict(sigma_state, strict=False)
        print("[surgery] Copied log_std from teacher to student action head")
        return

    if src_log_std.ndim != 1 or dst_log_std.ndim != 1:
        raise ValueError(
            "Chunk-aware log_std surgery requires one-dimensional tensors, got "
            f"teacher {tuple(src_log_std.shape)} and student "
            f"{tuple(dst_log_std.shape)}."
        )
    action_dim = dst_head.action_dim
    if src_log_std.shape[0] % action_dim != 0:
        raise ValueError(
            "Teacher log_std length must be divisible by the student's per-step "
            f"action dimension, got teacher {tuple(src_log_std.shape)} and student "
            f"{tuple(dst_log_std.shape)} (per-step action dimension {action_dim})."
        )
    teacher_chunk_size = src_log_std.shape[0] // action_dim
    student_chunk_size = dst_head.action_chunk_size
    if student_chunk_size % teacher_chunk_size != 0:
        raise ValueError(
            "Student action chunk size must be divisible by the teacher chunk "
            f"size during sigma surgery, got {student_chunk_size} and "
            f"{teacher_chunk_size}."
        )
    if dst_log_std.shape[0] != student_chunk_size * action_dim:
        raise ValueError(
            "Student log_std shape does not match its action head dimensions: "
            f"{tuple(dst_log_std.shape)} versus chunk={student_chunk_size}, "
            f"action_dim={action_dim}."
        )
    sigma_state["log_std"] = src_log_std.repeat(student_chunk_size // teacher_chunk_size)
    dst_head.load_state_dict(sigma_state, strict=False)
    print(
        "[surgery] Copied teacher log_std across aligned student action chunks "
        f"({teacher_chunk_size}->{student_chunk_size})"
    )

