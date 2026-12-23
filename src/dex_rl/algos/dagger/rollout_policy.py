"""DAgger rollout policy — runs student and teacher together.

Wraps a student RolloutPolicy and a frozen teacher policy.  During
``act()``, both policies run on the current observations.  The teacher's
distribution parameters (mu, sigma) are added to the RolloutRecord extras
so the collector writes them to the buffer automatically.

The collector stays completely generic — all DAgger-specific logic lives here.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from dex_rl.models.policies.composed import ComposedPolicy

if TYPE_CHECKING:
    from dex_rl.models.critics.critic import Critic

import torch
from torch import Tensor

from dex_rl.core.rollout_policy import ObsTransform, RolloutPolicy
from dex_rl.core.types import RolloutRecord

ROLLOUT_ACTION_MODES = (
    "student_sample", "student_mean", "teacher_mean", "mixed_mean",
)
DEFAULT_ROLLOUT_ACTION_MODE = "student_sample"


def _validate_rollout_action_mode(mode: str) -> None:
    if mode not in ROLLOUT_ACTION_MODES:
        raise ValueError(
            f"rollout_action_mode must be one of {ROLLOUT_ACTION_MODES}, "
            f"got {mode!r}")


def resolve_teacher_roles(declared: Dict[str, str], teacher_obs_keys: List[str],
                          spec_names: List[str]) -> Dict[str, str]:
    """The env teacher role -> teacher spec name map for every role of the teacher group:
    ``declared`` (``algo_cfg.teacher_roles``) for the roles it lists, the role's own name
    otherwise. Refused by name when the map names a role outside the group, when a role lands
    on no spec the teacher reads, or when two roles land on the same spec."""
    unknown = [k for k in declared if k not in teacher_obs_keys]
    if unknown:
        raise ValueError(
            f"algo_cfg.teacher_roles names {unknown!r}, which are not in obs_groups['teacher'] "
            f"{list(teacher_obs_keys)!r}")
    roles = {k: str(declared.get(k, k)) for k in teacher_obs_keys}
    unbound = {k: s for k, s in roles.items() if s not in spec_names}
    if unbound:
        specs = (f"its specs: {list(spec_names)!r}" if spec_names
                 else "the saved teacher cfg carries no obs_specs")
        raise ValueError(
            f"teacher role(s) {unbound!r} bind to no obs spec of the teacher ({specs}); map each "
            f"env role to a teacher spec name in algo_cfg.teacher_roles")
    seen: Dict[str, str] = {}
    for k, s in roles.items():
        if s in seen:
            raise ValueError(f"teacher roles {seen[s]!r} and {k!r} both bind to the teacher spec {s!r}")
        seen[s] = k
    return roles


def rollout_action_mode_from_cfg(algo_cfg: dict[str, Any]) -> str:
    """The run's rollout action mode: ``algo_cfg.rollout_action_mode`` or the
    default.

    The single read site for the key. Validated here rather than only in
    :class:`DAggerRolloutPolicy`, because a distributed learner never builds
    that object and would otherwise treat a misspelled mode as a mean mode.
    """
    mode = algo_cfg.get("rollout_action_mode", DEFAULT_ROLLOUT_ACTION_MODE)
    _validate_rollout_action_mode(mode)
    return mode


class DAggerRolloutPolicy(RolloutPolicy):
    """Rollout policy that runs both student and teacher.

    Args:
        policy:           Student policy (trained).
        teacher_policy:   Frozen teacher policy.
        teacher_obs_keys: Env obs keys the teacher consumes.  Concatenated
                          into a flat ``"obs"`` tensor.  If *None*, the
                          teacher sees the same obs as the student.
        critic:      Optional critic (for BC+RL mode).
        obs_transform:    Optional :class:`~dex_rl.core.rollout_policy.ObsTransform`
                          applied to the shared obs dict before either policy
                          runs, so the student and the teacher both see the
                          augmented images (the base class owns it).
        rollout_action_mode: Which action drives the env.  The default
                          ``student_sample`` executes the student's sampled
                          action.  ``student_mean`` / ``teacher_mean`` execute
                          that policy's distribution mean; ``mixed_mean``
                          picks the teacher or student mean per env per step
                          with p=0.5 (BC warm-start on a mixed state
                          distribution).  Mean modes leave the stored
                          ``log_prob`` describing the student's *sampled*
                          action, so they are valid only for pure BC —
                          enforced by :class:`~dex_rl.algos.dagger.algo.DAgger`
                          via ``actor_coef == 0``.
    """

    def __init__(
        self,
        policy: ComposedPolicy,
        teacher_policy: ComposedPolicy,
        teacher_obs_keys: Optional[List[str]] = None,
        teacher_roles: Optional[Dict[str, str]] = None,
        critic: Optional[Critic] = None,
        obs_transform: Optional[ObsTransform] = None,
        rollout_action_mode: str = DEFAULT_ROLLOUT_ACTION_MODE,
        discount: float | None = None,
        vision_obs_keys: list[str] | None = None,
        aux_target_shapes: dict[str, tuple[int, ...]] | None = None,
    ) -> None:
        super().__init__(
            policy=policy, critic=critic, discount=discount, aux_target_shapes=aux_target_shapes, obs_transform=obs_transform
        )
        self._teacher = RolloutPolicy(policy=teacher_policy)
        self._teacher_obs_keys = teacher_obs_keys
        # env teacher role -> the spec name the teacher's graph binds it to (``algo_cfg.teacher_roles``
        # for the roles whose env name differs, the role's own name otherwise), checked against the
        # teacher's obs keys here, once; None when the teacher sees the student's obs
        self._teacher_roles: Optional[Dict[str, str]] = None
        if teacher_obs_keys is not None:
            self._teacher_roles = resolve_teacher_roles(
                teacher_roles or {}, list(teacher_obs_keys), list(self._teacher.policy.obs_keys))
        elif teacher_roles:
            raise ValueError("teacher_roles needs teacher_obs_keys (the teacher group they rename)")
        self._obs_transform = obs_transform
        vision_keys = vision_obs_keys
        if vision_keys is None:
            vision_keys = getattr(obs_transform, "vision_keys", None)
        teacher_keys = (
            teacher_obs_keys if teacher_obs_keys is not None else teacher_policy.obs_specs
        )
        if vision_keys is None:
            self._teacher_uses_vision = obs_transform is not None
        else:
            self._teacher_uses_vision = bool(set(teacher_keys) & set(vision_keys))
        self._last_masks: Optional[Dict[str, Tensor]] = None
        _validate_rollout_action_mode(rollout_action_mode)
        if rollout_action_mode != "student_sample":
            # act() reads the means from the rollout extras, which only carry
            # dist params wired to a bus key literally named "loc" — validate
            # the wiring (predict_bus_specs), not just the head family.
            for who, pol in (("student", policy), ("teacher", teacher_policy)):
                if "loc" not in pol.predict_bus_specs:
                    raise ValueError(
                        f"rollout_action_mode={rollout_action_mode!r} reads "
                        f"the 'loc' bus output, but the {who} policy's "
                        f"predict outputs are "
                        f"{sorted(pol.predict_bus_specs)} — wire "
                        f"predict_outputs: {{loc: loc, ...}} on its action "
                        f"head.")
                squash = pol.action_head.cfg.squash
                if squash != "none":
                    raise ValueError(
                        f"rollout_action_mode={rollout_action_mode!r} "
                        f"executes the raw pre-squash 'loc', but the {who} "
                        f"action head squashes actions "
                        f"(squash={squash!r}) — the bounded deterministic "
                        f"action is its 'mode' output. Squashed heads are "
                        f"not supported by the mean modes.")
        self._rollout_action_mode = rollout_action_mode
        self._student_chunk_size = self.action_chunk_size
        self._teacher_chunk_size = self._teacher.action_chunk_size
        if self._student_chunk_size % self._teacher_chunk_size != 0:
            raise ValueError(
                "DAgger requires the student action chunk size to be divisible "
                "by the teacher action chunk size, got "
                f"{self._student_chunk_size} and {self._teacher_chunk_size}."
            )
        student_head = self.policy.action_head
        teacher_head = teacher_policy.action_head
        if student_head.action_dim != teacher_head.action_dim:
            raise ValueError(
                "DAgger teacher and student action dimensions must match, got "
                f"{student_head.action_dim} and {teacher_head.action_dim}."
            )
        student_params = tuple(spec.name for spec in student_head.dist_param_specs)
        teacher_params = tuple(spec.name for spec in teacher_head.dist_param_specs)
        if student_params != teacher_params:
            raise ValueError(
                "DAgger teacher and student must expose the same distribution "
                f"parameters, got student={student_params}, teacher={teacher_params}."
            )
        self._teacher_param_names = teacher_params
        self._teacher_input_keys = tuple(
            teacher_obs_keys if teacher_obs_keys is not None else teacher_policy.obs_specs
        )
        self._composed_teacher_params: Dict[str, Tensor] = {}

    def networks(self) -> Dict[str, "torch.nn.Module"]:
        """Add the frozen teacher to the network enumeration.

        The teacher lives only on the rollout side (loaded from
        ``exp.teacher_ckpt`` at assembly time) and is not synced via
        IPC — it doesn't show up in :meth:`networks_for_sharing`, but
        it does consume memory and should be visible to consumers
        iterating the rollout's networks. The obs transform is not a network
        (it holds augmentation buffers, no parameters) and is not listed.
        """
        nets = super().networks()
        nets["teacher"] = self._teacher.policy
        return nets

    def observe_step(self, info: Optional[Dict[str, Any]]) -> None:
        """Hand the info to the teacher too: its blocks may ask the env to state what they
        hold, as the student's may."""
        super().observe_step(info)
        self._teacher.observe_step(info)

    def is_observed_aux_key(self, name: str) -> bool:
        return super().is_observed_aux_key(name) or self._teacher.is_observed_aux_key(name)

    def extra_records(self, obs: Dict[str, Tensor], extras: Dict[str, Tensor]):
        """Run the teacher and stash its distribution params under teacher_*.

        Teacher buffer slots are the student's ``dist_param_specs`` names
        prefixed with ``"teacher_"`` — the BC loss reads them back via
        the student head's ``distribution_from_params`` for analytical
        KL distillation, or via direct param access for the legacy
        weighted-mu/sigma loss types.
        """
        teacher_record = self._teacher_record(obs)
        if self._teacher_chunk_size == self._student_chunk_size:
            return {
                f"teacher_{name}": teacher_record.extras[name]
                for name in self._teacher_param_names
            }

        if not self._composed_teacher_params:
            self._composed_teacher_params = self._allocate_composed_teacher_params(teacher_record)
        params = self._composed_teacher_params
        # Cross-chunk covariances stay zero; each native teacher call provides
        # an independent block in the student's decision distribution.
        for action_offset in range(
            0,
            self._student_chunk_size,
            self._teacher_chunk_size,
        ):
            self._copy_teacher_params(params, teacher_record, action_offset)
        return {f"teacher_{name}": value for name, value in params.items()}

    def needs_observation_after_step(self, completed_steps: int) -> bool:
        """Student features are refreshed only at student decision boundaries."""
        return completed_steps == self._student_chunk_size

    def observation_keys_after_step(self, completed_steps: int) -> tuple[str, ...]:
        """Refresh a shorter teacher's own inputs at its native boundary."""
        if (
            completed_steps < self._student_chunk_size
            and completed_steps % self._teacher_chunk_size == 0
        ):
            return self._teacher_input_keys
        return ()

    def needs_camera_after_step(self, completed_steps: int) -> bool:
        return self._teacher_uses_vision and bool(self.observation_keys_after_step(completed_steps))

    def after_chunk_step(
        self,
        completed_steps: int,
        obs: Dict[str, Tensor],
        critic_obs: Optional[Tensor],
        info: Dict[str, Any],
        done: Tensor,
        valid: Tensor,
        record: RolloutRecord,
    ) -> None:
        """Query a shorter teacher at reached teacher-chunk boundaries."""
        del critic_obs
        if completed_steps >= self._student_chunk_size:
            return
        if completed_steps % self._teacher_chunk_size != 0:
            return
        next_valid = valid & ~done
        if self._teacher_uses_vision:
            self.observe_step(info)
            teacher_obs = self.transform_obs(obs)
        else:
            teacher_obs = obs
        teacher_record = self._teacher_record(teacher_obs)
        params = {
            name: record.extras[f"teacher_{name}"]
            for name in self._teacher_param_names
        }
        self._copy_teacher_params(
            params,
            teacher_record,
            completed_steps,
            valid=next_valid,
        )
        if self._rollout_action_mode in ("teacher_mean", "mixed_mean"):
            stop = completed_steps + self._teacher_chunk_size
            target = record.action[:, completed_steps:stop]
            choose_teacher = next_valid
            if self._rollout_action_mode == "mixed_mean":
                choose_teacher = choose_teacher & self._use_teacher
            teacher_mean = teacher_record.extras["loc"]
            if self._teacher_chunk_size == 1:
                teacher_mean = teacher_mean.unsqueeze(-2)
            target.copy_(torch.where(
                choose_teacher[:, None, None], teacher_mean, target
            ))

    def _teacher_record(self, obs: Dict[str, Tensor]) -> RolloutRecord:
        teacher_obs = self._build_teacher_obs(obs)
        context = torch.no_grad if self._teacher.policy.is_recurrent else torch.inference_mode
        with context():
            return self._teacher.act(teacher_obs)

    def _allocate_composed_teacher_params(
        self,
        teacher_record: RolloutRecord,
    ) -> Dict[str, Tensor]:
        params: Dict[str, Tensor] = {}
        action_dim = self.policy.action_head.action_dim
        flat_action_dim = self._student_chunk_size * action_dim
        for name in self._teacher_param_names:
            source = teacher_record.extras[name]
            if name == "scale_tril":
                params[name] = source.new_zeros(
                    source.shape[:-2] + (flat_action_dim, flat_action_dim)
                )
            else:
                event_ndim = len(self._teacher.policy.action_spec.shape)
                params[name] = source.new_empty(
                    source.shape[:-event_ndim]
                    + (self._student_chunk_size, source.shape[-1])
                )
        return params

    def _copy_teacher_params(
        self,
        destination: Dict[str, Tensor],
        teacher_record: RolloutRecord,
        action_offset: int,
        valid: Tensor | None = None,
    ) -> None:
        action_dim = self.policy.action_head.action_dim
        flat_start = action_offset * action_dim
        flat_stop = flat_start + self._teacher_chunk_size * action_dim
        for name in self._teacher_param_names:
            source = teacher_record.extras[name]
            if name == "scale_tril":
                target = destination[name][..., flat_start:flat_stop, flat_start:flat_stop]
            else:
                chunk_stop = action_offset + self._teacher_chunk_size
                target = destination[name][..., action_offset:chunk_stop, :]
                if self._teacher_chunk_size == 1:
                    source = source.unsqueeze(-2)
            if valid is None:
                target.copy_(source)
            else:
                mask = valid.reshape(valid.shape + (1,) * (target.ndim - valid.ndim))
                torch.where(mask, source, target, out=target)

    def act(self, obs: Dict[str, Tensor],
            critic_obs: Optional[Tensor] = None) -> RolloutRecord:
        """Act, then swap the env-driving action per ``rollout_action_mode``.

        Only the executed action changes — the record's ``log_prob`` and
        distribution params still describe the student's own step, which is
        what the BC loss consumes.  Both policies always run, so their RNN
        states advance identically regardless of whose action drives the env.
        """
        record = super().act(obs, critic_obs)
        mode = self._rollout_action_mode
        if mode == "student_sample":
            return record
        # The executed action must not alias the stored dist params: the
        # BC loss reads them back from the record, so an in-place edit of
        # the action downstream would silently corrupt its own label.
        student_mean = record.extras["loc"]
        if mode == "student_mean":
            record.action = student_mean.clone()
        elif mode == "teacher_mean":
            record.action = record.extras["teacher_loc"].clone()
        elif mode == "mixed_mean":
            teacher_mean = record.extras["teacher_loc"]
            use_teacher = torch.rand(
                teacher_mean.shape[0], device=teacher_mean.device) < 0.5
            self._use_teacher = use_teacher
            record.action = torch.where(
                use_teacher.view((-1,) + (1,) * len(self.policy.action_spec.shape)),
                teacher_mean, student_mean)
        return record

    def reset(self, dones: Tensor) -> None:
        """Reset the student (and its transform, in the base) and the teacher."""
        super().reset(dones)
        self._teacher.reset(dones)

    def _build_teacher_obs(self, obs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Build teacher obs from the full obs dict.

        If ``teacher_obs_keys`` is set, extracts those keys from the obs dict under the
        teacher's saved spec names (``teacher_roles``; the role's own name without a map).
        The teacher policy's backbone selects its own keys via ``obs_keys`` and normalizes
        per-key.  Otherwise the teacher sees the same obs as the student.
        """
        if self._teacher_obs_keys is None:
            return obs
        missing = [k for k in self._teacher_obs_keys if k not in obs]
        if missing:
            raise KeyError(
                f"teacher obs keys {missing!r} missing from env observations "
                f"(have {sorted(obs)!r}); build_teacher_cfg validated the "
                f"declared group against the env — the obs dict changed.")
        roles = self._teacher_roles
        if roles is None:
            return {k: obs[k].float() for k in self._teacher_obs_keys}
        return {roles[k]: obs[k].float() for k in self._teacher_obs_keys}
