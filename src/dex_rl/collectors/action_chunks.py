"""Execute one policy decision at physical control cadence on either host."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.types import RolloutRecord
from dex_rl.core.vec_env import PolicyObservationCadence, SelectiveObservationCadence, VecEnv


@dataclass
class ControlStep:
    """Reached control state; ``valid=None`` means every environment is valid."""

    offset: int
    obs: dict[str, Tensor]
    critic_obs: Tensor | None
    reward: Tensor
    terminated: Tensor
    truncated: Tensor
    done: Tensor
    valid: Tensor | None
    info: dict[str, Any]


@dataclass
class ChunkResult:
    """Decision reward and end flags, plus the final reached observations."""

    reward: Tensor
    terminated: Tensor
    truncated: Tensor
    done: Tensor
    obs: dict[str, Tensor]
    critic_obs: Tensor | None
    info: dict[str, Any]
    aux_targets: dict[str, Tensor] = field(default_factory=dict)


class ActionChunkExecutor:
    """Shared hook ordering, padding, reward folding and likelihood masking.

    The single-action path returns the environment's transition directly.
    Multi-action scratch is allocated once and reused; result tensors must be
    consumed before the next call. Each environment's valid actions form a
    prefix ending at its first reset. Remaining controls send zero commands.
    """

    def __init__(
        self,
        env: VecEnv,
        policy: RolloutPolicy,
        split_obs: Callable[[dict[str, Tensor]], tuple[dict[str, Tensor], Tensor | None]],
        *,
        discount: float | None,
        clip_actions: float | None = None,
    ) -> None:
        self.env = env
        self.policy = policy
        self.split_obs = split_obs
        self.size = policy.action_chunk_size
        self._per_control_log_prob_key: str | None = None
        if self.size > 1:
            head = policy.policy.action_head
            if isinstance(head.predict_outputs, dict):
                self._per_control_log_prob_key = head.predict_outputs.get("per_control_log_prob")
        if self.size > 1 and discount is None:
            raise ValueError("Multi-action execution requires the algorithm discount.")
        self.discount = discount
        self.clip_actions = clip_actions
        # Observation cadence is an optional environment capability. A host
        # without selective access must refresh the full pack for its teacher.
        self.request_policy = (
            env.request_policy_observation if isinstance(env, PolicyObservationCadence) else None
        )
        self.request_keys = (
            env.request_observation_keys if isinstance(env, SelectiveObservationCadence) else None
        )
        self.scratch: dict[str, Tensor] = {}
        self.aux_targets: dict[str, Tensor] = {}
        for key, shape in policy.aux_target_shapes.items():
            if self.size == 1:
                valid_shape = len(shape) == 1
            else:
                valid_shape = len(shape) == 2 and shape[0] == self.size
            if not key.startswith("aux_") or not valid_shape:
                raise ValueError(
                    f"Invalid future auxiliary target {key!r} shape {shape} for chunk size {self.size}"
                )

    def _stage_auxiliary_targets(
        self, info: dict[str, Any], offset: int, valid: Tensor
    ) -> dict[str, Tensor]:
        """Read each reached state's labels before the next control mutates them."""
        if not self.policy.aux_target_shapes:
            return {}
        aux = info.get("aux_info", {})
        for key, shape in self.policy.aux_target_shapes.items():
            name = key[4:]
            value = aux.get(name)
            if not isinstance(value, Tensor) or value.shape != (valid.shape[0], shape[-1]):
                raise ValueError(
                    f"step() info['aux_info'][{name!r}] must provide target {key!r} with shape {(valid.shape[0], shape[-1])}"
                )
            if self.size == 1:
                self.aux_targets[key] = value.detach()
            else:
                if key not in self.aux_targets:
                    self.aux_targets[key] = value.new_empty((valid.shape[0], *shape))
                self.aux_targets[key][:, offset].copy_(value.detach())
        if self.size == 1:
            self.aux_targets["aux_valid_mask"] = valid
        else:
            if "aux_valid_mask" not in self.aux_targets:
                self.aux_targets["aux_valid_mask"] = valid.new_empty((valid.shape[0], self.size))
            self.aux_targets["aux_valid_mask"][:, offset].copy_(valid)
        return self.aux_targets

    def _step(
        self,
        action: Tensor,
        completed_steps: int,
    ) -> tuple[dict[str, Tensor], Tensor | None, Tensor, Tensor, Tensor, dict[str, Any]]:
        required = self.policy.needs_observation_after_step(completed_steps)
        keys = self.policy.observation_keys_after_step(completed_steps)
        if self.request_policy is not None:
            self.request_policy(required or (self.request_keys is None and bool(keys)))
        if self.request_keys is not None:
            self.request_keys(keys, camera=self.policy.needs_camera_after_step(completed_steps))
        raw, reward, terminated, truncated, info = self.env.step(action)
        obs, critic_obs = self.split_obs(raw)
        return (
            obs,
            critic_obs,
            reward.float().reshape(action.shape[0]),
            terminated.bool().reshape(action.shape[0]),
            truncated.bool().reshape(action.shape[0]),
            info,
        )

    def execute(
        self,
        record: RolloutRecord,
        observe: Callable[[ControlStep], None],
    ) -> ChunkResult:
        """Execute all controls, invoking ``observe(ControlStep)`` once per control.

        Policy hooks run after reached observations are available and before
        the host observes the transition. ``observe`` receives borrowed tensors:
        it may update its own statistics, but must not mutate the transition's
        rewards, validity or end flags. Copy tensors the callback retains.
        """
        action = record.action
        if self.size == 1:
            control = action
            if self.clip_actions is not None:
                control = control.clamp(-self.clip_actions, self.clip_actions)
            obs, critic, reward, terminated, truncated, info = self._step(control, 1)
            done = terminated | truncated
            targets = (
                self._stage_auxiliary_targets(info, 0, ~done)
                if self.policy.aux_target_shapes
                else {}
            )
            observe(ControlStep(0, obs, critic, reward, terminated, truncated, done, None, info))
            return ChunkResult(reward, terminated, truncated, done, obs, critic, info, targets)

        if action.ndim != 3 or action.shape[1] != self.size:
            raise ValueError(
                f"Expected rank 3 action for chunk size {self.size}, got {tuple(action.shape)}"
            )
        count = action.shape[0]
        assert self.discount is not None
        if not self.scratch:
            self.scratch = {
                "reward": action.new_empty(count, dtype=torch.float32),
                "terminated": torch.empty(count, dtype=torch.bool, device=action.device),
                "truncated": torch.empty(count, dtype=torch.bool, device=action.device),
                "done": torch.empty(count, dtype=torch.bool, device=action.device),
                "result_done": torch.empty(count, dtype=torch.bool, device=action.device),
                "active": torch.empty(count, dtype=torch.bool, device=action.device),
                "valid": torch.empty((count, self.size), dtype=torch.bool, device=action.device),
                "control": torch.empty_like(action[:, 0]),
                "zero": action.new_zeros(()),
            }
        scratch = self.scratch
        reward_sum = scratch["reward"].zero_()
        terminated_sum = scratch["terminated"].zero_()
        truncated_sum = scratch["truncated"].zero_()
        done_sum = scratch["done"].zero_()
        active = scratch["active"].fill_(True)
        valid_mask = scratch["valid"]
        last_step: ControlStep | None = None
        for offset in range(self.size):
            valid_mask[:, offset].copy_(active)
            control = action[:, offset]
            if self.clip_actions is not None:
                torch.clamp(control, -self.clip_actions, self.clip_actions, out=scratch["control"])
                control = scratch["control"]
            torch.where(active[:, None], control, scratch["zero"], out=scratch["control"])
            obs, critic, reward, terminated, truncated, info = self._step(
                scratch["control"], offset + 1
            )
            done = (terminated | truncated) & active
            if self.policy.aux_target_shapes:
                self._stage_auxiliary_targets(info, offset, active & ~done)
            self.policy.after_chunk_step(offset + 1, obs, critic, info, done, active, record)
            last_step = ControlStep(
                offset, obs, critic, reward, terminated, truncated, done, active, info
            )
            observe(last_step)
            reward_sum.add_((self.discount**offset) * torch.where(active, reward, 0.0))
            terminated_sum |= terminated & active
            truncated_sum |= truncated & active
            done_sum |= done
            active &= ~done
        self._apply_action_mask(record, valid_mask)
        assert last_step is not None
        # Preserve the preceding result while the next execution clears and
        # accumulates done_sum; replace it only when that next result is ready.
        scratch["result_done"].copy_(done_sum)
        return ChunkResult(
            reward_sum,
            terminated_sum,
            truncated_sum,
            scratch["result_done"],
            last_step.obs,
            last_step.critic_obs,
            last_step.info,
            self.aux_targets,
        )

    def _apply_action_mask(self, record: RolloutRecord, action_valid_mask: Tensor) -> None:
        """Consume sampled likelihoods and score only controls that executed."""
        head = self.policy.policy.action_head
        sampled = (
            record.extras.pop(self._per_control_log_prob_key)
            if self._per_control_log_prob_key is not None
            else None
        )
        if sampled is not None:
            masked_log_prob = torch.where(action_valid_mask, sampled, 0.0).sum(dim=-1)
        else:
            params = {spec.name: record.extras[spec.name] for spec in head.dist_param_specs}
            masked_log_prob = head.action_log_prob_from_params(params, record.action, action_valid_mask)
        # Preserve the exact sampled joint likelihood on complete decisions.
        # A cold inverse tanh cannot recover a saturated pre-transform draw.
        record.log_prob = torch.where(
            action_valid_mask.all(dim=-1), record.log_prob, masked_log_prob
        )
        record.extras["action_valid_mask"] = action_valid_mask
