"""Shared policy inference semantics for play and evaluation."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Protocol

import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.core.policy import PolicyState


class RuntimePolicy(Protocol):
    """Structural policy interface required for inference execution."""

    @property
    def is_recurrent(self) -> bool: ...

    def predict(self, obs: dict[str, Tensor], /) -> dict[str, Tensor]: ...

    def reset(self, dones: Tensor, /) -> None: ...

    def get_state(self) -> PolicyState: ...

    def set_state(self, state: PolicyState, /) -> None: ...

    def modules(self) -> Iterator[nn.Module]: ...

    def eval(self) -> nn.Module: ...


@dataclass(frozen=True)
class PolicyOutput:
    """Selected action and the complete named output bus from a policy."""

    action: Tensor
    outputs: dict[str, Tensor]


@torch.no_grad()
def _restore_state_addresses(
    previous: PolicyState,
    reset: PolicyState,
    path: str = "state",
) -> PolicyState:
    """Copy reset values into the tensor storage used before reset."""
    if isinstance(previous, Tensor) and isinstance(reset, Tensor):
        if previous.shape != reset.shape:
            raise ValueError(
                f"{path} shape changed during reset: {previous.shape} != {reset.shape}"
            )
        if previous.dtype != reset.dtype or previous.device != reset.device:
            raise ValueError(
                f"{path} dtype/device changed during reset: "
                f"{previous.dtype}/{previous.device} != {reset.dtype}/{reset.device}"
            )
        previous.copy_(reset)
        return previous
    if isinstance(previous, dict) and isinstance(reset, dict):
        if previous.keys() != reset.keys():
            raise ValueError(f"{path} keys changed during reset: {list(previous)} != {list(reset)}")
        return {
            key: _restore_state_addresses(previous[key], reset[key], f"{path}.{key}")
            for key in previous
        }
    if isinstance(previous, tuple) and isinstance(reset, tuple):
        if len(previous) != len(reset):
            raise ValueError(
                f"{path} tuple length changed during reset: {len(previous)} != {len(reset)}"
            )
        return tuple(
            _restore_state_addresses(old, new, f"{path}[{index}]")
            for index, (old, new) in enumerate(zip(previous, reset))
        )
    if isinstance(previous, list) and isinstance(reset, list):
        if len(previous) != len(reset):
            raise ValueError(
                f"{path} list length changed during reset: {len(previous)} != {len(reset)}"
            )
        return [
            _restore_state_addresses(old, new, f"{path}[{index}]")
            for index, (old, new) in enumerate(zip(previous, reset))
        ]
    if previous is None and reset is None:
        return None
    raise TypeError(
        f"{path} type changed during reset: {type(previous).__name__} != {type(reset).__name__}"
    )


def _assert_state_addresses_stable(
    previous: PolicyState,
    current: PolicyState,
    path: str = "state",
) -> None:
    """Raise when recurrent inference replaces captured tensor storage."""
    if isinstance(previous, Tensor) and isinstance(current, Tensor):
        if previous.data_ptr() != current.data_ptr():
            raise RuntimeError(
                f"CUDA graph capture is unsafe: {path} rebound state storage "
                "during policy inference."
            )
        return
    if isinstance(previous, dict) and isinstance(current, dict):
        if previous.keys() != current.keys():
            raise RuntimeError(
                f"CUDA graph capture is unsafe: {path} keys changed during policy inference."
            )
        for key in previous:
            _assert_state_addresses_stable(previous[key], current[key], f"{path}.{key}")
        return
    if isinstance(previous, (tuple, list)) and isinstance(current, type(previous)):
        if len(previous) != len(current):
            raise RuntimeError(
                f"CUDA graph capture is unsafe: {path} length changed during policy inference."
            )
        for index, (old, new) in enumerate(zip(previous, current)):
            _assert_state_addresses_stable(old, new, f"{path}[{index}]")
        return
    if previous is None and current is None:
        return
    raise RuntimeError(
        f"CUDA graph capture is unsafe: {path} changed from "
        f"{type(previous).__name__} to {type(current).__name__} during policy inference."
    )


class PolicyRuntime:
    """Execute an already-constructed policy with deployment semantics.

    This class is deliberately independent of checkpoints, algorithms, and
    environments. It is the single implementation of observation clipping,
    action selection, action clipping, recurrent reset, and inference mode
    used by both :class:`PolicyPlayer` and periodic evaluation.

    Args:
        policy: Live or checkpoint-loaded policy to execute.
        device: Device on which recurrent reset masks are allocated.
        num_envs: Number of parallel policy states.
        clip_observations: Optional symmetric observation clipping value.
        clip_actions: Optional symmetric action clipping value.
    """

    def __init__(
        self,
        policy: RuntimePolicy,
        *,
        device: str | torch.device,
        num_envs: int,
        clip_observations: float | None,
        clip_actions: float | None,
    ) -> None:
        if isinstance(num_envs, bool) or not isinstance(num_envs, int):
            raise TypeError(f"num_envs must be an integer, got {num_envs!r}")
        if num_envs <= 0:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        self.policy = policy
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.clip_observations = clip_observations
        self.clip_actions = clip_actions
        # Inference-only policies need not expose an algorithm action head.
        # Their existing contract is one action event per call.
        action_head = getattr(policy, "action_head", None)
        self.action_chunk_size = 1 if action_head is None else action_head.action_chunk_size
        self._action_chunk: Tensor | None = None
        self._action_chunk_step = 0
        self._chunk_deterministic: bool | None = None


    @property
    def is_recurrent(self) -> bool:
        """Whether the policy carries per-environment recurrent state."""
        return self.policy.is_recurrent

    def _clip_obs(self, obs: dict[str, Tensor]) -> dict[str, Tensor]:
        if self.clip_observations is None:
            return obs
        return {
            key: value.clamp(-self.clip_observations, self.clip_observations)
            if isinstance(value, Tensor) and value.is_floating_point()
            else value
            for key, value in obs.items()
        }

    @torch.no_grad()
    def predict(self, obs: dict[str, Tensor], *, deterministic: bool = True) -> PolicyOutput:
        """Run policy inference and select a deterministic or sampled action."""
        outputs = self.policy.predict(self._clip_obs(obs))
        if deterministic:
            action = outputs["mode"] if "mode" in outputs else outputs["loc"]
        else:
            action = outputs["action"]
        if self.clip_actions is not None:
            action = action.clamp(-self.clip_actions, self.clip_actions)
        if self.action_chunk_size > 1 and (
            action.dim() != 3 or action.shape[1] != self.action_chunk_size
        ):
            raise RuntimeError(
                f"PolicyRuntime.predict expected rank 3 action with "
                f"K={self.action_chunk_size}, got {tuple(action.shape)}."
            )
        return PolicyOutput(action=action, outputs=outputs)

    def step(self, obs: dict[str, Tensor]) -> Tensor:
        """Return the next deterministic control-step action."""
        return self._next_action(obs, deterministic=True)

    def get_action(self, obs: dict[str, Tensor], *, deterministic: bool = True) -> Tensor:
        """Return a deterministic or sampled action."""
        return self._next_action(obs, deterministic=deterministic)

    def _next_action(self, obs: dict[str, Tensor], *, deterministic: bool) -> Tensor:
        if self.action_chunk_size == 1:
            return self.predict(obs, deterministic=deterministic).action
        if self._action_chunk is None or self._action_chunk_step == self.action_chunk_size:
            self._action_chunk = self.predict(obs, deterministic=deterministic).action
            self._action_chunk_step = 0
            self._chunk_deterministic = deterministic
        elif deterministic != self._chunk_deterministic:
            raise ValueError("Changing deterministic mode requires a chunk boundary or full reset.")
        action = self._action_chunk[:, self._action_chunk_step]
        self._action_chunk_step += 1
        return action

    @property
    def needs_policy_observation(self) -> bool:
        """Whether the next action requires inference rather than a cached action."""
        return self._action_chunk is None or self._action_chunk_step == self.action_chunk_size

    def reset(
        self,
        dones: Tensor | None = None,
        *,
        preserve_state_addresses: bool = False,
    ) -> None:
        """Reset episode state, preserving cadence for a supplied done mask.

        Masked rows receive zero controls until the shared chunk boundary, even
        when every row is done. Omitting ``dones`` discards the cached chunk and
        restarts inference, for use with an explicit environment reset.
        """
        if dones is None:
            self._action_chunk = None
            self._action_chunk_step = 0
        else:
            if dones.dtype != torch.bool:
                raise ValueError(f"dones must have bool dtype, got {dones.dtype}.")
            if dones.shape != (self.num_envs,):
                raise ValueError(
                    f"dones must have shape ({self.num_envs},), got {tuple(dones.shape)}."
                )
            if self.action_chunk_size == 1:
                pass
            elif self._action_chunk is not None:
                # In-step resets retain the requested observation cadence, even
                # for all rows. Zero is a real midpoint command for absolute
                # action spaces, not a physical hold.
                chunk_dones = dones.to(device=self._action_chunk.device)
                self._action_chunk[chunk_dones, self._action_chunk_step :] = 0.0
        if not self.is_recurrent:
            return
        if dones is None:
            dones = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        previous_state: PolicyState = None
        if preserve_state_addresses:
            previous_state = self.policy.get_state()
            if previous_state is None:
                raise RuntimeError(
                    "Recurrent policy state must be initialized before a capture-safe reset"
                )
        self.policy.reset(dones)
        if preserve_state_addresses:
            reset_state = self.policy.get_state()
            self.policy.set_state(_restore_state_addresses(previous_state, reset_state))

    @torch.no_grad()
    def validate_capture_state_storage(self, obs: dict[str, Tensor]) -> None:
        """Require recurrent inference to update state tensors in place."""
        if not self.is_recurrent:
            return
        previous_state = self.policy.get_state()
        if previous_state is None:
            self.predict(obs)
            previous_state = self.policy.get_state()
        if previous_state is None:
            raise RuntimeError("Recurrent policy did not initialize state during inference.")
        self.predict(obs)
        _assert_state_addresses_stable(previous_state, self.policy.get_state())

    @contextmanager
    def evaluation_mode(self) -> Iterator[None]:
        """Use eval mode temporarily, restoring every nested module exactly."""
        module_modes = [(module, module.training) for module in self.policy.modules()]
        self.policy.eval()
        try:
            yield
        finally:
            for module, training in module_modes:
                module.train(training)
