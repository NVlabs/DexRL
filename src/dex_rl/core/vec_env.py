"""Protocol for vectorized environments (gymnasium step/reset API)."""
from __future__ import annotations

from typing import Dict, Protocol, Tuple, runtime_checkable

from torch import Tensor


@runtime_checkable
class PolicyObservationCadence(Protocol):
    """Optional deferral of policy-only observation producers.

    Requests apply to the next physical control. Rewards, privileged state and
    declared auxiliary targets remain fresh; full resets refresh observations.
    """

    def request_policy_observation(self, required: bool) -> None:
        """Request a fresh policy observation, or permit its deferral."""
        ...


@runtime_checkable
class SelectiveObservationCadence(Protocol):
    """Optional fresh teacher inputs independent of the student cadence."""

    def request_observation_keys(self, keys: tuple[str, ...], *, camera: bool) -> None:
        """Refresh the named inputs on the next control, capturing images if needed."""
        ...


@runtime_checkable
class CameraObservationCadence(Protocol):
    """Optional image capture independent of policy feature production."""

    def request_camera_observation(self, required: bool) -> None:
        """Set the next control's camera request without refreshing policy features."""
        ...


class VecEnv(Protocol):
    """Structural interface for vectorized gymnasium-style environments.

    Both single-env wrappers and multi-env vectorized envs satisfy this
    protocol as long as they implement ``reset`` and ``step`` with the
    standard return signatures.
    """

    def reset(self) -> Tuple[Dict[str, Tensor], dict]:
        """Reset all environments and return (obs_dict, info)."""
        ...

    def step(
        self, action: Tensor
    ) -> Tuple[Dict[str, Tensor], Tensor, Tensor, Tensor, dict]:
        """Step all environments and return (obs, reward, terminated, truncated, info)."""
        ...
