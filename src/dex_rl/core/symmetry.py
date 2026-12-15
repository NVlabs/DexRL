"""Task-owned reflection maps for feed-forward vector policies."""

from collections.abc import Sequence

import torch
from torch import Tensor


class SignedPermutation:
    """Reflect the last tensor dimension using an involutive signed permutation.

    Args:
        indices: Source coordinate for each reflected coordinate.
        signs: Coordinate signs, each exactly -1 or +1.
        device: Device on which the policy runs.

    Raises:
        ValueError: If the map is not a permutation or reflecting twice is not
            the identity. Validation happens before allocating device tensors.
    """

    def __init__(
        self, indices: Sequence[int], signs: Sequence[float], *, device: str | torch.device
    ) -> None:
        size = len(indices)
        if size == 0 or any(type(i) is not int for i in indices):
            raise ValueError("Reflection indices must be a nonempty integer permutation")
        if sorted(indices) != list(range(size)):
            raise ValueError("Reflection indices must be a permutation")
        if len(signs) != size or any(s not in (-1.0, 1.0) for s in signs):
            raise ValueError("Reflection signs must contain one -1 or +1 per coordinate")
        if any(indices[j] != i or signs[i] * signs[j] != 1 for i, j in enumerate(indices)):
            raise ValueError("Reflection must be an involution (applying it twice is identity)")
        self.size = size
        self.indices = torch.tensor(indices, dtype=torch.long, device=device)
        self.signs = torch.tensor(signs, dtype=torch.float32, device=device)

    def __call__(self, value: Tensor) -> Tensor:
        return value.index_select(-1, self.indices) * self.signs.to(dtype=value.dtype)


class PolicyReflection:
    """Reflection of raw observation vectors and policy action coordinates.

    Tasks subclass this and construct their maps from the same coordinate order
    as their observations/actions. Subclass constructors accept ``device`` only;
    PPO loads them from the explicit ``mirror_loss.type`` class path. Maps apply
    to raw observations: running normalization statistics need not be symmetric.
    """

    def __init__(
        self, observations: dict[str, SignedPermutation], actions: SignedPermutation
    ) -> None:
        self.observations = observations
        self.actions = actions

    def validate(
        self, obs_shapes: dict[str, tuple[int, ...]], action_shape: tuple[int, ...]
    ) -> None:
        """Reject missing maps and incompatible coordinate layouts at construction."""
        if self.observations.keys() != obs_shapes.keys():
            raise ValueError(
                f"Reflection observation keys {sorted(self.observations)} do not match "
                f"policy observations {sorted(obs_shapes)}"
            )
        for key, shape in obs_shapes.items():
            if shape != (self.observations[key].size,):
                raise ValueError(f"Reflection for {key!r} does not match observation shape {shape}")
        if action_shape != (self.actions.size,):
            raise ValueError(f"Reflection does not match action shape {action_shape}")

    def paired_bus(self, bus: dict[str, Tensor]) -> dict[str, Tensor]:
        """Pair raw samples with their reflections for one DDP forward call.

        Only declared policy inputs are forwarded. Other learner inputs, such as
        privileged critic observations, are not policy inputs and stay outside
        this forward pass.
        """
        paired = {
            key: torch.cat((bus[key], reflection(bus[key])), dim=0)
            for key, reflection in self.observations.items()
        }
        paired["action"] = torch.cat((bus["action"], self.actions(bus["action"])), dim=0)
        if "_dones" in bus:
            paired["_dones"] = torch.cat((bus["_dones"], bus["_dones"]), dim=0)
        return paired
