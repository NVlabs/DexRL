"""Validation helpers for synchronous action-chunk rollouts."""

from typing import TYPE_CHECKING

from torch import Tensor

from dex_rl.core.types import TensorSpec

if TYPE_CHECKING:
    from dex_rl.core.policy import Policy


def configure_action_chunking(
    policy: "Policy",
    control_seq_length: int,
) -> tuple[int, int]:
    """Resolve the action chunk size and recurrent sequence length in decisions.

    Args:
        policy: Policy owning the action head.
        control_seq_length: Recurrent sequence length in control steps.

    Returns:
        The action chunk size and sequence length in policy decisions.

    Raises:
        ValueError: If recurrent sequences cannot be partitioned into complete chunks.
    """
    head = policy.action_head
    if head is None:
        raise ValueError("Action chunking requires a policy action head.")
    action_chunk_size = head.action_chunk_size

    if not policy.is_recurrent:
        return action_chunk_size, 1
    if type(control_seq_length) is not int or control_seq_length < 1:
        raise ValueError(f"seq_length must be a positive integer, got {control_seq_length!r}")
    if control_seq_length < action_chunk_size:
        raise ValueError(
            f"seq_length={control_seq_length} must be >= action_chunk_size="
            f"{action_chunk_size} for a recurrent chunked policy."
        )
    if control_seq_length % action_chunk_size != 0:
        raise ValueError(
            f"seq_length={control_seq_length} must be divisible by "
            f"action_chunk_size={action_chunk_size}."
        )
    return action_chunk_size, control_seq_length // action_chunk_size


def resolve_decision_horizon(
    rollout_horizon: int, action_chunk_size: int, decision_seq_length: int = 1
) -> int:
    """Convert control horizon to decision rows, requiring complete recurrent windows."""
    if type(rollout_horizon) is not int or rollout_horizon < 1:
        raise ValueError(f"rollout_horizon must be a positive integer, got {rollout_horizon!r}")
    if rollout_horizon % action_chunk_size:
        raise ValueError(
            f"rollout_horizon={rollout_horizon} must be divisible by "
            f"action_chunk_size={action_chunk_size}"
        )
    horizon = rollout_horizon // action_chunk_size
    if horizon % decision_seq_length:
        raise ValueError(
            f"decision_horizon={horizon} must be divisible by "
            f"decision_seq_length={decision_seq_length}"
        )
    return horizon


def resolve_collection_geometry(
    policy: "Policy", rollout_horizon: int, control_seq_length: int
) -> tuple[int, int, int]:
    """Return chunk size, decision horizon and decision sequence length for PPO/DAgger."""
    chunk_size, sequence_length = configure_action_chunking(policy, control_seq_length)
    horizon = resolve_decision_horizon(rollout_horizon, chunk_size, sequence_length)
    return chunk_size, horizon, sequence_length


def action_chunk_tensor_specs(action_chunk_size: int) -> list[TensorSpec]:
    """Declare the executed-prefix mask only for multi-control decisions."""
    if action_chunk_size == 1:
        return []
    return [TensorSpec("action_valid_mask", (action_chunk_size,), dtype="bool")]


def chunk_gae_discounts(
    gamma: float, lam: float, action_chunk_size: int, action_valid_mask: Tensor | None
) -> tuple[float, float, Tensor | None]:
    """Decision discounts and timeout discounts for executed control prefixes.

    The mask is ``(..., K)``; its sum gives elapsed controls before a timeout.
    Single-control decisions retain the existing GAE timeout path without tensor work.
    """
    if action_chunk_size == 1:
        return gamma, lam, None
    if action_valid_mask is None:
        raise ValueError("Chunked GAE requires action_valid_mask")
    return gamma**action_chunk_size, lam**action_chunk_size, gamma ** action_valid_mask.sum(-1)
