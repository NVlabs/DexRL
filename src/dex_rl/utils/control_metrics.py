"""Control-level diagnostic reductions shared by collection hosts."""

import torch
from torch import Tensor


def reduce_control_metric(
    value: Tensor | int | float,
    *,
    num_envs: int,
    valid: Tensor | None,
    valid_count: Tensor | int,
    dtype: torch.dtype | None = None,
) -> tuple[Tensor | int | float, Tensor | int] | None:
    """Return a diagnostic sum and contribution count without synchronizing.

    Per-environment values have shape ``(N, ...)`` and contribute every feature
    of each valid row. Scalars contribute once because their individual
    environment contributions cannot be recovered. Other tensor shapes are
    not ordinary diagnostics and return ``None``.

    Args:
        value: One raw metric or an explicitly broadcast global metric.
        num_envs: Environment count N.
        valid: Optional ``(N,)`` row validity; None avoids masking work.
        valid_count: Count of valid rows, computed once for the control by the
            caller; use N when valid is None.
        dtype: Optional per-environment reduction dtype. Scalars retain theirs.
    """
    if isinstance(value, Tensor):
        if value.ndim > 0 and value.shape[0] == num_envs:
            values = value
            if valid is not None:
                values = torch.where(valid.view((-1,) + (1,) * (value.ndim - 1)), values, 0)
            return values.sum(dtype=dtype), valid_count * (value.numel() // num_envs)
        if value.numel() == 1:
            return value.detach().reshape(()), 1
        return None
    if isinstance(value, (int, float)):
        return value, 1
    return None
