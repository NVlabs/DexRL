"""Running-statistics and minibatch-planning primitives for the SAPG update contract."""

from __future__ import annotations

import torch
from torch import Tensor

from dex_rl.core.planner import MinibatchPlanner, Plan
from dex_rl.utils.running_norm import RunningNorm


def SapgRunningNorm(
    shape: tuple[int, ...],
    *,
    clip: float | None,
    initial_count: float,
) -> RunningNorm:
    """Compatibility constructor for synchronized sample-variance normalization.

    Args:
        shape: Normalized feature shape.
        clip: Optional finite-value clipping bound.
        initial_count: Weight of the initial unit-variance prior.

    Returns:
        A shared running normalizer with the SAPG statistics contract.
    """
    return RunningNorm(
        shape,
        clip=clip,
        initial_count=initial_count,
        variance_correction=1,
        synchronize_on_update=True,
        output_dtype=torch.float32,
    )


class SapgMinibatchPlanner(MinibatchPlanner):
    """Keep a jointly shuffled dataset's order and absorb its tail in the last minibatch."""

    covers_all_once = True

    def __init__(self, shuffle: bool) -> None:
        if shuffle is not False:
            raise ValueError(
                "SAPG requires a shared sequence permutation, not independent shuffling"
            )

    def plan(
        self,
        total: int,
        chunk: int,
        num_epochs: int,
        *,
        device: torch.device,
        can_slice: bool,
        meta: dict[str, Tensor],
    ) -> Plan:
        if min(total, chunk, num_epochs) <= 0:
            raise ValueError("SAPG planning requires positive rows, minibatch size and epochs")
        count = max(1, total // chunk)
        order = torch.arange(total, device=device)
        for epoch in range(num_epochs):
            for index in range(count):
                start = index * chunk
                stop = total if index == count - 1 else start + chunk
                yield epoch, slice(start, stop) if can_slice else order[start:stop]
