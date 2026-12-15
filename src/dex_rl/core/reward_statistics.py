"""Collector-stream reward moments; independent of replay ownership and retention."""

from abc import ABC, abstractmethod

import torch
from torch import Tensor


class RewardStatisticsCollector(ABC):
    """Collector-owned stream tracking; the learner alone applies normalization."""

    @property
    @abstractmethod
    def statistics_config(self) -> dict:
        """Parameters determining the statistic, checked against the learner."""

    @abstractmethod
    def update_stats(self, reward: Tensor, done: Tensor, *, valid: Tensor | None = None) -> None:
        """Observe an ordered step; exclude invalid rows from statistics and resets."""

    @abstractmethod
    def moments(self) -> Tensor:
        """Export cumulative float64 [count, mean, M2, max_abs]."""


class RewardStatisticsSource(ABC):
    """One node's cumulative collector moments, supplied by one learner rank only.

    ``session_id`` identifies the logical experiment, surviving learner/buffer
    replacement. ``read`` returns CPU float64 [count, mean, M2, max_abs]. Reads
    are non-destructive; repeated snapshots must not add samples. Other local
    ranks return zeros. All ranks still participate in the global merge.
    """

    session_id: str = ""

    @abstractmethod
    def read(self) -> Tensor:
        """Read a consistent cumulative snapshot; never include a collector twice."""


def combine_reward_moments(left: Tensor, right: Tensor) -> Tensor:
    """Parallel Welford combination of disjoint populations (zero count is identity)."""
    a, b = left[0], right[0]
    count = a + b
    divisor = count.clamp_min(1)
    delta = right[1] - left[1]
    return torch.stack(
        (
            count,
            left[1] + delta * b / divisor,
            left[2] + right[2] + delta.square() * a * b / divisor,
            torch.maximum(left[3], right[3]),
        )
    )


def global_reward_moments(local: Tensor) -> Tensor:
    """Merge node snapshots on the learner process group, without delta bookkeeping."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        rows = [local]
    else:
        rows = [torch.empty_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(rows, local)
    packed = torch.stack(rows)
    if not bool(torch.isfinite(packed).all() & (packed[:, [0, 2, 3]] >= 0).all()):
        raise RuntimeError("a learner rank could not read valid collector reward statistics")
    result = torch.zeros_like(local)
    for row in rows:
        result = combine_reward_moments(result, row)
    return result
