"""Host-owned collective membership supplied to the training context."""

from typing import Protocol

import torch
import torch.distributed as dist
from torch.distributed import GradBucket  # pyright: ignore[reportPrivateImportUsage]


class CollectiveBackend(Protocol):
    """One membership for gradients, statistics and CPU control operations.

    A host may replace its communicators at a coordinated training boundary.
    ``ddp_group`` must have the same rank and size as this backend. DDP uses it
    for constructor checks, bucket-order agreement and used-parameter maps,
    outside the gradient communication hook. A local singleton is insufficient.
    """

    @property
    def rank(self) -> int: ...

    @property
    def size(self) -> int: ...

    @property
    def ddp_group(self) -> dist.ProcessGroup: ...

    def all_reduce(self, tensor: torch.Tensor, op: dist.ReduceOp.RedOpType) -> None: ...

    def reduce_gradients(
        self, tensor: torch.Tensor, *, overlap: bool
    ) -> torch.futures.Future[torch.Tensor]:
        """Average a bucket; overlap remaining backward work when requested.

        The returned future fences its consuming CUDA stream.
        """
        ...

    def broadcast(self, tensor: torch.Tensor, source: int) -> None: ...

    def barrier(self) -> None: ...

    def all_gather_bytes(self, value: bytes) -> list[bytes]: ...

    def close(self) -> None: ...


def gradient_hook(
    backend: CollectiveBackend, bucket: GradBucket
) -> torch.futures.Future[torch.Tensor]:
    """Keep DDP bucketing while the host overlaps reduction with backward work."""
    # A lone bucket has no remaining parameter gradients to overlap.
    overlap = bucket.index() != 0 or not bucket.is_last()
    return backend.reduce_gradients(bucket.buffer(), overlap=overlap)
