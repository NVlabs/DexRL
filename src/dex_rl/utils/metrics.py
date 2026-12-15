"""Per-update metric accumulation with a single device-to-host transfer."""
from typing import Dict, Mapping, Union

import torch
from torch import Tensor

from dex_rl.utils.distributed import DistributedContext

Metric = Union[Tensor, float]


def info_metric_name(name: str) -> str:
    """Keep explicit dashboard sections; place bare environment keys under Info/."""
    return name if "/" in name else f"Info/{name}"


class MetricAccumulator:
    """Sum per-step metrics, then materialize them all at once.

    An update produces the same handful of scalars once per minibatch or
    gradient step, and reading each one on the host as it is produced drains the
    CUDA pipeline every time. Summing on device and transferring once at the end
    leaves the inner loop free of synchronization points, and — where the step is
    compiled — keeps a ``.item()`` out of the traced region, which would
    otherwise split it into separate graphs.

    Host-side floats (learning rates, counts) are accepted and summed on the
    host, because both callers mix them with device scalars. A metric must be a
    scalar, and must keep the same kind — device tensor or host float — for the
    accumulator's lifetime; :meth:`add` raises otherwise.
    """

    def __init__(self) -> None:
        self._device_sums: Dict[str, Tensor] = {}
        self._host_sums: Dict[str, float] = {}
        self._counts: Dict[str, int] = {}

    def add(self, metrics: Mapping[str, Metric]) -> None:
        """Accumulate one step's metrics. Tensors stay on device.

        Args:
            metrics: One step's ``{name: scalar}``, device tensors or host floats.

        Raises:
            ValueError: if a tensor metric is not 0-dim, or if a name arrives as
                a tensor having already arrived as a host float, or vice versa.
                Both are checked here rather than in :meth:`mean`, where the
                failure would be a shape mismatch or a wrong number with nothing
                naming the metric that caused it.
        """
        for name, value in metrics.items():
            # The two sums are kept apart, so a name that switches kind leaves a
            # partial sum in each while its count covers both, and mean() returns
            # one of the partials over the combined count — a plausible number.
            if isinstance(value, Tensor):
                if value.ndim != 0:
                    raise ValueError(
                        f"metric '{name}' must be a scalar tensor, got shape {tuple(value.shape)}"
                    )
                if name in self._host_sums:
                    raise ValueError(
                        f"metric '{name}' arrived as a tensor after arriving as a "
                        f"host float; a metric must keep one kind for the update"
                    )
                # detach(): an undetached scalar kept for logging pins the whole
                # autograd graph until the metrics are read, which is every
                # graph of the update rather than the current one.
                value = value.detach()
                previous = self._device_sums.get(name)
                # clone(): the first store would otherwise alias the caller's
                # tensor. Under `compile_mode: reduce-overhead` that is a
                # cudagraph output buffer, which the next replay overwrites in
                # place — torch raises on the read, and where it does not the
                # running sum is silently wrong. Every later store is already a
                # fresh tensor from the add, so only the first needs copying.
                self._device_sums[name] = (
                    value.clone() if previous is None else previous + value)
            else:
                if name in self._device_sums:
                    raise ValueError(
                        f"metric '{name}' arrived as a host float after arriving as "
                        f"a tensor; a metric must keep one kind for the update"
                    )
                self._host_sums[name] = self._host_sums.get(name, 0.0) + float(value)
            self._counts[name] = self._counts.get(name, 0) + 1

    def mean(
        self, *, dist_ctx: DistributedContext | None = None,
        distributed_keys: tuple[str, ...] = (),
    ) -> Dict[str, float]:
        """Mean of each metric, with one host transfer for all of them.

        ``distributed_keys`` selects metrics whose rank means must be averaged
        before reporting, such as DDP-scaled loss contributions. All ranks must
        request the same keys. A key absent everywhere is omitted; a key missing
        on only some ranks raises on every rank. Other metrics stay local.
        The collective runs once at the update boundary, outside recorded steps.
        """
        result = {name: total / self._counts[name]
                  for name, total in self._host_sums.items()}
        pooled_names = (
            tuple(sorted(set(distributed_keys)))
            if dist_ctx is not None and dist_ctx.is_distributed else ()
        )
        if not self._device_sums and not pooled_names:
            return result
        names = list(self._device_sums)
        local = [self._device_sums[name] for name in names]
        if pooled_names:
            # Collective shape and participation depend on declared keys, never
            # local availability. Presence counts make missing data fail on all
            # ranks after the collective instead of stranding a peer inside it.
            pooled = torch.zeros((2, len(pooled_names)), dtype=torch.float64, device=dist_ctx.device)
            for index, name in enumerate(pooled_names):
                if name in self._device_sums:
                    pooled[0, index] = self._device_sums[name] / self._counts[name]
                    pooled[1, index] = 1
                elif name in result:
                    pooled[0, index] = result[name]
                    pooled[1, index] = 1
            dist_ctx.all_reduce(pooled)
            parts = [torch.stack(local).to(pooled)] if local else []
            stacked = torch.cat([*parts, pooled.flatten()]).cpu().tolist()
            values = stacked[len(names):len(names) + len(pooled_names)]
            counts = stacked[len(names) + len(pooled_names):]
            for name, value, count in zip(pooled_names, values, counts):
                if count == dist_ctx.world_size:
                    result[name] = value / dist_ctx.world_size
                elif count != 0:
                    raise ValueError(f"distributed metric '{name}' is missing on some ranks")
        else:
            stacked = torch.stack(local).cpu().tolist()
        for name, total in zip(names, stacked):
            if name not in pooled_names:
                result[name] = total / self._counts[name]
        return result

    def __len__(self) -> int:
        return len(self._counts)

    def __contains__(self, name: str) -> bool:
        return name in self._counts
