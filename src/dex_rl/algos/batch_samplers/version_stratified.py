"""Form minibatches that preserve an acquired batch's policy-version proportions."""

from __future__ import annotations

import torch
from torch import Tensor

from dex_rl.core.planner import MinibatchPlanner, Plan


class VersionStratifiedBatchSampler(MinibatchPlanner):
    """Spread each policy version across minibatches in its original proportion.

    Each epoch visits every selected sample once. This arranges an acquired
    batch; it does not select replay slots or correct stale-policy losses.
    Requires one ``_version`` value per sample or recurrent window. Built
    from ``algo_cfg.planner``, ``shuffle`` follows ``algo_cfg.shuffle_data``.
    """

    covers_all_once = True

    def __init__(self, shuffle: bool = True) -> None:
        """Bind ``shuffle``: random order within each version group and a random per-group grid
        offset when True, deterministic when False."""
        self.shuffle = bool(shuffle)

    def _stratified_order(self, version: Tensor) -> Tensor:
        """Interleave samples so every contiguous run holds each version in its overall
        proportion: group by version, spread each group on a regular grid over ``[0, 1)`` and
        sort by grid key. Fixed-size scans keep it free of device-to-host syncs.
        """
        total, device = version.shape[0], version.device
        position = torch.arange(total, device=device)
        within = torch.argsort(torch.rand(total, device=device)) if self.shuffle else position
        order = within[torch.argsort(version[within], stable=True)]
        grouped = version[order]

        first = torch.ones(total, dtype=torch.bool, device=device)
        first[1:] = grouped[1:] != grouped[:-1]
        last = torch.ones_like(first)
        last[:-1] = first[1:]
        # Fixed-size scans avoid nonzero's device-to-host size synchronization.
        starts = torch.where(first, position, 0).cummax(0).values
        ends = torch.where(last, position + 1, total).flip(0).cummin(0).values.flip(0)
        sizes = (ends - starts).float()
        # One offset per group keeps its keys on a regular grid. Per-sample
        # jitter would lose the bound on each minibatch's version proportions.
        offset = torch.rand(total, device=device)[starts] if self.shuffle else 0.5
        keys = ((position - starts).float() + offset) / sizes
        return order[torch.argsort(keys, stable=True)]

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
        """One stratified order per epoch, cut into consecutive ``chunk`` slices; requires a
        per-sample ``_version`` column of length ``total``."""
        version = self.require_meta(meta, "_version", type(self).__name__)
        if version.shape[0] != total:
            raise ValueError(
                f"{type(self).__name__}: '_version' has {version.shape[0]} entries "
                f"but the view has {total} samples — the algorithm must reduce "
                "metadata to one value per sample/window before planning."
            )
        version = version.to(device, non_blocking=True)
        for epoch in range(num_epochs):
            order = self._stratified_order(version)
            for start in range(0, total, chunk):
                yield epoch, order[start : min(start + chunk, total)]
