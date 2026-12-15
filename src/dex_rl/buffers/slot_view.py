"""Per-unit CPU metadata shared by replay samplers and buffer hosts.

Each row describes one storage unit. Hosts protect shared views with their
allocator lock and broadcast per-sample batch columns when acquiring data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from dex_rl.core import buffer
from dex_rl.core.replay_sampler import SAMPLING_COLUMNS


@dataclass(frozen=True)
class SlotView:
    """Read-only per-unit table. All columns are 1-D of the same length.

    ``complete``           bool    — unit holds finished data and may be drawn
    ``version``            int64   — policy version that produced the unit
    ``claim_seq``          int64   — monotonic claim order; the age key
    ``times_trained``      int64   — updates that have consumed the unit (unbounded under replay)
    ``transitions_drawn``  int64   — transitions drawn from the unit so far
    ``priority``           float32 — learner-written sampling priority (1.0 default)
    ``leased``             bool    — unit is held by an in-flight read (optional; a
                                     host without leases leaves it None). A leased
                                     unit is complete but not drawable: a second
                                     concurrent draw never re-selects it.
    """

    complete: np.ndarray
    version: np.ndarray
    claim_seq: np.ndarray
    times_trained: np.ndarray
    transitions_drawn: np.ndarray
    priority: np.ndarray
    leased: Optional[np.ndarray] = None

    COLUMNS = SAMPLING_COLUMNS

    def copy(self) -> SlotView:
        """Detach every column; shared hosts hold their allocator lock while copying."""
        return SlotView(
            complete=self.complete.copy(),
            version=self.version.copy(),
            claim_seq=self.claim_seq.copy(),
            times_trained=self.times_trained.copy(),
            transitions_drawn=self.transitions_drawn.copy(),
            priority=self.priority.copy(),
            leased=None if self.leased is None else self.leased.copy(),
        )

    def __post_init__(self) -> None:
        n = self.complete.shape[0]
        for name in ("complete", *sorted(self.COLUMNS)):
            col = getattr(self, name)
            if col.ndim != 1 or col.shape[0] != n:
                raise ValueError(
                    f"SlotView.{name} must be 1-D of length {n}, got shape {col.shape}")
        if self.complete.dtype != np.bool_:
            raise ValueError(f"SlotView.complete must be bool, got {self.complete.dtype}")
        if self.leased is not None and (self.leased.shape != (n,) or self.leased.dtype != np.bool_):
            raise ValueError(f"SlotView.leased must be bool of length {n}, got "
                             f"shape {self.leased.shape} dtype {self.leased.dtype}")

    @property
    def n_units(self) -> int:
        """Rows in the view: the units a sampler may index."""
        return int(self.complete.shape[0])

    def drawable_mask(self) -> np.ndarray:
        """Bool mask of units a sampler may select: complete and not leased.
        Samplers that build their own masks start from this, never from
        ``complete`` — a leased unit is complete and must not be re-selected."""
        if self.leased is None:
            return self.complete
        return self.complete & ~self.leased

    def drawable(self) -> np.ndarray:
        """Indices of units a sampler may select: complete and not leased by an
        in-flight read. ``complete`` alone keeps its meaning for everything that
        is not a selection (``version_now`` reads the newest complete unit, leased
        or not, so a round being trained on still sets the version floor)."""
        if self.leased is None:
            return np.flatnonzero(self.complete)
        return np.flatnonzero(self.complete & ~self.leased)

    def version_now(self) -> int:
        """Newest version among complete units — the pool's proxy for the
        learner's live version, so samplers need no extra plumbing."""
        pool = np.flatnonzero(self.complete)
        if pool.size == 0:
            raise buffer.NotEnoughUnits("no complete unit to read a version from")
        return int(self.version[pool].max())
