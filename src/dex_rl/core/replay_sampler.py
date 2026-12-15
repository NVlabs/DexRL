"""Replay sampling contract and composition requirements.

A sampler chooses resident slots or window anchors from CPU metadata. Hosts
own locking and gathers; minibatch planners order the acquired training batch.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from dex_rl.core.plugin import register_builtin, require_declarations

if TYPE_CHECKING:
    from dex_rl.buffers.slot_view import SlotView

# Columns exposed to sampling plugins; SlotView implements this schema.
SAMPLING_COLUMNS = frozenset({"version", "claim_seq", "times_trained",
                              "transitions_drawn", "priority"})

Granularity = Literal["slot", "window"]
Contiguity = Literal["preferred", "irrelevant"]

_GRANULARITIES = ("slot", "window")
_CONTIGUITIES = ("preferred", "irrelevant")


@dataclass(frozen=True, kw_only=True)
class Requirements:
    """What a sampler needs from, and promises to, its backing. Validated where
    the buffer is bound to an algorithm, so an impossible pairing fails before
    the first draw. ``granularity`` and ``rotates_pool`` have no default.

    ``granularity``         "slot": whole units; "window": units used to form
                            time-contiguous windows around sampled anchors.
    ``rotates_pool``        successive draws over a pool nothing frees move on
                            to other units (random draws, least-trained-first,
                            version-gated). A sampler that re-selects the same
                            unit while it stays complete — storage-order FIFO —
                            declares False and is refused with a retaining
                            retention rule, where it would re-read one unit
                            forever while fresh rounds go unread.
    ``needs_columns``       metadata columns the sampler reads.
    ``needs_retained_pool`` the sampler re-draws units after they were
                            trained on, so the backing must not free at consume.
    ``gates_learner``       :meth:`ReplaySampler.select` may refuse to draw from a
                            non-empty complete pool (it waits for fresher or
                            more data), so something else must be what
                            eventually releases it — a victim rule or writer
                            back-pressure — or a full pool deadlocks.
    ``expires_units``       :meth:`ReplaySampler.selectable` can permanently exclude
                            a complete unit (too many versions behind): such a
                            unit is dead data the writer may recycle unread,
                            which is what keeps a gate from waiting on a read
                            it is itself preventing.
    ``contiguity``          "preferred" lets a backing favour a contiguous
                            run (zero-copy read); "irrelevant" does not.
    """

    granularity: Granularity
    rotates_pool: bool
    needs_columns: frozenset[str] = frozenset()
    needs_retained_pool: bool = False
    gates_learner: bool = False
    expires_units: bool = False
    contiguity: Contiguity = "irrelevant"

    def __post_init__(self) -> None:
        if self.granularity not in _GRANULARITIES:
            raise ValueError(
                f"Requirements.granularity={self.granularity!r}; must be one of {_GRANULARITIES}")
        if self.contiguity not in _CONTIGUITIES:
            raise ValueError(
                f"Requirements.contiguity={self.contiguity!r}; must be one of {_CONTIGUITIES}")
        unknown = set(self.needs_columns) - SAMPLING_COLUMNS
        if unknown:
            raise ValueError(
                f"Requirements.needs_columns has unknown column(s) {sorted(unknown)}; "
                f"SlotView exposes {sorted(SAMPLING_COLUMNS)}")


class ReplaySampler(ABC):
    """Choose resident units using CPU :class:`SlotView` columns.

    The host owns locking and payload gathers. NumPy operations and the supplied
    generator select indices without querying GPU tensors.

    ``algo_cfg.replay.sampling.type`` names a built-in by bare name or a third-party
    subclass by dotted path; every other key
    in the block is forwarded to the constructor. Concrete subclasses must
    declare ``requirements`` or inherit a declaration from another concrete
    sampler. The ABC supplies no default; missing declarations fail at class
    definition.
    """

    requirements: Requirements

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        require_declarations(cls, ReplaySampler, ("requirements",),
                             "what the composition check needs from a replay sampler")
        register_builtin(cls, ReplaySampler)

    @abstractmethod
    def select(self, view: SlotView, count: int, rng: np.random.Generator) -> np.ndarray:
        """Return ``count`` unit indices into ``view``.

        Raises rather than returning fewer when the view cannot satisfy the
        draw — the backing decides whether to wait or fail.
        """

    def selectable(self, view: SlotView) -> np.ndarray:
        """Bool mask of the units this sampler could still draw. Default: every
        complete unit. A sampler that declares ``expires_units`` overrides it;
        the backing's victim rule treats an unread unit this mask excludes as
        dead data it may recycle."""
        return view.complete

    def window_starts(self, count: int, *, max_start: int, stride: int,
                      device: torch.device | str,
                      generator: torch.Generator | None = None) -> torch.Tensor:
        """Choose starts inside each selected default/trailing slot.

        ``max_start`` is inclusive and supplied by storage geometry. Return
        int64 ``[count]`` indices on ``device``, within that bound and on the
        ``stride`` grid. Implementations must not read GPU results back to the
        host. The default is uniform; subclasses can change row selection
        without changing either buffer host.

        Logical storage selects complete eligible (slot, start) candidates
        through ``select`` instead: availability and leases can differ by row.
        """
        if count < 1 or stride < 1 or max_start < 0:
            raise ValueError("window count/stride must be positive and max_start non-negative")
        starts = torch.randint(max_start // stride + 1, (count,), device=device,
                               generator=generator)
        return starts if stride == 1 else starts * stride
