"""Residency and eviction contract for the shared slot engine."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

import numpy as np

from dex_rl.core.plugin import register_builtin, require_declarations

if TYPE_CHECKING:
    from dex_rl.buffers.logical_windows import LogicalWindowIndex
    from dex_rl.buffers.slot_table import SlotTable

ZERO_COPY = "zero_copy"
COPY_OUT = "copy_out"
READ_MODES = frozenset({ZERO_COPY, COPY_OUT})


class Retention(ABC):
    """Base of every retention rule.

    Declarations (assigned by every instantiable subclass):

    ``retains``          data survives its first training read
    ``has_victim_rule``  :meth:`victim` can name a COMPLETE block a claim may
                         overwrite when nothing is EMPTY
    ``legal_reads``      the learner read modes the rule works under; a
                         zero-copy read leases its slots for the whole update,
                         so a rule whose eviction waits on leases stalls
                         writers update-lengths and must declare copy_out only
    ``frees_at_consume`` :meth:`frees` can return slots when a whole-horizon
                         read ends — the rule's residency depends on consume
    ``frees_on_draw``    the rule also frees on the per-draw path (a window
                         learner never consumes). No shipped rule does yet;
                         a consume-driven policy under a window learner would
                         silently behave as RecycleOldest, so it is refused
    """

    retains: bool
    has_victim_rule: bool
    legal_reads: frozenset[str]
    frees_at_consume: bool
    frees_on_draw: bool

    @property
    def max_slot_reads(self) -> int | None:
        """Maximum whole-horizon reads before retirement, or no fixed limit.

        A pacing target above this limit cannot be sustained, even with enough
        startup data and slack. Rules with a fixed use count override this.
        """
        return None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        require_declarations(
            cls, Retention,
            ("retains", "has_victim_rule", "legal_reads", "frees_at_consume", "frees_on_draw"),
            "what the composition check needs from a retention rule")
        register_builtin(cls, Retention)

    @abstractmethod
    def frees(self, slots: np.ndarray, table: SlotTable) -> np.ndarray:
        """Slots that go back to EMPTY when a whole-horizon read of ``slots``
        ends (their draw is already accounted and their lease released).
        May return slots outside ``slots`` (a sweep), never a leased one."""

    def empty_block(self, table: SlotTable, k: int, order: Optional[np.ndarray],
                    learner_read: str) -> Optional[int]:
        """Which EMPTY block (aligned blocks of ``k``) a claim takes when one
        exists, or None when none does. Default: the first in ``order`` (a
        host's locality preference; ascending when None). A rule whose
        eviction order is address order overrides this to allocate at its
        cursor even past EMPTY blocks."""
        return table.first_empty_block(k, order)

    def victim(self, table: SlotTable, k: int, learner_read: str) -> Optional[int]:
        """Block index (aligned blocks of ``k``) a claim may overwrite because
        nothing is EMPTY, or None to make the claim wait. Only called when
        ``has_victim_rule``; must never name a leased block, nor an unread one
        the bound strategy could still select."""
        raise RuntimeError(f"{type(self).__name__} declares no victim rule")

    def frees_without_read(self, learner_read: str) -> bool:
        """Whether, under ``learner_read``, space is made without a learner read
        ever touching the data — the property a gated learner needs from its
        retention when nothing else paces the writer. Default False: every
        shipped rule frees at consume or recycles read blocks, except
        :class:`RecycleOldest` under ``copy_out``, whose cursor advances on the
        writer's own schedule."""
        return False

    def claimable_fragment(self, replay: LogicalWindowIndex, blocks: int) -> int | None:
        """Logical-mode allocation/retention hook, naming a physical fragment.

        Logical storage owns ordering and residency. Custom rules must opt in
        explicitly instead of having their physical victim hook ignored.
        """
        raise ValueError(f"{type(self).__name__} does not support logical retention")
