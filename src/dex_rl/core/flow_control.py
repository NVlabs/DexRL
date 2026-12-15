"""Writer/learner pacing contract for the shared slot engine."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

from dex_rl.core.plugin import register_builtin, require_declarations

if TYPE_CHECKING:
    from dex_rl.buffers.slot_table import SlotTable
    from dex_rl.core.retention import Retention


class FlowControl(ABC):
    """Base of every flow control.

    Declarations (assigned by every instantiable subclass):

    ``gates_learner``                    :meth:`learner_may_draw` can return False
    ``writer_backpressure_is_contract``  :meth:`writer_may_claim` returning False
                                         is how the pacing is achieved, so a
                                         gated learner is released by training
                                         alone, never by a free or a recycle
    ``bounds_replay_ratio``              the two gates together pin how many
                                         times each transition is trained on,
                                         so a learner over a retained pool
                                         cannot outrun the writer; this is what
                                         makes a retaining replay rule legal for an
                                         on-policy algorithm
    """

    gates_learner: bool
    writer_backpressure_is_contract: bool
    bounds_replay_ratio: bool

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        require_declarations(
            cls, FlowControl,
            ("gates_learner", "writer_backpressure_is_contract", "bounds_replay_ratio"),
            "what the composition check needs from a flow control")
        register_builtin(cls, FlowControl)

    @abstractmethod
    def writer_may_claim(self, table: SlotTable, claim_transitions: int) -> bool:
        """May a writer reserve ``claim_transitions`` more transitions now?"""

    @abstractmethod
    def learner_may_draw(self, table: SlotTable, draw_transitions: int,
                         within: Optional[slice]) -> bool:
        """May the learner draw ``draw_transitions`` from ``within`` now?"""

    def validate_composition(self, *, consumer_granularity: str | None,
                             retention: Retention) -> None:
        """Reject plugin-specific combinations before binding. Default: no constraints."""

    def validate_intake(self, *, required_slots: int, round_slots: int) -> None:
        """Check whether the writer can reach the host's first legal draw.

        Hosts include shard placement, pending tails and required context in
        ``required_slots``. Ungated flows need no additional intake check.
        """

    def validate_refill(self, *, required_slots: int, round_slots: int,
                        retention: Retention) -> None:
        """Check a whole-horizon intake after consume can retire resident data.

        The host includes shard placement in ``required_slots``, as for startup
        intake. This is a bind-time check, separate from per-claim pacing.
        Ungated flows need no additional refill check.
        """
