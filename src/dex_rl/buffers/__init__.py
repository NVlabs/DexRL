"""Buffers: one :class:`SlotBuffer`, configured by plugins.

Retention (:mod:`.retention`), flow control (:mod:`.flow`) and sampling
strategies (:mod:`.sampling`) are user-extensible families selected by dotted
``type:`` paths; :mod:`.compose` checks that a chosen set works together.
"""
from dex_rl.core.flow_control import FlowControl
from dex_rl.core.retention import COPY_OUT, READ_MODES, ZERO_COPY, Retention

from .compose import check_composition
from .flow import BUILTIN_FLOWS, MinFreshFraction, NoFlowControl, ReplayRatio
from .retention import BUILTIN_RETENTIONS, FreeAfterUse, KeepKUses, KeepUntilStale, RecycleOldest
from .sampling import build_strategy
from .slot_buffer import SlotBuffer
from .slot_table import ReplayRules, SlotTable, Status

__all__ = [
    "BUILTIN_FLOWS", "BUILTIN_RETENTIONS", "COPY_OUT", "READ_MODES", "ZERO_COPY",
    "FlowControl", "FreeAfterUse", "KeepKUses", "KeepUntilStale", "MinFreshFraction",
    "NoFlowControl", "RecycleOldest", "ReplayRatio", "Retention",
    "SlotBuffer", "ReplayRules", "SlotTable", "Status",
    "build_strategy", "check_composition",
]
