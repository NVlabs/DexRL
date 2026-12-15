"""Composition delegates plugin-specific constraints to the flow contract."""

import pytest

from dex_rl.buffers.compose import check_composition
from dex_rl.buffers.flow import NoFlowControl
from dex_rl.buffers.slot_table import ReplayRules


class RejectSingleUse(NoFlowControl):
    def validate_composition(self, *, consumer_granularity, retention):
        if not retention.retains:
            raise ValueError("custom flow requires retained data")


def test_custom_flow_validates_composition_without_host_type_checks():
    with pytest.raises(ValueError, match="custom flow requires retained data"):
        check_composition(
            strategy=None, replay_rules=ReplayRules(flow=RejectSingleUse()),
            learner_read="zero_copy", consumer_granularity="slot")
