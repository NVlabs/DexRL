"""Whole-horizon replay needs enough pacing credit after retention frees data."""

import numpy as np
import pytest

from dex_rl.buffers.compose import check_composition
from dex_rl.buffers.flow import ReplayRatio
from dex_rl.buffers.retention import KeepKUses, RecycleOldest
from dex_rl.buffers.sampling import LeastTrainedFirst
from dex_rl.buffers.slot_table import ReplayRules, SlotTable
from dex_rl.core.buffer import NotEnoughUnits

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize("target,k", [(2.0, 1), (2.5, 2), (3.0, 2)])
def test_replay_target_cannot_exceed_the_retention_read_limit(target: float, k: int) -> None:
    with pytest.raises(ValueError, match=rf"ReplayRatio.*target={target}.*at most {k}.*reads"):
        check_composition(
            strategy=LeastTrainedFirst(),
            replay_rules=ReplayRules(retention=KeepKUses(k), flow=ReplayRatio(target, 4)),
            learner_read="zero_copy",
            consumer_granularity="slot",
        )


@pytest.mark.parametrize("target,k", [(1.0, 1), (1.5, 2), (2.0, 2), (2.0, 3)])
def test_retention_read_limit_admits_achievable_targets(target: float, k: int) -> None:
    check_composition(
        strategy=LeastTrainedFirst(),
        replay_rules=ReplayRules(retention=KeepKUses(k), flow=ReplayRatio(target, 4)),
        learner_read="zero_copy",
        consumer_granularity="slot",
    )


@pytest.mark.parametrize("tolerance", [1, 2, 3])
def test_seed_coverage_does_not_imply_a_sufficient_steady_state_refill(tolerance: int) -> None:
    flow = ReplayRatio(target=2.0, tolerance_rounds=tolerance)
    flow.validate_intake(required_slots=8192, round_slots=4096)
    with pytest.raises(ValueError, match="refill.*8192.*tolerance_rounds.*at least 4"):
        flow.validate_refill(required_slots=8192, round_slots=4096, retention=KeepKUses(2))


def test_refill_validation_does_not_increase_configured_slack() -> None:
    flow = ReplayRatio(target=2.0, tolerance_rounds=4)
    flow.validate_refill(required_slots=8192, round_slots=4096, retention=KeepKUses(2))
    assert flow.tolerance_rounds == 4


def test_retention_without_consume_retirement_needs_no_refill_allowance() -> None:
    flow = ReplayRatio(target=2.0, tolerance_rounds=1)
    flow.validate_refill(required_slots=8192, round_slots=4096, retention=RecycleOldest())


@pytest.mark.parametrize("learner_read", ["zero_copy", "copy_out"])
@pytest.mark.parametrize("refill_between_reads", [False, True])
def test_validated_budget_keeps_whole_batches_available_after_retirement(
    learner_read: str, refill_between_reads: bool
) -> None:
    flow = ReplayRatio(target=2.0, tolerance_rounds=4)
    retention = KeepKUses(2)
    flow.validate_intake(required_slots=8, round_slots=4)
    flow.validate_refill(required_slots=8, round_slots=4, retention=retention)
    table = SlotTable(
        80,
        horizon=3,
        round_slots=4,
        learner_read=learner_read,
        replay_rules=ReplayRules(retention=retention, flow=flow),
    )
    sampler = LeastTrainedFirst()
    rng = np.random.default_rng(0)
    for update in range(100):
        if update != 1 or refill_between_reads:
            while True:
                try:
                    slots, _ = table.claim_block(1, policy_version=update)
                except NotEnoughUnits:
                    break
                table.complete(slots, policy_version=update)
        slots = table.select_blocks(8, 1, sampler, rng)
        table.acquire(slots)
        table.consume(slots)
    assert table.counters.trained / table.counters.inserted == pytest.approx(2.0, rel=0.03)
