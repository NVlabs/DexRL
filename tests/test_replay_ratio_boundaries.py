"""ReplayRatio at its boundaries: seed→steady, exact fill, over-fill, and the
one precondition of "a wedge is impossible" — a draw must fit in two slacks.

The earlier deadlock lived here (a post-claim gate that never admitted the
first claim). These pin the current gate arithmetic exactly, over the targets
and tolerances the shipped configs and their comments use.
"""
import math

import pytest

from dex_rl.buffers.flow import ReplayRatio
from dex_rl.buffers.retention import RecycleOldest
from dex_rl.buffers.slot_table import ReplayRules, SlotTable

pytestmark = pytest.mark.replay_buffer
N, T = 4, 3
ROUND = N * T


def _table(target, tolerance, rounds=8):
    flow = ReplayRatio(target=float(target), tolerance_rounds=tolerance)
    return SlotTable(rounds * N, horizon=T, replay_rules=ReplayRules(retention=RecycleOldest(), flow=flow),
                     round_slots=N), flow


def _state(tab, inserted_rounds, trained_rounds):
    tab.counters.inserted = int(inserted_rounds * ROUND)
    tab.counters.trained = int(trained_rounds * ROUND)


def test_intake_must_fit_the_guaranteed_seed_before_collection() -> None:
    flow = ReplayRatio(target=1.0, tolerance_rounds=1)
    with pytest.raises(ValueError, match="ReplayRatio.*seed.*1250.*256"):
        flow.validate_intake(required_slots=1250, round_slots=256)
    flow.validate_intake(required_slots=256, round_slots=256)
    ReplayRatio(target=5.0, tolerance_rounds=1).validate_intake(required_slots=1250, round_slots=256)


@pytest.mark.parametrize("target", [0.5, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("tolerance", [1, 2])
def test_seed_phase_ends_after_exactly_ceil_target_rounds(target, tolerance):
    tab, flow = _table(target, tolerance)
    seed_rounds = math.ceil(target)
    for r in range(seed_rounds):
        _state(tab, r, 0)
        assert tab.writer_may_claim(ROUND), f"seed claim {r} refused"
    # first steady-state claim, nothing trained yet: admitted iff the debt fits the slack
    _state(tab, seed_rounds, 0)
    debt_rounds = seed_rounds * target
    assert tab.writer_may_claim(ROUND) is (debt_rounds <= tolerance)
    assert flow.seed_transitions(tab) == seed_rounds * ROUND


@pytest.mark.parametrize("target", [0.5, 1.0, 2.0, 3.0])
def test_exact_fill_is_admitted_and_one_transition_past_it_is_not(target):
    tab, flow = _table(target, tolerance=1)
    slack = ROUND
    inserted = 6
    # writer: debt == slack admits; debt == slack + 1 transition refuses
    _state(tab, inserted, 0)
    tab.counters.trained = int(inserted * ROUND * target - slack)
    assert tab.writer_may_claim(ROUND)
    tab.counters.trained -= 1
    assert not tab.writer_may_claim(ROUND)
    # learner: trained + draw == inserted·t + slack admits; one past refuses
    tab.counters.trained = int(inserted * ROUND * target + slack - ROUND)
    assert tab.learner_may_draw(ROUND)
    tab.counters.trained += 1
    assert not tab.learner_may_draw(ROUND)


@pytest.mark.parametrize("target", [0.5, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("tolerance", [1, 2])
def test_gates_overlap_for_every_state_when_one_draw_fits_two_slacks(target, tolerance):
    """No (inserted, trained) state in steady phase blocks BOTH gates when the
    learner's draw is at most 2·slack — a wedge needs both."""
    tab, flow = _table(target, tolerance)
    draw = 2 * tolerance * ROUND                      # the largest draw the bound admits
    seed = math.ceil(target)
    for inserted in range(seed, seed + 12):
        for trained_t in range(0, int(inserted * ROUND * target) + 4 * ROUND):
            tab.counters.inserted = inserted * ROUND
            tab.counters.trained = trained_t
            assert tab.writer_may_claim(ROUND) or tab.learner_may_draw(draw), \
                f"wedge at inserted={inserted} rounds, trained={trained_t}"


def test_a_draw_larger_than_two_slacks_fails_loud_instead_of_wedging():
    tab, flow = _table(1.0, tolerance=1)
    _state(tab, 3, 0)
    assert tab.learner_may_draw(2 * ROUND) in (True, False)          # at the bound: a normal answer
    with pytest.raises(ValueError, match=r"at most 2·tolerance_rounds·round = 24 .*Raise tolerance_rounds to at least 2"):
        tab.learner_may_draw(2 * ROUND + 1)
    # …and the state that would have wedged: writer blocked AND learner blocked
    big = 3 * ROUND
    tab.counters.inserted, tab.counters.trained = 6 * ROUND, 6 * ROUND - ROUND - 1   # debt > slack
    assert not tab.writer_may_claim(ROUND)
    with pytest.raises(ValueError):
        tab.learner_may_draw(big)


def test_greedy_pair_at_tolerance_one_never_wedges_for_the_shipped_target_grid():
    for target in (0.5, 1.0, 2.0, 3.0, 8.0):
        tab, flow = _table(target, tolerance=1, rounds=16)
        inserted = trained = 0
        for _ in range(500):
            if tab.writer_may_claim(ROUND):
                inserted += 1
                tab.counters.inserted = inserted * ROUND
            elif tab.learner_may_draw(ROUND):
                trained += 1
                tab.counters.trained = trained * ROUND
            else:
                pytest.fail(f"target={target}: wedged at inserted={inserted} trained={trained}")
        assert inserted > 0 and trained > 0
        assert abs(trained / inserted - target) < target * 0.25 + 0.5
