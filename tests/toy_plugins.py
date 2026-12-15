"""Third-party-shaped buffer plugins, one per family, living outside dex_rl.

They exist to prove the extension contract: a user subclasses the family's
ABC anywhere importable, declares what the composition check reads, and names
the class by dotted path in the config. Nothing in dex_rl knows these exist.
"""
from __future__ import annotations

import numpy as np

from dex_rl.core.flow_control import FlowControl
from dex_rl.core.replay_sampler import ReplaySampler, Requirements
from dex_rl.core.retention import READ_MODES, Retention
from dex_rl.buffers.slot_view import SlotView
from dex_rl.core.buffer import NotEnoughUnits


class ToyRetention(Retention):
    """Free a slot once its version is at least ``versions_behind`` behind the
    newest complete one — the retention a user might write for 'keep this
    policy's and the previous one's data only'. Never recycles."""

    retains = True
    has_victim_rule = False
    legal_reads = READ_MODES
    frees_at_consume = True
    frees_on_draw = False

    def __init__(self, versions_behind: int) -> None:
        self.versions_behind = int(versions_behind)

    def frees(self, slots: np.ndarray, table) -> np.ndarray:
        complete = table.complete_mask()
        if not complete.any():
            return np.empty(0, dtype=np.int64)
        newest = int(table.version[complete].max())
        stale = complete & (table.lease == 0) & (table.version <= newest - self.versions_behind)
        return np.flatnonzero(stale)


class ToyFlow(FlowControl):
    """Writer back-pressure only: never more than ``max_ahead`` transitions
    inserted beyond what has been trained."""

    gates_learner = False
    writer_backpressure_is_contract = True
    bounds_replay_ratio = False

    def __init__(self, max_ahead: int) -> None:
        self.max_ahead = int(max_ahead)

    def writer_may_claim(self, table, claim_transitions: int) -> bool:
        c = table.counters
        return c.inserted + claim_transitions - c.trained <= self.max_ahead

    def learner_may_draw(self, table, draw_transitions: int, within) -> bool:
        return True


class ToyStrategy(ReplaySampler):
    """Newest-first window anchors: every draw comes from the most recently
    claimed complete units."""

    requirements = Requirements(granularity="window", rotates_pool=True,
                                needs_columns=frozenset({"claim_seq"}), needs_retained_pool=True)

    def __init__(self, newest: int) -> None:
        self.newest = int(newest)

    def select(self, view: SlotView, count: int, rng: np.random.Generator) -> np.ndarray:
        pool = view.drawable()
        if pool.size == 0:
            raise NotEnoughUnits("ToyStrategy: nothing complete")
        newest = pool[np.argsort(-view.claim_seq[pool], kind="stable")][:self.newest]
        return rng.choice(newest, size=count, replace=True)
