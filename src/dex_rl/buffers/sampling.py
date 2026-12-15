"""Replay samplers — the ``algo_cfg.replay.sampling`` block.

Each sampler selects resident units from CPU :class:`SlotView` metadata under
the host's allocator lock. Its inherited ``window_starts`` hook chooses
default/trailing rows using Torch on the payload device after selection. Hosts
own the gather and read lifetime, so the same sampler drives both.

``OldestFirst`` supplies whole-horizon FIFO for on-policy training. A host
without an explicit sampler uses its storage-native FIFO order.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np

from dex_rl.buffers.slot_view import SlotView
from dex_rl.core.buffer import NotEnoughUnits
from dex_rl.core.plugin import build_plugin
from dex_rl.core.replay_sampler import ReplaySampler, Requirements

_EPS = 1e-9  # keeps a zero-priority unit drawable, never a zero-probability row


def _need(pool: np.ndarray, count: int, what: str) -> None:
    """Raise ``NotEnoughUnits`` naming the sampler when ``pool`` cannot supply ``count``."""
    if pool.size < count:
        raise NotEnoughUnits(f"{what}: {pool.size} unit(s) available, {count} requested")


# ---------------------------------------------------------------------------
# Window granularity — anchors, with replacement
# ---------------------------------------------------------------------------

class UniformWindows(ReplaySampler):
    """iid anchors WITH replacement — a unit appears as often as chance puts it
    there. The per-draw default for a replay learner. Distinct
    from the slot-granular :class:`UniformReplay`, which draws units without
    replacement so each appears at most once per batch."""

    requirements = Requirements(granularity="window", rotates_pool=True, needs_retained_pool=True)

    def select(self, view: SlotView, count: int, rng: np.random.Generator) -> np.ndarray:
        """Uniform anchors with replacement from the drawable pool; one drawable unit
        suffices, not ``count``."""
        pool = view.drawable()
        _need(pool, 1, "UniformWindows")
        return rng.choice(pool, size=count, replace=True)


class PrioritizedWindows(ReplaySampler):
    """Anchors with replacement, weighted by ``priority ** alpha`` (PER)."""

    requirements = Requirements(granularity="window", rotates_pool=True,
                                needs_columns=frozenset({"priority"}), needs_retained_pool=True)

    def __init__(self, alpha: float) -> None:
        """Bind the PER exponent ``alpha`` (> 0): 1 is proportional prioritization, smaller
        values flatten the draw toward uniform."""
        self.alpha = _positive("alpha", alpha)

    def select(self, view: SlotView, count: int, rng: np.random.Generator) -> np.ndarray:
        """Anchors with replacement, weighted by ``priority ** alpha`` over the drawable pool."""
        pool = view.drawable()
        _need(pool, 1, "PrioritizedWindows")
        return rng.choice(pool, size=count, replace=True,
                          p=_priority_weights(view, pool, self.alpha))


# ---------------------------------------------------------------------------
# Slot granularity — whole units, without replacement
# ---------------------------------------------------------------------------

class UniformReplay(ReplaySampler):
    """Uniform over complete units WITHOUT replacement — a unit appears at most
    once per batch, so release and lease bookkeeping stay index-set based."""

    requirements = Requirements(granularity="slot", rotates_pool=True, needs_retained_pool=True)

    def select(self, view: SlotView, count: int, rng: np.random.Generator) -> np.ndarray:
        """``count`` distinct drawable units, uniformly."""
        pool = view.drawable()
        _need(pool, count, "UniformReplay")
        return rng.choice(pool, size=count, replace=False)


class Prioritized(ReplaySampler):
    """Units without replacement, weighted by ``priority ** alpha`` (PER)."""

    requirements = Requirements(granularity="slot", rotates_pool=True,
                                needs_columns=frozenset({"priority"}), needs_retained_pool=True)

    def __init__(self, alpha: float) -> None:
        """Bind the PER exponent ``alpha`` (> 0): 1 is proportional prioritization, smaller
        values flatten the draw toward uniform."""
        self.alpha = _positive("alpha", alpha)

    def select(self, view: SlotView, count: int, rng: np.random.Generator) -> np.ndarray:
        """``count`` distinct drawable units, weighted by ``priority ** alpha``."""
        pool = view.drawable()
        _need(pool, count, "Prioritized")
        return rng.choice(pool, size=count, replace=False,
                          p=_priority_weights(view, pool, self.alpha))


class OldestFirst(ReplaySampler):
    """Whole units in claim order, oldest first — storage-order FIFO, the
    whole-horizon default under :class:`~dex_rl.buffers.retention.FreeAfterUse`,
    where every complete unit is untrained and this is exactly the on-policy
    read. It declares ``rotates_pool=False``: over a pool nothing frees it
    re-selects the same oldest unit forever while fresh rounds go unread, so
    the composition check refuses it with a retaining replay rule —
    :class:`LeastTrainedFirst` is the whole-horizon strategy there."""

    requirements = Requirements(granularity="slot", rotates_pool=False,
                                needs_columns=frozenset({"claim_seq"}))

    def select(self, view: SlotView, count: int, rng: np.random.Generator) -> np.ndarray:
        """The ``count`` drawable units with the smallest ``claim_seq``, in claim order."""
        pool = view.drawable()
        _need(pool, count, "OldestFirst")
        return pool[np.argsort(view.claim_seq[pool], kind="stable")[:count]]


class LeastTrainedFirst(ReplaySampler):
    """Whole units, the least-trained first and the oldest claim among equals:
    coverage-driven whole-horizon reads over a retained pool. Pure FIFO would
    re-read the oldest unit forever once nothing frees; this walks the pool."""

    requirements = Requirements(granularity="slot", rotates_pool=True,
                                needs_columns=frozenset({"times_trained", "claim_seq"}),
                                needs_retained_pool=True)

    def select(self, view: SlotView, count: int, rng: np.random.Generator) -> np.ndarray:
        """The ``count`` drawable units with the fewest reads, oldest claim first among equals."""
        pool = view.drawable()
        _need(pool, count, "LeastTrainedFirst")
        order = np.lexsort((view.claim_seq[pool], view.times_trained[pool]))
        return pool[order[:count]]


class VersionWindow(ReplaySampler):
    """Only units within ``max_version_gap`` of the pool's newest version,
    freshest version first; older claim order breaks ties. Bounds staleness
    without a learner-side correction."""

    requirements = Requirements(granularity="slot", rotates_pool=True,
                                needs_columns=frozenset({"version", "claim_seq"}),
                                gates_learner=True, expires_units=True)

    def __init__(self, max_version_gap: int) -> None:
        """Bind ``max_version_gap`` (a non-negative int), the staleness bound in policy versions."""
        if int(max_version_gap) != max_version_gap or max_version_gap < 0:
            raise ValueError(f"max_version_gap must be a non-negative int, got {max_version_gap!r}")
        self.max_version_gap = int(max_version_gap)

    def selectable(self, view: SlotView) -> np.ndarray:
        """Complete units within ``max_version_gap`` of the newest; a unit that
        has fallen behind is dead data and the writer may recycle it unread."""
        free = view.drawable_mask()
        if not view.complete.any():
            return free
        return free & (view.version >= view.version_now() - self.max_version_gap)

    def select(self, view: SlotView, count: int, rng: np.random.Generator) -> np.ndarray:
        """The ``count`` selectable units, freshest version first, oldest claim among equals."""
        pool = np.flatnonzero(self.selectable(view))
        _need(pool, count, "VersionWindow")
        order = np.lexsort((view.claim_seq[pool], -view.version[pool]))
        return pool[order[:count]]


class MixedFreshReplay(ReplaySampler):
    """A guaranteed MINIMUM fraction of never-trained units, oldest first; the
    remainder uniform from already-trained units AS AVAILABLE, with fresh units
    covering any replay shortfall. Bootstraps before a replay pool exists and
    degrades to plain FIFO when nothing is retained."""

    requirements = Requirements(granularity="slot", rotates_pool=True,
                                needs_columns=frozenset({"times_trained", "claim_seq"}),
                                needs_retained_pool=True, gates_learner=True)

    def __init__(self, fresh_fraction: float) -> None:
        """Bind ``fresh_fraction`` in ``[0, 1]``, the guaranteed minimum share of never-trained
        units per batch."""
        if not 0.0 <= fresh_fraction <= 1.0:
            raise ValueError(f"fresh_fraction must be in [0, 1], got {fresh_fraction!r}")
        self.fresh_fraction = float(fresh_fraction)

    def select(self, view: SlotView, count: int, rng: np.random.Generator) -> np.ndarray:
        """Oldest fresh units for at least ``fresh_fraction`` of ``count``, the rest uniform from
        trained units as available; fresh units cover any replay shortfall."""
        trained = view.times_trained > 0
        free = view.drawable_mask()
        fresh = np.flatnonzero(free & ~trained)
        replay = np.flatnonzero(free & trained)
        n_replay = min(count - int(round(count * self.fresh_fraction)), replay.size)
        n_fresh = count - n_replay
        _need(fresh, n_fresh, "MixedFreshReplay (fresh units)")
        chosen = fresh[np.argsort(view.claim_seq[fresh], kind="stable")][:n_fresh]
        if n_replay:
            chosen = np.concatenate([chosen, rng.choice(replay, size=n_replay, replace=False)])
        return chosen


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def _positive(name: str, value: float) -> float:
    """Validate a strictly positive constructor argument and return it as ``float``."""
    if not value > 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return float(value)


def _priority_weights(view: SlotView, pool: np.ndarray, alpha: float) -> np.ndarray:
    """Normalized ``priority ** alpha`` over ``pool``; ``_EPS`` keeps a zero-priority unit
    drawable rather than a zero-probability row."""
    w = np.power(view.priority[pool].astype(np.float64), alpha) + _EPS
    return w / w.sum()


def build_strategy(cfg: Optional[Union[str, Dict[str, Any]]], *, granularity: str) -> ReplaySampler:
    """Construct the sampler for ``algo_cfg.replay.sampling``.

    ``type`` names a :class:`ReplaySampler` — a bare built-in name
    (``UniformWindows``, ``LeastTrainedFirst``, …) or a third-party dotted path —
    through :func:`~dex_rl.core.plugin.build_plugin`; every other key is a
    constructor kwarg. The name is required: the algorithm's ``REPLAY_DEFAULTS``
    (top of its ``algo.py``) is the one place a default sampler comes from, and
    ``Algorithm.resolve_replay_config`` has filled it before this runs. A strategy
    declaring the other granularity is refused here, before any data is collected.
    """
    if granularity not in ("window", "slot"):
        raise ValueError(f"granularity must be 'window' or 'slot', got {granularity!r}")
    if not cfg:
        raise ValueError(
            "algo_cfg.replay.sampling is unset: resolve the block through the algorithm's "
            "REPLAY_DEFAULTS (Algorithm.resolve_replay_config) before building the sampler.")
    strategy = build_plugin(cfg, base=ReplaySampler, default=UniformWindows, block="algo_cfg.replay.sampling")
    declared = strategy.requirements.granularity
    if declared != granularity:
        raise ValueError(
            f"algo_cfg.replay.sampling: {type(strategy).__name__} draws at {declared!r} "
            f"granularity but this algorithm consumes {granularity!r} draws.")
    return strategy
