"""Plateau detection on the periodic evaluation metric (``evaluation.early_stop``)."""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping

from dex_rl.config import EarlyStopConfig


class EarlyStopMonitor:
    """Decide, after each evaluation, whether the run has plateaued.

    Fed the training loop's full per-update metrics dict (training ``Info/``
    keys plus the just-merged ``Eval/`` keys), so the gate reads the training
    metric and the criterion reads the evaluation metric from one source.
    Evaluation metrics arrive cross-rank reduced; the gate metric is
    rank-local, so it goes through ``reduce_scalar`` (the distributed
    context's mean) before the comparison — every rank then sees the same
    inputs and reaches the same verdict. The gate is sticky: once the
    training metric has reached ``gate.min`` the curriculum is treated as
    finished for the rest of the run.
    """

    def __init__(self, cfg: EarlyStopConfig, *,
                 reduce_scalar: Callable[[float], float]) -> None:
        self.cfg = cfg
        self._reduce_scalar = reduce_scalar
        self.history: list[float] = []
        self._gate_open = cfg.gate is None

    @property
    def eval_key(self) -> str:
        return f"Eval/{self.cfg.metric}"

    def state_dict(self) -> dict[str, Any]:
        """What a resumed run needs to continue the plateau judgement."""
        return {"history": list(self.history), "gate_open": self._gate_open}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.history = [float(value) for value in state["history"]]
        self._gate_open = bool(state["gate_open"])

    def observe(self, completed_updates: int, metrics: Mapping[str, Any]) -> str | None:
        """Record this evaluation; return the stop reason once the criterion holds.

        Raises:
            KeyError: if the evaluation metric, or the gate's training metric,
                is missing from *metrics* — a misspelled key must not train to
                the budget silently.
            ValueError: if either value is not finite — a NaN success rate is
                a broken evaluation, not a plateau.
        """
        if self.eval_key not in metrics:
            available = sorted(key for key in metrics if key.startswith("Eval/"))
            raise KeyError(
                f"evaluation.early_stop.metric {self.cfg.metric!r}: {self.eval_key!r} is not "
                f"among the evaluation metrics {available}"
            )
        value = _finite(metrics[self.eval_key], self.eval_key, completed_updates)
        if not self._gate_open:
            assert self.cfg.gate is not None
            gate_key = self.cfg.gate.metric
            # Chunk collectors pair each control mean with its contribution
            # count. Older/single-action metrics retain the rank-mean contract.
            count_key = f"{gate_key}/contributed_controls"
            count = None
            mean_count = None
            if count_key in metrics:
                count = _finite(metrics[count_key], count_key, completed_updates)
                mean_count = self._reduce_scalar(count)
                # Reduce counts before deferring so every rank follows the same
                # collective order, including ranks with no local contribution.
                if mean_count == 0:
                    return None
            if gate_key not in metrics and count != 0:
                raise KeyError(
                    f"evaluation.early_stop.gate.metric {self.cfg.gate.metric!r} is not among "
                    f"the training metrics {sorted(metrics)}"
                )
            local_value = (
                _finite(metrics[gate_key], gate_key, completed_updates) if count != 0 else 0.0
            )
            if count is None:
                gate_value = self._reduce_scalar(local_value)
            else:
                assert mean_count is not None
                gate_value = self._reduce_scalar(local_value * count) / mean_count
            self._gate_open = gate_value >= self.cfg.gate.min
        if not self._gate_open or completed_updates < self.cfg.min_updates:
            return None

        self.history.append(value)
        if len(self.history) <= self.cfg.patience_evals:
            return None
        best = max(self.history)
        threshold = best - self.cfg.min_gain
        first_near_best = next(i for i, past in enumerate(self.history) if past >= threshold)
        plateau = len(self.history) - 1 - first_near_best
        if plateau < self.cfg.patience_evals:
            return None
        return (
            f"{self.eval_key} plateaued at {best:.4f}: first within {self.cfg.min_gain:g} of the "
            f"best at evaluation {first_near_best + 1} of {len(self.history)}, no gain above "
            f"{self.cfg.min_gain:g} in the {plateau} evaluations since"
        )


def _finite(raw: Any, key: str, completed_updates: int) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(
            f"evaluation.early_stop: {key} is {value} after update {completed_updates}; "
            "a non-finite metric means the evaluation is broken, not plateaued"
        )
    return value
