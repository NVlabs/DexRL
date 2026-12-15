"""PrintLogger stays orchestration-agnostic.

It renders only algorithm + sync-collector fields, and appends whatever
``extra_segments`` a caller injects. This is the seam dex_scale uses to add
its async perf/phase metrics without this logger knowing those concepts.
"""
from __future__ import annotations

import contextlib
import io

from dex_rl.utils.logger import PrintLogger

_M = {"Env/ep_rew_mean": 1.0, "Train/lr": 3e-4, "Perf/env_steps": 1000}


def _render(logger, metrics):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        logger.log(metrics, step=1)
    return buf.getvalue()


def test_no_async_orchestration_fields_without_a_segment():
    """Async keys present but NO segment → logger must not render them (the
    leak we removed: learner_fps/backlog/idle/stale were hardcoded here)."""
    out = _render(PrintLogger(num_updates=10),
                  {**_M, "Perf/learner_fps": 5000.0, "Perf/backlog_batches": 2.0,
                   "Perf/t_iteration_ms": 5.0})
    assert "learner_fps" not in out
    assert "backlog" not in out
    assert "phases" not in out


def test_appends_extra_segment_output():
    out = _render(PrintLogger(num_updates=10,
                              extra_segments=[lambda m: "  <<SENTINEL>>"]), _M)
    assert "<<SENTINEL>>" in out


def test_segment_receives_metrics_only():
    """The hook passes only the metrics dict — nothing logger-internal (e.g. no
    color palette) — so callers can't couple to this logger's internals."""
    seen = {}

    def seg(metrics):
        seen["m"] = metrics
        return ""

    _render(PrintLogger(extra_segments=[seg]), _M)
    assert seen["m"] is not None and "Env/ep_rew_mean" in seen["m"]


def test_sync_collector_fps_still_rendered():
    """The sync collector path (fps_rollout/total) is dex_rl-native and stays."""
    out = _render(PrintLogger(), {**_M, "Perf/fps_rollout": 1000.0,
                                  "Perf/fps_total": 2000.0})
    assert "rollout:" in out and "total:" in out
