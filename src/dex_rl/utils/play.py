"""Shared evaluation helpers for play / eval scripts.

The caller owns env construction and policy loading;
this module owns the rollout loop, episode bookkeeping, and the
per-episode + final summary print.

Policy inference is delegated to :class:`PolicyRuntime`, and environment
interaction to :class:`EvaluationRunner`. This module adds standalone-play
progress and summary output around those shared components.

Env contract — gym-style, returning per-env tensors::

    obs, info                      = env.reset()
    obs, reward, term, trunc, info = env.step(action)

The runtime applies policy-side observation and action clipping. A
:class:`TrainingEnv` wrapper can still provide observation selection and the
same environment-side clipping used during training.
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np

from dex_rl.core.vec_env import VecEnv
from dex_rl.utils.evaluation import EvaluationProgress, EvaluationRunner
from dex_rl.utils.policy_runtime import PolicyRuntime

if TYPE_CHECKING:
    from isaaclab.visualizers.base_visualizer import BaseVisualizer


def _resolved_headless(viewer: BaseVisualizer) -> bool:
    """A viewer's effective rendering mode after initialization.

    Newton and Kit viewers may resolve to offscreen rendering at runtime (no DISPLAY,
    ``HEADLESS=1``) without changing ``cfg.headless``; they record the outcome in
    ``_runtime_headless``. ``headless`` is optional on native configs (e.g. browser sinks).
    """
    return bool(getattr(viewer.cfg, "headless", False)) or bool(
        getattr(viewer, "_runtime_headless", False)
    )


def interactive_viewers(
    visualizers: Sequence[BaseVisualizer], *, kit_has_gui: bool,
) -> tuple[BaseVisualizer, ...]:
    """Exclude viewers rendering offscreen and Kit instances without a runtime GUI."""
    from isaaclab_visualizers.kit.kit_visualizer import KitVisualizer

    return tuple(
        viewer for viewer in visualizers
        if not _resolved_headless(viewer)
        and (not isinstance(viewer, KitVisualizer) or kit_has_gui)
    )


# ---------------------------------------------------------------------------
# ANSI color helpers — auto-disabled when stdout isn't a TTY.
# ---------------------------------------------------------------------------

def _a(code: str) -> str:
    return f"\033[{code}m" if sys.stdout.isatty() else ""

R, B, D                        = _a("0"),  _a("1"),  _a("2")
RED, GRN, YLW, CYN, MAG        = _a("31"), _a("32"), _a("33"), _a("36"), _a("35")
BGRN, BCYN                     = _a("1;32"), _a("1;36")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run_evaluation(
    runtime: PolicyRuntime,
    env: VecEnv,
    *,
    num_envs: int,
    device: str,
    num_episodes: int = 0,
    max_steps: int = 0,
    track_keys: Optional[List[str]] = None,
    should_continue: Callable[[], bool] | None = None,
) -> Tuple[List[float], dict, int]:
    """Run a policy on an env, collecting episode-level stats.

    Args:
        runtime:       Shared policy inference runtime.
        env:           gym-style; reset/step return obs dicts the runtime
                       can consume directly.
        num_envs:      Parallel envs (used for return-tensor sizing).
        device:        Torch device for the per-env reward accumulator.
        num_episodes:  Stop after this many completed episodes (0 = no cap).
        max_steps:     Stop after this many env-steps (0 = no cap).
        track_keys:    ``info`` keys to accumulate per-episode (mean over
                       finished envs).  ``[]`` auto-detects from the first
                       ``info["episode"]`` / ``info["log"]`` block.
        should_continue: Optional liveness check before each vector step;
                         required when neither episode nor step limit is set.

    Returns:
        ``(returns, sum_extras, step)``.  ``returns`` is the list of
        per-episode total rewards; ``sum_extras`` accumulates tracked
        info values (divide by ``len(returns)`` for the mean); ``step``
        is the total env-step count.
    """

    def print_progress(progress: EvaluationProgress) -> None:
        if progress.completed_returns.numel() == 0:
            return

        completed_count = progress.completed_returns.numel()
        extras = progress.tracked_episode_sums
        extras_str = (
            "  ".join(
                f"{D}{key}:{R} "
                f"{CYN}{extras[key] / progress.completed_episode_count:.3f}{R}"
                for key in sorted(extras)
            )
            if extras
            else ""
        )
        per_env = sorted(progress.completed_returns.tolist(), reverse=True)
        print(
            f"  {D}[{progress.completed_episode_count:>4d}]{R}  "
            f"{D}rew:{R} {BGRN}{progress.completed_returns.mean().item():>9.1f}{R}  "
            f"{D}done:{R} {CYN}{completed_count}{R}  {extras_str}  "
            f"{D}per_env(top5):{R} "
            f"{' '.join(f'{reward:+.0f}' for reward in per_env[:5])}  "
            f"{D}(bot5):{R} "
            f"{' '.join(f'{reward:+.0f}' for reward in per_env[-5:])}"
        )

    result = EvaluationRunner(
        runtime,
        env,
        num_envs=num_envs,
        device=device,
    ).run(
        num_episodes=num_episodes,
        max_env_steps=max_steps,
        track_keys=track_keys,
        progress_callback=print_progress,
        should_continue=should_continue,
    )
    if result.stopped_by_callback and (num_episodes > 0 or max_steps > 0):
        print("Stopped early: playback continuation ended (viewer or application closed); "
              "the requested evaluation limit was not reached.")
    return (
        result.episode_returns,
        result.tracked_episode_sums,
        result.env_steps,
    )


# ---------------------------------------------------------------------------
# Header / summary prints
# ---------------------------------------------------------------------------

def print_header(checkpoint: str, task: str, num_envs: int,
                 obs_dim: int, act_dim: int, num_episodes: int) -> None:
    """One-line "what we're evaluating" header."""
    print(f"\n{BCYN}{'─' * 55}{R}")
    print(f"  {D}Checkpoint:{R}  {GRN}{checkpoint}{R}")
    print(f"  {D}Task:{R}        {CYN}{task}{R}")
    print(f"  {D}Obs:{R} {MAG}{obs_dim}{R}  {D}Act:{R} {MAG}{act_dim}{R}  "
          f"{D}Envs:{R} {MAG}{num_envs}{R}  {D}Ep:{R} {MAG}{num_episodes}{R}")
    print(f"{BCYN}{'─' * 55}{R}")


def print_summary(returns: List[float], sum_extras: dict, step: int) -> None:
    """Mean / std / min / max of returns + averaged tracked extras."""
    n = len(returns)
    if n == 0:
        print(f"\n{RED}No episodes completed.{R}")
        return
    arr = np.array(returns)
    print(f"\n{BCYN}{'═' * 55}{R}")
    print(f"  {B}Evaluation{R}  ({n} episodes, {step:,} steps)")
    print(f"  {D}mean:{R} {BGRN}{arr.mean():.2f}{R} ± {arr.std():.2f}"
          f"  {D}min:{R} {YLW}{arr.min():.2f}{R}"
          f"  {D}max:{R} {GRN}{arr.max():.2f}{R}")
    for k in sorted(sum_extras):
        print(f"  {D}{k}:{R} {CYN}{sum_extras[k] / n:.4f}{R}")
    print(f"{BCYN}{'═' * 55}{R}")
