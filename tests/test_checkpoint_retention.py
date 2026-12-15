"""Periodic checkpoints are pruned to ``keep_last``; ``best_*`` always kept.

Regression: without retention, ``last_*_ep_N_rew_X.pth`` accrued one full
checkpoint per ``save_interval`` and never got overwritten, filling the
pod's ephemeral storage (400Gi evictions on long teacher runs).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from dex_rl.config import EvaluationConfig
from dex_rl.utils.checkpoint import REWARD_METRIC_KEY, CheckpointManager
from dex_rl.utils.training import default_train_loop
from tests.training_fixtures import (
    _FakeAlgorithm,
    _FakeDistributedContext,
    _FakeLogger,
    _FakeTrainingCollector,
    _run_config,
)


class _StubAlgo:
    device = "cpu"

    def checkpoint_state(self):
        return {"w": 0}


def _run(tmp_path, **kw):
    m = CheckpointManager(str(tmp_path), "exp", save_interval=1, **kw)
    for u in range(5):
        m.step(u, {REWARD_METRIC_KEY: float(u)}, _StubAlgo())
    return sorted(tmp_path.glob("last_exp_ep_*.pth"))


def test_keep_last_prunes_to_n(tmp_path):
    assert len(_run(tmp_path, keep_last=2)) == 2


def test_keep_last_zero_keeps_all(tmp_path):
    assert len(_run(tmp_path, keep_last=0)) == 5


def test_best_is_never_pruned(tmp_path):
    # Strictly increasing reward → best updates each step; keep_last=1 prunes
    # periodics but best_exp.pth (different prefix) must survive.
    lasts = _run(tmp_path, keep_last=1, save_best=True, save_best_after=0)
    assert len(lasts) == 1
    assert (tmp_path / "best_exp.pth").exists()


def test_pruning_guard_preserves_periodic_and_final_files_until_released(tmp_path: Path) -> None:
    paused = False

    @contextmanager
    def pruning_guard() -> Iterator[bool]:
        yield not paused

    manager = CheckpointManager(
        str(tmp_path), "exp", save_interval=1, keep_last=1, pruning_guard=pruning_guard
    )
    first = manager.step(0, {}, _StubAlgo())
    paused = True
    second = manager.step(1, {}, _StubAlgo())
    final = manager.save_final(3, _StubAlgo())
    assert manager.prune_periodic() == [1, 2, 3]
    for path in (first, second, final):
        assert Path(path).exists()
        assert torch.load(path, weights_only=False)["w"] == 0

    paused = False
    latest = manager.step(3, {}, _StubAlgo())
    assert manager.prune_periodic() == [4]
    assert list(tmp_path.glob("last_*.pth")) == [Path(latest)]


def test_periodic_filename_keeps_last_observed_reward_without_reusing_it_for_best(
    tmp_path: Path,
) -> None:
    manager = CheckpointManager(
        str(tmp_path), "exp", save_interval=3, save_best=True, save_best_after=2
    )
    manager.step(0, {REWARD_METRIC_KEY: 7.5}, _StubAlgo())
    manager.step(1, {}, _StubAlgo())
    path = manager.step(2, {}, _StubAlgo())
    assert path.endswith("_rew_7.5000.pth")
    assert manager.best_scores == {}
    assert not (tmp_path / "best_exp.pth").exists()


def test_periodic_filename_retains_observed_zero_after_selection_restore(tmp_path: Path) -> None:
    manager = CheckpointManager(str(tmp_path / "old"), "exp", save_interval=2)
    manager.prepare_step(0, {REWARD_METRIC_KEY: 0.0})
    resumed = CheckpointManager(str(tmp_path / "new"), "exp", save_interval=2)
    resumed.restore_selection_state(manager.selection_state())
    path = resumed.step(1, {}, _StubAlgo())
    assert path.endswith("_rew_0.0000.pth")


def test_periodic_filename_has_no_reward_before_first_finished_episode(tmp_path: Path) -> None:
    manager = CheckpointManager(str(tmp_path), "exp", save_interval=1)
    assert manager.step(0, {}, _StubAlgo()).endswith("_rew_nan.pth")


def test_explicit_nan_replaces_cached_filename_reward_until_a_finite_observation(
    tmp_path: Path,
) -> None:
    manager = CheckpointManager(str(tmp_path), "exp", save_interval=1)
    assert manager.step(0, {REWARD_METRIC_KEY: 7.5}, _StubAlgo()).endswith("_rew_7.5000.pth")
    assert manager.step(1, {REWARD_METRIC_KEY: float("nan")}, _StubAlgo()).endswith("_rew_nan.pth")
    assert manager.step(2, {}, _StubAlgo()).endswith("_rew_nan.pth")
    assert manager.step(3, {REWARD_METRIC_KEY: 0.0}, _StubAlgo()).endswith("_rew_0.0000.pth")


@pytest.mark.parametrize("recover", [False, True])
@pytest.mark.parametrize("save_interval", [1, 100])
def test_training_loop_keeps_nan_distinct_from_no_finished_episodes(
    tmp_path: Path, recover: bool, save_interval: int
) -> None:
    rewards = [7.5, None, float("nan"), None]
    if recover:
        rewards.append(0.0)

    class Collector(_FakeTrainingCollector):
        def __iter__(self) -> Iterator[None]:
            for reward in rewards:
                self.completed_episode_count = int(reward is not None)
                # LocalCollector retains the previous mean when no episode finishes.
                if reward is not None:
                    self.mean_episode_reward = reward
                yield

    class Algorithm(_FakeAlgorithm):
        def checkpoint_state(self) -> dict[str, int]:
            return {"updates": self.update_calls}

    manager = CheckpointManager(
        str(tmp_path),
        "exp",
        save_interval=save_interval,
        keep_last=0,
        save_best=True,
        save_best_after=1,
    )
    exp = _run_config(num_updates=len(rewards))
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    logger = _FakeLogger()
    default_train_loop(
        collector=Collector(),
        algo=Algorithm(),
        dist_ctx=_FakeDistributedContext(),
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=logger,
        ckpt_mgr=manager,
    )

    assert logger.records[0][1][REWARD_METRIC_KEY] == 7.5
    assert logger.records[0][1]["Env/ep_len_mean"] == 10.0
    assert REWARD_METRIC_KEY not in logger.records[1][1]
    assert "Env/ep_len_mean" not in logger.records[1][1]
    assert math.isnan(logger.records[2][1][REWARD_METRIC_KEY])
    assert logger.records[2][1]["Env/ep_len_mean"] == 10.0
    assert REWARD_METRIC_KEY not in logger.records[3][1]
    assert "Env/ep_len_mean" not in logger.records[3][1]
    if save_interval == 1:
        for epoch, reward in enumerate(["7.5000", "7.5000", "nan", "nan"], start=1):
            assert (tmp_path / f"last_exp_ep_{epoch}_rew_{reward}.pth").exists()
    terminal = "last_exp_ep_5_rew_0.0000.pth" if recover else "last_exp_ep_4_rew_nan.pth"
    assert (tmp_path / "final_checkpoint.txt").read_text().strip() == terminal
    best = tmp_path / "best_exp.pth"
    if recover:
        assert manager.best_scores == {"": 0.0}
        assert torch.load(best, weights_only=False)["updates"] == 5
    else:
        assert manager.best_scores == {}
        assert not best.exists()
