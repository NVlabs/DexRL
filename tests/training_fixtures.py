"""Small host-independent fixtures for training and evaluation tests."""

from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any

import torch

from dex_rl.config import EvaluationConfig, ResolvedEvaluationSchedule
from dex_rl.core.algorithm import Algorithm
from dex_rl.utils.evaluation import EvaluationResult
from dex_rl.utils.training_control import ControlResult, RolloutInfo, StopAction, TrainingController


class _FakeTrainingCollector:
    rollout_horizon = 2
    num_envs = 2

    def __init__(self, *, blank_metrics_on_reset: bool = False) -> None:
        self.train_epochs = 0
        self.reset_calls = 0
        self.close_calls = 0
        self.blank_metrics_on_reset = blank_metrics_on_reset
        self.mean_episode_reward = 1.0
        self.mean_episode_length = 10.0
        self.mean_episode_extras = {"in_success_region": 0.1}
        self.completed_episode_extras = {"true_objective": [0.25, 0.75]}
        self.completed_episode_count = 2
        self.rollout_time = 0.01
        self.rollout_fps = 400.0

    def __iter__(self):
        while True:
            self.train_epochs += 1
            yield

    def reset(self) -> None:
        self.reset_calls += 1
        if self.blank_metrics_on_reset:
            self.mean_episode_reward = float("nan")
            self.mean_episode_length = float("nan")

    def close(self) -> None:
        self.close_calls += 1


class _FakeEvaluationRunner:
    def __init__(self) -> None:
        self.max_env_steps: list[int] = []

    def run(self, *, max_env_steps: int, progress_callback=None) -> EvaluationResult:
        self.max_env_steps.append(max_env_steps)
        if progress_callback is not None:
            progress_callback(SimpleNamespace(env_steps=max_env_steps))
        return EvaluationResult(
            episode_returns=[2.0, 6.0],
            episode_lengths=[10.0, 30.0],
            info_sums={"in_success_region": 4.0},
            info_counts={"in_success_region": 10},
            tracked_episode_sums={},
            env_steps=max_env_steps,
            elapsed_seconds=0.25,
        )


class _FailingEvaluationRunner:
    def run(self, *, max_env_steps: int, progress_callback=None) -> EvaluationResult:
        raise RuntimeError("evaluation failed")


class _FakeEvaluationObserver:
    def __init__(self) -> None:
        self.events: list[tuple[str, int | None]] = []

    def start(self, run_dir: str) -> None:
        self.events.append(("start", None))

    def before_evaluation(self, *, training_epoch: int) -> None:
        self.events.append(("before", training_epoch))

    def after_env_step(self, progress) -> None:
        self.events.append(("step", progress.env_steps))

    def after_evaluation(self, *, training_epoch: int, result: EvaluationResult) -> None:
        self.events.append(("after", training_epoch))

    def close(self) -> None:
        self.events.append(("close", None))


class _FakeAlgorithm(Algorithm):
    def prepare_checkpoint(self):
        pass

    def __init__(self) -> None:
        self.update_calls = 0
        self.close_calls = 0

    def prepare_early_stop_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        return metrics

    def update(self) -> dict[str, float]:
        self.update_calls += 1
        return {"policy_loss": float(self.update_calls), "lr": 1.0e-4}

    def close(self) -> None:
        self.close_calls += 1


def _algorithm_double(**attrs) -> _FakeAlgorithm:
    """An ``Algorithm`` for run_sync_training tests: the declared hooks' defaults plus ``attrs``."""
    algo = _FakeAlgorithm()
    for name, value in {
        "policy": torch.nn.Linear(1, 1),
        "critic": None,
        "aux_heads": None,
        **attrs,
    }.items():
        setattr(algo, name, value)
    return algo


class _FakeDistributedContext:
    world_size = 1
    is_rank0 = True

    def __init__(self) -> None:
        self.close_calls = 0

    def mean_scalar(self, value: float) -> float:
        return value

    def sum_scalar(self, value: float) -> float:
        return value

    def union_strings(self, values: Iterable[str]) -> list[str]:
        return sorted(set(values))

    def any_bool(self, value: bool) -> bool:
        return bool(value)

    def max_int(self, value: int) -> int:
        return value

    def broadcast_object(self, value: Any, src: int = 0) -> Any:
        return value

    def all_gather_object(self, value: Any) -> list[Any]:
        return [value] * self.world_size

    def close(self) -> None:
        self.close_calls += 1


class _FakeNonRank0DistributedContext(_FakeDistributedContext):
    is_rank0 = False


class _FakeCrossRankInfoDistributedContext(_FakeDistributedContext):
    def __init__(self) -> None:
        super().__init__()
        self.union_inputs: list[list[str]] = []
        self.reduction_inputs: list[float] = []
        self.reduction_results = iter([2.0, 8.0, 40.0, 10.0, 4.0, 2.0, 6.0])

    def sum_scalar(self, value: float) -> float:
        self.reduction_inputs.append(value)
        return next(self.reduction_results)

    def union_strings(self, values: Iterable[str]) -> list[str]:
        self.union_inputs.append(sorted(values))
        return ["in_success_region", "rank1_only"]


class _FakeLogger:
    def __init__(self) -> None:
        self.records: list[tuple[int, dict[str, float]]] = []
        self.close_calls = 0

    def log(self, metrics: dict[str, float], step: int) -> None:
        self.records.append((step, dict(metrics)))

    def close(self) -> None:
        self.close_calls += 1


class _FakeCheckpointManager:
    def __init__(self) -> None:
        self.records: list[tuple[int, dict[str, float]]] = []
        self.final_update: int | None = None
        self.periodic_path: str | None = None
        self.written_path: str | None = None
        self.save_best = False
        self.prune_on_save = False
        self.save_interval_transitions = None
        self.keep_last = 1
        self.committed_cursor = 0
        self.selection_revision = 0
        self.pruned = 0

    def prepare_step(self, update: int, metrics: dict[str, float]) -> bool:
        return True

    def step(
        self, update: int, metrics: dict[str, float], algo: _FakeAlgorithm, train_loop_state=None
    ) -> None:
        self.records.append((update, dict(metrics)))
        self.last_train_loop_state = train_loop_state
        if self.periodic_path is not None:
            self.selection_revision += 1
        self.written_path = self.periodic_path
        return self.periodic_path

    def prune_periodic(self) -> list[int]:
        self.pruned += 1
        newest = self.final_update if self.final_update is not None else (self.records[-1][0] + 1 if self.records else None)
        return [] if newest is None else [newest]

    def adopt_committed_cursor(self, k: int) -> None:
        self.committed_cursor = k

    def restore_schedule_state(self, train_loop_state) -> bool:
        return False

    def schedule_digest(self) -> None:
        return None

    def selection_state(self) -> dict[str, int]:
        return {"last_periodic_update": self.records[-1][0] + 1}

    def save_final(self, update: int, algo: _FakeAlgorithm, train_loop_state=None) -> str:
        self.final_update = update
        self.last_train_loop_state = train_loop_state
        self.written_path = f"last_fake_ep_{update}.pth"
        return self.written_path

    def mark_complete(self, path: str) -> None:
        self.marked_path = path


class _FakeTrainingController(TrainingController):
    def __init__(self, *, stop_after_update: int) -> None:
        self.stop_after_update = stop_after_update
        self.updates: list[RolloutInfo] = []
        self.checkpoints: list[tuple[str, int]] = []
        self.close_calls = 0

    def after_rollout(self, rollout: RolloutInfo) -> ControlResult:
        assert rollout.completed_episode_count == len(
            rollout.completed_episode_extras["true_objective"]
        )
        self.updates.append(rollout)
        action = (
            StopAction.STOP_WITHOUT_SAVE
            if rollout.update >= self.stop_after_update
            else StopAction.CONTINUE
        )
        return ControlResult(
            action, {"PBT/objective": sum(rollout.completed_episode_extras["true_objective"])}
        )

    def after_checkpoint(self, checkpoint_path: str, update: int) -> None:
        self.checkpoints.append((checkpoint_path, update))

    def close(self) -> None:
        self.close_calls += 1


class _FakeRolloutController(_FakeTrainingController):
    def __init__(self, *, stop_after_update: int, algo: _FakeAlgorithm) -> None:
        super().__init__(stop_after_update=stop_after_update)
        self.algo = algo
        self.events: list[tuple[str, int, int]] = []

    def after_rollout(self, rollout: RolloutInfo) -> ControlResult:
        result = super().after_rollout(rollout)
        self.events.append(("rollout", rollout.update, self.algo.update_calls))
        return ControlResult(
            result.action,
            {**result.metrics, "PBT/training_env_steps": float(rollout.training_env_steps)},
        )


def _run_config(num_updates: int = 5) -> SimpleNamespace:
    evaluation = EvaluationConfig(
        enabled=True,
        frequency_episodes=0.4,
        duration_episodes=0.6,
    )
    return SimpleNamespace(
        algorithm="ppo",
        algo_cfg={},
        num_updates=num_updates,
        evaluation=evaluation,
        evaluation_schedule=ResolvedEvaluationSchedule.from_config(
            evaluation,
            episode_length_steps=10,
            rollout_horizon=2,
        ),
        score_to_win=None,
    )
