"""Training failures, controller accounting, and resource ownership."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from dex_rl.config import EvaluationConfig, ResolvedEvaluationSchedule, TrainingRunConfig
from dex_rl.utils import training
from dex_rl.utils.distributed import DistributedContext, raise_if_distributed_phase_failed
from dex_rl.utils.training import default_train_loop
from dex_rl.utils.training_control import ControlResult, RolloutInfo, StopAction, TrainingController
from tests.test_early_stop import _cfg as early_stop_config
from tests.test_early_stop import _run_config as early_stop_run_config
from tests.training_fixtures import (
    _algorithm_double,
    _FakeAlgorithm,
    _FakeCheckpointManager,
    _FakeDistributedContext,
    _FakeEvaluationObserver,
    _FakeEvaluationRunner,
    _FakeLogger,
    _FakeRolloutController,
    _FakeTrainingCollector,
    _FakeTrainingController,
    _run_config,
)


def test_default_distributed_loop_agrees_failures_once_per_update() -> None:
    ctx = _FakeDistributedContext()
    ctx.world_size = 2
    ctx.any_bool = Mock(side_effect=lambda value: value)
    exp = _run_config(num_updates=4)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    checkpoints = _FakeCheckpointManager()
    checkpoints.prepare_step = lambda update, metrics: False
    training.default_train_loop(
        collector=_FakeTrainingCollector(),
        algo=_FakeAlgorithm(),
        dist_ctx=ctx,
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=checkpoints,
    )
    # The pending-schedule drain at loop start, one failure agreement per update, and final checkpoint completion.
    assert ctx.any_bool.call_count == 6


@pytest.mark.parametrize("action", [StopAction.STOP_AND_SAVE, StopAction.STOP_WITHOUT_SAVE])
def test_generic_controller_selects_its_final_checkpoint_policy(action: StopAction) -> None:
    class StopController(TrainingController):
        def after_rollout(self, rollout: RolloutInfo) -> ControlResult:
            return ControlResult(action)

    algo = _FakeAlgorithm()
    checkpoints = _FakeCheckpointManager()
    exp = _run_config(num_updates=3)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    training.default_train_loop(
        collector=_FakeTrainingCollector(),
        algo=algo,
        dist_ctx=_FakeDistributedContext(),
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=checkpoints,
        training_controller=StopController(),
    )
    assert algo.update_calls == 1
    if action is StopAction.STOP_AND_SAVE:
        assert [update for update, _ in checkpoints.records] == [0]
        assert checkpoints.final_update == 1
        assert checkpoints.marked_path == "last_fake_ep_1.pth"
    else:
        assert checkpoints.records == []
        assert checkpoints.final_update is None
        assert not hasattr(checkpoints, "marked_path")


@pytest.mark.parametrize(
    "key",
    [
        "Env/ep_rew_mean",
        "Env/ep_len_mean",
        "Perf/fps_total",
        "Perf/env_steps",
        "Loss/policy",
        "Train/lr",
        "Info/in_success_region",
        "Eval/Env/ep_rew_mean",
        "Eval/Info/in_success_region",
        "Train/early_stopped",
    ],
)
@pytest.mark.parametrize("completed_episodes", [True, False])
def test_controller_cannot_replace_framework_metrics(key: str, completed_episodes: bool) -> None:
    collector = _FakeTrainingCollector()
    if not completed_episodes:
        collector.mean_episode_reward = float("nan")
        collector.mean_episode_length = float("nan")
    algo = _FakeAlgorithm()
    controller = _FakeRolloutController(stop_after_update=99, algo=algo)
    controller.after_rollout = lambda rollout: ControlResult(metrics={key: 999.0})
    logger = _FakeLogger()
    checkpoints = _FakeCheckpointManager()
    with pytest.raises(ValueError) as raised:
        training.default_train_loop(
            collector=collector,
            algo=algo,
            dist_ctx=_FakeDistributedContext(),
            exp=_run_config(),
            start_update=0,
            print_logger=None,
            logger=logger,
            ckpt_mgr=checkpoints,
            evaluation_runner=_FakeEvaluationRunner(),
            training_controller=controller,
        )
    assert key in str(raised.value)
    assert type(controller).__name__ in str(raised.value)
    assert logger.records == checkpoints.records == []


@pytest.mark.parametrize(
    "failing_resource",
    [
        "training controller",
        "evaluation observer",
        "collector",
        "algorithm",
        "logger",
        "distributed context",
    ],
)
@pytest.mark.parametrize("training_error_type", [None, ValueError, KeyboardInterrupt])
def test_cleanup_attempts_every_resource_and_preserves_training_error(
    failing_resource: str,
    training_error_type: type[BaseException] | None,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    collector = _FakeTrainingCollector()
    algo = _FakeAlgorithm()
    controller = _FakeRolloutController(stop_after_update=99, algo=algo)
    evaluation_observer = _FakeEvaluationObserver()
    logger = _FakeLogger()
    ctx = _FakeDistributedContext()
    resources = {
        "training controller": controller,
        "evaluation observer": evaluation_observer,
        "collector": collector,
        "algorithm": algo,
        "logger": logger,
        "distributed context": ctx,
    }
    cleanup_error = OSError("cleanup failed")
    for name, resource in resources.items():
        resource.close = Mock(side_effect=cleanup_error if name == failing_resource else None)
    # A second failure must not prevent later cleanup or replace the first error.
    if failing_resource != "distributed context":
        ctx.close.side_effect = RuntimeError("process group cleanup failed")
    training_error = None
    if training_error_type is not None:
        training_error = training_error_type("original training failure")
        algo.update = Mock(side_effect=training_error)
    expected_error = training_error if training_error is not None else cleanup_error
    with pytest.raises(type(expected_error)) as raised:
        training.default_train_loop(
            collector=collector,
            algo=algo,
            dist_ctx=ctx,
            exp=_run_config(num_updates=1),
            start_update=0,
            print_logger=None,
            logger=logger,
            ckpt_mgr=_FakeCheckpointManager(),
            evaluation_runner=_FakeEvaluationRunner(),
            evaluation_observer=evaluation_observer,
            training_controller=controller,
        )
    assert raised.value is expected_error
    for resource in resources.values():
        resource.close.assert_called_once()
    assert failing_resource in caplog.text
    assert "cleanup failed" in caplog.text
    assert "Done. Total env steps:" in capsys.readouterr().out


def test_no_controller_does_not_read_terminal_extras() -> None:
    collector = _FakeTrainingCollector()
    del collector.completed_episode_extras
    training.default_train_loop(
        collector=collector,
        algo=_FakeAlgorithm(),
        dist_ctx=_FakeDistributedContext(),
        exp=_run_config(num_updates=1),
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=_FakeCheckpointManager(),
        evaluation_runner=_FakeEvaluationRunner(),
    )


def test_cleanup_failure_propagates_when_caller_is_handling_an_exception() -> None:
    logger = _FakeLogger()
    logger.close = Mock(side_effect=OSError("logger cleanup failed"))
    try:
        raise ValueError("already handled by the caller")
    except ValueError:
        with pytest.raises(OSError, match="logger cleanup failed"):
            training.default_train_loop(
                collector=_FakeTrainingCollector(),
                algo=_FakeAlgorithm(),
                dist_ctx=_FakeDistributedContext(),
                exp=_run_config(num_updates=1),
                start_update=0,
                print_logger=None,
                logger=logger,
                ckpt_mgr=_FakeCheckpointManager(),
                evaluation_runner=_FakeEvaluationRunner(),
            )


@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.parametrize("error_type", [ValueError, OSError, torch.cuda.OutOfMemoryError])
def test_phase_failure_preserves_original_exception(
    monkeypatch: pytest.MonkeyPatch, world_size: int, error_type: type[Exception]
) -> None:
    ctx = DistributedContext(device="cpu", world_size=world_size)
    monkeypatch.setattr(ctx, "any_bool", lambda value: value)
    error = error_type("original diagnostic")
    with pytest.raises(error_type) as raised:
        raise_if_distributed_phase_failed(ctx, "checkpoint", error)
    assert raised.value is error


@pytest.mark.parametrize("remote_failure", [False, True])
def test_phase_check_uses_only_one_flag_collective(
    monkeypatch: pytest.MonkeyPatch, remote_failure: bool
) -> None:
    ctx = DistributedContext(device="cpu", world_size=2)
    flags = []

    def all_reduce(value: torch.Tensor, op: torch.distributed.ReduceOp) -> None:
        assert value.dtype == torch.uint8 and value.numel() == 1
        assert op == torch.distributed.ReduceOp.MAX
        flags.append(bool(value.item()))
        value.fill_(remote_failure)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    if remote_failure:
        with pytest.raises(RuntimeError, match="metric logging.*another rank"):
            raise_if_distributed_phase_failed(ctx, "metric logging", None)
    else:
        raise_if_distributed_phase_failed(ctx, "metric logging", None)
    assert flags == [False]


@pytest.mark.parametrize("start_update", [0, 2])
def test_controller_counts_training_samples_only_across_evaluation_and_resume(
    start_update: int,
) -> None:
    logger = _FakeLogger()
    algo = _FakeAlgorithm()
    controller = _FakeRolloutController(stop_after_update=3, algo=algo)
    training.default_train_loop(
        collector=_FakeTrainingCollector(),
        algo=algo,
        dist_ctx=_FakeDistributedContext(),
        exp=_run_config(),
        start_update=start_update,
        print_logger=None,
        logger=logger,
        ckpt_mgr=_FakeCheckpointManager(),
        evaluation_runner=_FakeEvaluationRunner(),
        training_controller=controller,
    )

    assert [metrics["PBT/training_env_steps"] for _, metrics in logger.records] == [
        update * 4 for update in range(start_update, 4)
    ]
    # Reporting still includes the two evaluation segments, including resumed ones.
    assert logger.records[-1][1]["Perf/env_steps"] == 40


def test_plateau_completion_wins_over_a_rollout_stop() -> None:
    checkpoint_manager = _FakeCheckpointManager()
    logger = _FakeLogger()
    algo = _FakeAlgorithm()
    controller = _FakeRolloutController(stop_after_update=5, algo=algo)
    training.default_train_loop(
        collector=_FakeTrainingCollector(),
        algo=algo,
        dist_ctx=_FakeDistributedContext(),
        exp=early_stop_run_config(50, early_stop_config(patience_evals=2)),
        start_update=0,
        print_logger=None,
        logger=logger,
        ckpt_mgr=checkpoint_manager,
        evaluation_runner=_FakeEvaluationRunner(),
        training_controller=controller,
    )

    assert controller.events[-1] == ("rollout", 5, 5)
    assert logger.records[-1][1]["Train/early_stopped"] == 1.0
    assert [step for step, _ in checkpoint_manager.records] == list(range(6))
    assert checkpoint_manager.final_update == 6
    assert checkpoint_manager.marked_path == "last_fake_ep_6.pth"


def test_controller_without_the_required_rollout_hook_fails_loudly() -> None:
    controller = SimpleNamespace(
        after_update=Mock(return_value=False),
        close=Mock(),
    )
    algo = _FakeAlgorithm()
    with pytest.raises(AttributeError, match="after_rollout"):
        training.default_train_loop(
            collector=_FakeTrainingCollector(),
            algo=algo,
            dist_ctx=_FakeDistributedContext(),
            exp=_run_config(),
            start_update=0,
            print_logger=None,
            logger=_FakeLogger(),
            ckpt_mgr=_FakeCheckpointManager(),
            evaluation_runner=_FakeEvaluationRunner(),
            training_controller=controller,
        )
    assert algo.update_calls == 0
    controller.after_update.assert_not_called()
    controller.close.assert_called_once()


@pytest.mark.parametrize("close_fails", [False, True])
@pytest.mark.parametrize("error_type", [None, KeyboardInterrupt, RuntimeError])
def test_sync_training_closes_environment_when_loop_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException] | None,
    close_fails: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from contextlib import nullcontext

    error = error_type("interrupted training") if error_type is not None else None
    monkeypatch.setattr(training, "default_train_loop", Mock(side_effect=error))
    monkeypatch.setattr(training, "write_wandb_run_sidecar", lambda _: None)
    exp = TrainingRunConfig(
        experiment_name="cleanup",
        device="cpu",
        num_envs=2,
        evaluation=EvaluationConfig(enabled=False),
    )
    cleanup_error = OSError("environment cleanup failed") if close_fails else None
    env = SimpleNamespace(close=Mock(side_effect=cleanup_error))
    expected_error = error if error is not None else cleanup_error
    outcome = pytest.raises(type(expected_error)) if expected_error is not None else nullcontext()
    with outcome as raised:
        training.run_sync_training(
            env=env,
            algo=_algorithm_double(),
            collector=SimpleNamespace(num_envs=2, rollout_horizon=exp.rollout_horizon),
            exp=exp,
            dist_ctx=DistributedContext(device="cpu"),
            args=SimpleNamespace(
                resume=None,
                print_enabled=False,
                tensorboard_enabled=False,
                wandb_enabled=False,
            ),
            log_dir_root=str(tmp_path),
            print_arch=False,
        )
    if expected_error is not None:
        assert raised.value is expected_error
    if close_fails and error is not None:
        assert "environment cleanup failed" in caplog.text
    env.close.assert_called_once()


@pytest.mark.parametrize("close_fails", [False, True])
@pytest.mark.parametrize("error_type", [None, KeyboardInterrupt, RuntimeError])
def test_train_entrypoint_closes_simulator_when_main_raises(
    error_type: type[BaseException] | None,
    close_fails: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from contextlib import nullcontext

    # Execute the real entrypoint guard without booting Isaac Sim at module import.
    path = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
    tree = ast.parse(path.read_text())
    guard = next(
        node
        for node in tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
    )
    entrypoint = compile(ast.Module(body=[guard], type_ignores=[]), str(path), "exec")
    error = error_type("interrupted main") if error_type is not None else None
    cleanup_error = OSError("simulator cleanup failed") if close_fails else None
    app = SimpleNamespace(close=Mock(side_effect=cleanup_error))
    expected_error = error if error is not None else cleanup_error
    outcome = pytest.raises(type(expected_error)) if expected_error is not None else nullcontext()
    with outcome as raised:
        exec(
            entrypoint,
            {"__name__": "__main__", "main": Mock(side_effect=error), "simulation_app": app},
        )
    if expected_error is not None:
        assert raised.value is expected_error
    if close_fails and error is not None:
        assert "simulator cleanup failed" in caplog.text
    app.close.assert_called_once()


def test_training_controller_sees_completed_episodes_and_stops_without_final_save() -> None:
    collector = _FakeTrainingCollector()
    algo = _FakeAlgorithm()
    logger = _FakeLogger()
    checkpoint_manager = _FakeCheckpointManager()
    controller = _FakeTrainingController(stop_after_update=1)

    exp = _run_config(num_updates=5)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    default_train_loop(
        collector=collector,
        algo=algo,
        dist_ctx=_FakeDistributedContext(),
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=logger,
        ckpt_mgr=checkpoint_manager,
        training_controller=controller,
    )

    assert algo.update_calls == 2
    assert controller.updates == [
        RolloutInfo(0, 0, 2, {"true_objective": (0.25, 0.75)}),
        RolloutInfo(1, 4, 2, {"true_objective": (0.25, 0.75)}),
    ]
    assert [record[1]["PBT/objective"] for record in logger.records] == [1.0, 1.0]
    assert checkpoint_manager.records[-1][1]["PBT/objective"] == 1.0
    assert checkpoint_manager.final_update is None
    assert controller.close_calls == 1
    assert collector.close_calls == 1
    assert algo.close_calls == 1


def test_rollout_controller_runs_before_update_and_its_metrics_are_logged() -> None:
    collector = _FakeTrainingCollector()
    algo = _FakeAlgorithm()
    logger = _FakeLogger()
    checkpoint_manager = _FakeCheckpointManager()
    controller = _FakeRolloutController(stop_after_update=1, algo=algo)

    exp = _run_config(num_updates=5)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    default_train_loop(
        collector=collector,
        algo=algo,
        dist_ctx=_FakeDistributedContext(),
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=logger,
        ckpt_mgr=checkpoint_manager,
        training_controller=controller,
    )

    assert controller.events == [("rollout", 0, 0), ("rollout", 1, 1)]
    assert algo.update_calls == 2
    assert [record[1]["PBT/objective"] for record in logger.records] == [1.0, 1.0]
    assert [record[1]["PBT/training_env_steps"] for record in logger.records] == [0.0, 4.0]
    assert checkpoint_manager.records == [
        (0, logger.records[0][1]),
    ]
    assert checkpoint_manager.final_update is None
    assert controller.close_calls == 1


def test_native_final_update_skips_controller_side_effects() -> None:
    collector = _FakeTrainingCollector()
    algo = _FakeAlgorithm()
    checkpoint_manager = _FakeCheckpointManager()
    controller = _FakeTrainingController(stop_after_update=0)

    exp = _run_config(num_updates=1)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    default_train_loop(
        collector=collector,
        algo=algo,
        dist_ctx=_FakeDistributedContext(),
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=checkpoint_manager,
        training_controller=controller,
    )

    assert controller.updates == []
    assert algo.update_calls == 1
    assert checkpoint_manager.final_update == 1


def test_native_final_update_skips_rollout_controller() -> None:
    collector = _FakeTrainingCollector()
    algo = _FakeAlgorithm()
    checkpoint_manager = _FakeCheckpointManager()
    controller = _FakeRolloutController(stop_after_update=0, algo=algo)

    exp = _run_config(num_updates=1)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    default_train_loop(
        collector=collector,
        algo=algo,
        dist_ctx=_FakeDistributedContext(),
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=checkpoint_manager,
        training_controller=controller,
    )

    assert controller.events == []
    assert algo.update_calls == 1
    assert checkpoint_manager.final_update == 1


def test_score_to_win_skips_rollout_controller() -> None:
    collector = _FakeTrainingCollector()
    algo = _FakeAlgorithm()
    checkpoint_manager = _FakeCheckpointManager()
    controller = _FakeRolloutController(stop_after_update=0, algo=algo)

    exp = _run_config(num_updates=5)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    exp.score_to_win = 0.5
    default_train_loop(
        collector=collector,
        algo=algo,
        dist_ctx=_FakeDistributedContext(),
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=checkpoint_manager,
        training_controller=controller,
    )

    assert controller.events == []
    assert algo.update_calls == 1
    assert checkpoint_manager.final_update == 1


def test_training_controller_sees_completed_periodic_checkpoint() -> None:
    collector = _FakeTrainingCollector()
    algo = _FakeAlgorithm()
    checkpoint_manager = _FakeCheckpointManager()
    checkpoint_manager.periodic_path = "/tmp/periodic.pth"
    controller = _FakeTrainingController(stop_after_update=99)

    exp = _run_config(num_updates=1)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    default_train_loop(
        collector=collector,
        algo=algo,
        dist_ctx=_FakeDistributedContext(),
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=checkpoint_manager,
        training_controller=controller,
    )

    assert controller.checkpoints == [("/tmp/periodic.pth", 1)]


def test_resume_at_configured_limit_marks_completion_without_an_extra_update() -> None:
    collector = _FakeTrainingCollector()
    algo = _FakeAlgorithm()
    checkpoint_manager = _FakeCheckpointManager()

    exp = _run_config(num_updates=5)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    default_train_loop(
        collector=collector,
        algo=algo,
        dist_ctx=_FakeDistributedContext(),
        exp=exp,
        start_update=5,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=checkpoint_manager,
    )

    assert collector.train_epochs == 0
    assert algo.update_calls == 0
    assert checkpoint_manager.final_update == 5
    assert checkpoint_manager.marked_path == "last_fake_ep_5.pth"


def test_keyboard_interrupt_cleans_up_and_propagates_to_supervisor() -> None:
    collector = _FakeTrainingCollector()
    algo = _FakeAlgorithm()
    logger = _FakeLogger()
    dist_ctx = _FakeDistributedContext()

    def interrupt() -> dict[str, float]:
        raise KeyboardInterrupt

    algo.update = interrupt
    exp = _run_config(num_updates=2)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    with pytest.raises(KeyboardInterrupt):
        default_train_loop(
            collector=collector,
            algo=algo,
            dist_ctx=dist_ctx,
            exp=exp,
            start_update=0,
            print_logger=None,
            logger=logger,
            ckpt_mgr=_FakeCheckpointManager(),
        )

    assert collector.close_calls == 1
    assert algo.close_calls == 1
    assert logger.close_calls == 1
    assert dist_ctx.close_calls == 1


def _distributed_training_phase_failure_worker(
    rank: int,
    init_file: str,
    result_template: str,
    phase: str,
) -> None:
    """Exercise one rank-local loop failure through real gloo collectives."""
    from datetime import timedelta
    from unittest.mock import Mock

    import torch.distributed as dist

    from dex_rl.utils.distributed import DistributedContext

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    collector = _FakeTrainingCollector()
    algo = _FakeAlgorithm()
    logger = _FakeLogger()
    checkpoint_manager = _FakeCheckpointManager()
    controller = None
    selection_store = None
    if phase in {"validation", "validation_close", "validation_before_evaluation"}:

        def nonfinite_update() -> dict[str, float]:
            dist.all_reduce(torch.ones(1))
            return {"policy_loss": float("nan") if rank == 1 else 1.0}

        algo.update = nonfinite_update
        if phase == "validation_close":
            controller = _FakeRolloutController(stop_after_update=99, algo=algo)
            controller.close = Mock(side_effect=OSError("controller cleanup failed"))
    if phase == "logger" and rank == 0:

        def fail_log(metrics: dict[str, float], step: int) -> None:
            del metrics, step
            raise OSError("injected rank-0 logger failure")

        logger.log = fail_log

    if phase == "controller":
        controller = _FakeRolloutController(stop_after_update=99, algo=algo)

        def fail_controller(rollout: RolloutInfo) -> ControlResult:
            # A rank-local error after the hook's own collectives are finished.
            dist.barrier()
            if rank == 1:
                raise ValueError("injected rank-1 controller failure")
            return ControlResult()

        controller.after_rollout = fail_controller
    if phase == "controller_metrics":
        controller = _FakeRolloutController(stop_after_update=99, algo=algo)

        def collide_metrics(rollout: RolloutInfo) -> ControlResult:
            return ControlResult(metrics={"Env/ep_rew_mean": 999.0} if rank == 1 else {})

        controller.after_rollout = collide_metrics
    if phase == "controller_inputs":
        controller = _FakeRolloutController(stop_after_update=99, algo=algo)
        if rank == 1:
            collector.completed_episode_extras = None

        def collective_controller(rollout: RolloutInfo) -> ControlResult:
            dist.barrier()
            return ControlResult()

        controller.after_rollout = collective_controller
    if phase == "checkpoint" and rank == 0:
        checkpoint_manager.step = Mock(side_effect=OSError("checkpoint write failed"))
    if phase == "after_checkpoint":
        controller = _FakeRolloutController(stop_after_update=99, algo=algo)
        controller.after_checkpoint = Mock(side_effect=OSError("checkpoint hook failed"))
        checkpoint_manager.periodic_path = "checkpoint.pth"
    if phase == "persist_selection_state":
        selection_store = SimpleNamespace(
            load=lambda: None,
            persist=Mock(side_effect=OSError("selection persistence failed")),
        )
        checkpoint_manager.periodic_path = "checkpoint.pth"
    if phase == "final_checkpoint" and rank == 0:
        checkpoint_manager.save_final = Mock(side_effect=OSError("final write failed"))

    exp = _run_config(
        num_updates=2 if phase in {"controller", "controller_metrics", "controller_inputs"} else 1
    )
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    evaluation_runner = None
    if phase == "validation_before_evaluation":
        exp.evaluation = EvaluationConfig(
            enabled=True, frequency_episodes=0.2, duration_episodes=0.6
        )
        exp.evaluation_schedule = ResolvedEvaluationSchedule.from_config(
            exp.evaluation, episode_length_steps=10, rollout_horizon=2
        )
        evaluation_runner = _FakeEvaluationRunner()
    ctx = DistributedContext(
        device="cpu",
        local_rank=rank,
        global_rank=rank,
        world_size=2,
    )
    try:
        default_train_loop(
            collector=collector,
            algo=algo,
            dist_ctx=ctx,
            exp=exp,
            start_update=0,
            print_logger=None,
            logger=logger,
            ckpt_mgr=checkpoint_manager,
            training_controller=controller,
            checkpoint_selection_store=selection_store,
            evaluation_runner=evaluation_runner,
        )
        verdict = "did not raise"
    except Exception as error:
        verdict = f"{type(error).__name__}: {error}"
    assert collector.close_calls == algo.close_calls == logger.close_calls == 1
    if evaluation_runner is not None:
        assert evaluation_runner.max_env_steps == []
    assert not dist.is_initialized()
    with open(result_template.format(rank), "w", encoding="utf-8") as stream:
        stream.write(verdict)


@pytest.mark.parametrize(
    ("phase", "failed_rank", "expected", "remote_phase"),
    [
        ("validation", 1, "RuntimeError: Non-finite loss at update 0", "post-update processing 0"),
        (
            "validation_close",
            1,
            "RuntimeError: Non-finite loss at update 0",
            "post-update processing 0",
        ),
        (
            "validation_before_evaluation",
            1,
            "RuntimeError: Non-finite loss at update 0",
            "post-update validation 0",
        ),
        (
            "controller_metrics",
            1,
            "ValueError: training controller _FakeRolloutController",
            "post-update processing 0",
        ),
        ("logger", 0, "OSError: injected rank-0 logger failure", "post-update processing 0"),
        (
            "controller_inputs",
            1,
            "AttributeError: 'NoneType' object has no attribute 'items'",
            "training controller snapshot",
        ),
        (
            "controller",
            1,
            "ValueError: injected rank-1 controller failure",
            "training controller rollout",
        ),
        ("checkpoint", 0, "OSError: checkpoint write failed", "checkpoint step 0"),
        (
            "after_checkpoint",
            0,
            "OSError: checkpoint hook failed",
            "checkpoint step 0",
        ),
        (
            "persist_selection_state",
            0,
            "OSError: selection persistence failed",
            "checkpoint step 0",
        ),
        ("final_checkpoint", 0, "OSError: final write failed", "final checkpoint"),
    ],
)
def test_rank_local_training_phase_failure_reaches_every_rank(
    tmp_path: Path, phase: str, failed_rank: int, expected: str, remote_phase: str
) -> None:
    import torch.multiprocessing as mp

    init_file = tmp_path / f"{phase}-rendezvous"
    result_template = str(tmp_path / f"{phase}-rank-{{}}.txt")
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_distributed_training_phase_failure_worker,
            args=(rank, str(init_file), result_template, phase),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=60)
    for process in processes:
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
        assert process.exitcode == 0
    for rank in range(2):
        verdict = open(result_template.format(rank), encoding="utf-8").read()
        if rank == failed_rank:
            assert verdict.startswith(expected)
        else:
            assert verdict == f"RuntimeError: distributed {remote_phase} failed on another rank"


def _interrupted_update_worker(
    rank: int, init_file: str, result_template: str, failed_rank: int
) -> None:
    import json
    from datetime import timedelta

    import torch.distributed as dist

    from dex_rl.utils.distributed import DistributedContext

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=6),
    )
    collector = _FakeTrainingCollector()
    algo = _FakeAlgorithm()
    logger = _FakeLogger()
    checkpoint_manager = _FakeCheckpointManager()

    def interrupted_update() -> dict[str, float]:
        dist.barrier()
        if rank == failed_rank:
            raise ValueError("interrupted before gradient reduction")
        # Stand in for a gradient collective inside the algorithm update.
        dist.all_reduce(torch.ones(1))
        return {"policy_loss": 1.0}

    algo.update = interrupted_update
    exp = _run_config(num_updates=1)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    ctx = DistributedContext(device="cpu", global_rank=rank, local_rank=rank, world_size=2)
    try:
        default_train_loop(
            collector=collector,
            algo=algo,
            dist_ctx=ctx,
            exp=exp,
            start_update=0,
            print_logger=None,
            logger=logger,
            ckpt_mgr=checkpoint_manager,
        )
    except Exception as error:
        Path(result_template.format(rank)).write_text(
            json.dumps(
                {
                    "type": type(error).__name__,
                    "message": str(error),
                    "closed": [collector.close_calls, algo.close_calls, logger.close_calls],
                    "distributed_closed": not dist.is_initialized(),
                    "logged": logger.records,
                    "checkpoints": checkpoint_manager.records,
                    "final_update": checkpoint_manager.final_update,
                }
            )
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("failed_rank", [0, 1])
def test_interrupted_update_exits_without_mismatched_collectives(
    tmp_path: Path, failed_rank: int
) -> None:
    import json
    import time

    import torch.multiprocessing as mp

    result_template = str(tmp_path / "interrupted-rank-{}.json")
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_interrupted_update_worker,
            args=(rank, str(tmp_path / "rendezvous"), result_template, failed_rank),
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 30
        for process in processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)

    assert [process.exitcode for process in processes] == [0, 0]
    for rank in range(2):
        result = json.loads(Path(result_template.format(rank)).read_text())
        if rank == failed_rank:
            assert result["type"] == "ValueError"
            assert result["message"] == "interrupted before gradient reduction"
        else:
            assert result["type"] == "RuntimeError"
            assert any(
                message in result["message"]
                for message in (
                    "Connection closed by peer",
                    "Connection reset by peer",
                )
            )
        assert "timed out" not in result["message"].lower()
        assert result["closed"] == [1, 1, 1]
        assert result["distributed_closed"]
        assert result["logged"] == result["checkpoints"] == []
        assert result["final_update"] is None


def _distributed_training_controller_stop_worker(
    rank: int,
    init_file: str,
    result_template: str,
    stop_rank: int,
) -> None:
    """Request a stop on one rank while both ranks run real collectives."""
    import json
    from datetime import timedelta

    import torch.distributed as dist

    from dex_rl.utils.distributed import DistributedContext

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    collector = _FakeTrainingCollector()
    algo = _FakeAlgorithm()
    logger = _FakeLogger()
    checkpoint_manager = _FakeCheckpointManager()
    stop_after_update = 1 if rank == stop_rank else 99
    controller = _FakeRolloutController(stop_after_update=stop_after_update, algo=algo)
    exp = _run_config(num_updates=5)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    ctx = DistributedContext(device="cpu", local_rank=rank, global_rank=rank, world_size=2)
    try:
        default_train_loop(
            collector=collector,
            algo=algo,
            dist_ctx=ctx,
            exp=exp,
            start_update=0,
            print_logger=None,
            logger=logger,
            ckpt_mgr=checkpoint_manager,
            training_controller=controller,
        )
        result = {
            "rollouts": collector.train_epochs,
            "updates": algo.update_calls,
            "logged_steps": [step for step, _ in logger.records],
            "logged_objectives": [metrics["PBT/objective"] for _, metrics in logger.records],
            "checkpoint_steps": [step for step, _ in checkpoint_manager.records],
            "final_update": checkpoint_manager.final_update,
            "close_calls": [
                controller.close_calls,
                collector.close_calls,
                algo.close_calls,
                logger.close_calls,
            ],
            "distributed_closed": not dist.is_initialized(),
        }
        Path(result_template.format(rank)).write_text(json.dumps(result))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("stop_rank", [0, 1])
def test_rank_local_controller_stop_reaches_every_rank(tmp_path: Path, stop_rank: int) -> None:
    import json
    import time

    import torch.multiprocessing as mp

    init_file = tmp_path / "stop-rendezvous"
    result_template = str(tmp_path / "stop-rank-{}.json")
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_distributed_training_controller_stop_worker,
            args=(rank, str(init_file), result_template, stop_rank),
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 30
        for process in processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)

    assert [process.exitcode for process in processes] == [0, 0]
    for rank in range(2):
        result = json.loads(Path(result_template.format(rank)).read_text())
        assert result["rollouts"] == 2
        assert result["updates"] == 2
        assert result["logged_steps"] == [0, 1]
        assert result["logged_objectives"] == [1.0, 1.0]
        assert result["checkpoint_steps"] == ([0] if rank == 0 else [])
        assert result["final_update"] is None
        assert result["close_calls"] == [1, 1, 1, 1]
        assert result["distributed_closed"]
