"""Host control is reusable without a collector or training-loop implementation."""

import json
import traceback
from dataclasses import FrozenInstanceError
from datetime import timedelta
from pathlib import Path

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.training_control import (
    ControlResult,
    RolloutInfo,
    StopAction,
    TrainingControlDriver,
    TrainingController,
)


class _Controller(TrainingController):
    def __init__(self, action: StopAction = StopAction.CONTINUE) -> None:
        self.action = action
        self.rollouts: list[RolloutInfo] = []

    def after_rollout(self, rollout: RolloutInfo) -> ControlResult:
        self.rollouts.append(rollout)
        return ControlResult(self.action, {"Host/samples": float(rollout.training_env_steps)})


class _CountingDistributedContext(DistributedContext):
    def __init__(self, rank: int) -> None:
        super().__init__(device="cpu", local_rank=rank, global_rank=rank, world_size=2)
        self.failure_agreements = 0
        self.status_votes = 0

    def any_bool(self, value: bool) -> bool:
        self.failure_agreements += 1
        return super().any_bool(value)

    def max_int(self, value: int) -> int:
        self.status_votes += 1
        return super().max_int(value)


def _snapshot() -> RolloutInfo:
    return RolloutInfo(3, 240, 2, {"success": (1.0, 0.0)})


@pytest.mark.parametrize("action", list(StopAction))
def test_driver_returns_explicit_action_and_metrics(action: StopAction) -> None:
    controller = _Controller(action)
    driver = TrainingControlDriver(controller, DistributedContext(device="cpu"))
    result = driver.after_rollout(_snapshot, native_terminal=False)
    metrics = {"Loss/policy": 0.2}
    driver.merge_metrics(metrics, result)
    assert result.action is action
    assert metrics == {"Loss/policy": 0.2, "Host/samples": 240.0}
    assert controller.rollouts == [_snapshot()]


def test_native_completion_skips_snapshot_and_controller() -> None:
    controller = _Controller(StopAction.STOP_WITHOUT_SAVE)
    driver = TrainingControlDriver(controller, DistributedContext(device="cpu"))

    def forbidden_snapshot() -> RolloutInfo:
        raise AssertionError("native completion must not prepare controller inputs")

    result = driver.after_rollout(forbidden_snapshot, native_terminal=True)
    assert result.action is StopAction.CONTINUE
    assert not result.metrics
    assert not controller.rollouts


@pytest.mark.parametrize("action", list(StopAction))
@pytest.mark.parametrize("native_terminal", [False, True])
def test_late_native_completion_controls_final_save_policy(
    action: StopAction, native_terminal: bool
) -> None:
    assert TrainingControlDriver.resolve_action(
        ControlResult(action), native_terminal=native_terminal
    ) is (StopAction.CONTINUE if native_terminal else action)


def test_rollout_and_result_own_immutable_copies() -> None:
    values = [1.0]
    extras = {"success": values}
    metrics = {"Host/value": 2.0}
    rollout = RolloutInfo(1, 80, 1, extras)
    result = ControlResult(metrics=metrics)
    values.append(0.0)
    extras.clear()
    metrics.clear()
    assert rollout.completed_episode_extras == {"success": (1.0,)}
    assert result.metrics == {"Host/value": 2.0}
    with pytest.raises(TypeError):
        rollout.completed_episode_extras["new"] = ()
    with pytest.raises(TypeError):
        result.metrics["new"] = 3.0
    with pytest.raises(FrozenInstanceError):
        rollout.update = 8


def test_custom_loop_can_control_training_without_episode_data() -> None:
    controller = _Controller(StopAction.STOP_AND_SAVE)
    driver = TrainingControlDriver(controller, DistributedContext(device="cpu"))
    result = driver.after_rollout(lambda: RolloutInfo(3, 240), native_terminal=False)
    assert result == ControlResult(StopAction.STOP_AND_SAVE, {"Host/samples": 240.0})
    assert controller.rollouts[0].completed_episode_count == 0
    assert not controller.rollouts[0].completed_episode_extras


def test_controller_requires_real_training_hook() -> None:
    class IncompleteController(TrainingController):
        pass

    with pytest.raises(TypeError, match="abstract.*after_rollout"):
        IncompleteController()


def test_optional_hooks_and_resume_have_explicit_defaults() -> None:
    controller = _Controller()
    driver = TrainingControlDriver(controller, DistributedContext(device="cpu"))
    driver.start("run")
    assert controller.checkpoint_extra_state() is None
    controller.restore_checkpoint_extra_state(None)
    controller.restore_checkpoint_extra_state({})
    assert driver.resume_update(12) == 12
    driver.after_checkpoint("checkpoint.pth", 12)
    controller.close()
    with pytest.raises(ValueError, match="host state"):
        controller.restore_checkpoint_extra_state({"host": {"counter": 7}})


@pytest.mark.parametrize("value", [None, True, -1, 1.5])
def test_invalid_resume_update_fails_before_training(value: int | float | None) -> None:
    class InvalidResume(_Controller):
        def resume_update(self, checkpoint_update: int) -> int:
            return value

    driver = TrainingControlDriver(InvalidResume(), DistributedContext(device="cpu"))
    with pytest.raises(ValueError, match="non-negative integer"):
        driver.resume_update(3)


def test_driver_rejects_boolean_hook_return() -> None:
    class OldStyleController(_Controller):
        def after_rollout(self, rollout: RolloutInfo) -> ControlResult:
            return True

    driver = TrainingControlDriver(OldStyleController(), DistributedContext(device="cpu"))
    with pytest.raises(TypeError, match="ControlResult"):
        driver.after_rollout(_snapshot, native_terminal=False)


@pytest.mark.parametrize("key", ["Env/ep_rew_mean", "Eval/result", "Train/early_stopped"])
def test_controller_metrics_cannot_replace_loop_owned_values(key: str) -> None:
    driver = TrainingControlDriver(_Controller(), DistributedContext(device="cpu"))
    with pytest.raises(ValueError, match="collide"):
        driver.merge_metrics({}, ControlResult(metrics={key: 1.0}))


def _distributed_worker(rank: int, rendezvous: str, root: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    context = _CountingDistributedContext(rank)
    findings: dict[str, str | int] = {}
    try:
        for rank_zero_action in StopAction:
            for rank_one_action in StopAction:
                local_action = rank_one_action if rank else rank_zero_action
                driver = TrainingControlDriver(_Controller(local_action), context)
                result = driver.after_rollout(_snapshot, native_terminal=False)
                findings[f"{rank_zero_action.name}/{rank_one_action.name}"] = int(result.action)
        findings["snapshot_failure_agreements"] = context.failure_agreements
        findings["callback_status_votes"] = context.status_votes

        class DivergentResume(_Controller):
            def resume_update(self, checkpoint_update: int) -> int:
                return checkpoint_update + rank

        try:
            TrainingControlDriver(DivergentResume(), context).resume_update(3)
        except (ValueError, RuntimeError) as error:
            findings["resume_mismatch"] = str(error)

        class InvalidResult(_Controller):
            def after_rollout(self, rollout: RolloutInfo) -> ControlResult:
                if rank:
                    return True
                return super().after_rollout(rollout)

        try:
            TrainingControlDriver(InvalidResult(), context).after_rollout(
                _snapshot, native_terminal=False
            )
        except (TypeError, RuntimeError) as error:
            findings["invalid_result"] = str(error)

        interrupted = KeyboardInterrupt("controller interrupted")

        def interrupt_callback() -> None:
            raise interrupted

        class InterruptedController(_Controller):
            def after_rollout(self, rollout: RolloutInfo) -> ControlResult:
                if rank:
                    interrupt_callback()
                return super().after_rollout(rollout)

        try:
            TrainingControlDriver(InterruptedController(), context).after_rollout(
                _snapshot, native_terminal=False
            )
        except BaseException as error:
            findings["interrupt_error"] = f"{type(error).__name__}: {error}"
            findings["interrupt_identity"] = int(error is interrupted)
            findings["interrupt_origin"] = int(
                any(
                    frame.name == "interrupt_callback"
                    for frame in traceback.extract_tb(error.__traceback__)
                )
            )

        controller = _Controller()
        driver = TrainingControlDriver(controller, context)

        def broken_snapshot() -> RolloutInfo:
            if rank:
                raise ValueError("broken rollout snapshot")
            return _snapshot()

        try:
            driver.after_rollout(broken_snapshot, native_terminal=False)
        except (ValueError, RuntimeError) as error:
            findings["snapshot_error"] = str(error)
        findings["hook_calls_after_snapshot_error"] = len(controller.rollouts)
    finally:
        context.close()
    (Path(root) / f"control-{rank}.json").write_text(json.dumps(findings))


def test_driver_any_rank_stop_overrides_continue_and_saving_wins(tmp_path: Path) -> None:
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_distributed_worker,
            args=(rank, str(tmp_path / "rendezvous"), str(tmp_path)),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=30)
        assert all(process.exitcode == 0 for process in processes)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    for rank in range(2):
        findings = json.loads((tmp_path / f"control-{rank}.json").read_text())
        assert findings["CONTINUE/CONTINUE"] == int(StopAction.CONTINUE)
        assert findings["CONTINUE/STOP_WITHOUT_SAVE"] == int(StopAction.STOP_WITHOUT_SAVE)
        assert findings["STOP_WITHOUT_SAVE/CONTINUE"] == int(StopAction.STOP_WITHOUT_SAVE)
        assert findings["STOP_WITHOUT_SAVE/STOP_WITHOUT_SAVE"] == int(StopAction.STOP_WITHOUT_SAVE)
        assert findings["CONTINUE/STOP_AND_SAVE"] == int(StopAction.STOP_AND_SAVE)
        assert findings["STOP_AND_SAVE/CONTINUE"] == int(StopAction.STOP_AND_SAVE)
        assert findings["STOP_WITHOUT_SAVE/STOP_AND_SAVE"] == int(StopAction.STOP_AND_SAVE)
        assert findings["STOP_AND_SAVE/STOP_WITHOUT_SAVE"] == int(StopAction.STOP_AND_SAVE)
        assert findings["STOP_AND_SAVE/STOP_AND_SAVE"] == int(StopAction.STOP_AND_SAVE)
        # Each callback needs one snapshot agreement and one combined result vote.
        assert findings["snapshot_failure_agreements"] == 9
        assert findings["callback_status_votes"] == 9
        assert "resume" in findings["resume_mismatch"]
        assert "rollout" in findings["invalid_result"]
        assert "snapshot" in findings["snapshot_error"]
        assert findings["hook_calls_after_snapshot_error"] == 0
        if rank:
            assert findings["interrupt_error"] == "KeyboardInterrupt: controller interrupted"
            assert findings["interrupt_identity"] == findings["interrupt_origin"] == 1
        else:
            assert findings["interrupt_error"] == (
                "RuntimeError: distributed training controller rollout failed on another rank"
            )
