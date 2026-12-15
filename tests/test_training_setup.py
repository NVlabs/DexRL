"""Local setup failures must be agreed before collective lifecycle callbacks."""

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_rl.config import (
    EvaluationConfig,
    EvaluationObservationVideoConfig,
    EvaluationVideoConfig,
    TrainingRunConfig,
)
from dex_rl.utils import checkpoint, logger, training
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.training_control import ControlResult, RolloutInfo, TrainingController
from tests.training_fixtures import _algorithm_double


def _setup_worker(rank: int, rendezvous: str, root: str, phase: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=3),
    )
    ctx = DistributedContext(device="cpu", local_rank=rank, global_rank=rank, world_size=2)
    events: list[str] = []
    failure = OSError(f"injected {phase} failure")
    camera_setup = phase in {"camera_missing", "camera_probe"}
    failed_rank = 0 if phase in {"logger", "directory"} or camera_setup else 1

    def start(run_dir: str) -> None:
        events.append("start")
        ctx.gather_object(run_dir, dst=0)
        ctx.broadcast_object("started" if rank == 0 else None, src=0)

    def restore_host(state: dict[str, int] | None) -> None:
        events.append("host")
        ctx.gather_object(state, dst=0)
        ctx.broadcast_object("restored" if rank == 0 else None, src=0)
        if phase == "host" and rank == failed_rank:
            raise failure

    def restore_learner(state: dict[str, int]) -> None:
        events.append("learner")
        if phase == "learner" and rank == failed_rank:
            raise failure

    algo = _algorithm_double(device="cpu", restore_checkpoint=restore_learner)

    class SetupController(TrainingController):
        def after_rollout(self, rollout: RolloutInfo) -> ControlResult:
            return ControlResult()

        def start(self, run_dir: str) -> None:
            start(run_dir)

        def restore_checkpoint_extra_state(self, state: dict[str, int] | None) -> None:
            restore_host(state)

    controller = SetupController()
    path = Path(root) / f"checkpoint-{rank}.pth"
    state = {"update": 7, "extra_state": {"value": 1}}
    if phase == "payload" and rank == failed_rank:
        state["extra_state"] = "invalid"
    torch.save(state, path)
    exp = TrainingRunConfig(
        experiment_name="setup",
        device="cpu",
        num_envs=2,
        evaluation=EvaluationConfig(
            enabled=camera_setup,
            video=EvaluationVideoConfig(
                enabled=camera_setup,
                observations=EvaluationObservationVideoConfig(render_every_step=camera_setup),
            ),
        ),
    )
    env = SimpleNamespace(close=Mock())
    if camera_setup:
        algo.policy.action_head = SimpleNamespace(action_chunk_size=1)
    if phase == "camera_probe":

        def request_camera_observation(required: bool) -> None:
            if rank == failed_rank:
                raise failure

        env.request_camera_observation = request_camera_observation
    loop = Mock()
    make_loggers = Mock(return_value=(None, logger.CompositeLogger([])))
    if phase == "logger" and rank == failed_rank:
        make_loggers.side_effect = failure
    real_make_dir = checkpoint.make_log_dir
    make_dir = Mock(wraps=real_make_dir)
    if phase == "directory" and rank == failed_rank:
        make_dir.side_effect = failure
    real_load = torch.load
    load = Mock(wraps=real_load)
    if phase == "file" and rank == failed_rank:
        load.side_effect = failure
    loop_state = Mock(return_value={})
    if phase == "loop_state" and rank == failed_rank:
        loop_state.side_effect = failure
    result = {"events": events}
    try:
        with (
            patch.object(logger, "make_loggers", make_loggers),
            patch.object(checkpoint, "make_log_dir", make_dir),
            patch.object(checkpoint.CheckpointManager, "save_metadata", Mock()),
            patch.object(checkpoint.CheckpointManager, "load_train_loop_state", loop_state),
            patch.object(torch, "load", load),
            patch.object(training, "write_wandb_run_sidecar", Mock(return_value=None)),
            patch.object(training, "default_train_loop", loop),
        ):
            training.run_sync_training(
                env=env,
                algo=algo,
                collector=SimpleNamespace(num_envs=2, env=env),
                exp=exp,
                dist_ctx=ctx,
                args=SimpleNamespace(resume=str(path)),
                log_dir_root=str(Path(root) / f"rank-{rank}"),
                training_controller=controller,
                print_arch=False,
            )
        result["error"] = None
        assert loop.call_args.args[4] == 7
        env.close.assert_called_once()
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        result["original_error"] = error is failure
    finally:
        result["trained"] = loop.called
        ctx.close()
    (Path(root) / f"result-{rank}.json").write_text(json.dumps(result))


@pytest.mark.parametrize(
    ("phase", "failure_phase"),
    [
        ("logger", "local logging setup"),
        ("directory", "local logging setup"),
        ("file", "checkpoint file load"),
        ("learner", "checkpoint learner restore"),
        ("payload", "checkpoint learner restore"),
        ("loop_state", "checkpoint resume preparation"),
        ("host", "checkpoint host restore"),
        ("camera_missing", "evaluation runner setup"),
        ("camera_probe", "evaluation runner setup"),
        ("healthy", None),
    ],
)
def test_setup_failure_precedes_collective_callbacks(
    tmp_path: Path, phase: str, failure_phase: str | None
) -> None:
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_setup_worker, args=(rank, str(tmp_path / "init"), str(tmp_path), phase)
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=20)
        assert all(process.exitcode == 0 for process in processes)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    camera_setup = phase in {"camera_missing", "camera_probe"}
    failed_rank = 0 if phase in {"logger", "directory"} or camera_setup else 1
    for rank in range(2):
        result = json.loads((tmp_path / f"result-{rank}.json").read_text())
        if phase == "healthy":
            assert result["error"] is None
            assert result["trained"]
            assert result["events"] == ["start", "learner", "host"]
            continue
        assert not result["trained"]
        if rank != failed_rank:
            assert (
                result["error"]
                == f"RuntimeError: distributed {failure_phase} failed on another rank"
            )
        elif phase == "payload":
            assert result["error"].startswith("TypeError: checkpoint 'extra_state'")
        elif phase == "camera_missing":
            assert (
                result["error"]
                == "ValueError: Environment does not support camera-only observation requests."
            )
        else:
            assert result["original_error"]
        if phase in {"logger", "directory"}:
            assert "start" not in result["events"]
        if phase != "host" and not camera_setup:
            assert "host" not in result["events"]


def _run_with_gathered_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, peer_digest
) -> list:
    """run_sync_training at world 2 without a process group: the context's own collectives are faked,
    and the peer's startup schedule digest is ``peer_digest`` (``None`` = identical to this rank's)."""
    exp = TrainingRunConfig(
        experiment_name="schedule-digest",
        device="cpu",
        num_envs=4,
        evaluation=EvaluationConfig(enabled=False),
    )
    ctx = DistributedContext(device="cpu", world_size=2)
    gathered: list = []

    def all_gather_object(value):
        gathered.append(value)
        return [value, value if peer_digest is None else peer_digest]

    monkeypatch.setattr(ctx, "broadcast_weights", Mock())
    monkeypatch.setattr(ctx, "any_bool", lambda value: value)
    monkeypatch.setattr(ctx, "broadcast_object", lambda value, src=0: value)
    monkeypatch.setattr(ctx, "all_gather_object", all_gather_object)
    monkeypatch.setattr(training, "default_train_loop", Mock())
    training.run_sync_training(
        env=SimpleNamespace(close=Mock()),
        algo=_algorithm_double(),
        collector=SimpleNamespace(num_envs=exp.num_envs, rollout_horizon=exp.rollout_horizon),
        exp=exp,
        dist_ctx=ctx,
        args=SimpleNamespace(
            resume=None,
            init_policy_ckpt=None,
            print_enabled=False,
            tensorboard_enabled=False,
            wandb_enabled=False,
        ),
        log_dir_root=str(tmp_path),
        print_arch=False,
    )
    return gathered


def test_startup_schedule_digest_is_exchanged_through_the_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gathered = _run_with_gathered_digests(tmp_path, monkeypatch, peer_digest=None)
    assert gathered == [
        {
            "ckpt": {
                "save_interval": 50,
                "interval": None,
                "last_completed_k": 0,
                "save_best": False,
                "save_best_after": 100,
            },
            "algo": None,
            "transitions": None,
            "restored": None,  # no own-run recovery bundle
        }
    ]


def test_startup_schedule_digest_mismatch_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    peer = {"ckpt": {"interval": 8, "last_completed_k": 1}, "algo": None, "transitions": None}
    with pytest.raises(RuntimeError, match="schedule state differs across ranks"):
        _run_with_gathered_digests(tmp_path, monkeypatch, peer_digest=peer)
