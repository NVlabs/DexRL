"""Local evaluation failures must agree before any evaluation metric reduction."""

import json
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.evaluation import EvaluationResult, ProgressCallback
from dex_rl.utils.training import run_periodic_evaluation
from tests.training_fixtures import (
    _FakeEvaluationObserver,
    _FakeEvaluationRunner,
    _FakeTrainingCollector,
)


def _worker(rank: int, rendezvous: str, root: str, phase: str, failing_rank: int) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
        timeout=timedelta(seconds=5),
    )
    context = DistributedContext(device="cpu", local_rank=rank, global_rank=rank, world_size=2)
    collector = _FakeTrainingCollector()
    runner = _FakeEvaluationRunner()
    observer = _FakeEvaluationObserver() if rank == 0 else None
    failure = OSError(f"injected {phase} failure on rank {rank}")

    if rank == failing_rank:
        if phase == "before":
            def before(*, training_epoch: int) -> None:
                raise failure
            observer.before_evaluation = before
        elif phase == "runner":
            def run(*, max_env_steps: int, progress_callback: ProgressCallback | None = None) -> EvaluationResult:
                raise failure
            runner.run = run
        elif phase == "after":
            def after(*, training_epoch: int, result: EvaluationResult) -> None:
                raise failure
            observer.after_evaluation = after
        elif phase == "reset":
            original_reset = collector.reset

            def reset() -> None:
                original_reset()
                raise failure
            collector.reset = reset
        else:
            raise AssertionError(phase)

    reductions: list[str] = []
    original_reduce = dist.all_reduce

    def record_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM) -> None:
        reductions.append(str(tensor.dtype))
        original_reduce(tensor, op=op)

    error_type = message = ""
    try:
        dist.all_reduce = record_reduce
        try:
            run_periodic_evaluation(
                runner, collector, duration_steps=6, episode_length_steps=10,
                dist_ctx=context, training_epoch=2, observer=observer,
            )
        except Exception as error:
            error_type, message = type(error).__name__, str(error)
    finally:
        dist.all_reduce = original_reduce
        context.close()
    (Path(root) / f"rank-{rank}.json").write_text(json.dumps({
        "error_type": error_type,
        "message": message,
        "reductions": reductions,
        "reset_calls": collector.reset_calls,
    }))


@pytest.mark.parametrize(("phase", "failing_rank"), [("before", 0), ("runner", 1), ("after", 0), ("reset", 1)])
def test_evaluation_failure_prevents_metric_collectives(
    tmp_path: Path, phase: str, failing_rank: int,
) -> None:
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_worker,
            args=(rank, str(tmp_path / "rendezvous"), str(tmp_path), phase, failing_rank),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=20)
        assert all(process.exitcode == 0 for process in processes)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    for rank in range(2):
        result = json.loads((tmp_path / f"rank-{rank}.json").read_text())
        assert result["reset_calls"] == 1
        assert result["reductions"] == ["torch.uint8"], "only the failure agreement is safe"
        if rank == failing_rank:
            assert result["error_type"] == "OSError"
            assert result["message"] == f"injected {phase} failure on rank {rank}"
        else:
            assert result["error_type"] == "RuntimeError"
            assert "distributed periodic evaluation segment failed on another rank" in result["message"]
