"""Checkpoint I/O overlaps peer collection, with failure agreement before learning."""

import json
from collections.abc import Iterator
from datetime import timedelta
from multiprocessing.synchronize import Event
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_rl.config import EvaluationConfig
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.training import default_train_loop
from tests.training_fixtures import (
    _FakeAlgorithm,
    _FakeCheckpointManager,
    _FakeLogger,
    _FakeTrainingCollector,
    _run_config,
)


def _worker(
    rank: int,
    rendezvous: str,
    root: str,
    saving: Event,
    collecting: Event,
    fail: bool,
    exhaust: bool,
) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=8),
    )
    findings = {"overlapped": False, "updates": 0, "error": ""}

    class Collector(_FakeTrainingCollector):
        def __iter__(self) -> Iterator[None]:
            for result in super().__iter__():
                if exhaust and self.train_epochs == 2:
                    return
                if rank == 1 and self.train_epochs == 2:
                    if saving.wait(timeout=3):
                        collecting.set()
                # Dextrah ADR also performs collectives inside each rollout.
                dist.barrier()
                yield result

    class Manager(_FakeCheckpointManager):
        def prepare_step(self, update: int, metrics: dict[str, float]) -> bool:
            return True

        def step(
            self,
            update: int,
            metrics: dict[str, float],
            algo: _FakeAlgorithm,
            train_loop_state: dict[str, Any] | None = None,
        ) -> str | None:
            if update == 0:
                saving.set()
                findings["overlapped"] = collecting.wait(timeout=2)
                if fail:
                    raise OSError("checkpoint storage unavailable")
            return super().step(update, metrics, algo, train_loop_state)

    algo = _FakeAlgorithm()
    original_update = algo.update

    def update() -> dict[str, float]:
        dist.all_reduce(torch.ones(1))
        return original_update()

    algo.update = update
    exp = _run_config(num_updates=2)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    try:
        default_train_loop(
            collector=Collector(),
            algo=algo,
            dist_ctx=DistributedContext(
                device="cpu", global_rank=rank, local_rank=rank, world_size=2
            ),
            exp=exp,
            start_update=0,
            print_logger=None,
            logger=_FakeLogger(),
            ckpt_mgr=Manager(),
        )
    except BaseException as error:
        findings["error"] = f"{type(error).__name__}: {error}"
    finally:
        findings["updates"] = algo.update_calls
        if dist.is_initialized():
            dist.destroy_process_group()
        (Path(root) / f"rank-{rank}.json").write_text(json.dumps(findings))


@pytest.mark.parametrize(("fail", "exhaust"), [(False, False), (True, False), (True, True)])
def test_peer_collects_during_checkpoint_and_agrees_failure_before_next_update(
    tmp_path: Path,
    fail: bool,
    exhaust: bool,
) -> None:
    context = mp.get_context("spawn")
    saving, collecting = context.Event(), context.Event()
    processes = [
        context.Process(
            target=_worker,
            args=(
                rank,
                str(tmp_path / "rendezvous"),
                str(tmp_path),
                saving,
                collecting,
                fail,
                exhaust,
            ),
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=25)
        assert all(process.exitcode == 0 for process in processes)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    results = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]
    if not exhaust:
        assert results[0]["overlapped"]
    if fail:
        assert results[0]["error"] == "OSError: checkpoint storage unavailable"
        assert (
            results[1]["error"]
            == "RuntimeError: distributed checkpoint step 0 failed on another rank"
        )
        assert [result["updates"] for result in results] == [1, 1]
    else:
        assert all(result["error"] == "" for result in results)
        assert [result["updates"] for result in results] == [2, 2]
