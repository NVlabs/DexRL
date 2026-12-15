"""Two gloo ranks that disagree about the checkpoint gate (``save_interval_transitions``, ``save_interval``
under the default update cadence, ``save_best``, ``save_best_after``) refuse at startup with the schedule
mismatch error on both ranks: the schedule digests are compared before any synchronization whose
collectives depend on the gate, so the mismatch cannot leave the ranks in different collectives."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch.multiprocessing as mp

from tests.training_fixtures import _algorithm_double

INTERVAL = 40


def _worker(rank: int, init_file: str, root: str, configs: list) -> None:
    import torch.distributed as dist

    from dex_rl.config import EvaluationConfig, TrainingRunConfig
    from dex_rl.utils import checkpoint, logger, training
    from dex_rl.utils.distributed import DistributedContext

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    ctx = DistributedContext(device="cpu", local_rank=rank, global_rank=rank, world_size=2)
    exp = TrainingRunConfig(
        experiment_name="startup-agreement",
        device="cpu",
        num_envs=4,
        **configs[rank],
        evaluation=EvaluationConfig(enabled=False),
    )
    loop = Mock()
    result: dict = {"rank": rank}
    try:
        with (
            patch.object(
                logger, "make_loggers", Mock(return_value=(None, logger.CompositeLogger([])))
            ),
            patch.object(checkpoint.CheckpointManager, "save_metadata", Mock()),
            patch.object(training, "write_wandb_run_sidecar", Mock(return_value=None)),
            patch.object(training, "default_train_loop", loop),
        ):
            training.run_sync_training(
                env=SimpleNamespace(close=Mock()),
                algo=_algorithm_double(),
                collector=SimpleNamespace(
                    num_envs=exp.num_envs, rollout_horizon=exp.rollout_horizon
                ),
                exp=exp,
                dist_ctx=ctx,
                args=SimpleNamespace(resume=None),
                log_dir_root=str(Path(root) / f"rank-{rank}"),
                print_arch=False,
            )
        result["error"] = None
    except BaseException as error:  # noqa: BLE001
        result["error"] = f"{type(error).__name__}: {error}"
    finally:
        result["trained"] = loop.called
        (Path(root) / f"result-{rank}.json").write_text(json.dumps(result))
        if dist.is_initialized():
            dist.destroy_process_group()


def _run(tmp_path: Path, configs: list) -> list[dict]:
    context = mp.get_context("spawn")
    processes = [
        context.Process(target=_worker, args=(rank, str(tmp_path / "init"), str(tmp_path), configs))
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=60)
        if any(process.is_alive() for process in processes):
            pytest.fail("a rank hung at startup")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    return [json.loads((tmp_path / f"result-{rank}.json").read_text()) for rank in range(2)]


def _transitions(interval: int | None) -> dict:
    return {"save_interval_transitions": interval}


@pytest.mark.parametrize(
    "configs",
    [
        [_transitions(INTERVAL), _transitions(None)],
        [_transitions(None), _transitions(INTERVAL)],
        [_transitions(INTERVAL), _transitions(2 * INTERVAL)],
        [{"save_interval": 10}, {"save_interval": 20}],  # the default update cadence
        [{"save_best": True}, {"save_best": False}],
        [{"save_best_after": 10}, {"save_best_after": 20}],
    ],
)
def test_a_cadence_mismatch_is_refused_on_both_ranks(tmp_path: Path, configs: list) -> None:
    results = _run(tmp_path, configs)
    for result in results:
        assert result["error"] is not None
        assert "schedule state differs across ranks" in result["error"]
        assert not result["trained"]


@pytest.mark.parametrize(
    "config", [_transitions(INTERVAL), {"save_interval": 10, "save_best": True}]
)
def test_agreeing_ranks_start_training(tmp_path: Path, config: dict) -> None:
    results = _run(tmp_path, [config, dict(config)])
    assert [r["error"] for r in results] == [None, None]
    assert all(r["trained"] for r in results)
