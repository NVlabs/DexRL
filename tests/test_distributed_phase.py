"""Local phase failures agree before ranks enter another collective."""

import json
import traceback
from datetime import timedelta
from pathlib import Path

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_rl.utils.distributed import DistributedContext, distributed_phase


def _raise_local_error(error: BaseException) -> None:
    raise error


def _phase_failure_worker(
    rank: int,
    failing_rank: int,
    error_type: type[BaseException],
    root: str,
) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root}/rendezvous",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=5),
    )
    context = DistributedContext(device="cpu", local_rank=rank, global_rank=rank, world_size=2)
    original = error_type("rank-local abort")
    result: dict[str, str | bool] = {"continued": False}
    try:
        try:
            with distributed_phase(context, "interruptible local work"):
                if rank == failing_rank:
                    _raise_local_error(original)
            result["continued"] = True
        except BaseException as error:
            result.update(
                type=type(error).__name__,
                message=str(error),
                original=error is original,
                origin_in_traceback=any(
                    frame.name == "_raise_local_error"
                    for frame in traceback.extract_tb(error.__traceback__)
                ),
            )
    finally:
        context.close()
    (Path(root) / f"rank-{rank}.json").write_text(json.dumps(result))


@pytest.mark.parametrize("failing_rank", [0, 1])
@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt, SystemExit])
def test_distributed_phase_agrees_local_abort_on_real_gloo_ranks(
    tmp_path: Path, failing_rank: int, error_type: type[BaseException]
) -> None:
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_phase_failure_worker,
            args=(rank, failing_rank, error_type, str(tmp_path)),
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
        assert not result["continued"]
        if rank == failing_rank:
            assert result["type"] == error_type.__name__
            assert result["message"] == "rank-local abort"
            assert result["original"]
            assert result["origin_in_traceback"]
        else:
            assert result["type"] == "RuntimeError"
            assert (
                result["message"] == "distributed interruptible local work failed on another rank"
            )


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("context", [None, DistributedContext(device="cpu")])
def test_local_phase_preserves_abort_without_distributed_context(
    context: DistributedContext | None, error_type: type[BaseException]
) -> None:
    original = error_type("local abort")
    with pytest.raises(error_type) as caught:
        with distributed_phase(context, "local work"):
            _raise_local_error(original)
    assert caught.value is original


def test_deferred_phase_preserves_interrupt_for_outer_agreement() -> None:
    original = KeyboardInterrupt("nested local abort")
    with pytest.raises(KeyboardInterrupt) as caught:
        with distributed_phase(None, "outer work"):
            with distributed_phase(None, "nested work", synchronize=False):
                _raise_local_error(original)
    assert caught.value is original
