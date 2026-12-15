"""Actor, critic and temperature updates must agree across real CPU ranks."""

from datetime import timedelta
from pathlib import Path
from time import monotonic

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_rl.utils.distributed import DistributedContext
from tests.fixtures import fill_replay, make_off_policy


def _rank(rank: int, directory: str) -> None:
    torch.set_num_threads(1)
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'store'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        ctx = DistributedContext(device="cpu", global_rank=rank, world_size=2)
        for objective in ("sac", "td3"):
            for shared_trunk in (None, True, False):
                torch.manual_seed(13)
                algorithm, _, buffer = make_off_policy(
                    4,
                    2,
                    num_envs=4,
                    hidden_dims=(8,),
                    policy_loss=objective,
                    shared_trunk=shared_trunk,
                    dist_ctx=ctx,
                    batch_size=16,
                    gradient_steps=2,
                )
                fill_replay(buffer, 4, 4, 2, rows=12, seed=100 + rank)
                for _ in range(3):
                    algorithm.update()
                torch.save(
                    algorithm.checkpoint_state(), root / f"{objective}-{shared_trunk}-{rank}.pt"
                )
                algorithm.close()
    finally:
        dist.destroy_process_group()


def test_off_policy_ddp_keeps_all_training_state_equal(tmp_path: Path) -> None:
    processes = mp.spawn(_rank, args=(str(tmp_path),), nprocs=2, join=False)
    deadline = monotonic() + 30
    try:
        while not processes.join(timeout=max(0, deadline - monotonic())):
            if monotonic() >= deadline:
                raise AssertionError("Off-policy DDP did not complete within 30 seconds")
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.kill()
                process.join(5)
    for objective in ("sac", "td3"):
        for shared_trunk in (None, True, False):
            states = [
                torch.load(tmp_path / f"{objective}-{shared_trunk}-{rank}.pt", weights_only=True)
                for rank in range(2)
            ]
            torch.testing.assert_close(states[0], states[1], rtol=1e-5, atol=1e-6)
