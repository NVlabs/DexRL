"""Chunked cloning uses the same valid-control objective across learner ranks."""

import copy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_rl.algos.dagger import DAgger
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.distributed import DistributedContext
from tests.fixtures import make_policy_cfg


def _check_bc_gradients(rank: int, rendezvous: str, chunk_size: int, loss_type: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        torch.manual_seed(51)
        policy_cfg = make_policy_cfg(3, 1)
        policy_cfg["graph"]["action_head"]["action_chunk_size"] = chunk_size
        policy = ComposedPolicy(policy_cfg, num_envs=2)
        cfg = {
            "num_envs": 2,
            "device": "cpu",
            "minibatch_size": 2,
            "num_epochs": 1,
            "actor_coef": 0.0,
            "bc_loss_type": loss_type,
            "bc_weight": 1.0,
            "optimizer": {"type": "torch.optim.SGD", "lr": 0.01},
        }
        reference = DAgger(
            copy.deepcopy(policy),
            None,
            dict(cfg),
            rollout_horizon=chunk_size,
            dist_ctx=DistributedContext(device="cpu"),
        )
        distributed = DAgger(
            policy,
            None,
            dict(cfg),
            rollout_horizon=chunk_size,
            dist_ctx=DistributedContext(device="cpu", global_rank=rank, world_size=2),
        )
        event_shape = (1,) if chunk_size == 1 else (chunk_size, 1)
        teacher_loc = torch.tensor([1.0, 1.0, 3.0, 3.0]).reshape(4, *([1] * len(event_shape)))
        full = {
            "obs": torch.zeros(4, 3),
            "action": torch.zeros(4, *event_shape),
            "teacher_loc": teacher_loc.expand(4, *event_shape),
            "teacher_scale": torch.ones(4, *event_shape),
        }
        if chunk_size > 1:
            full["action_valid_mask"] = torch.tensor(
                [
                    [True, False, False, False],
                    [True, False, False, False],
                    [True, True, True, True],
                    [True, True, False, False],
                ]
            )
        local = {key: value[rank * 2 : (rank + 1) * 2] for key, value in full.items()}
        for algo, batch in ((reference, full), (distributed, local)):
            context = algo.build_loss_context(batch, {"obs": batch["obs"]})
            loss, _ = algo.losses.compute_all(**context)
            loss.backward()
        for actual, expected in zip(
            distributed.policy.parameters(), reference.policy.parameters(), strict=True
        ):
            if expected.grad is None:
                assert actual.grad is None
            else:
                torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-5, atol=1e-7)
        reference.close()
        distributed.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("loss_type", ["mse", "kl"])
def test_bc_ddp_gradient_matches_pooled_valid_controls(
    tmp_path: Path, chunk_size: int, loss_type: str
) -> None:
    mp.spawn(
        _check_bc_gradients,
        args=(f"file://{tmp_path / 'rendezvous'}", chunk_size, loss_type),
        nprocs=2,
        join=True,
    )
