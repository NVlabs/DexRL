"""DDP must preserve PPO's mean gradient at fixed global samples and LR."""
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_rl.algos.losses.policy import DecoupledPPOLoss, PPOClipLoss, PPOClipLossWithTarget
from dex_rl.utils.distributed import DistributedContext


def _rank(rank, world_size, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=world_size, timeout=timedelta(seconds=45))
    try:
        ctx = DistributedContext(device="cpu", global_rank=rank, world_size=world_size)
        torch.manual_seed(19)
        x = torch.randn(32, 3)
        advantages = torch.randn(32)
        behavior = torch.randn(32) * 0.1
        for loss_cls in (PPOClipLoss, PPOClipLossWithTarget, DecoupledPPOLoss):
            torch.manual_seed(7)
            reference = torch.nn.Linear(3, 1)
            model = torch.nn.Linear(3, 1)
            model.load_state_dict(reference.state_dict())
            model = ctx.wrap_ddp(model)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            ref_optimizer = torch.optim.Adam(reference.parameters(), lr=1e-3)
            loss_fn = loss_cls(name="policy")
            local = slice(rank * 32 // world_size, (rank + 1) * 32 // world_size)
            for _ in range(3):
                def loss(network, rows):
                    return loss_fn.compute(log_prob_new=network(x[rows]).squeeze(-1),
                                           log_prob_behavior=behavior[rows],
                                           log_prob_target=behavior[rows],
                                           advantage=advantages[rows])[0]
                DistributedContext(device="cpu").backward_step(
                    loss(reference, slice(None)), ref_optimizer, reference.parameters(),
                    max_grad_norm=0.5)
                ctx.backward_step(loss(model, local), optimizer, model.parameters(), max_grad_norm=0.5)
                for actual, expected in zip(model.parameters(), reference.parameters()):
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_ppo_step_matches_single_rank_global_batch(tmp_path, world_size):
    mp.spawn(_rank, args=(world_size, f"file://{tmp_path / 'rendezvous'}"),
             nprocs=world_size, join=True)
