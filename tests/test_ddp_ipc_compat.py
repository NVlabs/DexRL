"""DDP / IPC compatibility — keep parameter names unprefixed.

When dex_scale's :class:`GPUPolicyManager` shares the learner's
policy/critic tensors with rollout workers via CUDA IPC, it walks
``module.named_parameters()`` and uses the names as keys on the
rollout side. The rollout side reconstructs a fresh (un-wrapped)
policy and maps tensors back by those names.

A PyTorch :class:`DistributedDataParallel`-wrapped module prefixes
every parameter name with ``module.`` (e.g.
``module._graph.blocks.encoder.net.0.weight``). If the learner's
:meth:`Algorithm.networks_for_sharing` returned the wrapped module
directly, the rollout side would see names like ``_graph.blocks.encoder....``
and the lookup would silently miss every key — manifesting in
production as "policy never updates" plateaus.

The fix is :func:`dex_rl.utils.distributed.unwrap_ddp`, applied at
the IPC boundary. This test pins that fix: parameter names returned
by ``networks_for_sharing`` are byte-identical between a bare
single-rank run and a DDP-wrapped multi-rank run.
"""
from __future__ import annotations

import os
import tempfile
from typing import Dict

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _bare_param_names() -> Dict[str, list]:
    """Build a single-rank PPO and collect every shareable param name."""
    from dex_rl.algos.ppo import PPO
    from dex_rl.buffers import SlotBuffer
    from dex_rl.utils.distributed import DistributedContext
    from tests.fixtures import make_policy, DummyCritic

    ctx = DistributedContext(device="cpu")
    policy = make_policy(obs_dim=4, action_dim=2, hidden_dims=[8])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    pc_net = DummyCritic(5)
    algo = PPO(policy, buffer, {
        "obs_shape": (4,), "action_shape": (2,),
        "critic_obs_shape": (5,),
        "num_envs": 2, "device": "cpu",
        "minibatch_size": 8, "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }, critic=pc_net,
       critic_cfg={"minibatch_size": 8, "num_epochs": 1,
           "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [5], "dtype": "float32"}}},
       dist_ctx=ctx)
    nets = algo.networks_for_sharing()
    return {k: list(dict(m.named_parameters()).keys())
            for k, m in nets.items()}


def _ddp_worker(rank: int, world_size: int, init_file: str, out_path: str):
    """2-rank worker that builds a DDP-wrapped PPO and dumps param names."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    dist.init_process_group(
        backend="gloo", init_method=f"file://{init_file}",
        rank=rank, world_size=world_size,
    )
    from dex_rl.algos.ppo import PPO
    from dex_rl.buffers import SlotBuffer
    from dex_rl.utils.distributed import DistributedContext
    from tests.fixtures import make_policy, DummyCritic

    ctx = DistributedContext(device="cpu", local_rank=0,
                             global_rank=rank, world_size=world_size)
    policy = make_policy(obs_dim=4, action_dim=2, hidden_dims=[8])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    pc_net = DummyCritic(5)
    algo = PPO(policy, buffer, {
        "obs_shape": (4,), "action_shape": (2,),
        "critic_obs_shape": (5,),
        "num_envs": 2, "device": "cpu",
        "minibatch_size": 8, "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }, critic=pc_net,
       critic_cfg={"minibatch_size": 8, "num_epochs": 1,
           "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [5], "dtype": "float32"}}},
       dist_ctx=ctx)

    nets = algo.networks_for_sharing()
    names = {k: list(dict(m.named_parameters()).keys())
             for k, m in nets.items()}

    if rank == 0:
        torch.save(names, out_path)
    dist.barrier()
    dist.destroy_process_group()


def _ddp_param_names() -> Dict[str, list]:
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "rendezvous")
        out_path = os.path.join(tmp, "names.pt")
        ctx = mp.get_context("spawn")
        procs = [
            ctx.Process(target=_ddp_worker,
                        args=(rank, 2, init_file, out_path))
            for rank in range(2)
        ]
        for p in procs: p.start()
        for p in procs: p.join(timeout=120)
        for p in procs:
            assert p.exitcode == 0, f"worker exited with {p.exitcode}"
        return torch.load(out_path, weights_only=False)


def test_networks_for_sharing_param_names_match_bare_module():
    """``networks_for_sharing()`` parameter names are identical across
    single-rank and DDP-wrapped builds.

    The IPC layer relies on these names as dict keys when reconstructing
    the policy on the rollout side. If the names diverged (e.g. DDP's
    ``module.`` prefix leaked through), every IPC tensor would land in
    the wrong slot — equivalent to a silent "policy never updates" bug
    in production multi-GPU runs.
    """
    bare = _bare_param_names()
    ddp = _ddp_param_names()

    assert bare.keys() == ddp.keys(), (
        f"networks_for_sharing returned different network keys under "
        f"single-rank vs DDP: bare={list(bare.keys())} "
        f"ddp={list(ddp.keys())}"
    )
    for key in bare:
        assert bare[key] == ddp[key], (
            f"Parameter names for network ``{key}`` differ between "
            f"single-rank and DDP. This means ``unwrap_ddp`` was not "
            f"applied on one of the paths, and the dex_scale IPC layer "
            f"would silently mis-route tensors.\n"
            f"  single-rank: {bare[key][:3]}...\n"
            f"  DDP:         {ddp[key][:3]}..."
        )

    # Spot-check: no name starts with ``module.`` (the DDP prefix).
    for key, names in ddp.items():
        for name in names:
            assert not name.startswith("module."), (
                f"Network ``{key}`` returned param name ``{name}`` with "
                f"the DDP ``module.`` prefix — IPC compat will break. "
                f"Ensure ``networks_for_sharing`` calls ``unwrap_ddp``."
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
