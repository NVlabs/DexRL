"""A PPO update issues the collectives it issued before the two-pass advantage normalization.

The cross-rank advantage normalization keeps a single all-reduce — every rank's count, sum
and centered second moment travel in one packed buffer and merge with the parallel-variance
formula, so the two-pass numerics cost no second collective. Two gloo ranks each run two PPO
updates and count every call that reaches ``torch.distributed`` during the second one (the first
binds the buffer, once-per-run traffic; DDP's gradient reduction lives in its C++ reducer on both
trees and is not a learner call). ``DEVELOP_REFERENCE`` was measured with :func:`measure` on
dex-rl develop 5c4dbb86 (2026-10-15) with the same recipe and the same two ranks.
"""
from __future__ import annotations

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 2
#: per-rank calls into torch.distributed during one steady-state update on develop 5c4dbb86:
#: the cross-rank advantage normalization (one packed all_reduce) and the normalizer merge
DEVELOP_REFERENCE = {"all_reduce": 2, "broadcast": 0, "barrier": 0, "broadcast_object_list": 0, "all_gather_object": 0}
COUNTED = tuple(DEVELOP_REFERENCE)


def _one_update(rank: int) -> dict[str, int]:
    """Build a plain PPO on this rank, run one update, return the collective counts."""
    from dex_rl.algos.ppo import PPO
    from dex_rl.buffers import SlotBuffer
    from dex_rl.utils.distributed import DistributedContext
    from tests.fixtures import make_policy
    from tests.helpers import end_rollout, rollout_step

    counts = {name: 0 for name in COUNTED}
    for name in COUNTED:
        original = getattr(dist, name)

        def counting(*args, _name=name, _original=original, **kwargs):
            counts[_name] += 1
            return _original(*args, **kwargs)
        setattr(dist, name, counting)
    torch.manual_seed(rank)
    num_envs, horizon, obs_dim, action_dim = 4, 4, 3, 2
    policy = make_policy(obs_dim, action_dim, hidden_dims=[8, 8])
    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu")
    cfg = {"obs_shape": (obs_dim,), "action_shape": (action_dim,), "num_envs": num_envs, "device": "cpu",
           "minibatch_size": num_envs * horizon, "num_epochs": 1,
           "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
           "normalization": {"obs": {"enabled": True, "clip": 5.0},
                             "value": {"enabled": True, "mode": "running", "clip": 5.0, "update_from": "returns"},
                             "advantage": {"enabled": True, "scope": "rollout", "cross_rank": True}}}
    algo = PPO(policy, buffer, cfg, dist_ctx=DistributedContext(device="cpu", global_rank=rank, world_size=WORLD))

    def one_update() -> dict:
        for _ in range(horizon):
            rollout_step(algo, {"obs": torch.randn(num_envs, obs_dim)}, torch.randn(num_envs),
                         torch.zeros(num_envs, dtype=torch.bool))
        end_rollout(algo, {"obs": torch.randn(num_envs, obs_dim)})
        return algo.update()
    one_update()                                         # the first update binds the buffer: once-per-run traffic
    for name in counts:
        counts[name] = 0
    one_update()                                         # the steady-state cost of one update
    return counts


def _worker(rank: int, init_file: str, out_tmpl: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    counts = _one_update(rank)
    torch.save(counts, out_tmpl.format(rank))
    dist.barrier()
    dist.destroy_process_group()


def measure() -> list[dict[str, int]]:
    """The per-rank collective counts of one PPO update under two gloo ranks."""
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "rendezvous")
        out_tmpl = os.path.join(tmp, "counts_{}.pt")
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_worker, args=(r, init_file, out_tmpl)) for r in range(WORLD)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=300)
        for p in procs:
            assert p.exitcode == 0, f"worker exited with {p.exitcode}"
        return [torch.load(out_tmpl.format(r), weights_only=True) for r in range(WORLD)]


@pytest.fixture(scope="module")
def counts():
    return measure()


def test_update_collectives_are_rank_consistent_and_unchanged(counts):
    """Every rank issues the same collectives, and the count is develop's."""
    assert counts[0] == counts[1], counts
    assert counts[0] == DEVELOP_REFERENCE, counts[0]
