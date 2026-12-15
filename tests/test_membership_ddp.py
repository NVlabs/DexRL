"""Real reducers preserve training across boundaries and fail together on host errors."""

from datetime import timedelta
from pathlib import Path
from time import monotonic

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.core.algorithm import Algorithm
from dex_rl.utils.distributed import DistributedContext, unwrap_ddp
from tests.fixtures import (
    fill_replay,
    make_critic,
    make_critic_cfg,
    make_off_policy,
    make_policy,
    make_recurrent_off_policy,
    make_rnd_cfg,
)
from tests.helpers import end_rollout, rollout_step
from tests.test_q_critic_trunk import ACTION_DIM as TRUNK_ACTION_DIM
from tests.test_q_critic_trunk import OBS_DIM as TRUNK_OBS_DIM
from tests.test_q_critic_trunk import _cfg as ensemble_trunk_cfg


class GlooMembership:
    """Exercise the host seam with real CPU collectives, including DDP's gradient hook."""

    @property
    def rank(self) -> int:
        return dist.get_rank()

    @property
    def size(self) -> int:
        return dist.get_world_size()

    @property
    def ddp_group(self) -> dist.ProcessGroup:
        assert dist.group.WORLD is not None
        return dist.group.WORLD

    def all_reduce(self, tensor: torch.Tensor, op: dist.ReduceOp.RedOpType) -> None:
        dist.all_reduce(tensor, op=op)

    def reduce_gradients(self, tensor: torch.Tensor, *, overlap: bool) -> torch.futures.Future[torch.Tensor]:
        return dist.all_reduce(tensor, async_op=True).get_future().then(
            lambda result: result.value()[0].div_(self.size))

    def broadcast(self, tensor: torch.Tensor, source: int) -> None:
        dist.broadcast(tensor, src=source)

    def barrier(self) -> None:
        dist.barrier()

    def all_gather_bytes(self, value: bytes) -> list[bytes]:
        values = [b""] * self.size
        dist.all_gather_object(values, value)
        return values

    def close(self) -> None:
        dist.destroy_process_group()


def _ppo(ctx: DistributedContext, variant: str) -> PPO:
    cfg = {
        "obs_shape": (4,), "action_shape": (2,), "num_envs": 4, "device": "cpu",
        "num_epochs": 1, "minibatch_size": 16,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    critic, critic_cfg = None, None
    policy = make_policy(4, 2, hidden_dims=[8])
    if variant == "critic":
        cfg["critic_obs_shape"] = (5,)
        critic, critic_cfg = make_critic(5), make_critic_cfg(5)
        critic_cfg.update(num_epochs=1, minibatch_size=16)
    if variant == "rnd":
        exploration = make_rnd_cfg(4)
        exploration["reward_normalization"] = {"enabled": True, "mode": "reward_std", "clip": None}
        cfg.update(exploration=exploration, obs_keys_shapes={"obs": (4,)})
    return PPO(policy, SlotBuffer(horizon=4, slots_per_round=4, device="cpu"), cfg,
               critic=critic, critic_cfg=critic_cfg, dist_ctx=ctx)


def _update_ppo(algo: PPO, rank: int, step: int) -> None:
    data_rng = torch.Generator().manual_seed(100 + 10 * step + rank)
    for _ in range(4):
        rollout_step(algo, {"obs": torch.randn(4, 4, generator=data_rng)},
                     torch.randn(4, generator=data_rng), torch.zeros(4, dtype=torch.bool),
                     critic_obs=torch.randn(4, 5, generator=data_rng) if algo.critic else None)
    end_rollout(algo, {"obs": torch.randn(4, 4, generator=data_rng)},
                last_critic_obs=torch.randn(4, 5, generator=data_rng) if algo.critic else None)
    algo.update()


def _reducers(algo: Algorithm) -> list[DistributedDataParallel]:
    modules = [algo.policy]
    if isinstance(algo, PPO):
        if algo.critic is not None:
            modules.append(algo.critic.net)
        if algo.exploration is not None:
            modules.append(algo.exploration.net)
    else:
        modules.extend(algo.q_critic.nets)
        if algo.q_critic.trunk_net is not None:
            modules.append(algo.q_critic.trunk_net)
    assert all(isinstance(module, DistributedDataParallel) for module in modules)
    return modules


def _compare_training(rank: int, backend: GlooMembership) -> None:
    # Off-policy variants: the actor-side shared trunk (None / detached / trained) and the
    # critic ensemble's own recurrent trunk, a reducer beside the members'.
    cases = [(objective, trunk) for objective in ("sac", "td3") for trunk in (None, True, False, "ensemble")]
    cases += [("ppo", variant) for variant in ("plain", "critic", "rnd")]
    for objective, variant in cases:
        states = []
        for rewrap in (False, True):
            torch.manual_seed(13)
            ctx = DistributedContext(device="cpu", backend=backend)
            if objective == "ppo":
                algo = _ppo(ctx, variant)
            elif variant == "ensemble":
                algo, _, buffer = make_recurrent_off_policy(
                    TRUNK_OBS_DIM, TRUNK_ACTION_DIM, num_envs=4, policy_loss=objective,
                    q_critic_cfg=ensemble_trunk_cfg(obs_key="obs"), seq_length=4, burn_in=4,
                    dist_ctx=ctx, batch_size=4, gradient_steps=2, capacity_per_env=64)
                fill_replay(buffer, 4, TRUNK_OBS_DIM, TRUNK_ACTION_DIM, rows=64, seed=100 + rank)
            else:
                algo, _, buffer = make_off_policy(
                    4, 2, num_envs=4, hidden_dims=(8,), policy_loss=objective,
                    shared_trunk=variant, dist_ctx=ctx, batch_size=16, gradient_steps=2)
                fill_replay(buffer, 4, 4, 2, rows=12, seed=100 + rank)
            for step in range(4):
                if rewrap and step == 2:
                    # A real DDP constructor must leave rank-local buffers intact.
                    unwrap_ddp(algo.policy).register_buffer("rank_local_history", torch.tensor(float(rank)))
                    old = _reducers(algo)
                    parameters = [(id(p), p.data_ptr()) for p in algo.policy.parameters()]
                    algo.prepare_membership_change(2)
                    algo.finish_membership_change()
                    for original, rebuilt in zip(old, _reducers(algo), strict=True):
                        assert original is not rebuilt
                        assert unwrap_ddp(original) is unwrap_ddp(rebuilt)
                    assert parameters == [(id(p), p.data_ptr()) for p in algo.policy.parameters()]
                    assert algo.policy.rank_local_history.item() == rank
                    del unwrap_ddp(algo.policy).rank_local_history
                if objective == "ppo":
                    _update_ppo(algo, rank, step)
                else:
                    algo.update()
            state = algo.checkpoint_state()
            if objective == "ppo" and variant == "rnd":
                # Membership merges must preserve the training diagnostic window.
                assert state["exploration"]["constant_obs_checks_remaining"] == 6
                assert state["exploration"].pop("mask_rng_backend") == "cpu"
            states.append(state)
            algo.close()
        torch.testing.assert_close(states[0], states[1], rtol=1e-5, atol=1e-6)


def _late_rnd_join(rank: int, backend: GlooMembership) -> None:
    algo = _ppo(DistributedContext(device="cpu"), "rnd")
    state = [None]
    if rank == 0:
        for _ in range(12):
            algo.exploration.advance_stats({"obs": torch.randn(2, 4, 4)})
            algo.exploration.merge_across_ranks()
        algo.prepare_membership_change(2)
        state[0] = algo.checkpoint_state()
    dist.broadcast_object_list(state, src=0)
    # Hosts install their backend before restoring an admitted learner.
    algo.dist.backend = backend
    if rank == 1:
        algo.restore_checkpoint(state[0])
    algo.finish_membership_change()
    _update_ppo(algo, rank, 0)
    assert algo.exploration.state_dict()["constant_obs_checks_remaining"] == 0
    # Both ranks finish their last collective before either destroys the group.
    dist.barrier()
    algo.close()


def _hook_failure(rank: int, backend: GlooMembership) -> None:
    algo, _, _ = make_off_policy(4, 2, dist_ctx=DistributedContext(device="cpu", backend=backend))

    for error_type in (RuntimeError, KeyboardInterrupt, SystemExit):
        def check_alignment(attr: str, iteration: int) -> None:
            if rank == 1:
                raise error_type("IPC alignment lost")

        algo.post_rewrap_hooks.clear()
        algo.add_post_rewrap_hook(check_alignment)
        expected = error_type if rank == 1 else RuntimeError
        message = "IPC alignment lost" if rank == 1 else "Membership post-rewrap check"
        with pytest.raises(expected, match=message):
            algo.finish_membership_change()
        # Neither an error nor an interrupt may strand the healthy peer.
        dist.barrier()
    algo.close()


def _rank(rank: int, directory: str, scenario: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{directory}/store", rank=rank,
                            world_size=2, timeout=timedelta(seconds=20))
    try:
        backend = GlooMembership()
        checks = {"training": _compare_training, "rnd_join": _late_rnd_join,
                  "hook_failure": _hook_failure}
        checks[scenario](rank, backend)
    finally:
        if dist.is_initialized():   # the scenario's close() already destroyed it
            dist.destroy_process_group()


@pytest.mark.parametrize("scenario", ["training", "rnd_join", "hook_failure"])
def test_membership_boundaries_with_real_reducers(tmp_path: Path, scenario: str) -> None:
    processes = mp.spawn(_rank, args=(str(tmp_path), scenario), nprocs=2, join=False)
    deadline = monotonic() + 60
    try:
        while not processes.join(timeout=max(0, deadline - monotonic())):
            if monotonic() >= deadline:
                raise AssertionError("Membership boundary did not complete within 60 seconds")
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.kill()
                process.join(5)
