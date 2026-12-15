import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
from sapg_fixtures import CRITIC_OBS_DIM, OBS_DIM, RandomEnv, sapg_cfg
from torch.multiprocessing.spawn import spawn

from dex_rl.algos.dagger import DAgger
from dex_rl.algos.ppo import PPO
from dex_rl.algos.ppo.config import CriticConfig, PPOConfig
from dex_rl.algos.sapg import SAPG, SapgPolicy
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors import LocalCollector
from dex_rl.models.factory import build_critic
from dex_rl.utils.distributed import DistributedContext
from tests.fixtures import make_critic, make_policy
from tests.helpers import end_rollout, rollout_step


def make_algo(actor_cadence: str, critic_cadence: str) -> PPO:
    return PPO(
        make_policy(3, 2, hidden_dims=[8]),
        SlotBuffer(horizon=4, slots_per_round=8, device="cpu"),
        {
            "num_envs": 8,
            "device": "cpu",
            "num_updates": 10,
            "num_epochs": 5,
            "minibatch_size": 8,
            "obs_stats_update": actor_cadence,
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
            "normalization": {
                "obs": {"enabled": True, "clip": 5.0},
                "value": {
                    "enabled": True,
                    "mode": "running",
                    "clip": 5.0,
                    "update_from": "values_and_returns",
                },
            },
        },
        critic=make_critic(5),
        critic_cfg={
            "normalize_input": True,
            "obs_stats_update": critic_cadence,
            "num_epochs": 5,
            "minibatch_size": 8,
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
            "obs_specs": {"critic_obs": {"shape": [5], "dtype": "float32"}},
        },
    )


def fill_rollout(algo: PPO) -> None:
    for _ in range(4):
        rollout_step(
            algo,
            {"obs": torch.randn(8, 3)},
            torch.ones(8),
            torch.zeros(8, dtype=torch.bool),
            critic_obs=torch.randn(8, 5),
        )
    end_rollout(algo, {"obs": torch.randn(8, 3)}, torch.randn(8, 5))


@pytest.mark.parametrize("actor_cadence,actor_count", [("first_epoch", 33)])
@pytest.mark.parametrize("critic_cadence,critic_count", [("first_epoch", 33)])
def test_independent_actor_and_critic_cadence(
    actor_cadence: str, actor_count: int, critic_cadence: str, critic_count: int
) -> None:
    algo = make_algo(actor_cadence, critic_cadence)
    fill_rollout(algo)
    assert all(math.isfinite(value) for value in algo.update().values())
    assert algo.policy.obs_normalizer.norms["obs"].count.item() == actor_count
    assert algo.critic.obs_normalizer.count.item() == critic_count
    algo.close()


def test_legacy_defaults_remain_first_pass_only() -> None:
    assert not hasattr(PPOConfig(), "obs_stats_update")
    assert not hasattr(CriticConfig(), "obs_stats_update")


@pytest.mark.parametrize("actor,critic", [("invalid", "first_epoch"), ("first_epoch", "invalid"),
                                            ("every_epoch", "first_epoch"), ("first_epoch", "every_epoch")])
def test_invalid_cadence_is_rejected_at_construction(actor: str, critic: str) -> None:
    with pytest.raises(ValueError, match="obs_stats_update"):
        make_algo(actor, critic)


def test_dagger_rejects_unsupported_every_pass_option() -> None:
    with pytest.raises(ValueError, match="obs_stats_update"):
        DAgger(
            make_policy(3, 2, hidden_dims=[8]),
            SlotBuffer(horizon=4, slots_per_round=8, device="cpu"),
            {
                "num_envs": 8,
                "device": "cpu",
                "actor_coef": 1.0,
                "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
                "obs_stats_update": "every_epoch",
            },
            dist_ctx=DistributedContext(device="cpu"),
        )


#: a loaded CI box can hold a spawned interpreter well past a minute before its first collective
GLOO_BUDGET_S = 300


def distributed_cadence(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=GLOO_BUDGET_S)
    )
    try:
        torch.manual_seed(42 + rank)
        np.random.seed(42 + rank)
        cfg = sapg_cfg(num_envs=32, world_size=2)
        cfg["algo_cfg"].update(
            num_envs=32,
            device="cpu",
            num_epochs=5,
            obs_stats_update="first_epoch",
            obs_keys_shapes={"obs": (OBS_DIM,), "sapg_coefficient": (1,)},
        )
        cfg["critic"].update(num_epochs=5, obs_stats_update="first_epoch")
        algo = SAPG(
            SapgPolicy(cfg["policy"], num_envs=32),
            SlotBuffer(horizon=16, slots_per_round=32, device="cpu"),
            cfg["algo_cfg"],
            critic=build_critic(cfg["critic"], CRITIC_OBS_DIM, num_envs=32, device="cpu"),
            critic_cfg=cfg["critic"],
            dist_ctx=DistributedContext(device="cpu", world_size=2, global_rank=rank),
        )
        collector = LocalCollector(
            RandomEnv(32),
            policy=algo.rollout_policy,
            buffer=algo.buffer,
            rollout_horizon=16,
            num_envs=32,
            seq_length=16,
        )
        stream = iter(collector)
        total_rows = 0.0
        for _ in range(2):
            next(stream)
            logs = algo.update()
            assert all(math.isfinite(value) for value in logs.values())
            rows = torch.tensor(logs["sapg_augmented_rows"], dtype=torch.float64)
            dist.all_reduce(rows)
            total_rows += rows.item()
            normalizer = algo.policy.obs_normalizer.norms["obs"]
            assert normalizer.count.item() == 1 + total_rows
            assert algo.critic.obs_normalizer.count.item() == 1 + total_rows
            for tensor in (
                *normalizer.state_dict().values(),
                *algo.critic.obs_normalizer.state_dict().values(),
                next(algo.policy.parameters()).detach(),
            ):
                values = [torch.empty_like(tensor) for _ in range(2)]
                dist.all_gather(values, tensor.contiguous())
                torch.testing.assert_close(values[0], values[1], rtol=0, atol=0)
        algo.close()
    finally:
        dist.destroy_process_group()


def test_recurrent_sapg_rms_cadence_and_cross_rank_agreement(tmp_path: Path) -> None:
    spawn(distributed_cadence, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True)
