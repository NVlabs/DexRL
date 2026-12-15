"""SAPG donor targets and collection/capture boundaries in control-step units."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from sapg_fixtures import ACTION_DIM, CRITIC_OBS_DIM, OBS_DIM, RandomEnv, sapg_cfg

from dex_rl.algos.sapg import SAPG, SapgPolicy
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors import LocalCollector
from dex_rl.core.buffer import Batch
from dex_rl.models.factory import build_critic
from dex_rl.utils.distributed import DistributedContext


def make_chunk_algo(chunk_size: int, world_size: int = 1, rank: int = 0) -> SAPG:
    n = 64 // world_size
    cfg = sapg_cfg(num_envs=n, world_size=world_size)
    cfg["policy"]["graph"]["action_head"]["action_chunk_size"] = chunk_size
    cfg["policy"]["graph"]["action_head_log_std"]["action_dim"] = (
        "${eval:'${policy.graph.action_head.action_dim} * "
        "${policy.graph.action_head.action_chunk_size}'}"
    )
    cfg = OmegaConf.to_container(OmegaConf.create(cfg), resolve=True)
    cfg["algo_cfg"].update(
        num_envs=n, device="cpu", obs_keys_shapes={"obs": (OBS_DIM,), "sapg_coefficient": (1,)}
    )
    policy = SapgPolicy(cfg["policy"], num_envs=n)
    critic = build_critic(cfg["critic"], CRITIC_OBS_DIM, num_envs=n, device="cpu")
    return SAPG(
        policy,
        SlotBuffer(horizon=16 // chunk_size, slots_per_round=n, device="cpu"),
        cfg["algo_cfg"],
        critic=critic,
        critic_cfg=cfg["critic"],
        dist_ctx=DistributedContext(device="cpu", world_size=world_size, global_rank=rank),
        rollout_horizon=16,
    )


def collect(algo: SAPG) -> None:
    collector = LocalCollector(
        RandomEnv(algo.num_envs),
        policy=algo.rollout_policy,
        buffer=algo.buffer,
        rollout_horizon=algo.rollout_horizon,
        num_envs=algo.num_envs,
        seq_length=algo.decision_seq_length,
        discount=algo.gamma,
    )
    next(iter(collector))


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_sapg_preserves_rollout_contract_and_declared_scale_width(chunk_size: int) -> None:
    algo = make_chunk_algo(chunk_size)
    try:
        wrapper = algo.rollout_policy
        assert wrapper.discount == algo.gamma
        assert wrapper.decision_horizon == 16 // chunk_size
        assert wrapper.decision_seq_length == 16 // chunk_size
        assert wrapper.decision_snapshot_stride == 16 // chunk_size
        assert algo.policy.blocks["action_head_log_std"].table.weight.shape == (
            32,
            ACTION_DIM * chunk_size,
        )
        expected = (ACTION_DIM,) if chunk_size == 1 else (chunk_size, ACTION_DIM)
        assert algo.policy.predict_bus_specs["action"].shape == expected
    finally:
        algo.close()


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("owner", ["actor", "critic"])
def test_sapg_capture_admission_uses_decision_windows(chunk_size: int, owner: str) -> None:
    algo = make_chunk_algo(chunk_size)
    try:
        # All 66 augmented windows fit one batch; a 128-row batch leaves a
        # larger final window batch for both singleton and chunked collection.
        algo.minibatch_size = algo.critic.minibatch_size = 66 * algo.decision_seq_length
        algo._refuse_shorter_last_minibatch(algo.buffer)
        if owner == "actor":
            algo.minibatch_size = 128
        else:
            algo.critic.minibatch_size = 128
        with pytest.raises(ValueError, match="66 windows"):
            algo._refuse_shorter_last_minibatch(algo.buffer)
    finally:
        algo.close()


def check_donor_targets(algo: SAPG, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise full continuations, terminations and every timeout prefix."""
    monkeypatch.setattr("dex_rl.algos.sapg.algo.sample_repeat_indices", lambda *args: [0, 1])
    monkeypatch.setattr(
        algo.critic, "estimate", lambda obs, *args, **kwargs: torch.full(obs.shape[:-1], 10.0)
    )
    with algo.buffer.acquire() as original:
        cases = [("continue", algo.action_chunk_size), ("terminal", 1)]
        cases += [("timeout", prefix) for prefix in range(1, algo.action_chunk_size + 1)]
        for kind, prefix in cases:
            data = {
                key: value.clone() if isinstance(value, torch.Tensor) else value
                for key, value in original.data.items()
            }
            data["source_coefficient"] = data["sapg_coefficient"].clone()
            data["done"].fill_(kind != "continue")
            data["terminal_done"].fill_(kind != "continue")
            data["truncated"].fill_(kind == "timeout")
            prefixes = torch.full((original.N,), prefix)
            if kind == "timeout":
                prefixes = (torch.arange(original.N) + prefix - 1) % algo.action_chunk_size + 1
            data["source_prefix"] = prefixes.expand(original.T, -1)
            if algo.action_chunk_size > 1:
                data["action_valid_mask"].copy_(
                    torch.arange(algo.action_chunk_size) < prefixes.unsqueeze(-1)
                )
            batch = Batch(
                data,
                original.T,
                original.N,
                "cpu",
                {key: {} for key in ("flat", "flat_rnn", "seq", "seq_rnn")},
                None,
            )
            algo._returns = torch.full((batch.T, batch.N), -7.0)
            algo._advantages = torch.full((batch.T, batch.N), -8.0)
            result = algo.prepare_training_batch(batch, torch.full((batch.T, batch.N), 2.0))
            donor = (result.data["sapg_coefficient"] != result.data["source_coefficient"])[..., 0]
            assert donor.sum().item() == batch.T * (2 // algo.dist.world_size)
            expected = torch.full_like(algo._returns[donor], 2.0)
            if kind != "terminal":
                expected += 10.0 * algo.gamma ** result.data["source_prefix"][donor]
            torch.testing.assert_close(algo._returns[donor], expected)
            torch.testing.assert_close(algo._advantages[donor], expected - 10.0)
            assert torch.all(algo._returns[~donor] == -7.0)
            assert torch.all(algo._advantages[~donor] == -8.0)
            if algo.action_chunk_size > 1:
                torch.testing.assert_close(
                    result.data["action_valid_mask"][donor].sum(-1),
                    result.data["source_prefix"][donor],
                )


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_sapg_donor_discounts_and_update(chunk_size: int) -> None:
    algo = make_chunk_algo(chunk_size)
    try:
        collect(algo)
        with pytest.MonkeyPatch.context() as monkeypatch:
            check_donor_targets(algo, monkeypatch)
        collect(algo)
        logs = algo.update()
        assert all(torch.isfinite(torch.tensor(value)) for value in logs.values())
        assert logs["sapg_augmented_rows"] == (16 // chunk_size) * 66
    finally:
        algo.close()


def distributed_donor_worker(rank: int, rendezvous: str, chunk_size: int) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=45),
    )
    try:
        algo = make_chunk_algo(chunk_size, world_size=2, rank=rank)
        try:
            collect(algo)
            with pytest.MonkeyPatch.context() as monkeypatch:
                check_donor_targets(algo, monkeypatch)
            collect(algo)
            logs = algo.update()
            assert all(torch.isfinite(torch.tensor(value)) for value in logs.values())
            assert logs["sapg_augmented_rows"] == (16 // chunk_size) * 33
        finally:
            algo.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_sapg_distributed_donor_discounts_and_update(tmp_path, chunk_size: int) -> None:
    mp.spawn(distributed_donor_worker, args=(str(tmp_path / "gloo"), chunk_size), nprocs=2)
