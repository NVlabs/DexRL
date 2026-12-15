"""Regression coverage for legacy clips and rank-local SAPG continuation."""
from datetime import timedelta
from pathlib import Path
import random

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_sapg import make_algo
from sapg_fixtures import RandomEnv
from dex_rl.collectors import LocalCollector

from dex_rl.config import TrainingRunConfig
from dex_rl.utils.policy_player import _clip_values
from dex_rl.utils.distributed import unwrap_ddp


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("raw", ["absent", None, 10.0])
def test_legacy_clip_preserved_at_config_and_playback_seams(enabled, raw):
    cfg = {"algorithm": "ppo", "algo_cfg": {"normalization": {
        "obs": {"enabled": enabled, "clip": 5.0}}}}
    if raw != "absent":
        cfg["clip_observations"] = raw
    expected = (5.0 if enabled else None) if raw == "absent" else raw
    exp = TrainingRunConfig.from_dex_rl_cfg(cfg, task_id="test", algorithm="ppo", num_envs=4, device="cpu")
    assert exp.clip_observations == expected
    assert TrainingRunConfig.from_yaml_dict(cfg).clip_observations == expected
    for saved in (cfg, exp, exp.to_dict()):
        assert _clip_values(saved)[1] == expected


def _resume_worker(rank, root):
    dist.init_process_group("gloo", init_method=f"file://{root}/rendezvous",
                            rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        algo = make_algo(world_size=2, rank=rank)
        collector = LocalCollector(RandomEnv(32), policy=algo.rollout_policy, buffer=algo.buffer,
                                   rollout_horizon=16, num_envs=32, seq_length=16)
        next(iter(collector))
        algo.update()
        random.seed(70 + rank)
        np.random.seed(80 + rank)
        torch.manual_seed(90 + rank)
        algo.prepare_checkpoint()
        if rank == 0:
            torch.save(algo.checkpoint_state(), Path(root) / "checkpoint.pth")
        dist.barrier()
        expected = (random.random(), np.random.random(), torch.rand(4))
        state = torch.load(Path(root) / "checkpoint.pth", weights_only=True)
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        for parameter in algo.policy.parameters():
            parameter.data.zero_()
        algo.restore_checkpoint(state)
        assert algo._update_count == state["update_count"] == 1
        torch.testing.assert_close(unwrap_ddp(algo.policy).state_dict(), state["policy"], rtol=0, atol=0)
        torch.testing.assert_close(algo.optimizer.state_dict(), state["optimizer"], rtol=0, atol=0)
        assert random.random() == expected[0]
        assert np.random.random() == expected[1]
        torch.testing.assert_close(torch.rand(4), expected[2], rtol=0, atol=0)
        bad = dict(state)
        bad["sapg_rank_rng"] = state["sapg_rank_rng"][:1]
        with pytest.raises(ValueError, match="rank RNG"):
            algo.restore_checkpoint(bad)
        algo.close()
    finally:
        dist.destroy_process_group()


def test_two_rank_checkpoint_restores_distinct_rng_streams(tmp_path):
    mp.spawn(_resume_worker, args=(str(tmp_path),), nprocs=2)


def test_legacy_single_rank_rng_checkpoint_remains_readable():
    from dex_rl.algos.sapg.ladder import capture_rng_state
    algo = make_algo()
    try:
        state = algo.checkpoint_state()
        state["sapg_contract"]["version"] = 2
        state["sapg_contract"].pop("world_size")
        state["sapg_process_rng"] = capture_rng_state(cuda_device="cpu")
        state.pop("sapg_rank_rng")
        algo.restore_checkpoint(state)
    finally:
        algo.close()
