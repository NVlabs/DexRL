from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import cast

import pytest
import test_sapg
import torch
import torch.distributed as dist
import yaml
from sapg_fixtures import ACTION_DIM, CRITIC_OBS_DIM, OBS_DIM, RAW_OBS_DIMS, sapg_cfg
from test_critic_initialization import make_algo
from test_periodic_evaluation import _FakeCheckpointManager, _FakeEvaluationRunner, _FakeLogger
from test_sapg import NamedObservationEnv, RandomEnv
from torch.multiprocessing.spawn import spawn

from dex_rl.algos.registry import assemble_algorithm, assemble_buffer
from dex_rl.algos.sapg.primitives import SapgRunningNorm
from dex_rl.collectors import LocalCollector
from dex_rl.config import EarlyStopConfig, EarlyStopGateConfig, EvaluationConfig, TrainingRunConfig
from dex_rl.core.planner import build_planner
from dex_rl.core.vec_env import VecEnv
from dex_rl.utils.checkpoint import CheckpointManager, load_run_config
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.env import EnvInfo, TrainingEnv
from dex_rl.utils.evaluation import EvaluationRunner
from dex_rl.utils.logger import CompositeLogger
from dex_rl.utils.training import default_train_loop


@pytest.mark.parametrize(
    "key,width", [("obs", OBS_DIM), ("critic_obs", CRITIC_OBS_DIM), ("extra", 8)]
)
def test_named_observation_rnd_collects_boundaries_and_updates(key: str, width: int) -> None:
    cfg = sapg_cfg()
    graph = {
        "head": {
            "type": "MLPHeadBlock",
            "input_dim": width,
            "output_dim": 8,
            "hidden_dims": [8],
            "activation": "elu",
            "inputs": {"emb": key},
            "outputs": {"prediction": "rnd_emb"},
        }
    }
    cfg["algo_cfg"]["exploration"] = {
        "type": "dex_rl.algos.exploration.rnd.RND",
        "weight": 0.01,
        "obs_specs": {key: "???"},
        "obs_clip": 5.0,
        "reward_normalization": {"enabled": False},
        "update_proportion": 1.0,
        "predictor_update": "first_epoch",
        "optimizer": {"type": "torch.optim.Adam", "lr": 0.001},
        "target_graph": graph,
        "predictor_graph": graph,
        "output_key": "rnd_emb",
    }
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg, task_id="named-rnd", algorithm="sapg", num_envs=64, device="cpu"
    )
    exp.set_env_info(
        EnvInfo(
            obs_dim=OBS_DIM,
            action_dim=ACTION_DIM,
            critic_obs_dim=CRITIC_OBS_DIM,
            obs_groups=cfg["obs_groups"],
            obs_space_shapes={
                **{name: (size,) for name, size in RAW_OBS_DIMS.items()},
                "privileged": (CRITIC_OBS_DIM - OBS_DIM,),
            },
            episode_length_steps=600,
        )
    )
    exp.resolve_env_info()
    buffer = assemble_buffer("sapg", exp=exp, device="cpu")
    algo = assemble_algorithm(
        "sapg", exp=exp, dist_ctx=DistributedContext(device="cpu"), buffer=buffer
    )
    assert exp.clip_actions is not None
    env = TrainingEnv(
        NamedObservationEnv(64),
        obs_groups=exp.obs_groups,
        clip_obs=exp.clip_observations,
        pack_policy_obs=exp.pack_policy_obs,
        clip_actions=exp.clip_actions,
        passthrough_keys=algo.collection_passthrough_keys,
    )
    collector = LocalCollector(
        cast(VecEnv, env),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=16,
        num_envs=64,
        seq_length=16,
        metric_env_mask=(algo.ladder.local_coefficient_ids == 0),
    )
    stream = iter(collector)
    for _ in range(2):
        next(stream)
        metrics = algo.update()
        assert all(torch.isfinite(torch.tensor(value)).all() for value in metrics.values())
    assert algo.exploration.obs_specs[key].shape == (width,)
    assert algo.critic.optimizer.state
    algo.close()




def test_effective_critic_controls_are_saved_in_run_config() -> None:
    algo, exp = make_algo()
    assert exp.critic is not None
    assert exp.critic["planner"] == {"type": "EpochPermutation"}
    assert exp.critic["amp"] is None
    assert algo.critic.amp is False
    assert "obs_stats_update" not in exp.critic
    assert exp.init_components is None
    algo.close()


@pytest.mark.parametrize(
    "planner", [{"type": "MissingPlanner"}, {"type": "EpochPermutation", "shuffle": True}]
)
def test_critic_planner_error_names_critic_path(planner: dict[str, str | bool]) -> None:
    with pytest.raises((ValueError, ImportError), match="critic.planner"):
        build_planner(planner, shuffle=False, block_path="critic.planner")


def _large_mean_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        for seed in range(8):
            chunks = [
                10000
                + 0.01
                * torch.randn(256, 2, generator=torch.Generator().manual_seed(2 * seed + worker))
                for worker in range(2)
            ]
            norm = SapgRunningNorm((2,), clip=5.0, initial_count=0.0)
            norm.update(chunks[rank])
            variance: torch.Tensor = norm.state_dict()["var"]
            assert (variance >= 0).all()
            assert torch.isfinite(norm.normalize(chunks[rank])).all()
            torch.testing.assert_close(
                variance.double(), torch.cat(chunks).double().var(0), rtol=0.02, atol=1e-6
            )
    finally:
        dist.destroy_process_group()


def test_distributed_small_variance_survives_large_mean(tmp_path: Path) -> None:
    spawn(_large_mean_worker, args=(str(tmp_path / "large-mean-gloo"),), nprocs=2)


@pytest.mark.parametrize("critic_budget", [None, 7])
def test_critic_snapshot_keeps_budget_inheritance_on_reload(critic_budget: int | None) -> None:
    algo, exp = make_algo()
    assert exp.critic is not None and exp.env_info is not None
    if critic_budget is None:
        assert "num_updates" not in exp.critic
    elif critic_budget == 7:
        exp.critic["num_updates"] = critic_budget
    else:
        raise AssertionError(critic_budget)
    snapshot = yaml.safe_load(yaml.safe_dump(exp.to_dict(), sort_keys=False))
    snapshot.pop("num_updates")
    snapshot["algo_cfg"]["num_updates"] = 20
    snapshot["critic"]["lr_scheduler"] = {
        "type": "dex_rl.utils.lr_scheduler.LinearLRScheduler",
        "lr_min": 0.0,
    }
    loaded = TrainingRunConfig.from_dex_rl_cfg(
        snapshot, task_id="reload", algorithm="ppo", num_envs=4, device="cpu"
    )
    loaded.set_env_info(exp.env_info)
    loaded.resolve_env_info()
    restored = assemble_algorithm(
        "ppo",
        exp=loaded,
        dist_ctx=DistributedContext(device="cpu"),
        buffer=assemble_buffer("ppo", exp=loaded, device="cpu"),
    )
    expected_budget = 20 if critic_budget is None else critic_budget
    assert restored.critic.num_updates == expected_budget
    assert restored.critic.lr_scheduler.num_updates == expected_budget
    restored.critic.lr_scheduler.step()
    assert restored.critic.optimizer.param_groups[0]["lr"] == pytest.approx(
        1e-4 * (1 - 1 / expected_budget)
    )
    algo.close()
    restored.close()


@pytest.mark.parametrize("requested_amp", [None, False, True])
def test_critic_snapshot_preserves_requested_precision(requested_amp: bool | None) -> None:
    algo, exp = make_algo()
    assert exp.critic is not None
    exp.critic["amp"] = requested_amp
    exp.algo_cfg["amp"] = True
    restored = assemble_algorithm(
        "ppo",
        exp=exp,
        dist_ctx=DistributedContext(device="cpu"),
        buffer=assemble_buffer("ppo", exp=exp, device="cpu"),
    )
    assert restored.critic.amp is False
    assert exp.critic["amp"] is requested_amp
    algo.close()
    restored.close()


@pytest.mark.parametrize("knob", ["entropy_coef", "cross_rank"])
def test_sapg_rejects_silently_ignored_knobs(knob: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = sapg_cfg()
    cfg["algo_cfg"]["normalization"]["advantage"]["cross_rank"] = False
    if knob == "entropy_coef":
        cfg["algo_cfg"][knob] = 0.3
    elif knob == "cross_rank":
        cfg["algo_cfg"]["normalization"]["advantage"][knob] = True
    else:
        raise AssertionError(knob)
    monkeypatch.setattr(test_sapg, "sapg_cfg", lambda **kwargs: cfg)
    with pytest.raises(ValueError, match=knob):
        test_sapg.make_algo()


def test_generic_early_stop_metrics_are_identity() -> None:
    algo, _ = make_algo()
    metrics = {"Info/curriculum": 50.0}
    assert algo.prepare_early_stop_metrics(metrics) is metrics
    algo.close()


class _GateEnv(RandomEnv):
    def step(
        self, action: torch.Tensor
    ) -> tuple[
        dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
    ]:
        obs, reward, terminated, truncated, info = super().step(action)
        info["curriculum"] = torch.full((self.num_envs,), 50.0)
        return obs, reward, terminated, truncated, info


def _distributed_gate_worker(rank: int, rendezvous: str, missing: bool) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        algo = test_sapg.make_algo(world_size=2, rank=rank)
        collector = LocalCollector(
            _GateEnv(32),
            policy=algo.rollout_policy,
            buffer=algo.buffer,
            rollout_horizon=16,
            num_envs=32,
            seq_length=16,
            metric_env_mask=(algo.ladder.local_coefficient_ids == 0),
        )
        early_stop = EarlyStopConfig(
            metric="Info/in_success_region",
            patience_evals=2,
            min_gain=0.01,
            gate=EarlyStopGateConfig(
                metric="Info/missing" if missing else "Info/curriculum", min=50
            ),
        )
        cfg = sapg_cfg(num_envs=32, world_size=2)
        exp = TrainingRunConfig.from_dex_rl_cfg(
            cfg, task_id="gate", algorithm="sapg", num_envs=32, device="cpu"
        )
        exp.evaluation = EvaluationConfig(
            enabled=True, frequency_episodes=1, duration_episodes=1, early_stop=early_stop
        )
        exp.set_env_info(
            EnvInfo(
                obs_dim=OBS_DIM,
                action_dim=ACTION_DIM,
                critic_obs_dim=CRITIC_OBS_DIM,
                obs_groups=cfg["obs_groups"],
                obs_space_shapes={
                    **{name: (width,) for name, width in RAW_OBS_DIMS.items()},
                    "privileged": (CRITIC_OBS_DIM - OBS_DIM,),
                },
                episode_length_steps=16,
            )
        )
        exp.resolve_env_info()
        logger = _FakeLogger()
        run = partial(
            default_train_loop,
            collector=collector,
            algo=algo,
            dist_ctx=algo.dist,
            exp=exp,
            start_update=0,
            print_logger=None,
            logger=cast(CompositeLogger, logger),
            ckpt_mgr=cast(CheckpointManager, _FakeCheckpointManager()),
            evaluation_runner=cast(EvaluationRunner, _FakeEvaluationRunner()),
        )
        if missing:
            with pytest.raises(KeyError, match="among the training metrics"):
                run()
        else:
            run()
            assert len(logger.records) == 3
            assert logger.records[-1][1]["Train/early_stopped"] == 1.0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("missing", [False, True])
def test_distributed_exploit_gate_is_joint_and_missing_keys_fail(
    tmp_path: Path, missing: bool
) -> None:
    spawn(_distributed_gate_worker, args=(str(tmp_path / "gate-gloo"), missing), nprocs=2)
