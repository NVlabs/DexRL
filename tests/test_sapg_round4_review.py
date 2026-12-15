"""Saved config and production collection boundaries from the SAPG review."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from sapg_fixtures import sapg_cfg

from dex_rl.algos.dagger import DAgger  # noqa: F401
from dex_rl.algos.ppo import PPO  # noqa: F401
from dex_rl.algos.sapg.algo import _resolve_sapg_config
from dex_rl.algos.sapg.ladder import build_ladder, donor_block_count
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.policy_player import _clip_values


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("explicit", [None, 10.0])
def test_raw_clip_is_explicit_and_round_trips(enabled, explicit):
    cfg = {"algorithm": "ppo", "algo_cfg": {"normalization": {
        "obs": {"enabled": enabled, "clip": 5.0}}}}
    cfg["clip_observations"] = explicit
    exp = TrainingRunConfig.from_dex_rl_cfg(cfg, task_id="test", device="cpu", algorithm=cfg["algorithm"], num_envs=4)
    assert exp.clip_observations == explicit
    for saved in (cfg, exp, exp.to_dict()):
        assert _clip_values(saved)[1] == explicit


@pytest.mark.parametrize("algorithm", ["ppo", "dagger", "sapg"])
def test_saved_first_epoch_is_consumed_before_run_config_validation(algorithm):
    cfg = sapg_cfg() if algorithm == "sapg" else {"algorithm": algorithm, "algo_cfg": {}, "critic": {}}
    cfg["algo_cfg"]["obs_stats_update"] = "first_epoch"
    cfg["critic"]["obs_stats_update"] = "first_epoch"
    exp = TrainingRunConfig.from_dex_rl_cfg(cfg, task_id="test", device="cpu", algorithm=cfg["algorithm"], num_envs=4)
    saved = exp.to_dict()
    assert "obs_stats_update" not in saved["algo_cfg"]
    assert "obs_stats_update" not in saved["critic"]
    TrainingRunConfig.from_yaml_dict(saved)


@pytest.mark.parametrize("algorithm", ["ppo", "dagger", "sapg"])
def test_saved_nonfixed_cadence_is_rejected_at_run_config_seam(algorithm):
    cfg = sapg_cfg() if algorithm == "sapg" else {"algorithm": algorithm, "algo_cfg": {}}
    cfg["algo_cfg"]["obs_stats_update"] = "every_epoch"
    with pytest.raises(ValueError, match="algo_cfg.obs_stats_update.*first_epoch"):
        TrainingRunConfig.from_dex_rl_cfg(cfg, task_id="test", device="cpu", algorithm=cfg["algorithm"], num_envs=4)


@pytest.mark.parametrize("ratio", [0.9, 1.5, True, float("nan"), float("inf"), -1])
def test_fractional_donor_counts_are_rejected(ratio):
    spec = sapg_cfg()["algo_cfg"]["sapg"]
    spec["off_policy_ratio"] = ratio
    for build in (lambda: donor_block_count(16, ratio), lambda: _resolve_sapg_config(spec)):
        with pytest.raises(ValueError, match="off_policy_ratio"):
            build()


@pytest.mark.parametrize("ratio,expected", [(0, 0), (1.0, 1), (100, 15)])
def test_integral_donor_counts(ratio, expected):
    assert donor_block_count(16, ratio) == expected


@pytest.mark.parametrize("blocks", [1, 2])
def test_production_collector_uses_explicit_clip_and_exploit_index(blocks):
    source = Path(__file__).resolve().parents[1] / "scripts/train.py"
    tree = ast.parse(source.read_text())
    call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == "LocalCollector")
    class FakeSAPG(SimpleNamespace):
        pass
    ladder = build_ladder(num_envs=4, block_size=4 // blocks, entropy_coefficient_scale=0.002)
    algo = FakeSAPG(ladder=ladder, obs_clip=5.0, collection_passthrough_keys=(),
                   rollout_policy=SimpleNamespace(decision_snapshot_stride=2), buffer=SimpleNamespace(timestep_keys={}), reward_normalizer=None,
                   seq_length=1, decision_seq_length=1, decision_snapshot_stride=1, gamma=0.99)
    exp = SimpleNamespace(clip_observations=10.0, clip_actions=1.0, pack_policy_obs=True,
                          num_envs=4, rollout_horizon=2, algo_cfg={})
    def training_env(*args, **kwargs):
        return kwargs
    def collector(env, **kwargs):
        return env, kwargs
    scope = dict(SAPG=FakeSAPG, algo=algo, exp=exp, env=None, obs_groups={},
                 TrainingEnv=training_env, LocalCollector=collector, final_keys_from_declarations=lambda keys: ())
    env, args = eval(compile(ast.Expression(call), str(source), "eval"), scope)
    assert args["snapshot_stride"] == 2
    assert env["clip_obs"] == 10.0
    assert torch.equal(args["metric_env_mask"], torch.arange(4) >= (4 - 4 // blocks))


def test_explicit_single_rank_layout_requires_an_exploit_environment():
    with pytest.raises(ValueError, match="exploit environment"):
        build_ladder(num_envs=4, block_size=2, entropy_coefficient_scale=0.002,
                     coefficients=[50.0] * 4)
