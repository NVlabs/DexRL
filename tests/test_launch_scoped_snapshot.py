"""Launch-scoped fields keep their authored form in a snapshot: ``${num_envs}``
stays an expression, the concrete value is recorded under ``runtime.resolved``,
and a reload at another launch size resolves the buffer again."""
import pytest

from dex_rl.config import TrainingRunConfig
from dex_rl.utils.env import EnvInfo
from dex_rl.utils.logger import with_runtime_metadata

pytestmark = pytest.mark.replay_buffer

POLICY = {"obs_specs": {"obs": {"shape": ["${obs_dim}"], "dtype": "float32"}},
          "graph": {"encoder": {"type": "MLPHeadBlock", "input_dim": "${obs_dim}", "output_dim": 8,
                                "hidden_dims": [8], "activation": "elu",
                                "inputs": {"emb": "obs"}, "outputs": {"prediction": "emb"}}}}


def _resolved(num_envs: int, buffer: dict) -> TrainingRunConfig:
    exp = TrainingRunConfig(algorithm="ppo", num_envs=num_envs, device="cpu", rollout_horizon=4,
                            policy=dict(POLICY), buffer=dict(buffer), algo_cfg={})
    return exp.set_env_info(EnvInfo(obs_dim=3, action_dim=2, critic_obs_dim=0)).resolve_env_info()


def test_interpolated_buffer_keys_stay_authored_and_are_recorded_under_runtime():
    exp = _resolved(4, {"capacity_slots": "${num_envs}", "batch_slots": "${num_envs}", "learner_read": "zero_copy"})
    assert exp.buffer["capacity_slots"] == 4 and exp.buffer["batch_slots"] == 4     # this run resolves them
    d = exp.to_dict()
    assert d["buffer"]["capacity_slots"] == "${num_envs}" and d["buffer"]["batch_slots"] == "${num_envs}"
    assert d["runtime"] == {"resolved": {"buffer": {"capacity_slots": 4, "batch_slots": 4}}}
    assert d["policy"]["graph"]["encoder"]["input_dim"] == 3                          # a network shape stays concrete


def test_literal_launch_scoped_values_appear_once():
    d = _resolved(4, {"capacity_slots": 512, "learner_read": "zero_copy"}).to_dict()
    assert d["buffer"]["capacity_slots"] == 512 and "runtime" not in d


def test_a_reload_at_another_launch_size_resolves_the_buffer_again():
    saved = _resolved(4, {"capacity_slots": "${num_envs}", "batch_slots": "${num_envs}", "learner_read": "zero_copy"}).to_dict()
    again = TrainingRunConfig.from_yaml_dict(saved, scalar_overrides={"num_envs": 8})
    again.set_env_info(EnvInfo(obs_dim=3, action_dim=2, critic_obs_dim=0)).resolve_env_info()
    assert again.buffer["capacity_slots"] == 8 and again.buffer["batch_slots"] == 8
    assert "runtime" not in again.to_dict() or again.to_dict()["runtime"]["resolved"]["buffer"]["capacity_slots"] == 8


def test_runtime_metadata_keeps_the_resolved_record_beside_the_live_counts():
    saved = _resolved(4, {"capacity_slots": "${num_envs}", "learner_read": "zero_copy"}).to_dict()
    out = with_runtime_metadata(saved, world_size=2, num_envs_per_process=4)
    assert out["runtime"] == {"resolved": {"buffer": {"capacity_slots": 4}},
                              "world_size": 2, "num_envs_per_process": 4, "total_num_envs": 8}
