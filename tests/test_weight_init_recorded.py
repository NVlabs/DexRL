"""The saved run config records the effective ``weight_init`` of every network section, and an explicit
``orthogonal`` reaches the assembled networks.

An omitted key is filled into the run config's own section in place — ``policy`` by ``ComposedPolicy``,
``critic`` / ``q_critic`` by the algorithm's ``_init_critic`` / ``_init_q_critic``, ``algo_cfg.exploration``
by ``_resolve_exploration_cfg`` — so what ``CheckpointManager.save_metadata`` writes (``exp.to_dict()``)
carries it; an explicit ``orthogonal`` is recorded as written and every Linear the pass reaches comes out
orthonormal. Asserted through the path scripts/train.py and dex_scale's learner take: dex-rl cfg →
``from_dex_rl_cfg`` → ``resolve_env_info`` → ``assemble_algorithm``; the constructors themselves get copies
and must not be relied on to write back (tests/test_weight_init.py pins that they do not).
"""
from pathlib import Path

import pytest

from dex_rl.algos.registry import assemble_algorithm, assemble_buffer
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.env import EnvInfo
from tests.fixtures import assert_orthogonal

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
MODES = pytest.mark.parametrize("weight_init", [None, "orthogonal"], ids=["absent", "orthogonal"])


def _assembled(config: str, weight_init: str | None):
    from neural_blocks.utils.yaml_load import load_yaml
    data = load_yaml(CONFIGS / config) or {}
    if weight_init is not None:                       # written into every network section the config has
        for section in ("policy", "critic", "q_critic"):
            if data.get(section):
                data[section]["weight_init"] = weight_init
        if (data.get("algo_cfg") or {}).get("exploration"):
            data["algo_cfg"]["exploration"]["weight_init"] = weight_init
    exp = TrainingRunConfig.from_dex_rl_cfg(
        data, task_id="Test-Task", algorithm=data["algorithm"], num_envs=4, device="cpu")
    exp.set_env_info(EnvInfo(
        obs_dim=42, action_dim=8, critic_obs_dim=244,
        obs_groups={"obs": ["obs"], "depth": ["depth"], "proprio": ["proprio"]},
        obs_space_shapes={"obs": (42,), "depth": (1, 120, 160), "proprio": (159,)},
    )).resolve_env_info()
    algo = assemble_algorithm(exp.algorithm, exp=exp, dist_ctx=DistributedContext(device="cpu"),
                              buffer=assemble_buffer(exp.algorithm, exp=exp, device="cpu"))
    return algo, exp.to_dict(), weight_init or "default"


def _policy(algo):
    return getattr(algo.policy, "module", algo.policy)      # unwrap a DDP wrapper if one is present


@MODES
@pytest.mark.parametrize("config", ["shadow_hand_ff/dex_rl_ppo_cfg.yaml", "shadow_hand_lstm/dex_rl_ppo_cfg.yaml"])
def test_ppo_records_policy_and_critic_weight_init(config, weight_init):
    algo, recorded, want = _assembled(config, weight_init)
    assert recorded["policy"]["weight_init"] == want
    assert recorded["critic"]["weight_init"] == want
    if weight_init == "orthogonal":
        assert_orthogonal(_policy(algo), reached_only=True)
        assert_orthogonal(algo.critic.graph, reached_only=True)


@MODES
@pytest.mark.parametrize("config", ["cartpole/dex_rl_sac_cfg.yaml", "cartpole/dex_rl_td3_cfg.yaml"])
def test_off_policy_records_policy_and_q_critic_weight_init(config, weight_init):
    algo, recorded, want = _assembled(config, weight_init)
    assert recorded["policy"]["weight_init"] == want
    assert recorded["q_critic"]["weight_init"] == want
    if weight_init == "orthogonal":
        assert_orthogonal(_policy(algo), reached_only=True)
        for graph in algo.q_critic.graphs:
            assert_orthogonal(graph, reached_only=True)


@MODES
def test_ppo_rnd_records_the_exploration_weight_init(weight_init):
    algo, recorded, want = _assembled("shadow_hand_ff/dex_rl_ppo_rnd_cfg.yaml", weight_init)
    assert recorded["algo_cfg"]["exploration"]["weight_init"] == want
    assert recorded["policy"]["weight_init"] == want
    assert recorded["critic"]["weight_init"] == want
    if weight_init == "orthogonal":
        assert_orthogonal(algo.exploration.target, reached_only=True)
        assert_orthogonal(algo.exploration.predictor, reached_only=True)
