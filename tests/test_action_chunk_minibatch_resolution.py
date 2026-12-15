"""Null minibatches resolve at binding from the learner's decision batch."""

import re
from types import SimpleNamespace

import pytest

from dex_rl.algos.ppo.config import DAggerConfig, PPOConfig
from dex_rl.algos.registry import assemble_algorithm
from dex_rl.buffers import SlotBuffer
from tests.fixtures import make_critic_cfg, make_lstm_policy_cfg, make_policy_cfg, make_ppo


def _experiment(algorithm: str, chunk_size: int, recurrent: bool) -> SimpleNamespace:
    policy = make_lstm_policy_cfg(5, 3) if recurrent else make_policy_cfg(5, 3)
    policy["graph"]["action_head"]["action_chunk_size"] = chunk_size
    critic = make_critic_cfg(7)
    critic.update(minibatch_size=None, num_epochs=2)
    return SimpleNamespace(
        algorithm=algorithm,
        policy=policy,
        critic=critic,
        algo_cfg={
            "num_envs": 8,
            "device": "cpu",
            "minibatch_size": None,
            "num_epochs": 4,
            "seq_length": 8,
            "actor_coef": 1.0,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        },
        env_info=SimpleNamespace(critic_obs_dim=7, extras={}),
        device="cpu",
        num_envs=8,
        num_updates=1,
        rollout_horizon=16,
        teacher_ckpt=None,
        init_policy_ckpt=None,
        init_components=None,
    )


@pytest.mark.parametrize("algorithm", ["ppo", "dagger"])
@pytest.mark.parametrize("chunk_size,recurrent", [(1, False), (4, False), (1, True), (2, True)])
@pytest.mark.parametrize("batch_slots", [4, 8, 24])
def test_assembly_then_bind_uses_per_rank_decision_batch(
    algorithm: str,
    chunk_size: int,
    recurrent: bool,
    batch_slots: int,
) -> None:
    exp = _experiment(algorithm, chunk_size, recurrent)
    algo = assemble_algorithm(algorithm, exp=exp, dist_ctx=None)
    assert exp.algo_cfg["minibatch_size"] is None
    algo.bind_buffer(SlotBuffer(algo.decision_horizon, batch_slots, device="cpu"))
    rows = batch_slots * (16 // chunk_size)
    assert algo.minibatch_size == exp.algo_cfg["minibatch_size"] == rows // 4
    assert algo.critic.minibatch_size == exp.critic["minibatch_size"] == rows // 2
    assert algo.critic.resolved_config.minibatch_size == rows // 2
    assert exp.algo_cfg["num_epochs"] == 4
    assert exp.critic["num_epochs"] == 2
    assert algo.minibatch_size % algo.decision_seq_length == 0
    algo.close()


def test_constructor_with_buffer_resolves_null() -> None:
    algo, _, _ = make_ppo(5, 3, num_envs=8, horizon=16, minibatch_size=None, num_epochs=4)
    assert algo.minibatch_size == 32
    algo.close()


@pytest.mark.parametrize(
    "algorithm,default",
    [("ppo", PPOConfig.minibatch_size), ("dagger", DAggerConfig.minibatch_size)],
)
def test_omitted_sizes_keep_dataclass_defaults(algorithm: str, default: int) -> None:
    exp = _experiment(algorithm, 1, False)
    del exp.algo_cfg["minibatch_size"]
    del exp.critic["minibatch_size"]
    algo = assemble_algorithm(algorithm, exp=exp, dist_ctx=None)
    algo.bind_buffer(SlotBuffer(16, 8, device="cpu"))
    assert algo.minibatch_size == exp.algo_cfg["minibatch_size"] == default
    assert algo.critic.minibatch_size == exp.critic["minibatch_size"] == PPOConfig.minibatch_size
    algo.close()


@pytest.mark.parametrize("section", ["algo_cfg", "critic"])
@pytest.mark.parametrize("epochs", [3, 0, -1, True, 2.5, "4", None])
def test_invalid_epochs_refused_without_rewriting(
    section: str, epochs: int | float | str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    exp = _experiment("ppo", 2, True)
    cfg = getattr(exp, section)
    cfg["num_epochs"] = epochs
    algo = assemble_algorithm("ppo", exp=exp, dist_ctx=None)
    with pytest.raises(ValueError, match=section + r".*num_epochs"):
        algo.bind_buffer(SlotBuffer(8, 8, device="cpu"))
    assert cfg["num_epochs"] == epochs
    assert cfg["minibatch_size"] is None
    assert algo.buffer is None
    assert "minibatch_size=null ->" not in capsys.readouterr().out
    algo.close()


@pytest.mark.parametrize("algorithm", ["ppo", "dagger", "sac", "sapg"])
def test_a_prebuilt_policy_is_refused(algorithm: str) -> None:
    exp = _experiment("ppo", 1, False)
    with pytest.raises(TypeError, match="policy= has been removed"):
        assemble_algorithm(algorithm, exp=exp, dist_ctx=None, policy=object())


def test_explicit_sizes_are_unchanged() -> None:
    exp = _experiment("ppo", 1, False)
    exp.algo_cfg.update(minibatch_size=17, num_epochs=3)
    exp.critic.update(minibatch_size=19, num_epochs=7)
    algo = assemble_algorithm("ppo", exp=exp, dist_ctx=None)
    algo.bind_buffer(SlotBuffer(16, 8, device="cpu"))
    assert algo.minibatch_size == exp.algo_cfg["minibatch_size"] == 17
    assert algo.critic.minibatch_size == exp.critic["minibatch_size"] == 19
    algo.close()


def test_sapg_assembly_resolves_before_donor_augmentation() -> None:
    from sapg_fixtures import ACTION_DIM, CRITIC_OBS_DIM, OBS_DIM, RAW_OBS_DIMS, sapg_cfg

    from dex_rl.algos.sapg.models import SapgPlaybackPolicy
    from dex_rl.config import TrainingRunConfig
    from dex_rl.utils.env import EnvInfo

    cfg = sapg_cfg()
    cfg["algo_cfg"]["minibatch_size"] = None
    cfg["critic"]["minibatch_size"] = None
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg, task_id="test", algorithm="sapg", num_envs=64, device="cpu"
    )
    exp.set_env_info(
        EnvInfo(
            obs_dim=OBS_DIM,
            action_dim=ACTION_DIM,
            critic_obs_dim=CRITIC_OBS_DIM,
            obs_groups=cfg["obs_groups"],
            obs_space_shapes={
                **{k: (v,) for k, v in RAW_OBS_DIMS.items()},
                "privileged": (CRITIC_OBS_DIM - OBS_DIM,),
            },
            episode_length_steps=600,
        )
    )
    exp.resolve_env_info()
    algo = assemble_algorithm("sapg", exp=exp, dist_ctx=None)
    algo.bind_buffer(SlotBuffer(16, 64, device="cpu"))
    assert isinstance(algo.policy, SapgPlaybackPolicy)
    assert algo.minibatch_size == exp.algo_cfg["minibatch_size"] == 64 * 16 // 2
    assert (
        algo.critic.minibatch_size
        == exp.critic["minibatch_size"]
        == 64 * 16 // exp.critic["num_epochs"]
    )
    assert exp.to_dict()["critic"]["minibatch_size"] == algo.critic.minibatch_size
    algo.close()


def test_null_resolution_produces_a_usable_epoch_plan() -> None:
    import torch

    algo, _, _ = make_ppo(5, 3, num_envs=8, horizon=16, minibatch_size=None, num_epochs=4)
    plan = list(
        algo.planner.plan(
            total=128,
            chunk=algo.minibatch_size,
            num_epochs=algo.num_epochs,
            device=torch.device("cpu"),
            can_slice=False,
            meta={},
        )
    )
    assert len(plan) == 16
    for epoch in range(4):
        indices = torch.cat([idx for e, idx in plan if e == epoch])
        assert torch.equal(indices.sort().values, torch.arange(128))
    algo.close()


@pytest.mark.parametrize("algorithm", ["sac", "td3"])
def test_window_consumers_do_not_need_an_epoch_schedule(algorithm: str) -> None:
    from tests.fixtures import make_off_policy

    algo, _, buffer = make_off_policy(5, 3, policy_loss=algorithm)
    assert algo.buffer is buffer
    assert algo.consumer_granularity == "window"
    algo.close()


@pytest.mark.parametrize(
    "recurrent,unit,valid",
    [(True, "16 windows of 4", "[1, 2, 4, 8, 16]"), (False, "64 rows", "[1, 2, 4, 8, 16, 32, 64]")],
)
def test_non_divisible_epochs_name_valid_counts(recurrent: bool, unit: str, valid: str) -> None:
    exp = _experiment("ppo", 2, recurrent)
    exp.algo_cfg["num_epochs"] = 3
    algo = assemble_algorithm("ppo", exp=exp, dist_ctx=None)
    with pytest.raises(ValueError, match=re.escape(f"{unit}; valid num_epochs: {valid}")):
        algo.bind_buffer(SlotBuffer(8, 8, device="cpu"))
    assert exp.algo_cfg["minibatch_size"] is None
    assert exp.algo_cfg["num_epochs"] == 3
    algo.close()
