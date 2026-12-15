import copy
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from sapg_fixtures import ACTION_DIM, CRITIC_OBS_DIM, OBS_DIM, RAW_OBS_DIMS, RandomEnv, sapg_cfg

from dex_rl.algos.registry import ALGORITHMS, assemble_algorithm, assemble_buffer
from dex_rl.algos.sapg import SAPG, SapgPolicy
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors import LocalCollector
from dex_rl.config import TrainingRunConfig
from dex_rl.core.buffer import Batch
from dex_rl.models.factory import build_critic
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.env import EnvInfo, TrainingEnv
from dex_rl.utils.policy_player import PolicyPlayer


def make_algo(
    world_size: int = 1,
    rank: int = 0,
    rnd_weight: float | None = None,
    *,
    sapg_options: dict[str, int | float | str | list[float] | None] | None = None,
    task: dict | None = None,
) -> SAPG:
    n = 64 // world_size
    cfg = sapg_cfg(num_envs=n, world_size=world_size)
    algo_cfg = cfg["algo_cfg"]
    if sapg_options is not None:
        algo_cfg["sapg"].update(sapg_options)
    algo_cfg.update(
        num_envs=n, device="cpu", obs_keys_shapes={"obs": (OBS_DIM,), "sapg_coefficient": (1,)}
    )
    if task is not None:
        # the task code is a captured obs the policy declares and no block reads
        width = task["num_tasks"]
        cfg["policy"]["obs_specs"][task["index_key"]] = {"shape": [width], "dtype": "float32"}
        algo_cfg["obs_keys_shapes"][task["index_key"]] = (width,)
        algo_cfg["task"] = task
    if rnd_weight is not None:

        def graph(hidden):
            return {
                "head": {
                    "type": "MLPHeadBlock",
                    "input_dim": RAW_OBS_DIMS["extra"],
                    "output_dim": 16,
                    "hidden_dims": hidden,
                    "activation": "elu",
                    "inputs": {"emb": "extra"},
                    "outputs": {"prediction": "rnd_emb"},
                }
            }

        algo_cfg["env_obs_shapes"] = {"extra": (RAW_OBS_DIMS["extra"],)}
        algo_cfg["exploration"] = {
            "type": "dex_rl.algos.exploration.rnd.RND",
            "weight": rnd_weight,
            "obs_specs": {"extra": "???"},
            "obs_clip": 5.0,
            "reward_normalization": {"enabled": False},
            "update_proportion": 1.0,
            "predictor_update": "first_epoch",
            "optimizer": {"type": "torch.optim.Adam", "lr": 0.001},
            "target_graph": graph([16]),
            "predictor_graph": graph([16, 16]),
            "output_key": "rnd_emb",
        }
    policy = SapgPolicy(cfg["policy"], num_envs=n)
    critic = build_critic(cfg["critic"], CRITIC_OBS_DIM, num_envs=n, device="cpu")
    return SAPG(
        policy,
        SlotBuffer(horizon=16, slots_per_round=n, device="cpu"),
        algo_cfg,
        critic=critic,
        critic_cfg=cfg["critic"],
        dist_ctx=DistributedContext(device="cpu", world_size=world_size, global_rank=rank),
    )


class RndEnv(RandomEnv):
    def observations(self) -> dict[str, torch.Tensor]:
        result = super().observations()
        result["extra"] = result["obs"][:, -RAW_OBS_DIMS["extra"] :]
        return result


class NamedObservationEnv(RandomEnv):
    def observations(self) -> dict[str, dict[str, torch.Tensor]]:
        names = {**RAW_OBS_DIMS, "privileged": CRITIC_OBS_DIM - OBS_DIM}
        return {
            "policy": {name: torch.randn(self.num_envs, width) for name, width in names.items()}
        }


def test_sapg_is_registered_on_import() -> None:
    assert "sapg" in ALGORITHMS


@pytest.mark.usefixtures("isolate_algorithm_registry")
@pytest.mark.parametrize("declared", [None, False])
def test_sapg_alias_uses_class_resume_capability(declared: bool | None) -> None:
    from dex_rl.algos.registry import register_algorithm, get_algorithm_class

    name = f"SapgAlias_{declared}"
    register_algorithm(name, cls=SAPG)
    assert get_algorithm_class(name).supports_distributed_resume is True




@pytest.mark.parametrize("world_size", [1, 2])
def test_sapg_restore_does_not_require_canonical_registration(
    world_size: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algo = make_algo()
    state = algo.checkpoint_state()
    monkeypatch.delitem(ALGORITHMS, "sapg")
    monkeypatch.setattr(algo, "dist", DistributedContext(device="cpu", world_size=world_size))
    try:
        if world_size == 1:
            algo.restore_checkpoint(state)
            assert algo.checkpoint_state()["update_count"] == state["update_count"]
        elif world_size == 2:
            with pytest.raises(ValueError, match="rank RNG topology mismatch"):
                algo.restore_checkpoint(state)
        else:
            raise ValueError(world_size)
    finally:
        algo.close()


@pytest.mark.parametrize("section", ["algo_cfg", "critic"])
def test_sapg_training_requires_first_pass_observation_rms(section: str) -> None:
    cfg = sapg_cfg(num_envs=64, world_size=1)
    cfg[section]["obs_stats_update"] = "every_epoch"
    cfg["algo_cfg"].update(
        num_envs=64, device="cpu", obs_keys_shapes={"obs": (OBS_DIM,), "sapg_coefficient": (1,)}
    )
    with pytest.raises(ValueError, match="first_epoch"):
        SAPG(
            SapgPolicy(cfg["policy"], num_envs=64),
            SlotBuffer(horizon=16, slots_per_round=64, device="cpu"),
            cfg["algo_cfg"],
            critic=build_critic(cfg["critic"], CRITIC_OBS_DIM, num_envs=64, device="cpu"),
            critic_cfg=cfg["critic"],
            dist_ctx=DistributedContext(device="cpu"),
        )


@pytest.mark.parametrize(
    "algorithm,world_size,rejected", [("sapg", 2, False), ("sapg", 1, False), ("ppo", 2, False)]
)
def test_distributed_sapg_resume_is_allowed_before_simulation(
    algorithm: str,
    world_size: int,
    rejected: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from dex_rl.utils.launch import build_train_parser, validate_train_args

    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    parser = build_train_parser()
    args, extra = parser.parse_known_args(
        ["--task", "Task", "--algorithm", algorithm, "--resume", "parent.pth"]
    )
    if rejected:
        with pytest.raises(SystemExit):
            validate_train_args(args, extra, parser)
        message = capsys.readouterr().err
        assert "use --retries" not in message
        assert "--init_policy_ckpt" in message
    else:
        validate_train_args(args, extra, parser)


def test_registry_assembly_from_run_config_completes_finite_update(tmp_path) -> None:
    cfg = sapg_cfg()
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
    buffer = assemble_buffer("sapg", exp=exp, device="cpu")
    algo = assemble_algorithm(
        "sapg", exp=exp, dist_ctx=DistributedContext(device="cpu"), buffer=buffer
    )
    env = TrainingEnv(
        NamedObservationEnv(64),
        obs_groups=exp.obs_groups,
        clip_obs=exp.clip_observations,
        pack_policy_obs=exp.pack_policy_obs,
        clip_actions=exp.clip_actions,
    )
    collector = LocalCollector(
        env,
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=16,
        num_envs=64,
        seq_length=16,
        metric_env_mask=(algo.ladder.local_coefficient_ids == 0),
    )
    next(iter(collector))
    assert exp.clip_observations == 10.0
    assert algo.critic.obs_specs["critic_obs"].shape == (CRITIC_OBS_DIM,)
    assert (algo.ladder.local_coefficient_ids == 0).sum() == 2
    logs = algo.update()
    assert all(np.isfinite(value) for value in logs.values())
    torch.save(algo.checkpoint_state(), tmp_path / "assembled.pth")


def test_native_collector_sapg_update_and_checkpoint(tmp_path) -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    algo = make_algo()
    collector = LocalCollector(
        RandomEnv(64),
        policy=algo.rollout_policy,
        buffer=algo.buffer,
        rollout_horizon=16,
        num_envs=64,
        seq_length=16,
    )
    stream = iter(collector)
    initial = {key: value.clone() for key, value in algo.policy.state_dict().items()}
    for _ in range(2):
        next(stream)
        logs = algo.update()
        assert all(np.isfinite(value) for value in logs.values())
        assert logs["sapg_augmented_rows"] == 1056
    assert any(
        not torch.equal(initial[key], value) for key, value in algo.policy.state_dict().items()
    )
    path = tmp_path / "native.pth"
    torch.save(algo.checkpoint_state(), path)
    restored = make_algo()
    restored.restore_checkpoint(torch.load(path, weights_only=True))
    assert restored.checkpoint_state()["update_count"] == 2
    assert algo.policy_opt_step.scaler is algo._scaler
    assert restored.policy_opt_step.scaler is restored._scaler
    assert "policy" in algo.optimizer_steps and "critic" in algo.optimizer_steps
    assert restored.checkpoint_state()["sapg_actor_scaler"] == restored.policy_opt_step.scaler.state_dict()
    for key, value in algo.policy.state_dict().items():
        assert torch.equal(value, restored.policy.state_dict()[key])


def _distributed_worker(rank: int, rendezvous: str, rnd_weight: float | None) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=45),
    )
    try:
        torch.manual_seed(42 + rank)
        np.random.seed(42 + rank)
        algo = make_algo(2, rank, rnd_weight=rnd_weight)
        collector = LocalCollector(
            RndEnv(32),
            policy=algo.rollout_policy,
            buffer=algo.buffer,
            rollout_horizon=16,
            num_envs=32,
            seq_length=16,
        )
        stream = iter(collector)
        for _ in range(2):
            next(stream)
            logs = algo.update()
            assert all(np.isfinite(value) for value in logs.values())
            assert logs["sapg_augmented_rows"] == 528
        networks = [algo.policy, algo.critic.graph]
        if rnd_weight is not None:
            assert "rnd_predictor_loss" in logs
            networks.extend(algo.exploration.networks().values())
        for network in networks:
            for parameter in network.parameters():
                other = parameter.detach().clone()
                dist.broadcast(other, src=0)
                torch.testing.assert_close(parameter, other, rtol=0, atol=0)
        assert bool((algo.ladder.local_coefficient_ids == 0).any()) == (rank == 0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rnd_weight", [None, 0.5])
def test_two_rank_sapg_updates_share_actor_critic_and_route_exploit(tmp_path, rnd_weight) -> None:
    mp.spawn(_distributed_worker, args=(str(tmp_path / "gloo"), rnd_weight), nprocs=2)


@pytest.mark.parametrize("gae_lambda", [0.0, 0.95])
def test_donor_targets_log_probs_and_rnn_states_survive_relabeling(
    monkeypatch: pytest.MonkeyPatch, gae_lambda: float
) -> None:
    algo = make_algo()
    algo.lam = gae_lambda
    collector = LocalCollector(
        RandomEnv(64),
        policy=algo.rollout_policy,
        buffer=algo.buffer,
        rollout_horizon=16,
        num_envs=64,
        seq_length=16,
    )
    next(iter(collector))
    with algo.buffer.acquire() as original:
        data = {
            k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in original.data.items()
        }
        data["truncated"][3, 0] = 1
        data["value"].fill_(99)
        data["terminal_value"].fill_(77)
        assert "terminal_critic_obs" in data
        data["original_env"] = torch.arange(64).expand(16, -1)
        before = {k: v.clone() for k, v in data.items() if isinstance(v, torch.Tensor)}
        batch = Batch(
            data, 16, 64, "cpu", {k: {} for k in ("flat", "flat_rnn", "seq", "seq_rnn")}, None
        )
        rewards = torch.arange(1024).reshape(16, 64).float()
        algo._advantages = torch.zeros(16, 64)
        algo._returns = torch.zeros(16, 64)
        monkeypatch.setattr("dex_rl.algos.sapg.algo.sample_repeat_indices", lambda *args: [0, 1])
        estimate = Mock(wraps=algo.critic.estimate)
        monkeypatch.setattr(algo.critic, "estimate", estimate)
        result = algo.prepare_training_batch(batch, rewards)
        estimate.assert_called_once()
        assert "sapg_is_donor" not in result.data
        exploit_coefficients = torch.full((17, 64, 1), 31, dtype=torch.int64)
        exploit_values = algo.critic.estimate(torch.cat((data["critic_obs"], data["terminal_critic_obs"].unsqueeze(0))), algo.policy.value_normalizer, inputs={"sapg_coefficient": exploit_coefficients})
        follower_values = algo.critic.estimate(data["critic_obs"][:, :2], algo.policy.value_normalizer, inputs={"sapg_coefficient": torch.zeros(16, 2, 1, dtype=torch.int64)})
        assert not torch.allclose(exploit_values[:-1, :2], follower_values)
        acting_values = exploit_values[:-1]
        terminal_values = exploit_values[-1]
        next_values = torch.cat((acting_values[1:], terminal_values.unsqueeze(0)))
        next_done = torch.cat((data["done"][1:], data["terminal_done"].unsqueeze(0)))
        expected = (
            rewards
            + algo.gamma * acting_values * data["truncated"]
            + algo.gamma * next_values * (~next_done).float()
        )
        for env in (0, 1):
            donor_rows = (result.data["original_env"][0] == env) & (
                result.data["sapg_coefficient"][0, :, 0] == 31
            )
            index = donor_rows.nonzero().item()
            torch.testing.assert_close(algo.learner_record().returns[:, index], expected[:, env])
            torch.testing.assert_close(result.data["value"][:, index], acting_values[:, env])
            torch.testing.assert_close(result.data["terminal_value"][index], terminal_values[env])
            torch.testing.assert_close(
                algo.learner_record().advantage[:, index], expected[:, env] - acting_values[:, env]
            )
            assert (result.data["sapg_coefficient"][:, index] == 31).all()
            assert torch.equal(result.data["critic_obs"][:, index], data["critic_obs"][:, env])
            assert torch.equal(result.data["log_prob"][:, index], data["log_prob"][:, env])
            for key in data:
                if key.startswith("_rnn_"):
                    assert torch.equal(result.data[key][:, index], data[key][:, env])
        for key, value in before.items():
            assert torch.equal(data[key], value), key
        pointers = {key: value.data_ptr() for key, value in result.data.items()
                    if isinstance(value, torch.Tensor)}
        algo._advantages = torch.zeros(16, 64)
        algo._returns = torch.zeros(16, 64)
        repeated = algo.prepare_training_batch(batch, rewards)
        assert {key: repeated.data[key].data_ptr() for key in pointers} == pointers
        for key, value in before.items():
            assert torch.equal(data[key], value), key


@pytest.mark.parametrize("key", ["entropy_coefficient_scale", "off_policy_ratio"])
def test_sapg_rejects_non_numeric_scalars_at_configuration(key: str) -> None:
    with pytest.raises(ValueError, match=key):
        make_algo(sapg_options={key: "invalid"})


@pytest.mark.parametrize("value", [None, [], [True], [float("nan")]])
def test_sapg_rejects_invalid_coefficient_schema(value: list[float] | None) -> None:
    with pytest.raises(ValueError, match="coefficient_ids"):
        make_algo(sapg_options={"coefficient_ids": value})


def test_checkpoint_configuration_does_not_alias_the_live_contract() -> None:
    algo = make_algo()
    state = algo.checkpoint_state()
    state["sapg_contract"]["configuration"]["episode_metric_window"] = 100
    assert "episode_metric_window" not in algo.sapg_cfg
    algo.close()


def test_unknown_sapg_reporting_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="episode_metric_windo"):
        make_algo(sapg_options={"episode_metric_windo": 3000})


@pytest.mark.parametrize("window", [0, -1, True])
def test_invalid_sapg_reporting_window_is_rejected_at_construction(window: int) -> None:
    with pytest.raises(ValueError, match="episode_metric_window"):
        make_algo(sapg_options={"episode_metric_window": window})






def test_inference_packs_raw_observations_and_selects_exploit() -> None:
    policy = SapgPolicy(sapg_cfg()["policy"], num_envs=2)
    raw = {key: torch.randn(2, dim) for key, dim in RAW_OBS_DIMS.items()}
    with torch.no_grad():
        from dex_rl.utils.obs_config import ObsConfig
        packed, _ = ObsConfig(policy_keys=list(RAW_OBS_DIMS), pack_policy_obs=True).extract(raw)
        output = policy.predict(packed)
    assert torch.equal(output["sapg_coefficient"], torch.full((2, 1), 31, dtype=torch.int64))
    assert output["action"].shape == (2, ACTION_DIM)
    with pytest.raises(RuntimeError, match="indices"):
        policy.predict({"obs": torch.zeros(2, OBS_DIM), "sapg_coefficient": torch.ones(2, 1)})


def test_native_player_uses_raw_clip_and_frozen_exploit_policy(tmp_path) -> None:
    algo = make_algo()
    checkpoint = tmp_path / "policy.pth"
    torch.save(algo.checkpoint_state(), checkpoint)
    player = PolicyPlayer(str(checkpoint), sapg_cfg(), device="cpu", num_envs=2)
    assert player.runtime.clip_observations == 10.0
    assert not player.policy.training
    assert not any(parameter.requires_grad for parameter in player.policy.parameters())
    assert player.predict({"obs": torch.ones(2, OBS_DIM)}).action.shape == (2, ACTION_DIM)
    coefficient = torch.zeros(2, 1, dtype=torch.int64)
    output = player.predict({"obs": torch.ones(2, OBS_DIM), "sapg_coefficient": coefficient})
    torch.testing.assert_close(output.outputs["sapg_coefficient"], coefficient)
    algo.close()




@pytest.mark.parametrize("value_enabled", [False, True])
@pytest.mark.parametrize("critic_enabled", [False, True])
def test_sapg_honors_value_and_critic_normalization_switches(
    value_enabled: bool, critic_enabled: bool
) -> None:
    cfg = sapg_cfg()
    cfg["algo_cfg"]["normalization"]["value"]["enabled"] = value_enabled
    cfg["critic"]["normalize_input"] = critic_enabled
    cfg["algo_cfg"].update(
        num_envs=64, device="cpu", obs_keys_shapes={"obs": (OBS_DIM,), "sapg_coefficient": (1,)}
    )
    algo = SAPG(
        SapgPolicy(cfg["policy"], num_envs=64),
        SlotBuffer(horizon=16, slots_per_round=64, device="cpu"),
        cfg["algo_cfg"],
        critic=build_critic(cfg["critic"], CRITIC_OBS_DIM, num_envs=64, device="cpu"),
        critic_cfg=cfg["critic"],
        dist_ctx=DistributedContext(device="cpu"),
    )
    assert (algo.policy.value_normalizer is not None) is value_enabled
    assert (algo.critic.obs_normalizer is not None) is critic_enabled
    collector = LocalCollector(
        RandomEnv(64),
        policy=algo.rollout_policy,
        buffer=algo.buffer,
        rollout_horizon=16,
        num_envs=64,
        seq_length=16,
    )
    next(iter(collector))
    assert all(np.isfinite(value) for value in algo.update().values())
    algo.close()


@pytest.mark.parametrize("obs_clip,value_clip", [(None, 0.5), (0.5, None), (0.25, 1.5)])
@pytest.mark.parametrize("recorded_cadence", ["first_epoch", "every_epoch"])
def test_sapg_playback_preserves_configured_normalization_clips(
    tmp_path: Path, obs_clip: float | None, value_clip: float | None, recorded_cadence: str
) -> None:
    algo = make_algo()
    algo.policy.obs_normalizer.norms["obs"].clip = obs_clip
    algo.policy.value_normalizer.clip = value_clip
    checkpoint = tmp_path / "clips.pth"
    torch.save(algo.checkpoint_state(), checkpoint)
    cfg = sapg_cfg()
    cfg["algo_cfg"]["obs_stats_update"] = cfg["critic"]["obs_stats_update"] = recorded_cadence
    cfg["algo_cfg"]["normalization"]["obs"]["clip"] = obs_clip
    cfg["algo_cfg"]["normalization"]["value"]["clip"] = value_clip
    player = PolicyPlayer(str(checkpoint), cfg, device="cpu", num_envs=2)
    assert player.policy.obs_normalizer.norms["obs"].clip == obs_clip
    assert player.policy.value_normalizer.clip == value_clip
    algo.close()


def test_sapg_conditioned_sigma_honors_nonzero_initialization() -> None:
    cfg = sapg_cfg()
    cfg["policy"]["graph"]["action_head_log_std"]["log_std_init"] = -2.0
    policy = SapgPolicy(cfg["policy"], num_envs=64)
    coefficients = torch.arange(32).repeat_interleave(2)
    with torch.no_grad():
        result = policy.predict(
            {"obs": torch.zeros(64, OBS_DIM), "sapg_coefficient": coefficients.unsqueeze(-1)}
        )
    torch.testing.assert_close(result["scale"], torch.full_like(result["scale"], np.exp(-2.0)))


def test_sapg_rejects_mismatched_world_size_and_non_fp32_critic() -> None:
    cfg = sapg_cfg()
    cfg["algo_cfg"].update(
        num_envs=64, device="cpu", obs_keys_shapes={"obs": (OBS_DIM,), "sapg_coefficient": (1,)}
    )
    policy = SapgPolicy(cfg["policy"], num_envs=64)
    critic = build_critic(cfg["critic"], CRITIC_OBS_DIM, num_envs=64, device="cpu")
    bad_world = copy.deepcopy(cfg["algo_cfg"])
    bad_world["sapg"]["expected_world_size"] = 4
    with pytest.raises(ValueError, match="world size"):
        SAPG(
            policy,
            None,
            bad_world,
            critic=critic,
            critic_cfg=cfg["critic"],
            dist_ctx=DistributedContext(device="cpu"),
        )
    amp_critic = {**cfg["critic"], "amp": True}
    with pytest.raises(ValueError, match="FP32 central critic"):
        SAPG(
            policy,
            None,
            cfg["algo_cfg"],
            critic=critic,
            critic_cfg=amp_critic,
            dist_ctx=DistributedContext(device="cpu"),
        )




def test_donor_selection_follows_stored_ids_after_row_permutation(monkeypatch):
    algo = make_algo()
    try:
        collector = LocalCollector(RandomEnv(64), policy=algo.rollout_policy, buffer=algo.buffer,
                                   rollout_horizon=16, num_envs=64, seq_length=16)
        next(iter(collector))
        with algo.buffer.acquire() as original:
            permutation = torch.arange(64).roll(17)
            boundary = set(algo.buffer.declared_batch_keys)
            data = {k: v.index_select(0 if k in boundary else 1, permutation) if isinstance(v, torch.Tensor) else v
                    for k, v in original.data.items()}
            data['source_row'] = permutation.expand(16, -1)
            batch = Batch(data, 16, 64, 'cpu', {k:{} for k in ('flat','flat_rnn','seq','seq_rnn')}, None)
            algo._returns = torch.zeros(16,64)
            algo._advantages = torch.zeros(16,64)
            monkeypatch.setattr('dex_rl.algos.sapg.algo.sample_repeat_indices', lambda *args: [0,1])
            result = algo.prepare_training_batch(batch, torch.zeros(16,64))
            exploit = result.data['sapg_coefficient'][0,:,0] == 31
            assert sorted(result.data['source_row'][0,exploit].tolist()) == [0,1,62,63]
    finally:
        algo.close()


