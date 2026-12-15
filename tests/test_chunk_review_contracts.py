"""Regression contracts for chunk collection and declared prediction outputs."""

import pytest
import torch

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.action_chunks import ActionChunkExecutor
from dex_rl.collectors.local import LocalCollector
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.vec_env import (
    CameraObservationCadence,
    PolicyObservationCadence,
    SelectiveObservationCadence,
)
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.env import TrainingEnv
from tests.fixtures import make_policy_cfg
from tests.test_action_chunking import _chunk_policy, _ChunkEnv, _ppo

StepResult = tuple[
    dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
]


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_queued_rollouts_keep_distinct_terminal_done_masks(chunk_size: int) -> None:
    buffer = SlotBuffer(1, slots_per_round=2, capacity_slots=4)
    algo = PPO(
        _chunk_policy(chunk_size),
        buffer,
        {
            "num_envs": 2,
            "device": "cpu",
            "minibatch_size": 2,
            "num_epochs": 1,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        },
    )
    collector = LocalCollector(
        _ChunkEnv(num_envs=2, done_at=1, done_envs=(0,)),
        algo.rollout_policy,
        buffer,
        chunk_size,
        num_envs=2,
        discount=algo.gamma,
    )
    rollouts = iter(collector)
    next(rollouts)
    first = buffer.peek()
    torch.testing.assert_close(first.data["terminal_done"], torch.tensor([True, False]))
    next(rollouts)
    torch.testing.assert_close(first.data["terminal_done"], torch.tensor([True, False]))
    torch.testing.assert_close(
        buffer.peek().data["terminal_done"], torch.tensor([True, False, False, False])
    )


def test_full_covariance_collection_scores_prefix_without_entropy(monkeypatch) -> None:
    policy = _chunk_policy(4, sigma_mode="predicted_full")
    rollout = RolloutPolicy(policy)
    record = rollout.act({"obs": torch.randn(2, 5)})
    params = {spec.name: record.extras[spec.name] for spec in policy.action_head.dist_param_specs}
    valid = torch.tensor([[True, True, False, False], [True, True, True, True]])
    expected = policy.action_head.action_statistics_from_params(params, record.action, valid)["log_prob"]

    def unexpected_entropy(self) -> torch.Tensor:
        raise AssertionError("Collection has no entropy consumer")

    monkeypatch.setattr(torch.distributions.MultivariateNormal, "entropy", unexpected_entropy)
    executor = ActionChunkExecutor(
        _ChunkEnv(num_envs=2, done_at=2, done_envs=(0,)),
        rollout,
        lambda obs: (obs, None),
        discount=0.99,
    )
    executor.execute(record, lambda step: None)
    torch.testing.assert_close(record.log_prob, expected)


def test_padding_rewards_do_not_poison_chunk_returns_or_episode_metrics(monkeypatch) -> None:
    class PaddedRewardEnv(_ChunkEnv):
        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            reward.fill_(self.step_count)
            if 1 < self.step_count < 5:
                reward[0] = float("nan")
            return obs, reward, terminated, truncated, info

    monkeypatch.setattr("dex_rl.collectors.local._DEBUG_FINITE", False)
    algo, buffer = _ppo(4, rollout_horizon=8)
    env = PaddedRewardEnv(num_envs=2, done_at=1, done_envs=(0,))
    collector = LocalCollector(env, algo.rollout_policy, buffer, 8, num_envs=2, discount=algo.gamma)
    next(iter(collector))
    with buffer.acquire() as batch:
        assert torch.isfinite(batch.data["reward"]).all()
        assert batch.data["reward"][0, 0] == 1
    assert collector.mean_episode_reward == 1
    assert collector._ep_return[0] == 26


@pytest.mark.parametrize("chunk_size,bad_step", [(1, 1), (4, 1), (4, 3), (4, 6)])
@pytest.mark.parametrize("bad_reward", [float("nan"), float("inf")])
def test_debug_reward_check_stops_at_physical_control(
    monkeypatch: pytest.MonkeyPatch, chunk_size: int, bad_step: int, bad_reward: float
) -> None:
    class NonfiniteRewardEnv(_ChunkEnv):
        def step(self, action: torch.Tensor) -> StepResult:
            obs, reward, terminated, truncated, info = super().step(action)
            if self.step_count == bad_step:
                reward[0] = bad_reward
            return obs, reward, terminated, truncated, info

    monkeypatch.setattr("dex_rl.collectors.local._DEBUG_FINITE", True)
    algo, buffer = _ppo(chunk_size, rollout_horizon=8)
    env = NonfiniteRewardEnv(num_envs=2)
    collector = LocalCollector(env, algo.rollout_policy, buffer, 8, num_envs=2, discount=algo.gamma)
    with pytest.raises(RuntimeError, match=f"'reward' at collect step {bad_step - 1}"):
        next(iter(collector))
    assert env.step_count == bad_step
    if collector._ep_return is not None:
        assert torch.isfinite(collector._ep_return).all()


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("sigma_mode", ["free", "predicted_full"])
def test_per_control_likelihood_is_a_declared_prediction_only_output(
    chunk_size: int, sigma_mode: str
) -> None:
    cfg = make_policy_cfg(5, 3, sigma_mode=sigma_mode)
    cfg["graph"]["action_head"]["action_chunk_size"] = chunk_size
    policy = ComposedPolicy(cfg, num_envs=2)
    obs = {"obs": torch.zeros(2, 5)}
    prediction = policy.predict(obs)
    if chunk_size == 1 or sigma_mode == "predicted_full":
        assert "per_control_log_prob" not in prediction
        assert "per_control_log_prob" not in policy.predict_bus_specs
    else:
        assert policy.predict_bus_specs["per_control_log_prob"].shape == (chunk_size,)
        per_control = prediction["per_control_log_prob"]
        torch.testing.assert_close(per_control.sum(-1), prediction["log_prob"])
        saved = per_control.clone()
        policy({**obs, "action": prediction["action"]})
        policy.predict(obs)
        torch.testing.assert_close(per_control, saved, rtol=0, atol=0)


@pytest.mark.parametrize("explicit_name", [False, True])
def test_per_control_likelihood_respects_declared_output_names(explicit_name: bool) -> None:
    cfg = make_policy_cfg(5, 3)
    head_cfg = cfg["graph"]["action_head"]
    head_cfg["action_chunk_size"] = 4
    head_cfg["predict_outputs"]["log_prob"] = "renamed_log_prob"
    if explicit_name:
        head_cfg["predict_outputs"]["per_control_log_prob"] = "sample_terms"
    key = "sample_terms" if explicit_name else "per_control_renamed_log_prob"
    policy = ComposedPolicy(cfg, num_envs=2)
    output = policy.predict({"obs": torch.zeros(2, 5)})
    assert head_cfg["predict_outputs"]["per_control_log_prob"] == key
    torch.testing.assert_close(output[key].sum(-1), output["renamed_log_prob"])


@pytest.mark.parametrize("collision", ["loc", "obs", "value"])
def test_per_control_likelihood_rejects_bus_collision(collision: str) -> None:
    cfg = make_policy_cfg(5, 3)
    head_cfg = cfg["graph"]["action_head"]
    head_cfg["action_chunk_size"] = 4
    head_cfg["predict_outputs"]["per_control_log_prob"] = collision
    with pytest.raises(ValueError, match="per_control_log_prob.*collides"):
        ComposedPolicy(cfg, num_envs=2)


@pytest.mark.parametrize("key", ["critic_obs", "action_valid_mask", "_rnn_actor_0"])
def test_per_control_likelihood_rejects_reserved_rollout_fields(key: str) -> None:
    cfg = make_policy_cfg(5, 3)
    cfg["graph"]["action_head"]["action_chunk_size"] = 4
    cfg["graph"]["action_head"]["predict_outputs"]["per_control_log_prob"] = key
    policy = ComposedPolicy(cfg, num_envs=2)
    with pytest.raises(ValueError, match="per_control_log_prob.*collides"):
        RolloutPolicy(policy)


def test_policy_only_cadence_retains_full_pack_teacher_fallback() -> None:
    class PolicyOnlyEnv(_ChunkEnv):
        def __init__(self) -> None:
            super().__init__(num_envs=2)
            self.fresh = True

        def request_policy_observation(self, required: bool) -> None:
            self.fresh = required

        def step(self, action: torch.Tensor) -> StepResult:
            obs, reward, terminated, truncated, info = super().step(action)
            if not self.fresh:
                obs["obs"].zero_()
            return obs, reward, terminated, truncated, info

    raw = PolicyOnlyEnv()
    assert isinstance(raw, PolicyObservationCadence)
    assert not isinstance(raw, SelectiveObservationCadence)
    assert not isinstance(raw, CameraObservationCadence)
    env = TrainingEnv(raw, obs_groups={"obs": ["obs"]})
    env.request_policy_observation(False)
    first, *_ = env.step(torch.zeros(2, 3))
    assert torch.equal(first["obs"], torch.zeros(2, 5))
    env.request_observation_keys(("obs",), camera=False)
    second, *_ = env.step(torch.zeros(2, 3))
    assert torch.equal(second["obs"], torch.full((2, 5), 2.0))
    with pytest.raises(ValueError, match="camera-only"):
        env.request_camera_observation(True)


def test_selective_only_cadence_is_resolved_independently() -> None:
    class SelectiveEnv(_ChunkEnv):
        def __init__(self) -> None:
            super().__init__(num_envs=2)
            self.keys: tuple[str, ...] = ()

        def request_observation_keys(self, keys: tuple[str, ...], *, camera: bool) -> None:
            assert not camera
            self.keys = keys

        def step(self, action: torch.Tensor) -> StepResult:
            obs, reward, terminated, truncated, info = super().step(action)
            if "obs" not in self.keys:
                obs["obs"].zero_()
            return obs, reward, terminated, truncated, info

    raw = SelectiveEnv()
    assert isinstance(raw, SelectiveObservationCadence)
    assert not isinstance(raw, PolicyObservationCadence)
    env = TrainingEnv(raw, obs_groups={"obs": ["obs"]})
    env.request_policy_observation(False)
    env.request_observation_keys(("obs",), camera=False)
    obs, *_ = env.step(torch.zeros(2, 3))
    assert torch.equal(obs["obs"], torch.ones(2, 5))


def test_camera_only_cadence_is_resolved_independently() -> None:
    class CameraEnv(_ChunkEnv):
        def __init__(self) -> None:
            super().__init__(num_envs=2)
            self.camera = False
            self.frame = torch.zeros(2, 1)

        def request_camera_observation(self, required: bool) -> None:
            self.camera = required

        def step(self, action: torch.Tensor) -> StepResult:
            obs, reward, terminated, truncated, info = super().step(action)
            if self.camera:
                self.frame.fill_(self.step_count)
            return obs, reward, terminated, truncated, {"frame": self.frame}

    raw = CameraEnv()
    assert isinstance(raw, CameraObservationCadence)
    assert not isinstance(raw, PolicyObservationCadence)
    assert not isinstance(raw, SelectiveObservationCadence)
    env = TrainingEnv(raw, obs_groups={"obs": ["obs"]})
    env.request_policy_observation(False)
    env.request_camera_observation(True)
    *_, info = env.step(torch.zeros(2, 3))
    assert torch.equal(info["frame"], torch.ones(2, 1))
    env.request_camera_observation(False)
    *_, info = env.step(torch.zeros(2, 3))
    assert torch.equal(info["frame"], torch.ones(2, 1))


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_collector_stores_borrowed_critic_before_environment_mutation(chunk_size: int) -> None:
    from dex_rl.algos.ppo import PPO
    from dex_rl.buffers import SlotBuffer
    from tests.fixtures import make_lstm_critic

    class ReusedCriticEnv(_ChunkEnv):
        def __init__(self) -> None:
            super().__init__(num_envs=2)
            self.critic_obs = torch.zeros(2, 5)

        def step(self, action: torch.Tensor) -> StepResult:
            transition = super().step(action)
            self.critic_obs.fill_(self.step_count)
            return transition

    cfg = make_policy_cfg(5, 3)
    cfg["graph"]["action_head"]["action_chunk_size"] = chunk_size
    algo_cfg = {
        "num_envs": 2,
        "device": "cpu",
        "minibatch_size": 4,
        "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    critic_cfg = {
        "minibatch_size": 4,
        "num_epochs": 1,
        "obs_specs": {"critic_obs": {"shape": [5], "dtype": "float32"}},
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    algo = PPO(
        ComposedPolicy(cfg, num_envs=2),
        None,
        algo_cfg,
        rollout_horizon=8,
        critic=make_lstm_critic(5, num_envs=2),
        critic_cfg=critic_cfg,
    )
    buffer = SlotBuffer(algo.decision_horizon, slots_per_round=2)
    algo.bind_buffer(buffer)
    env = ReusedCriticEnv()
    collector = LocalCollector(env, algo.rollout_policy, buffer, 8, num_envs=2, discount=algo.gamma)
    next(iter(collector))
    with buffer.acquire() as batch:
        expected = torch.arange(0, 8, chunk_size).float()[:, None, None].expand(-1, 2, 5)
        torch.testing.assert_close(batch.data["critic_obs"], expected)
