"""End-to-end contracts for non-overlapping Gaussian action chunks."""

import math
from collections.abc import Callable, Iterator
from types import SimpleNamespace

import pytest
import torch

from dex_rl.algos.dagger import DAgger
from dex_rl.algos.dagger.rollout_policy import DAggerRolloutPolicy
from dex_rl.algos.losses import BCLoss
from dex_rl.algos.off_policy import OffPolicy
from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.action_chunks import ActionChunkExecutor
from dex_rl.collectors.local import LocalCollector
from dex_rl.core.step_runner import Step
from dex_rl.core.types import RolloutRecord
from dex_rl.models.policies.composed import ComposedPolicy
from tests.fixtures import (
    make_lstm_policy_cfg,
    make_off_policy_algo_cfg,
    make_policy_cfg,
)


def _chunk_policy(
    action_chunk_size: int,
    *,
    num_envs: int = 2,
    obs_dim: int = 5,
    action_dim: int = 3,
    sigma_mode: str = "free",
) -> ComposedPolicy:
    cfg = make_policy_cfg(obs_dim, action_dim, sigma_mode=sigma_mode)
    cfg["graph"]["action_head"]["action_chunk_size"] = action_chunk_size
    return ComposedPolicy(cfg, num_envs=num_envs)


def test_registered_buffer_assembler_receives_decision_horizon(monkeypatch) -> None:
    from dex_rl.algos import registry

    monkeypatch.setattr(registry, "ALGORITHMS", dict(registry.ALGORITHMS))

    def build_buffer(*, exp, device: str, decision_horizon: int) -> SlotBuffer:
        return SlotBuffer(decision_horizon, slots_per_round=exp.num_envs, device=device)

    registry.register_algorithm("chunk_contract", assemble_buffer=build_buffer)
    exp = SimpleNamespace(rollout_horizon=12, num_envs=2)
    buffer = registry.assemble_buffer("chunk_contract", exp=exp, device="cpu", decision_horizon=3)
    assert buffer.T == 3


def test_off_policy_buffer_rejects_macro_action_horizon() -> None:
    from dex_rl.algos.off_policy.assembly import assemble_off_policy_buffer

    exp = SimpleNamespace(rollout_horizon=12, num_envs=2, buffer={"capacity_slots": 2}, algo_cfg={})
    with pytest.raises(ValueError, match="single-action.*decision_horizon"):
        assemble_off_policy_buffer(exp=exp, device="cpu", decision_horizon=3)


@pytest.mark.parametrize(
    "algorithm, chunk_size", [("ppo", 4), ("dagger", 4), ("sac", 1), ("td3", 1)]
)
def test_algorithm_assembly_builds_the_chunked_policy(algorithm: str, chunk_size: int) -> None:
    from dex_rl.algos.registry import assemble_algorithm
    from tests.fixtures import make_q_critic_cfg

    if algorithm in {"sac", "td3"}:
        policy_cfg = make_policy_cfg(
            5,
            3,
            value_head=False,
            sigma_mode="predicted_diagonal" if algorithm == "sac" else "fixed",
            fixed_sigma=None if algorithm == "sac" else 0.1,
            squash="tanh" if algorithm == "sac" else "truncated",
            tanh_loc=algorithm == "td3",
            action_bounds=[-1.0, 1.0],
        )
    else:
        policy_cfg = make_policy_cfg(5, 3)
    policy_cfg["graph"]["action_head"]["action_chunk_size"] = chunk_size
    cfg = {
        "num_envs": 2,
        "device": "cpu",
        "minibatch_size": 6,
        "num_epochs": 1,
        "actor_coef": 1.0,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    if algorithm in {"sac", "td3"}:
        cfg = make_off_policy_algo_cfg(5, 3, 2, policy_loss=algorithm)
    exp = SimpleNamespace(
        algorithm=algorithm,
        policy=policy_cfg,
        algo_cfg=cfg,
        critic=None,
        q_critic=make_q_critic_cfg(5, 3),
        env_info=SimpleNamespace(critic_obs_dim=0, extras={}),
        device="cpu",
        num_envs=2,
        num_updates=1,
        rollout_horizon=12,
        teacher_ckpt=None,
        init_policy_ckpt=None,
        init_components=None,
    )
    algo = assemble_algorithm(algorithm, exp=exp, dist_ctx=None)
    action_shape = (chunk_size, 3) if chunk_size > 1 else (3,)
    assert tuple(algo.policy.predict_bus_specs["action"].shape) == action_shape
    assert algo.decision_horizon == 12 // chunk_size


def _ppo(
    action_chunk_size: int,
    *,
    rollout_horizon: int,
    num_envs: int = 2,
    seq_length: int = 1,
    recurrent: bool = False,
) -> tuple[PPO, SlotBuffer]:
    if recurrent:
        policy_cfg = make_lstm_policy_cfg(5, 3)
        policy_cfg["graph"]["action_head"]["action_chunk_size"] = action_chunk_size
        policy = ComposedPolicy(policy_cfg, num_envs=num_envs)
    else:
        policy = _chunk_policy(action_chunk_size, num_envs=num_envs)
    cfg = {
        "num_envs": num_envs,
        "device": "cpu",
        "minibatch_size": num_envs * (rollout_horizon // action_chunk_size),
        "num_epochs": 1,
        "seq_length": seq_length,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    algo = PPO(policy, None, cfg, rollout_horizon=rollout_horizon)
    buffer = SlotBuffer(algo.decision_horizon, slots_per_round=num_envs)
    algo.bind_buffer(buffer)
    return algo, buffer


class _ChunkEnv:
    def __init__(
        self,
        *,
        num_envs: int,
        done_at: int | tuple[int, ...] | None = None,
        done_envs: tuple[int, ...] | None = None,
    ) -> None:
        self.num_envs = num_envs
        self.done_at = done_at
        self.done_envs = tuple(range(num_envs)) if done_envs is None else done_envs
        self.step_count = 0
        self.actions: list[torch.Tensor] = []

    def reset(self) -> tuple[dict[str, torch.Tensor], dict]:
        self.step_count = 0
        return {"obs": torch.zeros(self.num_envs, 5)}, {}

    def step(
        self,
        action: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        self.actions.append(action.clone())
        self.step_count += 1
        obs = {"obs": torch.full((self.num_envs, 5), float(self.step_count))}
        reward = torch.full((self.num_envs,), float((self.step_count - 1) % 3 + 1))
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        done_steps = (self.done_at,) if isinstance(self.done_at, int) else self.done_at
        if done_steps is not None and self.step_count in done_steps:
            terminated[list(self.done_envs)] = True
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        return obs, reward, terminated, truncated, {}


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("shape", [(), (1,)])
def test_collector_snapshots_reused_scalar_info(chunk_size: int, shape: tuple[int, ...]) -> None:
    class ScalarEnv(_ChunkEnv):
        scalar = torch.zeros(shape)

        def step(
            self, action: torch.Tensor
        ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict]:
            obs, reward, terminated, truncated, _ = super().step(action)
            self.scalar.fill_(self.step_count)
            return obs, reward, terminated, truncated, {"diagnostic": self.scalar}

    algo, buffer = _ppo(chunk_size, rollout_horizon=4)
    collector = LocalCollector(
        ScalarEnv(num_envs=2),
        algo.rollout_policy,
        buffer,
        rollout_horizon=4,
        num_envs=2,
        discount=algo.gamma,
    )
    next(iter(collector))
    assert collector.mean_episode_extras["diagnostic"] == 2.5


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("num_envs", [1, 2])
def test_global_metrics_survive_empty_local_metric_selection(chunk_size: int, num_envs: int) -> None:
    class ScalarEnv(_ChunkEnv):
        def step(
            self, action: torch.Tensor
        ) -> tuple[
            dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor,
            dict[str, torch.Tensor | int | float],
        ]:
            obs, reward, terminated, truncated, _ = super().step(action)
            info = {
                "integer": self.step_count,
                "floating": float(self.step_count),
                "scalar": torch.tensor(float(self.step_count)),
                "per_env": torch.full((num_envs,), float(self.step_count)),
            }
            return obs, reward, terminated, truncated, info

    algo, buffer = _ppo(chunk_size, rollout_horizon=4, num_envs=num_envs)
    collector = LocalCollector(
        ScalarEnv(num_envs=num_envs, done_at=1),
        algo.rollout_policy,
        buffer,
        rollout_horizon=4,
        num_envs=num_envs,
        discount=algo.gamma,
        metric_env_mask=torch.zeros(num_envs, dtype=torch.bool),
    )
    next(iter(collector))
    for key in ("integer", "floating", "scalar"):
        assert collector.mean_episode_extras[key] == 2.5
        if chunk_size > 1:
            assert collector.mean_episode_extras[f"Info/{key}/contributed_controls"] == 4
    assert "per_env" not in collector.mean_episode_extras
    assert collector.episode_count == 0


@pytest.mark.parametrize("info_key", ["diagnostic", "Custom/diagnostic"])
@pytest.mark.parametrize("padding_only", [False, True])
@pytest.mark.parametrize("peer", [False, True])
def test_collector_counts_use_gate_metric_namespace(
    info_key: str, padding_only: bool, peer: bool
) -> None:
    from dex_rl.config import EarlyStopConfig, EarlyStopGateConfig
    from dex_rl.utils.early_stop import EarlyStopMonitor
    from dex_rl.utils.logger import build_metrics

    class DiagnosticEnv(_ChunkEnv):
        def step(
            self, action: torch.Tensor
        ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict]:
            obs, reward, terminated, truncated, _ = super().step(action)
            info = (
                {}
                if padding_only and self.step_count == 1
                else {info_key: torch.full((2,), float(self.step_count))}
            )
            return obs, reward, terminated, truncated, info

    algo, buffer = _ppo(4, rollout_horizon=4)
    collector = LocalCollector(
        DiagnosticEnv(num_envs=2, done_at=1 if padding_only else 2),
        algo.rollout_policy,
        buffer,
        rollout_horizon=4,
        num_envs=2,
        discount=algo.gamma,
    )
    next(iter(collector))
    metrics = build_metrics({}, info_extras=collector.mean_episode_extras)
    metric = info_key if "/" in info_key else f"Info/{info_key}"
    assert metrics[f"{metric}/contributed_controls"] == (0 if padding_only else 4)
    cfg = EarlyStopConfig(
        metric="Info/success",
        patience_evals=2,
        min_gain=0.01,
        gate=EarlyStopGateConfig(metric=metric, min=4.0 if peer else 1.0),
    )
    peer_values = iter([12.0, 60.0])

    def reduce_scalar(value: float) -> float:
        return (value + next(peer_values)) / 2 if peer else value

    monitor = EarlyStopMonitor(cfg, reduce_scalar=reduce_scalar)
    assert monitor.observe(1, {"Eval/Info/success": 0.5, **metrics}) is None
    assert monitor.history == ([] if padding_only and not peer else [0.5])


def test_completed_episode_extras_survive_chunk_collection() -> None:
    class EpisodeDiagnosticEnv(_ChunkEnv):
        def step(
            self, action: torch.Tensor
        ) -> tuple[
            dict[str, torch.Tensor],
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            dict[str, torch.Tensor],
        ]:
            obs, reward, terminated, truncated, _ = super().step(action)
            if self.step_count in {1, 3}:
                terminated[0] = True
            elif self.step_count == 2:
                truncated[1] = True
            info = {
                "true_objective": torch.arange(self.num_envs) + 10.0 * self.step_count,
                "global_scalar": torch.tensor(99.0),
            }
            return obs, reward, terminated, truncated, info

    algo, buffer = _ppo(4, rollout_horizon=8)
    collector = LocalCollector(
        EpisodeDiagnosticEnv(num_envs=2),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=8,
        num_envs=2,
        discount=algo.gamma,
        collect_completed_episode_extras=True,
    )
    rollouts = iter(collector)
    next(rollouts)
    # The second reset of env 0 occurs during padding and is not a collected episode.
    assert collector.completed_episode_count == 2
    assert collector.completed_episode_extras == {"true_objective": [10.0, 21.0]}
    algo.update()
    next(rollouts)
    assert collector.completed_episode_count == 0
    assert collector.completed_episode_extras == {}


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_auxiliary_targets_match_each_future_control(chunk_size: int) -> None:
    class LabelEnv(_ChunkEnv):
        def __init__(self) -> None:
            super().__init__(num_envs=2, done_at=1, done_envs=(0,))
            self.label = torch.zeros(2, 1)

        def reset(self):
            obs, _ = super().reset()
            self.label.zero_()
            return obs, {"aux_info": {"position": self.label}}

        def step(self, action):
            obs, reward, terminated, truncated, _ = super().step(action)
            self.label.fill_(self.step_count)
            return obs, reward, terminated, truncated, {"aux_info": {"position": self.label}}

    algo, buffer = _ppo(chunk_size, rollout_horizon=8)
    label_shape = (1,) if chunk_size == 1 else (chunk_size, 1)
    buffer.create_tensor("aux_position", label_shape)
    buffer.create_tensor("aux_valid_mask", label_shape[:-1], dtype=torch.bool)
    algo.rollout_policy.aux_target_shapes = {"aux_position": label_shape}
    collector = LocalCollector(
        LabelEnv(),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=8,
        num_envs=2,
        discount=algo.gamma,
    )
    rollouts = iter(collector)
    for horizon in range(2):
        next(rollouts)
        with buffer.acquire() as batch:
            expected = (
                torch.arange(horizon * 8 + 1, horizon * 8 + 9)
                .view(-1, 1, chunk_size, 1)
                .expand(-1, 2, -1, -1)
                .float()
            )
            if chunk_size == 1:
                expected = expected.squeeze(-2)
            torch.testing.assert_close(batch.data["aux_position"], expected)
            mask = torch.ones_like(batch.data["aux_valid_mask"])
            if horizon == 0:
                mask[0, 0] = False
            torch.testing.assert_close(batch.data["aux_valid_mask"], mask)
    collector.reset()
    next(rollouts)
    with buffer.acquire() as batch:
        expected = torch.arange(1, chunk_size + 1).view(1, chunk_size, 1).expand(2, -1, -1).float()
        if chunk_size == 1:
            expected = expected.squeeze(-2)
        torch.testing.assert_close(batch.data["aux_position"][0], expected)


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_collector_requests_policy_observations_at_chunk_boundaries(chunk_size: int) -> None:
    class CadenceEnv(_ChunkEnv):
        def request_policy_observation(self, required: bool) -> None:
            requests.append(required)

    requests: list[bool] = []
    algo, buffer = _ppo(chunk_size, rollout_horizon=8)
    env = CadenceEnv(num_envs=2)
    collector = LocalCollector(
        env,
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=8,
        num_envs=2,
        discount=algo.gamma,
    )
    next(iter(collector))
    assert requests == [(step + 1) % chunk_size == 0 for step in range(8)]
    assert len(env.actions) == 8


@pytest.mark.parametrize("algorithm", ["ppo", "dagger"])
def test_chunked_timeout_returns_use_executed_prefix(monkeypatch, algorithm: str) -> None:
    import dex_rl.utils.returns as returns_module

    class TimeoutEnv(_ChunkEnv):
        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            truncated.fill_(self.step_count == 1)
            return obs, reward, terminated, truncated, info

    if algorithm == "ppo":
        algo, buffer = _ppo(4, rollout_horizon=4)
    else:
        buffer = SlotBuffer(1, slots_per_round=2)
        algo = DAgger(
            _chunk_policy(4),
            buffer,
            {
                "num_envs": 2,
                "device": "cpu",
                "minibatch_size": 2,
                "num_epochs": 1,
                "actor_coef": 1.0,
                "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            },
            teacher_policy=_chunk_policy(4),
        )
    algo.gamma = 0.9
    next(
        iter(
            LocalCollector(
                TimeoutEnv(num_envs=2),
                policy=algo.rollout_policy,
                buffer=buffer,
                rollout_horizon=4,
                num_envs=2,
                discount=algo.gamma,
            )
        )
    )
    with buffer.acquire() as batch:
        data = batch.data
        data["value"].fill_(5.0)
        observed_returns = []
        compute_gae = returns_module.compute_gae

        def record_returns(**kwargs):
            result = compute_gae(**kwargs)
            observed_returns.append(result[1].clone())
            return result

        if algorithm == "ppo":
            monkeypatch.setattr(returns_module, "compute_gae", record_returns)
        else:
            monkeypatch.setattr("dex_rl.algos.dagger.algo.compute_gae", record_returns)
        algo.train_on(batch)
        torch.testing.assert_close(observed_returns[0], torch.full((1, 2), 5.5))


def test_chunked_collector_executes_each_action_and_updates_ppo() -> None:
    torch.manual_seed(0)
    action_chunk_size = 3
    rollout_horizon = 6
    gamma = 0.9
    algo, buffer = _ppo(action_chunk_size, rollout_horizon=rollout_horizon)
    algo.gamma = gamma
    env = _ChunkEnv(num_envs=2)
    collector = LocalCollector(
        env,
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=rollout_horizon,
        num_envs=2,
        discount=gamma,
    )

    next(iter(collector))
    with buffer.acquire() as batch:
        data = batch.data

        assert len(env.actions) == rollout_horizon
        assert all(action.shape == (2, 3) for action in env.actions)
        assert data["action"].shape == (2, 2, action_chunk_size, 3)
        expected_reward = 1.0 + gamma * 2.0 + gamma**2 * 3.0
        assert torch.allclose(data["reward"], torch.full((2, 2), expected_reward))
        logs = algo.train_on(batch)
        assert all(math.isfinite(value) for value in logs.values())


@pytest.mark.parametrize("teacher_chunk", [1, 2, 4])
@pytest.mark.parametrize("teacher_uses_vision", [False, True])
@pytest.mark.parametrize("with_transform", [False, True])
def test_shorter_dagger_teacher_requests_fresh_observations(
    monkeypatch,
    teacher_chunk: int,
    teacher_uses_vision: bool,
    with_transform: bool,
) -> None:
    class HeldImageEnv(_ChunkEnv):
        required = True
        teacher_required = False

        def __init__(self) -> None:
            super().__init__(num_envs=2)
            self.image = torch.zeros(2, 5)
            self.student_refreshes = 0
            self.teacher_captures = 0

        def request_policy_observation(self, required: bool) -> None:
            self.required = required
            self.student_refreshes += required

        def request_observation_keys(self, keys: tuple[str, ...], *, camera: bool) -> None:
            self.teacher_required = "obs" in keys
            self.teacher_camera = camera
            self.teacher_captures += camera

        def step(self, action):
            obs, reward, done, truncated, info = super().step(action)
            if self.required or self.teacher_required:
                self.image.copy_(obs["obs"])
            return {"obs": self.image.clone()}, reward, done, truncated, info

    algo, buffer = _ppo(4, rollout_horizon=8)
    teacher = _chunk_policy(teacher_chunk)
    predict = teacher.predict
    observed_steps = []

    def record_observation(obs):
        observed_steps.append(int(obs["obs"][0, 0]))
        return predict(obs)

    monkeypatch.setattr(teacher, "predict", record_observation)

    class ImageTransform:
        def __init__(self, vision_keys):
            self.vision_keys = vision_keys
            self.calls = 0

        def __call__(self, obs, masks=None):
            self.calls += 1
            return obs

    transform = ImageTransform(["obs"] if teacher_uses_vision else ["image"])
    rollout = DAggerRolloutPolicy(
        algo.policy,
        teacher,
        obs_transform=transform if with_transform else None,
        vision_obs_keys=["obs"] if teacher_uses_vision else ["image"],
    )
    env = HeldImageEnv()
    next(
        iter(
            LocalCollector(
                env,
                policy=rollout,
                buffer=buffer,
                rollout_horizon=8,
                num_envs=2,
                discount=algo.gamma,
            )
        )
    )
    expected = list(range(0, 8, teacher_chunk))
    assert observed_steps == expected
    expected_captures = 8 // teacher_chunk - 2 if teacher_uses_vision else 0
    assert env.student_refreshes == 2
    assert env.teacher_captures == expected_captures
    # The horizon-end value estimate consumes one transformed boundary frame.
    assert transform.calls == (3 + expected_captures if with_transform else 0)


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_collector_preserves_reused_decision_observation(chunk_size: int) -> None:
    class ReusedEnv(_ChunkEnv):
        def __init__(self) -> None:
            super().__init__(num_envs=2)
            self.state = torch.zeros(2, 5)

        def reset(self):
            return {"obs": self.state}, {}

        def step(self, action):
            _, reward, terminated, truncated, info = super().step(action)
            self.state.fill_(self.step_count)
            return {"obs": self.state}, reward, terminated, truncated, info

    algo, buffer = _ppo(chunk_size, rollout_horizon=8)
    next(
        iter(
            LocalCollector(
                ReusedEnv(), algo.rollout_policy, buffer, 8, num_envs=2, discount=algo.gamma
            )
        )
    )
    with buffer.acquire() as batch:
        expected = torch.arange(0, 8, chunk_size).float()[:, None, None].expand(-1, 2, 5)
        torch.testing.assert_close(batch.data["obs"], expected)


def test_auxiliary_targets_require_step_labels() -> None:
    algo, buffer = _ppo(4, rollout_horizon=8)
    buffer.create_tensor("aux_position", (4, 1))
    buffer.create_tensor("aux_valid_mask", (4,), dtype=torch.bool)
    algo.rollout_policy.aux_target_shapes = {"aux_position": (4, 1)}
    collector = LocalCollector(
        _ChunkEnv(num_envs=2), algo.rollout_policy, buffer, 8, num_envs=2, discount=algo.gamma
    )
    with pytest.raises(ValueError, match="step.*aux_info.*position"):
        next(iter(collector))


def test_all_valid_chunk_keeps_saturated_tanh_sampling_likelihood() -> None:
    cfg = make_policy_cfg(5, 3, squash="tanh", action_bounds=[-1.0, 1.0])
    cfg["graph"]["action_head"]["action_chunk_size"] = 4
    policy = ComposedPolicy(cfg, num_envs=2)
    from dex_rl.core.rollout_policy import RolloutPolicy

    with torch.no_grad():
        policy.action_head.mean_layer.weight.zero_()
        policy.action_head.mean_layer.bias.fill_(20.0)
    rollout = RolloutPolicy(policy)
    record = rollout.act({"obs": torch.zeros(2, 5)})
    original = record.log_prob.clone()
    executor = ActionChunkExecutor(
        _ChunkEnv(num_envs=2), rollout, lambda obs: (obs, None), discount=0.99
    )
    executor.execute(record, lambda step: None)
    torch.testing.assert_close(record.log_prob, original, rtol=0, atol=0)
    assert "per_control_log_prob" not in record.extras


def test_partial_chunk_scores_original_saturated_latent_draw(monkeypatch) -> None:
    from dex_rl.core.rollout_policy import RolloutPolicy

    cfg = make_policy_cfg(5, 3, squash="tanh", action_bounds=[-1.0, 1.0])
    cfg["graph"]["action_head"]["action_chunk_size"] = 4
    policy = ComposedPolicy(cfg, num_envs=2)
    with torch.no_grad():
        policy.action_head.mean_layer.weight.zero_()
        policy.action_head.mean_layer.bias.fill_(20.0)

    draws = []

    def fixed_draw(distribution, sample_shape=torch.Size()):
        draw = distribution.loc + torch.arange(12).reshape(1, 4, 3) * 0.05
        draws.append(draw)
        return draw

    monkeypatch.setattr(torch.distributions.Normal, "rsample", fixed_draw)
    rollout = RolloutPolicy(policy)
    record = rollout.act({"obs": torch.zeros(2, 5)})
    latent = draws[0]
    loc, scale = record.extras["loc"], record.extras["scale"]
    normal_density = (
        -0.5 * ((latent - loc) / scale).square() - scale.log() - 0.5 * math.log(2 * math.pi)
    )
    log_jacobian = 2 * (math.log(2) - latent - torch.nn.functional.softplus(-2 * latent))
    mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    expected = ((normal_density - log_jacobian).sum(-1) * mask).sum(-1)

    class PrefixEnv(_ChunkEnv):
        def step(self, action: torch.Tensor) -> tuple:
            obs, reward, terminated, truncated, info = super().step(action)
            terminated = torch.tensor([self.step_count == 2, self.step_count == 3])
            return obs, reward, terminated, truncated, info

    executor = ActionChunkExecutor(
        PrefixEnv(num_envs=2), rollout, lambda obs: (obs, None), discount=0.99
    )
    executor.execute(record, lambda step: None)
    torch.testing.assert_close(record.log_prob, expected)
    torch.testing.assert_close(record.extras["action_valid_mask"], mask)
    assert "per_control_log_prob" not in record.extras


@pytest.mark.parametrize("squash", ["truncated", "tanh"])
@pytest.mark.parametrize("loss_type", ["mse", "smooth_l1", "weighted_l2", "weighted_mse"])
@pytest.mark.parametrize("chunk_size", [1, 4])
def test_bc_regresses_matching_base_parameters_for_squashed_heads(
    squash: str, loss_type: str, chunk_size: int
) -> None:
    cfg = make_policy_cfg(5, 3, squash=squash, action_bounds=[-1.0, 1.0])
    cfg["graph"]["action_head"]["action_chunk_size"] = chunk_size
    head = ComposedPolicy(cfg, num_envs=2).action_head
    emb = torch.ones(2, head.mean_layer.in_features)
    with torch.no_grad():
        head.mean_layer.weight.zero_()
        head.mean_layer.bias.fill_(0.9)
    params = head.params_from_distribution(head.distribution(emb))
    loss = BCLoss(student_action_head=head, loss_type=loss_type, name="bc", weight=1.0)
    value, _ = loss.compute(
        emb,
        teacher_loc=params["loc"].detach(),
        teacher_scale=params["scale"].detach(),
        action_valid_mask=(
            torch.tensor([[True, False, False, False], [True, True, True, True]])
            if chunk_size > 1 else None
        ),
    )
    torch.testing.assert_close(value, torch.zeros_like(value))


@pytest.mark.parametrize("squash", ["truncated", "tanh"])
@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize(
    "loss_type, expected, loc_gradient, log_std_gradient",
    [("mse", 0.25, 1.0, None), ("weighted_mse", 0.3125, 0.25, -0.5),
     ("weighted_l2", 0.75, 0.5, -0.5), ("smooth_l1", 0.75, 0.5, -1.0)],
)
def test_squashed_bc_values_and_gradients_use_base_parameters(
    squash: str, chunk_size: int, loss_type: str, expected: float,
    loc_gradient: float, log_std_gradient: float | None,
) -> None:
    cfg = make_policy_cfg(5, 1, squash=squash, action_bounds=[-1.0, 1.0])
    cfg["graph"]["action_head"]["action_chunk_size"] = chunk_size
    head = ComposedPolicy(cfg, num_envs=2).action_head
    emb = torch.ones(2, head.mean_layer.in_features)
    with torch.no_grad():
        head.mean_layer.weight.zero_()
        head.mean_layer.bias.fill_(0.9)
        head.log_std.zero_()
    params = head.params_from_distribution(head.distribution(emb))
    loss = BCLoss(student_action_head=head, loss_type=loss_type, name="bc", weight=1.0)
    valid = None
    exposure = torch.ones(1)
    if chunk_size > 1:
        valid = torch.tensor([[True, False, False, False], [True, True, True, True]])
        exposure = torch.tensor([2.0, 1.0, 1.0, 1.0]) / 5
    value, _ = loss.compute(
        emb,
        teacher_loc=torch.full_like(params["loc"], 0.4),
        teacher_scale=torch.full_like(params["scale"], 2.0),
        action_valid_mask=valid,
    )
    # One action coordinate: mean error is 0.5, scale error is -1, and
    # teacher inverse variance is 1/4. Each offset owns its valid exposure.
    assert float(value.detach()) == pytest.approx(expected)
    mean_grad, scale_grad = torch.autograd.grad(
        value, (head.mean_layer.bias, head.log_std), allow_unused=True,
    )
    torch.testing.assert_close(mean_grad, loc_gradient * exposure)
    if log_std_gradient is None:
        assert scale_grad is None
    else:
        torch.testing.assert_close(scale_grad, log_std_gradient * exposure)


@pytest.mark.parametrize("batch_shape", [(4,), (2, 2)])
@pytest.mark.parametrize("partial_prefix", [False, True])
@pytest.mark.parametrize(
    "loss_type, full_expected, prefix_expected",
    [("weighted_mse", 0.505, 0.67), ("weighted_l2", 0.55, 0.7), ("smooth_l1", 0.55, 0.7)],
)
def test_bc_variance_weights_preserve_each_chunk_offset(
    batch_shape: tuple[int, ...],
    partial_prefix: bool,
    loss_type: str,
    full_expected: float,
    prefix_expected: float,
) -> None:
    head = _chunk_policy(2, action_dim=1).action_head
    emb = torch.zeros(*batch_shape, head.mean_layer.in_features)
    with torch.no_grad():
        head.mean_layer.weight.zero_()
        head.mean_layer.bias.fill_(1.0)
        head.log_std.copy_(torch.tensor([0.0, math.log(10.0)]))
    params = head.params_from_distribution(head.distribution(emb))
    valid = torch.ones(*batch_shape, 2, dtype=torch.bool)
    if partial_prefix:
        valid.reshape(-1, 2)[1::2, 1] = False
    loss = BCLoss(student_action_head=head, loss_type=loss_type, name="bc", weight=1.0)
    value, _ = loss.compute(
        emb,
        teacher_loc=torch.zeros_like(params["loc"]),
        teacher_scale=params["scale"].detach(),
        action_valid_mask=valid,
    )
    assert float(value.detach()) == pytest.approx(
        prefix_expected if partial_prefix else full_expected
    )


def test_scoring_does_not_mutate_sampled_chunk_likelihood_outputs() -> None:
    policy = _chunk_policy(2)
    obs = {"obs": torch.zeros(2, 5)}
    first = policy.predict(obs)
    cached = first["per_control_log_prob"]
    torch.testing.assert_close(cached.sum(dim=-1), first["log_prob"])
    policy({**obs, "action": first["action"]})
    second = policy.predict(obs)
    refreshed = second["per_control_log_prob"]
    assert refreshed is not cached
    torch.testing.assert_close(refreshed.sum(dim=-1), second["log_prob"])


def test_chunked_collector_masks_reset_env_until_next_decision() -> None:
    torch.manual_seed(1)
    gamma = 0.9
    algo, buffer = _ppo(3, rollout_horizon=3)
    algo.gamma = gamma
    env = _ChunkEnv(num_envs=2, done_at=1, done_envs=(0,))
    collector = LocalCollector(
        env,
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=3,
        num_envs=2,
        discount=gamma,
    )

    next(iter(collector))
    with buffer.acquire() as batch:
        data = batch.data

        assert torch.count_nonzero(env.actions[1][0]) == 0
        assert torch.count_nonzero(env.actions[2][0]) == 0
        assert torch.count_nonzero(env.actions[1][1]) > 0
        assert torch.count_nonzero(env.actions[2][1]) > 0
        assert torch.equal(
            data["action_valid_mask"],
            torch.tensor([[[True, False, False], [True, True, True]]]),
        )
        assert torch.allclose(
            data["reward"],
            torch.tensor([[1.0, 1.0 + gamma * 2.0 + gamma**2 * 3.0]]),
        )
        per_action_log_prob = (
            torch.distributions.Normal(data["loc"], data["scale"])
            .log_prob(data["action"])
            .sum(dim=-1)
        )
        expected_log_prob = (per_action_log_prob * data["action_valid_mask"]).sum(dim=-1)
        torch.testing.assert_close(data["log_prob"], expected_log_prob)
        assert torch.equal(data["terminal_done"], torch.tensor([True, False]))
        logs = algo.train_on(batch)
        assert all(math.isfinite(value) for value in logs.values())


def test_chunked_collector_ignores_inactive_episode_metrics() -> None:
    algo, buffer = _ppo(3, rollout_horizon=6)
    env = _ChunkEnv(num_envs=2, done_at=(1, 2, 4, 5))
    collector = LocalCollector(
        env,
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=6,
        num_envs=2,
        discount=algo.gamma,
    )

    next(iter(collector))

    assert collector.episode_count == 4
    assert collector.mean_episode_reward == 1.0
    assert collector.mean_episode_length == 1.0


def test_chunked_collector_excludes_padding_from_per_env_diagnostics() -> None:
    class DiagnosticEnv(_ChunkEnv):
        def step(self, action):
            obs, reward, terminated, truncated, _ = super().step(action)
            value = torch.tensor([2.0 if self.step_count == 1 else 100.0, 4.0])
            return obs, reward, terminated, truncated, {"diagnostic": value}

    algo, buffer = _ppo(4, rollout_horizon=4)
    collector = LocalCollector(
        DiagnosticEnv(num_envs=2, done_at=1, done_envs=(0,)),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=4,
        num_envs=2,
        discount=algo.gamma,
    )
    next(iter(collector))
    assert collector.mean_episode_extras["diagnostic"] == pytest.approx((2 + 4 * 4) / 5)


@pytest.mark.parametrize(
    "rollout_horizon,seq_length,match",
    [
        (3, 1, "rollout_horizon"),
        (8, 6, "seq_length"),
    ],
)
def test_chunked_horizon_and_recurrent_sequence_fail_loud(
    rollout_horizon: int,
    seq_length: int,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _ppo(
            4,
            rollout_horizon=rollout_horizon,
            seq_length=seq_length,
            recurrent=seq_length > 1,
        )


@pytest.mark.parametrize("chunk_size, horizon", [(1, True), (1, 4.0), (4, 4.0)])
def test_collector_refuses_noninteger_control_horizon(chunk_size: int, horizon: bool | float) -> None:
    algo, buffer = _ppo(chunk_size, rollout_horizon=4)
    with pytest.raises(ValueError, match="rollout_horizon must be a positive integer"):
        LocalCollector(
            _ChunkEnv(num_envs=2),
            algo.rollout_policy,
            buffer,
            rollout_horizon=horizon,
            num_envs=2,
            discount=algo.gamma,
        )


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_collector_preserves_off_policy_sequence_and_snapshot_geometry(policy_loss: str) -> None:
    from tests.fixtures import make_recurrent_off_policy

    algo, _, buffer = make_recurrent_off_policy(
        5, 3, 2, policy_loss=policy_loss, state_init="zero", seq_length=3, burn_in=2,
    )
    try:
        assert buffer.T % 3 != 0
        env = _ChunkEnv(num_envs=2)
        collector = LocalCollector(
            env,
            algo.rollout_policy,
            buffer,
            rollout_horizon=buffer.T,
            num_envs=2,
            seq_length=3,
            snapshot_stride=1,
        )
        next(iter(collector))
        assert collector.seq_length == 3
        assert collector.decision_horizon == buffer.T
        assert len(env.actions) == buffer.T
    finally:
        algo.close()


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_off_policy_rejects_macro_action_chunks(policy_loss: str) -> None:
    policy = _chunk_policy(2)
    cfg = make_off_policy_algo_cfg(5, 3, 2, policy_loss=policy_loss)

    with pytest.raises(ValueError, match="action_chunk_size=1"):
        OffPolicy(policy, None, cfg, rollout_horizon=8)


@pytest.mark.parametrize("algorithm", ["ppo", "dagger"])
def test_recurrent_chunk_windows_train_across_multiple_decisions(algorithm: str) -> None:
    cfg = make_lstm_policy_cfg(5, 3)
    cfg["graph"]["action_head"]["action_chunk_size"] = 4
    policy = ComposedPolicy(cfg, num_envs=2)
    algo_cfg = {
        "num_envs": 2,
        "device": "cpu",
        "seq_length": 8,
        "minibatch_size": 8,
        "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    if algorithm == "ppo":
        algo = PPO(policy, None, algo_cfg, rollout_horizon=16)
    else:
        algo = DAgger(policy, None, algo_cfg, rollout_horizon=16, teacher_policy=_chunk_policy(1))
    assert algo.rollout_horizon == 16 and algo.decision_horizon == 4
    assert algo.seq_length == 8 and algo.decision_seq_length == 2
    buffer = SlotBuffer(algo.decision_horizon, slots_per_round=2)
    algo.bind_buffer(buffer)
    collector = LocalCollector(
        _ChunkEnv(num_envs=2, done_at=3, done_envs=(0,)),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=16,
        num_envs=2,
        seq_length=algo.decision_seq_length,
        discount=algo.gamma,
    )
    stream = iter(collector)
    for _ in range(2):
        next(stream)
        with buffer.acquire() as batch:
            assert batch.data["action"].shape == (4, 2, 4, 3)
            logs = algo.train_on(batch)
            assert all(math.isfinite(value) for value in logs.values())


@pytest.mark.parametrize("algorithm", ["ppo", "dagger"])
def test_chunked_recurrent_critic_minibatches_use_decision_rows(
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str,
) -> None:
    from tests.fixtures import make_lstm_critic

    cfg = make_lstm_policy_cfg(5, 3)
    cfg["graph"]["action_head"]["action_chunk_size"] = 4
    policy = ComposedPolicy(cfg, num_envs=2)
    critic = make_lstm_critic(5, num_envs=2)
    algo_cfg = {
        "num_envs": 2,
        "device": "cpu",
        "seq_length": 8,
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
    if algorithm == "ppo":
        algo = PPO(policy, None, algo_cfg, rollout_horizon=16, critic=critic, critic_cfg=critic_cfg)
    else:
        algo = DAgger(
            policy,
            None,
            algo_cfg,
            rollout_horizon=16,
            critic=critic,
            critic_cfg=critic_cfg,
            teacher_policy=_chunk_policy(1),
        )
    buffer = SlotBuffer(algo.decision_horizon, slots_per_round=2)
    algo.bind_buffer(buffer)
    env = _ChunkEnv(num_envs=2)
    env.critic_obs = torch.zeros(2, 5)
    collector = LocalCollector(
        env,
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=16,
        num_envs=2,
        seq_length=algo.decision_seq_length,
        discount=algo.gamma,
    )
    batches = []
    minibatches = algo.critic.minibatches

    def record_batches(
        view: dict[str, torch.Tensor],
        initials: dict[str, torch.Tensor] | None,
        seq_length: int,
        *,
        metadata: dict[str, torch.Tensor] | None = None,
    ) -> Iterator[dict[str, torch.Tensor]]:
        for batch in minibatches(view, initials, seq_length, metadata=metadata):
            batches.append(tuple(batch["critic_obs"].shape))
            yield batch

    monkeypatch.setattr(algo.critic, "minibatches", record_batches)
    next(iter(collector))
    with buffer.acquire() as batch:
        logs = algo.train_on(batch)
    assert all(math.isfinite(value) for value in logs.values())
    assert batches == [(2, 2, 5), (2, 2, 5)]
    assert algo.seq_length == 8 and algo.decision_seq_length == 2


def test_recording_minibatch_guard_counts_decision_windows() -> None:
    algo, buffer = _ppo(4, rollout_horizon=16, num_envs=6, seq_length=8, recurrent=True)
    algo.minibatch_size = 10
    with pytest.raises(
        ValueError,
        match=r"12 windows of 2.*minibatches of 5.*last one of 2.*8 or 12 rows",
    ):
        algo._refuse_shorter_last_minibatch(buffer)
    algo.minibatch_size = 12
    algo._refuse_shorter_last_minibatch(buffer)


@pytest.mark.parametrize("target_tau", [0.9, 1.0])
@pytest.mark.parametrize("recurrent", [False, True])
def test_chunked_target_steps_mask_reset_padding(
    monkeypatch: pytest.MonkeyPatch,
    target_tau: float,
    recurrent: bool,
) -> None:
    cfg = make_lstm_policy_cfg(5, 3) if recurrent else make_policy_cfg(5, 3)
    cfg["graph"]["action_head"]["action_chunk_size"] = 4
    algo = PPO(
        ComposedPolicy(cfg, num_envs=2),
        None,
        {
            "num_envs": 2,
            "device": "cpu",
            "seq_length": 8 if recurrent else 1,
            "minibatch_size": 4,
            "num_epochs": 1,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            "policy_surrogate": "ppo_with_target",
            "target_tau": target_tau,
            "target_update_freq": 1,
            "target_ratio_clip": 1.0,
            "surrogate_clip": "standard",
        },
        rollout_horizon=16,
    )
    buffer = SlotBuffer(algo.decision_horizon, slots_per_round=2)
    algo.bind_buffer(buffer)
    collector = LocalCollector(
        _ChunkEnv(num_envs=2, done_at=2, done_envs=(0,)),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=16,
        num_envs=2,
        seq_length=algo.decision_seq_length,
        discount=algo.gamma,
    )
    target_step = algo._target_log_prob_step
    target_rows = []

    def check_target_step(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = target_step(batch)
        torch.testing.assert_close(out["log_prob_target"], batch["log_prob"], rtol=1e-5, atol=1e-5)
        assert not out["log_prob_target"].requires_grad
        target_rows.append(batch["action_valid_mask"].clone())
        return out

    monkeypatch.setattr(algo, "_target_log_prob_step", check_target_step)
    next(iter(collector))
    with buffer.acquire() as batch:
        logs = algo.train_on(batch)
    assert all(math.isfinite(value) for value in logs.values())
    assert sum(mask.shape[0] for mask in target_rows) == (4 if recurrent else 8)
    assert any(not mask.all() for mask in target_rows)


@pytest.mark.parametrize("shuffle", [False, True])
def test_recurrent_single_decision_windows_keep_rnd_rows_aligned(
    monkeypatch: pytest.MonkeyPatch,
    shuffle: bool,
) -> None:
    from tests.fixtures import make_rnd_cfg

    cfg = make_lstm_policy_cfg(5, 3)
    cfg["graph"]["action_head"]["action_chunk_size"] = 4
    algo = PPO(
        ComposedPolicy(cfg, num_envs=2),
        None,
        {
            "num_envs": 2,
            "device": "cpu",
            "seq_length": 4,
            "minibatch_size": 2,
            "num_epochs": 1,
            "shuffle_data": shuffle,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            "exploration": make_rnd_cfg(5),
            "env_obs_shapes": {"obs": (5,)},
        },
        rollout_horizon=8,
    )
    buffer = SlotBuffer(algo.decision_horizon, slots_per_round=2)
    algo.bind_buffer(buffer)
    collector = LocalCollector(
        _ChunkEnv(num_envs=2),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=8,
        num_envs=2,
        seq_length=algo.decision_seq_length,
        discount=algo.gamma,
    )
    expected_rows = []
    observed_rows = []
    extra_steps = algo._extra_policy_steps
    train_rows = algo.exploration.train_rows

    def record_extra_steps(
        run: Callable[[Step, dict[str, torch.Tensor]], dict[str, torch.Tensor]],
        idx: torch.Tensor | slice,
        epoch: int,
        out: dict[str, torch.Tensor],
    ) -> None:
        expected_rows.append(torch.arange(4)[idx])
        extra_steps(run, idx, epoch, out)

    def record_train_rows(rows: torch.Tensor | slice) -> dict[str, torch.Tensor]:
        observed_rows.append(torch.arange(4)[rows])
        return train_rows(rows)

    monkeypatch.setattr(algo, "_extra_policy_steps", record_extra_steps)
    monkeypatch.setattr(algo.exploration, "train_rows", record_train_rows)
    next(iter(collector))
    with buffer.acquire() as batch:
        logs = algo.train_on(batch)
    assert all(math.isfinite(value) for value in logs.values())
    assert len(observed_rows) == len(expected_rows) == 2
    for observed, expected in zip(observed_rows, expected_rows):
        torch.testing.assert_close(observed, expected)


def _teacher_record(
    value: float,
    *,
    num_envs: int,
    action_chunk_size: int,
    action_dim: int,
    full_covariance: bool,
) -> RolloutRecord:
    loc = torch.full((num_envs, action_chunk_size, action_dim), value)
    if full_covariance:
        flat_dim = action_chunk_size * action_dim
        params = {
            "loc": loc,
            "scale_tril": torch.eye(flat_dim).expand(num_envs, -1, -1) * value,
        }
    else:
        params = {"loc": loc, "scale": torch.full_like(loc, value)}
    return RolloutRecord(
        action=loc,
        log_prob=torch.zeros(num_envs),
        value=torch.zeros(num_envs),
        extras=params,
    )


@pytest.mark.parametrize("sigma_mode", ["free", "predicted_full"])
def test_dagger_composes_divisor_teacher_at_reached_states(sigma_mode: str) -> None:
    num_envs, action_dim = 2, 3
    student = _chunk_policy(
        4,
        num_envs=num_envs,
        action_dim=action_dim,
        sigma_mode=sigma_mode,
    )
    teacher = _chunk_policy(
        2,
        num_envs=num_envs,
        action_dim=action_dim,
        sigma_mode=sigma_mode,
    )
    rollout = DAggerRolloutPolicy(policy=student, teacher_policy=teacher)
    observed_values: list[float] = []

    def teacher_record(obs: dict[str, torch.Tensor]) -> RolloutRecord:
        value = float(obs["obs"][0, 0])
        observed_values.append(value)
        return _teacher_record(
            value,
            num_envs=num_envs,
            action_chunk_size=2,
            action_dim=action_dim,
            full_covariance=sigma_mode == "predicted_full",
        )

    rollout._teacher_record = teacher_record
    extras = rollout.extra_records({"obs": torch.ones(num_envs, 5)}, {})
    record = RolloutRecord(
        action=torch.zeros(num_envs, 4, action_dim),
        log_prob=torch.zeros(num_envs),
        value=torch.zeros(num_envs),
        extras=extras,
    )
    rollout.after_chunk_step(
        2,
        {"obs": torch.full((num_envs, 5), 3.0)},
        None,
        {},
        torch.zeros(num_envs, dtype=torch.bool),
        torch.ones(num_envs, dtype=torch.bool),
        record,
    )

    assert observed_values == [1.0, 3.0]
    assert torch.equal(extras["teacher_loc"][:, :2], torch.ones(num_envs, 2, action_dim))
    assert torch.equal(
        extras["teacher_loc"][:, 2:],
        torch.full((num_envs, 2, action_dim), 3.0),
    )
    if sigma_mode == "predicted_full":
        covariance = extras["teacher_scale_tril"]
        split = 2 * action_dim
        assert torch.count_nonzero(covariance[:, :split, split:]) == 0
        assert torch.count_nonzero(covariance[:, split:, :split]) == 0


def test_dagger_rejects_non_divisible_teacher_chunk() -> None:
    with pytest.raises(ValueError, match="divisible"):
        DAggerRolloutPolicy(
            policy=_chunk_policy(3),
            teacher_policy=_chunk_policy(2),
        )


@pytest.mark.parametrize("mode", ["teacher_mean", "mixed_mean"])
def test_shorter_teacher_mean_actions_follow_reached_observations(monkeypatch, mode: str) -> None:
    algo, buffer = _ppo(4, rollout_horizon=4)
    teacher = _chunk_policy(2)
    rollout = DAggerRolloutPolicy(algo.policy, teacher, rollout_action_mode=mode)

    def teacher_record(obs):
        return _teacher_record(
            float(obs["obs"][0, 0]) + 1,
            num_envs=2,
            action_chunk_size=2,
            action_dim=3,
            full_covariance=False,
        )

    monkeypatch.setattr(rollout, "_teacher_record", teacher_record)
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: torch.tensor([0.25, 0.75]))
    env = _ChunkEnv(num_envs=2)
    collector = LocalCollector(
        env, policy=rollout, buffer=buffer, rollout_horizon=4, num_envs=2, discount=algo.gamma
    )
    next(iter(collector))
    actions = torch.stack(env.actions)
    torch.testing.assert_close(actions[:2, 0], torch.ones(2, 3))
    torch.testing.assert_close(actions[2:, 0], torch.full((2, 3), 3.0))
    if mode == "teacher_mean":
        torch.testing.assert_close(actions[:, 1], actions[:, 0])
    else:
        with buffer.acquire() as batch:
            torch.testing.assert_close(actions[:, 1], batch.data["loc"][0, 1])


@pytest.mark.parametrize("sigma_mode", ["free", "predicted_full"])
def test_chunked_dagger_update_runs_with_divisor_teacher(sigma_mode: str) -> None:
    num_envs, action_dim = 2, 3
    student = _chunk_policy(
        4,
        num_envs=num_envs,
        action_dim=action_dim,
        sigma_mode=sigma_mode,
    )
    teacher = _chunk_policy(
        2,
        num_envs=num_envs,
        action_dim=action_dim,
        sigma_mode=sigma_mode,
    )
    teacher.eval()
    buffer = SlotBuffer(1, slots_per_round=num_envs)
    algo = DAgger(
        student,
        buffer,
        {
            "num_envs": num_envs,
            "device": "cpu",
            "minibatch_size": num_envs,
            "num_epochs": 1,
            "actor_coef": 0.0,
            "bc_loss_type": "kl" if sigma_mode == "predicted_full" else "smooth_l1",
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        },
        teacher_policy=teacher,
    )
    collector = LocalCollector(
        _ChunkEnv(num_envs=num_envs),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=4,
        num_envs=num_envs,
        discount=algo.gamma,
    )

    next(iter(collector))
    with buffer.acquire() as batch:
        data = batch.data

        assert data["teacher_loc"].shape == (1, num_envs, 4, action_dim)
        if sigma_mode == "predicted_full":
            assert data["teacher_scale_tril"].shape == (
                1,
                num_envs,
                4 * action_dim,
                4 * action_dim,
            )
        logs = algo.train_on(batch)
        assert math.isfinite(logs["bc_loss"])


@pytest.mark.parametrize("sigma_mode", ["free", "predicted_full"])
def test_gaussian_prefix_statistics_and_kl_match_explicit_marginals(
    sigma_mode: str,
) -> None:
    torch.manual_seed(2)
    batch_size, chunk_size, action_dim = 2, 3, 2
    head = _chunk_policy(
        chunk_size,
        num_envs=batch_size,
        action_dim=action_dim,
        sigma_mode=sigma_mode,
    ).action_head
    loc = torch.randn(batch_size, chunk_size, action_dim)
    current_loc = loc + 0.2
    action = torch.randn_like(loc)
    valid = torch.tensor([[True, False, False], [True, True, True]])
    if sigma_mode == "predicted_full":
        flat_dim = chunk_size * action_dim
        reference_scale = torch.eye(flat_dim).repeat(batch_size, 1, 1)
        reference_scale[:, 2:, :2] = 0.15
        current_scale = reference_scale.clone()
        current_scale.diagonal(dim1=-2, dim2=-1).mul_(1.2)
        reference = {"loc": loc, "scale_tril": reference_scale}
        current = {"loc": current_loc, "scale_tril": current_scale}
    else:
        reference = {"loc": loc, "scale": torch.full_like(loc, 0.8)}
        current = {"loc": current_loc, "scale": torch.full_like(loc, 1.1)}

    statistics = head.action_statistics_from_params(reference, action, valid)
    kl = head.kl_from_params(reference, current, valid)

    for batch_index, prefix_length in enumerate((1, 3)):
        prefix_dim = prefix_length * action_dim
        if sigma_mode == "predicted_full":
            reference_dist = torch.distributions.MultivariateNormal(
                loc[batch_index].flatten()[:prefix_dim],
                scale_tril=reference["scale_tril"][
                    batch_index,
                    :prefix_dim,
                    :prefix_dim,
                ],
            )
            current_dist = torch.distributions.MultivariateNormal(
                current_loc[batch_index].flatten()[:prefix_dim],
                scale_tril=current["scale_tril"][
                    batch_index,
                    :prefix_dim,
                    :prefix_dim,
                ],
            )
            expected_log_prob = reference_dist.log_prob(action[batch_index].flatten()[:prefix_dim])
            expected_entropy = reference_dist.entropy()
            expected_kl = torch.distributions.kl_divergence(reference_dist, current_dist)
        else:
            selection = (batch_index, slice(0, prefix_length))
            reference_dist = torch.distributions.Normal(
                reference["loc"][selection],
                reference["scale"][selection],
            )
            current_dist = torch.distributions.Normal(
                current["loc"][selection],
                current["scale"][selection],
            )
            expected_log_prob = reference_dist.log_prob(action[selection]).sum()
            expected_entropy = reference_dist.entropy().sum()
            expected_kl = torch.distributions.kl_divergence(
                reference_dist,
                current_dist,
            ).sum()
        assert torch.allclose(statistics["log_prob"][batch_index], expected_log_prob)
        assert torch.allclose(statistics["entropy"][batch_index], expected_entropy)
        assert torch.allclose(kl[batch_index], expected_kl)


def test_chunked_kl_bc_loss_normalizes_per_valid_control_step() -> None:
    head = _chunk_policy(3, num_envs=2, action_dim=1).action_head
    assert head is not None
    with torch.no_grad():
        head.mean_layer.weight.zero_()
        head.mean_layer.bias.zero_()
        head.log_std.zero_()

    loss_fn = BCLoss(
        name="bc",
        weight=1.0,
        student_action_head=head,
        loss_type="kl",
    )
    emb = torch.zeros(2, head.mean_layer.in_features)
    teacher_loc = torch.ones(2, 3, 1)
    teacher_scale = torch.ones_like(teacher_loc)
    action_valid_mask = torch.tensor(
        [[True, False, False], [True, True, True]],
    )

    loss, _ = loss_fn.compute(
        emb,
        teacher_loc=teacher_loc,
        teacher_scale=teacher_scale,
        action_valid_mask=action_valid_mask,
    )

    torch.testing.assert_close(loss, torch.tensor(0.5))


def test_gaussian_scoring_rejects_missing_chunk_axis() -> None:
    head = _chunk_policy(3, num_envs=2).action_head
    emb = torch.zeros(2, head.mean_layer.in_features)
    with pytest.raises(ValueError, match="must match policy shape"):
        head._forward_impl(emb, torch.zeros(2, head.action_dim))


def test_ppo_gae_uses_decision_discounts_over_two_chunks(monkeypatch) -> None:
    from dex_rl.utils import returns as returns_module

    algo, buffer = _ppo(2, rollout_horizon=4)
    collector = LocalCollector(
        _ChunkEnv(num_envs=2),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=4,
        num_envs=2,
        discount=algo.gamma,
    )
    next(iter(collector))
    captured = {}
    original = returns_module.compute_gae

    def capture_gae(**kwargs):
        result = original(**kwargs)
        captured.update(kwargs)
        captured["advantages"] = result[0].clone()
        return result

    monkeypatch.setattr(returns_module, "compute_gae", capture_gae)
    with buffer.acquire() as batch:
        algo.train_on(batch)

    gamma_decision = algo.gamma**2
    lam_decision = algo.lam**2
    torch.testing.assert_close(torch.tensor(captured["gamma"]), torch.tensor(gamma_decision))
    torch.testing.assert_close(torch.tensor(captured["lam"]), torch.tensor(lam_decision))
    values, rewards = captured["values"], captured["rewards"]
    last = rewards[1] + gamma_decision * captured["terminal_value"] - values[1]
    first = rewards[0] + gamma_decision * values[1] - values[0]
    first += gamma_decision * lam_decision * last
    torch.testing.assert_close(captured["advantages"], torch.stack([first, last]))


def test_ppo_prefix_statistics_and_kl_use_only_executed_actions() -> None:
    algo, _ = _ppo(3, rollout_horizon=3)
    loc = torch.zeros(2, 3, 1)
    scale = torch.ones_like(loc)
    action = torch.ones_like(loc)
    valid = torch.tensor([[True, False, False], [True, True, True]])
    output = {"loc": loc, "scale": scale, "log_prob": torch.zeros(2), "entropy": torch.zeros(2)}
    algo._mask_action_statistics(output, {"action_valid_mask": valid}, action)
    normal = torch.distributions.Normal(torch.tensor(0.0), torch.tensor(1.0))
    per_step_log_prob = normal.log_prob(torch.tensor(1.0))
    per_step_entropy = normal.entropy()
    torch.testing.assert_close(output["log_prob"], per_step_log_prob * torch.tensor([1, 3]))
    torch.testing.assert_close(output["entropy"], per_step_entropy * torch.tensor([1, 3]))

    current = {"loc": torch.ones_like(loc, requires_grad=True), "scale": scale}
    kl = algo._compute_kl({**output, "action_valid_mask": valid}, output["log_prob"], current)
    assert isinstance(kl, torch.Tensor)
    assert kl.ndim == 0 and kl.device == loc.device and not kl.requires_grad
    assert kl == pytest.approx(1.0)
