import pytest
import torch

from dex_rl.algos.ppo import PPO, CriticConfig
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors import LocalCollector
from dex_rl.core.planner import MinibatchPlanner
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.models.critics.critic import Critic
from tests.fixtures import make_critic, make_policy
from tests.helpers import end_rollout, rollout_step, run_critic_update


class TailPlanner(MinibatchPlanner):
    covers_all_once = True

    def plan(self, total, chunk, num_epochs, *, device, can_slice, meta):
        order = torch.arange(total, device=device)
        for epoch in range(num_epochs):
            for index in range(max(1, total // chunk)):
                stop = total if index == max(1, total // chunk) - 1 else (index + 1) * chunk
                yield epoch, order[index * chunk : stop]


class TrackingPPO(PPO):
    def prepare_training_batch(self, batch, rewards):
        self.seen_training_rewards = rewards.clone()
        self.seen_training_returns = self.learner_record().returns.clone()
        return batch


def test_post_return_batch_hook_is_used_before_optimization() -> None:
    policy = make_policy(3, 2, hidden_dims=[8])
    algo = TrackingPPO(
        policy,
        SlotBuffer(horizon=2, slots_per_round=4, device="cpu"),
        {
            "num_envs": 4,
            "device": "cpu",
            "obs_keys_shapes": {"obs": (3,)},
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
            "num_epochs": 1,
            "minibatch_size": 8,
        },
    )
    algo.seen_training_rewards = None
    for _ in range(2):
        rollout_step(
            algo, {"obs": torch.randn(4, 3)}, torch.ones(4), torch.zeros(4, dtype=torch.bool)
        )
    end_rollout(algo, {"obs": torch.randn(4, 3)})
    algo.update()
    assert algo.seen_training_rewards is not None
    assert algo.seen_training_rewards.shape == algo.seen_training_returns.shape == (2, 4)


def test_critic_uses_declared_planner_and_first_epoch_statistics(monkeypatch) -> None:
    critic = Critic(
        make_critic(3),
        {
            "obs_specs": {"critic_obs": {"shape": [3]}},
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
            "num_epochs": 2,
            "minibatch_size": 4,
            "normalize_input": True,
            "planner": {"type": "tests.test_update_adaptation.TailPlanner"},
        },
        device="cpu",
    )
    sizes = []

    prepare = critic.prepare

    def record_prepared_batch(batch, value_normalizer):
        sizes.append(len(batch["return"]))
        return prepare(batch, value_normalizer)

    monkeypatch.setattr(critic, "prepare", record_prepared_batch)
    run_critic_update(critic,
        flat_view={
            "critic_obs": torch.randn(9, 3),
            "return": torch.zeros(9),
            "value": torch.zeros(9),
        }
    )
    assert sizes == [4, 5, 4, 5]
    assert critic.obs_normalizer.count.item() == 10


@pytest.mark.parametrize("seq_length", [1, 2])
def test_critic_version_planner_receives_window_metadata(
    seq_length: int,
) -> None:
    critic = Critic(
        make_critic(3),
        {
            "obs_specs": {"critic_obs": {"shape": [3]}},
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
            "num_epochs": 2,
            "minibatch_size": 4,
            "planner": {"type": "VersionStratifiedBatchSampler"},
        },
        device="cpu",
    )
    shape = (4, seq_length) if seq_length > 1 else (4,)
    versions = torch.tensor([0, 0, 1, 1]).reshape(4, *([1] if seq_length > 1 else []))
    view = {
        "critic_obs": torch.zeros(*shape, 3),
        "return": torch.zeros(shape),
        "value": torch.zeros(shape),
        "_version": versions.expand(shape),
    }
    plan = list(critic.minibatch_plan(view, seq_length))
    batches = [critic.gather_minibatch(view, None, idx) for _, idx in plan]
    assert {epoch for epoch, _ in plan} == {0, 1}
    assert sum(batch["value"].numel() for batch in batches) == 2 * view["value"].numel()
    if seq_length > 1:
        view["_version"] = torch.tensor([[0, 1]]).expand(4, 2)
        with pytest.raises(ValueError, match="metadata.*varies"):
            list(critic.minibatch_plan(view, seq_length))


def test_critic_precision_can_override_actor_precision() -> None:
    assert CriticConfig.from_dict({"amp": False}).amp is False
    assert CriticConfig.from_dict({}).amp is None


def test_critic_rejects_non_boolean_precision_override() -> None:
    with pytest.raises(ValueError, match="critic.amp"):
        Critic(
            make_critic(3),
            {
                "obs_specs": {"critic_obs": {"shape": [3]}},
                "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
                "amp": "false",
            },
            device="cpu",
        )


class MetricEnv:
    observation_space = None
    action_space = None

    def reset(self):
        return {"obs": torch.zeros(2, 3)}, {}

    def step(self, action):
        return (
            {"obs": torch.zeros(2, 3)},
            torch.tensor([1.0, 9.0]),
            torch.ones(2, dtype=torch.bool),
            torch.zeros(2, dtype=torch.bool),
            {
                "progress": torch.tensor([2.0, 100.0]),
                "episode_cumulative": {"goals": torch.tensor([2.0, 100.0])},
            },
        )


def test_collector_metric_mask_does_not_filter_training_samples() -> None:
    policy = make_policy(3, 2, hidden_dims=[8])
    algo = PPO(
        policy,
        SlotBuffer(horizon=2, slots_per_round=2, device="cpu"),
        {
            "num_envs": 2,
            "device": "cpu",
            "obs_keys_shapes": {"obs": (3,)},
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
            "num_epochs": 1,
            "minibatch_size": 4,
        },
    )
    collector = LocalCollector(
        MetricEnv(),
        policy=RolloutPolicy(policy),
        buffer=algo.buffer,
        rollout_horizon=2,
        num_envs=2,
        metric_env_mask=torch.tensor([True, False]),
    )
    next(iter(collector))
    assert collector.mean_episode_reward == 1.0
    assert collector.mean_episode_extras["progress"] == 2.0
    assert collector.mean_episode_extras["episode_cumulative/goals"] == 2.0
    with algo.buffer.acquire() as batch:
        assert torch.equal(batch.data["reward"], torch.tensor([[1.0, 9.0], [1.0, 9.0]]))


class ChangingMetricEnv(MetricEnv):
    def __init__(self) -> None:
        self.step_count = 0

    def step(
        self, action: torch.Tensor
    ) -> tuple[
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor | dict[str, torch.Tensor]],
    ]:
        self.step_count += 1
        obs, _, terminated, truncated, _ = super().step(action)
        values = torch.tensor([float(self.step_count), 100.0 + self.step_count])
        return (
            obs,
            values,
            terminated,
            truncated,
            {"progress": values, "episode_cumulative": {"goals": 2 * values}},
        )


@pytest.mark.parametrize(
    "window,reset_phase,expected_reward,expected_goals",
    [(None, False, 3.5, 7.0), (None, True, 3.5, 7.0)],
)
def test_collector_bounded_episode_statistics_preserve_step_metrics_and_samples(
    window: int | None, reset_phase: bool, expected_reward: float, expected_goals: float
) -> None:
    policy = make_policy(3, 2, hidden_dims=[8])
    algo = PPO(
        policy,
        SlotBuffer(horizon=2, slots_per_round=2, device="cpu"),
        {
            "num_envs": 2,
            "device": "cpu",
            "obs_keys_shapes": {"obs": (3,)},
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
            "num_epochs": 1,
            "minibatch_size": 4,
        },
    )
    collector = LocalCollector(
        ChangingMetricEnv(),
        policy=RolloutPolicy(policy),
        buffer=algo.buffer,
        rollout_horizon=2,
        num_envs=2,
        metric_env_mask=torch.tensor([True, False]),
    )
    stream = iter(collector)
    next(stream)
    assert collector.mean_episode_extras["episode_cumulative/goals"] == 3.0
    with algo.buffer.acquire():
        pass
    if reset_phase:
        collector.reset()
    next(stream)
    assert collector.mean_episode_reward == pytest.approx(expected_reward)
    assert collector.mean_episode_length == 1.0
    assert collector.mean_episode_extras["episode_cumulative/goals"] == expected_goals
    assert collector.mean_episode_extras["progress"] == 3.5
    assert collector.episode_count == 4
    with algo.buffer.acquire() as batch:
        torch.testing.assert_close(batch.data["reward"], torch.tensor([[3.0, 103.0], [4.0, 104.0]]))




class QuietMetricEnv(MetricEnv):
    def __init__(self, unselected_finishes: bool) -> None:
        self.step_count = 0
        self.unselected_finishes = unselected_finishes

    def step(
        self, action: torch.Tensor
    ) -> tuple[
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor | dict[str, torch.Tensor]],
    ]:
        self.step_count += 1
        obs, reward, _, truncated, info = super().step(action)
        done = torch.tensor([self.step_count in (4, 10), self.unselected_finishes])
        if self.step_count == 4:
            info["transient"] = torch.tensor(7.0)
        return obs, reward, done, truncated, info


@pytest.mark.parametrize("unselected_finishes", [False, True])
@pytest.mark.parametrize("window", [None])
def test_cumulative_window_survives_quiet_rollouts(
    unselected_finishes: bool, window: int | None
) -> None:
    from dex_rl.config import EarlyStopConfig, EarlyStopGateConfig
    from dex_rl.utils.early_stop import EarlyStopMonitor

    policy = make_policy(3, 2, hidden_dims=[8])
    algo = PPO(
        policy,
        SlotBuffer(horizon=2, slots_per_round=2, device="cpu"),
        {
            "num_envs": 2,
            "device": "cpu",
            "obs_keys_shapes": {"obs": (3,)},
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        },
    )
    collector = LocalCollector(
        QuietMetricEnv(unselected_finishes),
        policy=algo.rollout_policy,
        buffer=algo.buffer,
        rollout_horizon=2,
        num_envs=2,
        metric_env_mask=torch.tensor([True, False]),
    )
    key = "episode_cumulative/goals"
    monitor = EarlyStopMonitor(
        EarlyStopConfig(
            metric="success",
            patience_evals=2,
            min_gain=0.01,
            gate=EarlyStopGateConfig(metric=key, min=100.0),
        ),
        reduce_scalar=lambda value: value,
    )
    stream = iter(collector)
    for update in range(1, 6):
        next(stream)
        metrics = collector.mean_episode_extras
        if update == 1:
            assert key not in metrics
        elif update == 2:
            assert metrics[key] == 8.0
            assert metrics["transient"] == 7.0
        elif update < 5:
            assert "transient" not in metrics
            if window is None:
                assert key not in metrics
            else:
                assert metrics[key] == 8.0
                assert monitor.observe(update, {"Eval/success": 0.0, **metrics}) is None
        else:
            assert metrics[key] == (12.0 if window is None else 10.0)
        with algo.buffer.acquire():
            pass
    assert collector.episode_count == 2
    algo.close()


class IntermittentCumulativeEnv:
    """Emits ``episode_cumulative/goals`` only on non-terminal steps."""

    observation_space = None
    action_space = None

    def __init__(self) -> None:
        self.t = 0

    def reset(self):
        self.t = 0
        return {"obs": torch.zeros(2, 3)}, {}

    def step(self, action):
        self.t += 1
        done = self.t % 2 == 0
        info = {} if done else {"episode_cumulative": {"goals": torch.tensor([1.0, 1.0])}}
        return (
            {"obs": torch.zeros(2, 3)},
            torch.zeros(2),
            torch.full((2,), done, dtype=torch.bool),
            torch.zeros(2, dtype=torch.bool),
            info,
        )


def test_cumulative_metrics_finalize_on_terminal_steps_that_omit_the_key() -> None:
    policy = make_policy(3, 2, hidden_dims=[8])
    algo = PPO(
        policy,
        SlotBuffer(horizon=4, slots_per_round=2, device="cpu"),
        {
            "num_envs": 2,
            "device": "cpu",
            "obs_keys_shapes": {"obs": (3,)},
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
            "num_epochs": 1,
            "minibatch_size": 8,
        },
    )
    collector = LocalCollector(
        IntermittentCumulativeEnv(),
        policy=RolloutPolicy(policy),
        buffer=algo.buffer,
        rollout_horizon=4,
        num_envs=2,
    )
    next(iter(collector))
    # Two episodes per env in the horizon; each accumulates exactly one goal
    # before a terminal step that carries no episode_cumulative entry.
    assert collector.mean_episode_extras["episode_cumulative/goals"] == 1.0
    assert not collector._ep_cumulative["goals"].any()
