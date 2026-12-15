"""Terminal-only episode info exported by :class:`LocalCollector`."""

from unittest.mock import Mock

import pytest
import torch

from dex_rl.collectors.local import LocalCollector
from dex_rl.utils.training_control import ControlResult, RolloutInfo, TrainingController
from tests.fixtures import make_ppo
from tests.training_fixtures import (
    _FakeCheckpointManager,
    _FakeDistributedContext,
    _FakeLogger,
    _run_config,
)


class _EpisodeInfoEnv:
    def __init__(self, num_envs: int, obs_dim: int) -> None:
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.steps = 0

    def reset(self):
        self.steps = 0
        return {"obs": torch.zeros(self.num_envs, self.obs_dim)}, {}

    def step(self, action):
        self.steps += 1
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        truncated = torch.zeros_like(terminated)
        if self.steps == 1:
            terminated[0] = True
        elif self.steps == 2:
            truncated[1] = True

        base = float(3 * (self.steps - 1))
        info = {
            "true_objective": torch.tensor([base + 1, base + 2, base + 3]),
            # A trailing singleton still represents one scalar per env.
            "success": torch.tensor([[base + 10], [base + 20], [base + 30]]),
            # Feature tensors and process-wide scalars have no unambiguous
            # completed-episode value and must not enter this API.
            "object_pose": torch.ones(self.num_envs, 7),
            "global_scalar": torch.tensor(99.0),
            "python_scalar": 42.0,
        }
        return (
            {"obs": torch.full((self.num_envs, self.obs_dim), float(self.steps))},
            torch.zeros(self.num_envs),
            terminated,
            truncated,
            info,
        )

    def close(self):
        pass


@pytest.mark.parametrize("collect_extras", [False, True])
def test_completed_episode_extras_are_terminal_only_and_rollout_local(
    collect_extras: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    num_envs, horizon, obs_dim = 3, 3, 4
    algo, _, buffer = make_ppo(
        obs_dim,
        action_dim=2,
        num_envs=num_envs,
        horizon=horizon,
    )
    collector = LocalCollector(
        _EpisodeInfoEnv(num_envs, obs_dim),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=horizon,
        num_envs=num_envs,
        collect_completed_episode_extras=collect_extras,
    )
    rollouts = iter(collector)
    if not collect_extras:
        monkeypatch.setattr(
            collector,
            "_accumulate_completed_episode_extras",
            Mock(
                side_effect=AssertionError(
                    "terminal info must not be transferred without a consumer"
                )
            ),
        )

    next(rollouts)
    # env 0 ended at step 1 (value 1); env 1 ended at step 2 (value 5).
    expected = {
        "true_objective": [1.0, 5.0],
        "success": [10.0, 23.0],
    }
    assert collector.completed_episode_extras == (expected if collect_extras else {})
    assert collector.completed_episode_count == 2

    # Consume/reset the on-policy buffer. The next horizon has no episode
    # boundaries and therefore must not retain values from the first one.
    algo.update()
    next(rollouts)
    assert collector.completed_episode_extras == {}
    assert collector.completed_episode_count == 0


@pytest.mark.parametrize(
    "selected,expected",
    [
        ([False, True, False], {"true_objective": [5.0], "success": [23.0]}),
        ([False, False, False], {}),
    ],
)
def test_completed_extras_and_counts_use_the_same_metric_environment_mask(
    selected: list[bool],
    expected: dict[str, list[float]],
) -> None:
    algo, _, buffer = make_ppo(4, action_dim=2, num_envs=3, horizon=3)
    collector = LocalCollector(
        _EpisodeInfoEnv(3, 4),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=3,
        num_envs=3,
        metric_env_mask=torch.tensor(selected),
        collect_completed_episode_extras=True,
    )
    next(iter(collector))
    assert collector.completed_episode_extras == expected
    assert collector.completed_episode_count == collector.episode_count == sum(selected)


def test_training_controller_enables_terminal_extras_before_the_first_rollout() -> None:
    from dex_rl.config import EvaluationConfig
    from dex_rl.utils.training import default_train_loop

    algo, _, buffer = make_ppo(4, action_dim=2, num_envs=3, horizon=3)
    collector = LocalCollector(
        _EpisodeInfoEnv(3, 4),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=3,
        num_envs=3,
    )
    assert not collector.collect_completed_episode_extras
    received: list[RolloutInfo] = []

    class RecordingController(TrainingController):
        def after_rollout(self, rollout: RolloutInfo) -> ControlResult:
            received.append(rollout)
            return ControlResult()

    observer = RecordingController()
    exp = _run_config(num_updates=2)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    default_train_loop(
        collector=collector,
        algo=algo,
        dist_ctx=_FakeDistributedContext(),
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=_FakeCheckpointManager(),
        training_controller=observer,
    )
    assert collector.collect_completed_episode_extras
    assert len(received) == 1
    assert received[0].completed_episode_extras == {
        "true_objective": (1.0, 5.0),
        "success": (10.0, 23.0),
    }
