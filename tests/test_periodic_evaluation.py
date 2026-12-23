from types import SimpleNamespace

import pytest
import torch

from dex_rl.collectors.local import LocalCollector
from dex_rl.config import (
    EvaluationConfig,
    EvaluationObservationVideoConfig,
    EvaluationVideoConfig,
    EvaluationViewportVideoConfig,
    ResolvedEvaluationSchedule,
    TrainingRunConfig,
)
from dex_rl.utils.dex_rl_cfg import apply_dex_rl_overrides
from dex_rl.utils.evaluation import EvaluationProgress, EvaluationRunner
from dex_rl.utils.play import run_evaluation
from dex_rl.utils.policy_runtime import PolicyRuntime
from dex_rl.utils.training import default_train_loop, run_periodic_evaluation
from tests.training_fixtures import (
    _FailingEvaluationRunner,
    _FakeAlgorithm,
    _FakeCheckpointManager,
    _FakeCrossRankInfoDistributedContext,
    _FakeDistributedContext,
    _FakeEvaluationObserver,
    _FakeEvaluationRunner,
    _FakeLogger,
    _FakeNonRank0DistributedContext,
    _FakeTrainingCollector,
    _run_config,
)


class _EvalPolicy(torch.nn.Module):
    is_recurrent = True

    def __init__(self, num_envs: int) -> None:
        super().__init__()
        self.dropout = torch.nn.Dropout()
        self.dropout.eval()
        self.state = torch.zeros(num_envs, 1)
        self.predict_modes: list[bool] = []
        self.reset_masks: list[torch.Tensor] = []
        self.action_head = SimpleNamespace(action_chunk_size=1)

    def predict(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.predict_modes.append(self.training)
        self.state.add_(1.0)
        return {"loc": torch.zeros(obs["obs"].shape[0], 1)}

    def reset(self, dones: torch.Tensor) -> None:
        self.reset_masks.append(dones.clone())
        self.state[dones] = 0.0

    def get_state(self) -> torch.Tensor:
        return self.state

    def set_state(self, state: torch.Tensor) -> None:
        self.state = state


class _CounterEnv:
    def __init__(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.steps = 0
        self.reset_calls = 0

    def reset(self) -> tuple[dict[str, torch.Tensor], dict]:
        self.steps = 0
        self.reset_calls += 1
        return {"obs": torch.zeros(self.num_envs, 1)}, {}

    def step(self, action: torch.Tensor):
        self.steps += 1
        obs = {"obs": torch.full((self.num_envs, 1), float(self.steps))}
        reward = torch.ones(self.num_envs)
        done = torch.full((self.num_envs,), self.steps % 2 == 0, dtype=torch.bool)
        info = {
            "in_success_region": torch.tensor([0.25, 0.75]),
            "scalar_metric": 2.0,
            "nested": {"ignored": torch.ones(self.num_envs)},
        }
        return obs, reward, done, torch.zeros_like(done), info


class _ResetPolicy:
    aux_target_shapes = {}
    critic = None
    critic_obs_keys = None
    is_recurrent = False
    action_chunk_size = 1

    def __init__(self) -> None:
        self.reset_masks: list[torch.Tensor] = []

    def reset(self, dones: torch.Tensor) -> None:
        self.reset_masks.append(dones.clone())


class _DeclaredBuffer:
    declared_keys: set[str] = set()


class _ResetNormalizer:
    def __init__(self) -> None:
        self.reset_calls = 0

    def reset_accumulator(self) -> None:
        self.reset_calls += 1


@pytest.mark.parametrize("full_reset_at", [None, 2])
def test_evaluation_requests_fresh_images_for_each_inference(full_reset_at: int | None) -> None:
    inference_steps: list[int] = []
    requests: list[bool] = []

    class ChunkPolicy(_EvalPolicy):
        def __init__(self) -> None:
            super().__init__(num_envs=2)
            self.action_head.action_chunk_size = 4

        def predict(self, obs):
            inference_steps.append(int(obs["obs"][0, 0]))
            result = super().predict(obs)
            result["loc"] = result["loc"].unsqueeze(1).expand(2, 4, 1).clone()
            return result

    class HeldImageEnv(_CounterEnv):
        required = True

        def __init__(self) -> None:
            super().__init__(num_envs=2)
            self.image = torch.zeros(2, 1)

        def request_policy_observation(self, required: bool) -> None:
            self.required = required
            requests.append(required)

        def step(self, action):
            obs, reward, done, truncated, info = super().step(action)
            done.fill_(self.steps == full_reset_at)
            if self.required:
                self.image.copy_(obs["obs"])
            return {"obs": self.image.clone()}, reward, done, truncated, info

    runtime = PolicyRuntime(
        ChunkPolicy(),
        device="cpu",
        num_envs=2,
        clip_observations=None,
        clip_actions=None,
    )
    EvaluationRunner(runtime, HeldImageEnv(), num_envs=2, device="cpu").run(max_env_steps=16)
    assert requests == [False, False, False, True] * 2
    assert inference_steps == [0, 4]


@pytest.mark.parametrize("num_envs", [1, 2])
@pytest.mark.parametrize("chunk_size", [1, 4])
def test_evaluation_synchronized_autoreset_keeps_requested_observation_cadence(
    num_envs: int, chunk_size: int
) -> None:
    class HeldObservationEnv:
        def __init__(self) -> None:
            self.steps = 0
            self.required = True
            self.image = torch.zeros(num_envs, 1)

        def reset(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
            self.steps = 0
            self.image.zero_()
            return {"obs": self.image}, {}

        def request_policy_observation(self, required: bool) -> None:
            self.required = required

        def step(
            self, action: torch.Tensor
        ) -> tuple[
            dict[str, torch.Tensor],
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            dict[str, torch.Tensor],
        ]:
            self.steps += 1
            done = torch.full((num_envs,), self.steps == 2, dtype=torch.bool)
            # In-step resets in graph/program envs retain the requested cadence,
            # including a synchronized reset of every environment.
            if self.required:
                self.image.fill_(self.steps)
            return {"obs": self.image}, torch.ones(num_envs), done, torch.zeros_like(done), {}

    env = HeldObservationEnv()
    inferred_steps: list[int] = []
    recurrent_states: dict[int, torch.Tensor] = {}

    class CheckedPolicy(_EvalPolicy):
        def __init__(self) -> None:
            super().__init__(num_envs=num_envs)
            self.action_head.action_chunk_size = chunk_size

        def predict(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            torch.testing.assert_close(obs["obs"], torch.full((num_envs, 1), float(env.steps)))
            inferred_steps.append(env.steps)
            recurrent_states[env.steps] = self.state.clone()
            out = super().predict(obs)
            if chunk_size > 1:
                out["loc"] = out["loc"].unsqueeze(1).expand(num_envs, chunk_size, 1).clone()
            return out

    runtime = PolicyRuntime(
        CheckedPolicy(),
        device="cpu",
        num_envs=num_envs,
        clip_observations=None,
        clip_actions=None,
    )
    result = EvaluationRunner(runtime, env, num_envs=num_envs, device="cpu").run(
        max_env_steps=8 * num_envs
    )
    assert inferred_steps == list(range(0, 8, chunk_size))
    first_after_reset = 2 if chunk_size == 1 else 4
    assert torch.count_nonzero(recurrent_states[first_after_reset]) == 0
    assert result.episode_lengths == [2.0] * num_envs


def test_evaluation_refuses_an_env_that_does_not_state_what_the_policy_holds() -> None:
    # A policy played against an env whose indices count something else acts on the wrong
    # rows without a word, as at collection, where the rollout policy refuses it.
    class StatedPolicy(_EvalPolicy):
        def env_stated_values(self) -> dict[str, tuple[int, str]]:
            return {"vocabulary": (7, "policy block 'tokens' holds")}

    class StatingEnv(_CounterEnv):
        def __init__(self, stated: int) -> None:
            super().__init__(num_envs=2)
            self.stated = stated

        def reset(self) -> tuple[dict[str, torch.Tensor], dict]:
            obs, _ = super().reset()
            return obs, {"aux_info": {"vocabulary": torch.full((2, 1), self.stated)}}

    runtime = PolicyRuntime(
        StatedPolicy(num_envs=2),
        device="cpu",
        num_envs=2,
        clip_observations=None,
        clip_actions=None,
    )

    result = EvaluationRunner(runtime, StatingEnv(7), num_envs=2, device="cpu").run(max_env_steps=4)
    assert result.env_steps == 4
    with pytest.raises(
        ValueError, match="the env's vocabulary is 8, not the 7 that policy block 'tokens' holds"
    ):
        EvaluationRunner(runtime, StatingEnv(8), num_envs=2, device="cpu").run(max_env_steps=4)
    with pytest.raises(ValueError, match="the env's info carries no vocabulary"):
        EvaluationRunner(runtime, _CounterEnv(2), num_envs=2, device="cpu").run(max_env_steps=4)


def test_evaluation_runner_uses_runtime_and_restores_nested_module_modes() -> None:
    policy = _EvalPolicy(num_envs=2)
    runtime = PolicyRuntime(
        policy,
        device="cpu",
        num_envs=2,
        clip_observations=None,
        clip_actions=None,
    )
    env = _CounterEnv(num_envs=2)

    result = EvaluationRunner(runtime, env, num_envs=2, device="cpu").run(max_env_steps=8)

    assert result.env_steps == 8
    assert result.episode_returns == [2.0] * 4
    assert result.episode_lengths == [2.0] * 4
    assert result.info_means == {
        "in_success_region": pytest.approx(0.5),
        "scalar_metric": pytest.approx(2.0),
    }
    assert policy.predict_modes == [False] * 4
    assert policy.training
    assert not policy.dropout.training
    assert env.reset_calls == 1
    assert torch.count_nonzero(policy.state) == 0




def test_evaluation_runner_requires_a_stopping_condition() -> None:
    policy = _EvalPolicy(num_envs=2)
    runtime = PolicyRuntime(
        policy,
        device="cpu",
        num_envs=2,
        clip_observations=None,
        clip_actions=None,
    )
    runner = EvaluationRunner(runtime, _CounterEnv(2), num_envs=2, device="cpu")

    with pytest.raises(ValueError, match="requires num_episodes or max_env_steps"):
        runner.run()


@pytest.mark.parametrize(
    "num_episodes,max_steps,close_after,expected_steps,expected_returns",
    [
        (0, 0, 3, 6, [2.0, 2.0]),
        (0, 100, 3, 6, [2.0, 2.0]),
        (100, 0, 3, 6, [2.0, 2.0]),
        (2, 100, 100, 4, [2.0, 2.0]),
        (2, 0, 100, 4, [2.0, 2.0]),
        (0, 6, 100, 6, [2.0, 2.0]),
        (0, 0, 0, 0, []),
    ],
)
def test_standalone_play_stops_when_viewer_closes_or_limit_is_reached(
    capsys,
    num_episodes: int,
    max_steps: int,
    close_after: int,
    expected_steps: int,
    expected_returns: list[float],
) -> None:
    policy = _EvalPolicy(num_envs=2)
    runtime = PolicyRuntime(
        policy,
        device="cpu",
        num_envs=2,
        clip_observations=None,
        clip_actions=None,
    )
    env = _CounterEnv(num_envs=2)

    returns, _, env_steps = run_evaluation(
        runtime,
        env,
        num_envs=2,
        device="cpu",
        num_episodes=num_episodes,
        max_steps=max_steps,
        should_continue=lambda: env.steps < close_after,
    )

    stopped_before_limit = (num_episodes > 0 or max_steps > 0) and not (
        (num_episodes > 0 and len(returns) >= num_episodes)
        or (max_steps > 0 and env_steps >= max_steps)
    )
    assert ("stopped early" in capsys.readouterr().out.lower()) == stopped_before_limit
    assert env_steps == expected_steps
    assert env.steps == expected_steps // env.num_envs
    assert returns == expected_returns
    assert policy.training
    assert not policy.dropout.training
    assert torch.count_nonzero(policy.state) == 0


def test_evaluation_progress_retains_episode_return_snapshots() -> None:
    policy = _EvalPolicy(num_envs=2)
    runtime = PolicyRuntime(
        policy,
        device="cpu",
        num_envs=2,
        clip_observations=None,
        clip_actions=None,
    )
    progress: list[EvaluationProgress] = []

    EvaluationRunner(runtime, _CounterEnv(2), num_envs=2, device="cpu").run(
        max_env_steps=8,
        progress_callback=progress.append,
    )

    assert [snapshot.episode_returns.tolist() for snapshot in progress] == [
        [1.0, 1.0],
        [2.0, 2.0],
        [1.0, 1.0],
        [2.0, 2.0],
    ]


def test_standalone_play_adapter_uses_shared_evaluation_runner(capsys) -> None:
    policy = _EvalPolicy(num_envs=2)
    runtime = PolicyRuntime(
        policy,
        device="cpu",
        num_envs=2,
        clip_observations=None,
        clip_actions=None,
    )

    returns, tracked_sums, env_steps = run_evaluation(
        runtime,
        _CounterEnv(2),
        num_envs=2,
        device="cpu",
        max_steps=4,
        track_keys=["in_success_region"],
    )

    assert returns == [2.0, 2.0]
    assert tracked_sums == {"in_success_region": pytest.approx(1.0)}
    assert env_steps == 4
    # The adapter drives the shared runner's progress callback, which prints the
    # per-episode summary line (previously asserted via a debug print that has
    # since been removed).
    out = capsys.readouterr().out
    assert "rew:" in out and "done: 2" in out and "per_env(top5):" in out


def test_local_collector_reset_reinitializes_rollout_boundary_state() -> None:
    env = _CounterEnv(num_envs=2)
    policy = _ResetPolicy()
    normalizer = _ResetNormalizer()
    collector = LocalCollector(
        env=env,
        policy=policy,
        buffer=_DeclaredBuffer(),
        rollout_horizon=2,
        num_envs=2,
        reward_normalizer=normalizer,
    )

    collector.reset()

    assert env.reset_calls == 1
    assert len(policy.reset_masks) == 1
    assert torch.equal(policy.reset_masks[0], torch.ones(2, dtype=torch.bool))
    assert normalizer.reset_calls == 1


def test_evaluation_config_requires_positive_finite_episode_multiples() -> None:
    assert EvaluationConfig.from_dict(
        {"enabled": True, "frequency_episodes": 10, "duration_episodes": 3}
    ) == EvaluationConfig(enabled=True, frequency_episodes=10.0, duration_episodes=3.0)

    for field in ("frequency_episodes", "duration_episodes"):
        with pytest.raises(ValueError, match=field):
            EvaluationConfig.from_dict({"enabled": True, field: 0})
        with pytest.raises(TypeError, match=field):
            EvaluationConfig.from_dict({"enabled": True, field: True})

    with pytest.raises(TypeError, match="unexpected"):
        EvaluationConfig.from_dict({"unexpected": 1})


def test_evaluation_schedule_combines_early_and_periodic_thresholds_once() -> None:
    evaluation = EvaluationConfig(
        enabled=True,
        frequency_episodes=0.5,
        duration_episodes=0.1,
        early_episodes=[0.25, 0.05, 0.5, 0.25],
    )
    schedule = ResolvedEvaluationSchedule.from_config(
        evaluation,
        episode_length_steps=20,
        rollout_horizon=2,
    )

    assert evaluation.early_episodes == [0.05, 0.25, 0.5]
    assert [epoch for epoch in range(1, 12) if schedule.is_scheduled(epoch)] == [
        1,
        3,
        5,
        10,
    ]
    assert schedule.count_through(10) == 4


@pytest.mark.parametrize(
    ("rollout_horizon", "expected_epoch"),
    [(1, 1200), (16, 75), (24, 50)],
)
def test_episode_aligned_schedule_is_independent_of_rollout_horizon(
    rollout_horizon: int,
    expected_epoch: int,
) -> None:
    schedule = ResolvedEvaluationSchedule.from_config(
        EvaluationConfig(enabled=True),
        episode_length_steps=600,
        rollout_horizon=rollout_horizon,
    )

    assert schedule.frequency_steps == 1200
    assert schedule.duration_steps == 600
    assert schedule.is_scheduled(expected_epoch)
    assert not schedule.is_scheduled(expected_epoch - 1)


def test_episode_schedule_does_not_accumulate_rollout_quantization_drift() -> None:
    schedule = ResolvedEvaluationSchedule.from_config(
        EvaluationConfig(enabled=True, frequency_episodes=2.0),
        episode_length_steps=500,
        rollout_horizon=16,
    )

    assert [epoch for epoch in range(1, 130) if schedule.is_scheduled(epoch)] == [63, 125]
    assert schedule.count_through(125) == 2


def test_episode_schedule_rejects_non_integral_environment_steps() -> None:
    with pytest.raises(ValueError, match="integer number of environment steps"):
        ResolvedEvaluationSchedule.from_config(
            EvaluationConfig(enabled=True, duration_episodes=1.0 / 3.0),
            episode_length_steps=100,
            rollout_horizon=2,
        )


def test_evaluation_video_config_defaults_to_complete_eval_segment() -> None:
    video = EvaluationVideoConfig.from_dict({"enabled": True})

    assert video.num_timesteps_to_record == -1
    assert video.type == "observations"
    assert video.observations.num_envs_to_record == 3
    assert video.viewport == EvaluationViewportVideoConfig()
    with pytest.raises(ValueError, match="num_timesteps_to_record"):
        EvaluationVideoConfig(num_timesteps_to_record=0)


def test_evaluation_viewport_video_config_parses_typed_overrides() -> None:
    video = EvaluationVideoConfig.from_dict(
        {
            "enabled": True,
            "type": "viewport",
            "viewport": {
                "resolution": [1280, 720],
                "origin_type": "env",
                "env_index": 4,
                "eye": [1.5, 1.0, 0.8],
                "lookat": [0.0, 0.0, 0.4],
            },
        }
    )

    assert video.viewport == EvaluationViewportVideoConfig(
        resolution=(1280, 720),
        origin_type="env",
        env_index=4,
        eye=(1.5, 1.0, 0.8),
        lookat=(0.0, 0.0, 0.4),
    )

    with pytest.raises(ValueError, match="evaluation.video.type"):
        EvaluationVideoConfig(type="unknown")


def test_training_run_config_parses_and_serializes_evaluation() -> None:
    run = TrainingRunConfig.from_yaml_dict(
        {
            "evaluation": {
                "enabled": True,
                "frequency_episodes": 7,
                "duration_episodes": 2,
            }
        }
    )

    assert run.evaluation == EvaluationConfig(
        enabled=True,
        frequency_episodes=7,
        duration_episodes=2,
    )
    serialized = run.to_dict()["evaluation"]
    assert serialized["enabled"] is True
    assert serialized["frequency_episodes"] == 7
    assert serialized["duration_episodes"] == 2
    assert serialized["early_episodes"] == []
    assert serialized["video"]["enabled"] is False
    assert serialized["video"]["num_timesteps_to_record"] == -1


@pytest.mark.parametrize("algorithm", ["ppo", "dagger"])
def test_native_config_defaults_to_disabled_algorithm_independent_evaluation(
    algorithm: str,
) -> None:
    run = TrainingRunConfig.from_dex_rl_cfg(
        {"algorithm": algorithm},
        task_id="test-task",
        algorithm=algorithm,
        num_envs=2,
        device="cpu",
    )

    assert run.evaluation == EvaluationConfig()


def test_explicit_evaluation_config_uses_algorithm_independent_defaults() -> None:
    cfg = {"algorithm": "dagger"}
    apply_dex_rl_overrides(
        cfg,
        [
            "evaluation.enabled=true",
            "evaluation.frequency_episodes=4",
            "evaluation.duration_episodes=0.5",
            "evaluation.early_episodes=[0.1, 0.7]",
            "evaluation.video.enabled=true",
            "evaluation.video.observations.num_envs_to_record=2",
        ],
    )
    run = TrainingRunConfig.from_dex_rl_cfg(
        cfg,
        task_id="test-task",
        algorithm="dagger",
        num_envs=2,
        device="cpu",
    )

    assert run.evaluation == EvaluationConfig(
        enabled=True,
        frequency_episodes=4,
        duration_episodes=0.5,
        early_episodes=[0.1, 0.7],
        video=EvaluationVideoConfig(
            enabled=True,
            observations=EvaluationObservationVideoConfig(num_envs_to_record=2),
        ),
    )


def test_explicit_null_evaluation_is_rejected_in_favor_of_enabled_flag() -> None:
    with pytest.raises(TypeError, match="evaluation.enabled=false"):
        TrainingRunConfig.from_dex_rl_cfg(
            {"algorithm": "ppo", "evaluation": None},
            task_id="test-task",
            algorithm="ppo",
            num_envs=2,
            device="cpu",
        )


def test_periodic_eval_uses_runner_skips_updates_and_resets_collector() -> None:
    collector = _FakeTrainingCollector()
    runner = _FakeEvaluationRunner()
    algo = _FakeAlgorithm()
    dist_ctx = _FakeDistributedContext()
    logger = _FakeLogger()
    checkpoint_manager = _FakeCheckpointManager()

    default_train_loop(
        collector=collector,
        algo=algo,
        dist_ctx=dist_ctx,
        exp=_run_config(),
        start_update=0,
        print_logger=None,
        logger=logger,
        ckpt_mgr=checkpoint_manager,
        evaluation_runner=runner,
    )

    assert collector.train_epochs == 5
    assert collector.reset_calls == 2
    assert runner.max_env_steps == [12, 12]
    assert algo.update_calls == 5
    for step in (1, 3):
        metrics = logger.records[step][1]
        assert metrics["Eval/Info/in_success_region"] == pytest.approx(0.4)
        assert metrics["Eval/Env/ep_rew_mean"] == pytest.approx(4.0)
        assert metrics["Eval/Env/ep_len_mean"] == pytest.approx(20.0)
        assert metrics["Eval/duration_episodes"] == pytest.approx(0.6)
        assert metrics["Eval/env_steps_per_env"] == 6
    assert logger.records[-1][1]["Perf/env_steps"] == 44
    assert checkpoint_manager.final_update == 5


def test_pre_evaluation_training_reward_survives_collector_reset() -> None:
    collector = _FakeTrainingCollector(blank_metrics_on_reset=True)
    logger = _FakeLogger()
    checkpoint_manager = _FakeCheckpointManager()

    default_train_loop(
        collector=collector,
        algo=_FakeAlgorithm(),
        dist_ctx=_FakeDistributedContext(),
        exp=_run_config(num_updates=2),
        start_update=0,
        print_logger=None,
        logger=logger,
        ckpt_mgr=checkpoint_manager,
        evaluation_runner=_FakeEvaluationRunner(),
    )

    assert collector.reset_calls == 1
    assert logger.records[-1][1]["Env/ep_rew_mean"] == pytest.approx(1.0)
    assert checkpoint_manager.records[-1][1]["Env/ep_rew_mean"] == pytest.approx(1.0)


def test_periodic_eval_aggregates_info_keys_missing_from_local_rank() -> None:
    dist_ctx = _FakeCrossRankInfoDistributedContext()

    metrics = run_periodic_evaluation(
        _FakeEvaluationRunner(),
        _FakeTrainingCollector(),
        duration_steps=6,
        episode_length_steps=10,
        dist_ctx=dist_ctx,
        training_epoch=2,
    )

    assert dist_ctx.union_inputs == [["in_success_region"]]
    assert dist_ctx.reduction_inputs[-2:] == [0.0, 0.0]
    assert metrics["Eval/Info/in_success_region"] == pytest.approx(0.4)
    assert metrics["Eval/Info/rank1_only"] == pytest.approx(3.0)


def test_periodic_eval_drives_observer_only_during_eval_segments() -> None:
    collector = _FakeTrainingCollector()
    runner = _FakeEvaluationRunner()
    observer = _FakeEvaluationObserver()

    default_train_loop(
        collector=collector,
        algo=_FakeAlgorithm(),
        dist_ctx=_FakeDistributedContext(),
        exp=_run_config(num_updates=2),
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=_FakeCheckpointManager(),
        evaluation_runner=runner,
        evaluation_observer=observer,
    )

    assert observer.events == [
        ("before", 2),
        ("step", 12),
        ("after", 2),
        ("close", None),
    ]


def test_evaluation_video_observer_is_required_only_on_rank_zero() -> None:
    exp = _run_config(num_updates=1)
    exp.evaluation = EvaluationConfig(
        enabled=True,
        frequency_episodes=1,
        duration_episodes=1,
        video=EvaluationVideoConfig(enabled=True),
    )
    exp.evaluation_schedule = ResolvedEvaluationSchedule.from_config(
        exp.evaluation,
        episode_length_steps=2,
        rollout_horizon=2,
    )

    default_train_loop(
        collector=_FakeTrainingCollector(),
        algo=_FakeAlgorithm(),
        dist_ctx=_FakeNonRank0DistributedContext(),
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=_FakeCheckpointManager(),
        evaluation_runner=_FakeEvaluationRunner(),
    )

    with pytest.raises(ValueError, match="evaluation_observer"):
        default_train_loop(
            collector=_FakeTrainingCollector(),
            algo=_FakeAlgorithm(),
            dist_ctx=_FakeDistributedContext(),
            exp=exp,
            start_update=0,
            print_logger=None,
            logger=_FakeLogger(),
            ckpt_mgr=_FakeCheckpointManager(),
            evaluation_runner=_FakeEvaluationRunner(),
        )


def test_resumed_env_step_count_includes_completed_evaluations() -> None:
    collector = _FakeTrainingCollector()
    runner = _FakeEvaluationRunner()
    logger = _FakeLogger()

    default_train_loop(
        collector=collector,
        algo=_FakeAlgorithm(),
        dist_ctx=_FakeDistributedContext(),
        exp=_run_config(),
        start_update=4,
        print_logger=None,
        logger=logger,
        ckpt_mgr=_FakeCheckpointManager(),
        evaluation_runner=runner,
    )

    assert logger.records[0][1]["Perf/env_steps"] == 44
    assert runner.max_env_steps == []


def test_periodic_eval_resets_collector_when_runner_fails() -> None:
    collector = _FakeTrainingCollector()

    with pytest.raises(RuntimeError, match="evaluation failed"):
        run_periodic_evaluation(
            _FailingEvaluationRunner(),
            collector,
            duration_steps=6,
            episode_length_steps=10,
            dist_ctx=_FakeDistributedContext(),
            training_epoch=2,
        )

    assert collector.reset_calls == 1


@pytest.mark.parametrize("camera_steps", [-1, 3])
@pytest.mark.parametrize("fail", [False, True])
def test_camera_capture_does_not_change_chunk_inference_or_leak_to_training(
    camera_steps: int, fail: bool
) -> None:
    class ChunkPolicy(_EvalPolicy):
        def __init__(self) -> None:
            super().__init__(num_envs=2)
            self.action_head.action_chunk_size = 4

        def predict(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            result = super().predict(obs)
            result["loc"] = torch.ones(2, 4, 1)
            return result

    class CameraEnv(_CounterEnv):
        pending_camera = False

        def request_camera_observation(self, required: bool) -> None:
            self.pending_camera = required

        def request_policy_observation(self, required: bool) -> None:
            policy_requests.append(required)

        def step(self, action):
            if fail and self.steps == 1:
                raise RuntimeError("step failed before consuming camera request")
            captures.append(self.pending_camera)
            self.pending_camera = False
            obs, reward, terminated, truncated, info = super().step(action)
            return obs, reward, torch.zeros_like(terminated), torch.zeros_like(truncated), info

    captures = []
    policy_requests = []
    env = CameraEnv(2)
    policy = ChunkPolicy()
    runtime = PolicyRuntime(
        policy, device="cpu", num_envs=2, clip_observations=None, clip_actions=None
    )
    runner = EvaluationRunner(
        runtime, env, num_envs=2, device="cpu", camera_observation_steps=camera_steps
    )
    if fail:
        with pytest.raises(RuntimeError, match="step failed"):
            runner.run(max_env_steps=32)
    else:
        runner.run(max_env_steps=32)
        assert len(policy.predict_modes) == 4
        assert policy_requests == [False, False, False, True] * 4
        assert captures == ([True] * 16 if camera_steps == -1 else [True] * 3 + [False] * 13)
        env.step(torch.zeros(2, 1))
        assert captures[-1] is False
    assert not env.pending_camera


def test_camera_video_config_requires_boolean() -> None:
    assert not EvaluationObservationVideoConfig().render_every_step
    with pytest.raises(TypeError, match="render_every_step must be a boolean"):
        EvaluationObservationVideoConfig(render_every_step="true")


@pytest.mark.parametrize("wrapped", [False, True])
def test_camera_video_rejects_unsupported_env_before_running(wrapped: bool) -> None:
    from dex_rl.utils.env import TrainingEnv
    from dex_rl.utils.obs_config import ObsConfig

    env = _CounterEnv(2)
    if wrapped:
        env = TrainingEnv(env, obs_config=ObsConfig(policy_keys=["obs"]))
    runtime = PolicyRuntime(
        _EvalPolicy(2), device="cpu", num_envs=2, clip_observations=None, clip_actions=None
    )
    with pytest.raises(ValueError, match="camera-only observation requests"):
        EvaluationRunner(runtime, env, num_envs=2, device="cpu", camera_observation_steps=-1)
    assert env.steps == 0
    assert env.reset_calls == 0
