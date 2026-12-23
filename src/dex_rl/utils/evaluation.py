"""Environment runner shared by standalone play and training-time evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from numbers import Real
from typing import Callable, Protocol

import torch
from torch import Tensor

from dex_rl.core.rollout_policy import check_env_stated
from dex_rl.core.vec_env import CameraObservationCadence, PolicyObservationCadence, VecEnv
from dex_rl.utils.policy_runtime import PolicyRuntime


@dataclass(frozen=True)
class EvaluationProgress:
    """One vector-environment step reported by :class:`EvaluationRunner`."""

    env_steps: int
    reward: Tensor
    terminated: Tensor
    truncated: Tensor
    episode_returns: Tensor
    completed_returns: Tensor
    completed_episode_count: int
    tracked_episode_sums: dict[str, float]


@dataclass(frozen=True)
class EvaluationResult:
    """Raw evaluation totals suitable for local or distributed reduction."""

    episode_returns: list[float]
    episode_lengths: list[float]
    info_sums: dict[str, float]
    info_counts: dict[str, int]
    tracked_episode_sums: dict[str, float]
    env_steps: int
    elapsed_seconds: float
    stopped_by_callback: bool = False

    @property
    def info_means(self) -> dict[str, float]:
        """Mean of each scalar-compatible step-info value."""
        return {key: total / self.info_counts[key] for key, total in self.info_sums.items()}


ProgressCallback = Callable[[EvaluationProgress], None]


class EvaluationObserver(Protocol):
    """Side-effect observer for scheduled evaluation segments."""

    def start(self, run_dir: str) -> None:
        """Initialize resources that depend on the finalized run directory."""
        ...

    def before_evaluation(self, *, training_epoch: int) -> None:
        """Prepare to observe a scheduled evaluation segment."""
        ...

    def after_env_step(self, progress: EvaluationProgress) -> None:
        """Observe live state immediately after one vector environment step."""
        ...

    def after_evaluation(
        self,
        *,
        training_epoch: int,
        result: EvaluationResult,
    ) -> None:
        """Finalize outputs for a completed evaluation segment."""
        ...

    def close(self) -> None:
        """Release observer resources."""
        ...


class EvaluationRunner:
    """Run a :class:`PolicyRuntime` against a vector environment.

    The runner owns only interaction and metrics. It resets the environment
    and recurrent state at entry, uses deterministic policy actions, and
    restores the policy's exact nested train/eval modes at exit. It never
    touches a rollout buffer, optimizer, teacher, scheduler, or normalizer.
    The reset's info must state what the policy's blocks ask an env to state
    (``env_stated_values``, such as an instruction vocabulary's digest), as
    at collection.

    Args:
        runtime: Shared policy inference runtime.
        env: Gymnasium-style vector environment.
        num_envs: Number of parallel environments.
        device: Device for episode accumulators.
        camera_observation_steps: Capture cameras at every control step for this
            many steps; -1 covers the whole evaluation, zero preserves decision
            cadence. Policy inference and observation encoding are unchanged.
    """

    def __init__(
        self,
        runtime: PolicyRuntime,
        env: VecEnv,
        *,
        num_envs: int,
        device: str | torch.device,
        camera_observation_steps: int = 0,
    ) -> None:
        if num_envs != runtime.num_envs:
            raise ValueError(
                f"EvaluationRunner num_envs ({num_envs}) does not match "
                f"PolicyRuntime num_envs ({runtime.num_envs})"
            )
        self.runtime = runtime
        self.env = env
        self._request_policy_observation = (
            env.request_policy_observation if isinstance(env, PolicyObservationCadence) else None
        )
        self._request_camera_observation = (
            env.request_camera_observation if isinstance(env, CameraObservationCadence) else None
        )
        if isinstance(camera_observation_steps, bool) or not isinstance(
            camera_observation_steps, int
        ):
            raise TypeError("camera_observation_steps must be an integer")
        if camera_observation_steps < -1:
            raise ValueError("camera_observation_steps must be -1, zero, or positive")
        if camera_observation_steps and self._request_camera_observation is None:
            raise ValueError("Environment does not support camera-only observation requests.")
        if camera_observation_steps:
            # Validate through wrappers before training, without requesting a frame.
            self._request_camera_observation(False)
        self.camera_observation_steps = camera_observation_steps
        self.num_envs = num_envs
        self.device = torch.device(device)
        # What the env's reset info must state for the policy to read its observations, as a
        # rollout policy checks at collection. getattr: an inference-only policy has no blocks
        # that ask for any.
        env_stated_values = getattr(runtime.policy, "env_stated_values", None)
        self._env_stated: dict[str, tuple[int, str]] = (
            dict(env_stated_values()) if callable(env_stated_values) else {}
        )

    def run(
        self,
        *,
        num_episodes: int = 0,
        max_env_steps: int = 0,
        track_keys: list[str] | None = None,
        progress_callback: ProgressCallback | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> EvaluationResult:
        """Run until a limit is reached or the continuation callback returns false.

        Args:
            num_episodes: Stop after this many completed episodes; zero disables
                this limit.
            max_env_steps: Stop after this many individual environment steps;
                zero disables this limit. A vector step advances this counter by
                ``num_envs``.
            track_keys: Optional episode/log info keys retained as sums for the
                standalone play summary. An empty list auto-detects keys.
            progress_callback: Optional observer called after each vector step.
            should_continue: Optional liveness check before each vector step.
                Returning false stops evaluation, including otherwise unbounded play.

        Returns:
            Raw episode and info totals for reporting or distributed reduction.

        Raises:
            ValueError: If no limit or continuation callback is supplied.
        """
        self._validate_limits(num_episodes, max_env_steps, should_continue)
        started = time.perf_counter()
        obs, info = self.env.reset()
        check_env_stated(self._env_stated, info)
        episode_return = torch.zeros(self.num_envs, device=self.device)
        episode_length = torch.zeros(self.num_envs, device=self.device)
        returns: list[float] = []
        lengths: list[float] = []
        info_sums: dict[str, float] = {}
        info_counts: dict[str, int] = {}
        tracked_sums: dict[str, float] = {}
        env_steps = 0
        stopped_by_callback = False

        self.runtime.reset()
        try:
            with self.runtime.evaluation_mode():
                while not self._limit_reached(
                    num_episodes=num_episodes,
                    max_env_steps=max_env_steps,
                    completed_episodes=len(returns),
                    env_steps=env_steps,
                ):
                    if should_continue is not None and not should_continue():
                        stopped_by_callback = True
                        break
                    action = self.runtime.step(obs)
                    if self.camera_observation_steps:
                        self._request_camera_observation(
                            self.camera_observation_steps == -1
                            or env_steps < self.camera_observation_steps * self.num_envs
                        )
                    if self._request_policy_observation is not None:
                        self._request_policy_observation(self.runtime.needs_policy_observation)
                    obs, reward, terminated, truncated, info = self.env.step(action)
                    finished = terminated | truncated
                    reward_f = reward.float()
                    episode_return += reward_f
                    episode_length += 1.0
                    env_steps += self.num_envs

                    self._accumulate_step_info(info, info_sums, info_counts)
                    completed_returns = episode_return[finished]
                    if finished.any():
                        returns.extend(completed_returns.tolist())
                        lengths.extend(episode_length[finished].tolist())
                        self._accumulate_tracked_info(
                            info,
                            finished,
                            track_keys,
                            tracked_sums,
                        )

                    if progress_callback is not None:
                        progress_callback(
                            EvaluationProgress(
                                env_steps=env_steps,
                                reward=reward_f,
                                terminated=terminated,
                                truncated=truncated,
                                episode_returns=episode_return.clone(),
                                completed_returns=completed_returns,
                                completed_episode_count=len(returns),
                                tracked_episode_sums=dict(tracked_sums),
                            )
                        )

                    if finished.any():
                        episode_return[finished] = 0.0
                        episode_length[finished] = 0.0
                        self.runtime.reset(finished)
        finally:
            if self.camera_observation_steps:
                self._request_camera_observation(False)
            self.runtime.reset()

        return EvaluationResult(
            episode_returns=returns,
            episode_lengths=lengths,
            info_sums=info_sums,
            info_counts=info_counts,
            tracked_episode_sums=tracked_sums,
            env_steps=env_steps,
            elapsed_seconds=time.perf_counter() - started,
            stopped_by_callback=stopped_by_callback,
        )

    @staticmethod
    def _validate_limits(
        num_episodes: int,
        max_env_steps: int,
        should_continue: Callable[[], bool] | None,
    ) -> None:
        for name, value in (("num_episodes", num_episodes), ("max_env_steps", max_env_steps)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer, got {value!r}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        if num_episodes == 0 and max_env_steps == 0 and should_continue is None:
            raise ValueError("EvaluationRunner requires num_episodes or max_env_steps, or should_continue")

    @staticmethod
    def _limit_reached(
        *,
        num_episodes: int,
        max_env_steps: int,
        completed_episodes: int,
        env_steps: int,
    ) -> bool:
        episodes_reached = num_episodes > 0 and completed_episodes >= num_episodes
        steps_reached = max_env_steps > 0 and env_steps >= max_env_steps
        return episodes_reached or steps_reached

    def _accumulate_step_info(
        self,
        info: dict,
        sums: dict[str, float],
        counts: dict[str, int],
    ) -> None:
        for key, value in info.items():
            if isinstance(value, Tensor):
                if value.numel() == 1:
                    value_sum = float(value)
                    value_count = 1
                elif value.dim() > 0 and value.shape[0] == self.num_envs:
                    value_sum = float(value.float().sum())
                    value_count = value.numel()
                else:
                    continue
            elif isinstance(value, Real):
                value_sum = float(value)
                value_count = 1
            else:
                continue
            sums[key] = sums.get(key, 0.0) + value_sum
            counts[key] = counts.get(key, 0) + value_count

    def _accumulate_tracked_info(
        self,
        info: dict,
        finished: Tensor,
        track_keys: list[str] | None,
        tracked_sums: dict[str, float],
    ) -> None:
        if track_keys is None:
            return
        source = info.get("episode", info.get("log"))
        if source is None:
            source = {
                key: value
                for key, value in info.items()
                if not isinstance(value, dict) and key != "time_outs"
            }
        keys = list(source) if len(track_keys) == 0 else track_keys
        finished_count = int(finished.sum())
        for key in keys:
            if key not in source:
                continue
            value = source[key]
            if isinstance(value, Tensor):
                if value.numel() == 1:
                    mean_value = float(value)
                elif value.dim() > 0 and value.shape[0] == self.num_envs:
                    mean_value = float(value[finished].float().mean())
                else:
                    continue
            elif isinstance(value, Real):
                mean_value = float(value)
            else:
                continue
            tracked_sums[key] = tracked_sums.get(key, 0.0) + mean_value * finished_count
