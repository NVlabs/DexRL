from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from dex_rl.core.vec_env import VecEnv


class Collector(ABC):
    """Iterator that fills the buffer with one rollout per iteration.

    The training loop is simply::

        for _ in collector:
            logs = algo.update()

    Timing attributes (updated after every yield):
        rollout_time          Seconds spent on env interaction this rollout.
        rollout_fps           Env steps / second for this rollout.
        mean_episode_reward   Mean episode return (NaN if no episodes completed).
        mean_episode_length   Mean episode length (NaN if no episodes completed).
    """

    env: "VecEnv"
    rollout_horizon: int
    num_envs: int
    rollout_time:         float = 0.0
    rollout_fps:          float = 0.0
    mean_episode_reward:  float = float("nan")
    mean_episode_length:  float = float("nan")
    mean_episode_extras:  dict  = {}
    # Per-rollout terminal values. Unlike ``mean_episode_extras`` (a step
    # average retained for logging compatibility), these contain only values
    # belonging to environments whose transition ended an episode.
    completed_episode_extras: dict[str, list[float]] = {}
    collect_completed_episode_extras: bool = False
    completed_episode_count: int = 0
    episode_count:        int   = 0

    @abstractmethod
    def __iter__(self) -> Iterator[None]:
        """Each iteration = one full rollout horizon collected into the buffer."""

    def reset(self) -> None:
        """Reset environment and rollout-local state after external stepping."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support external evaluation")

    def close(self) -> None:
        """Release resources (env handles, worker processes, etc.).

        Default: no-op.  dex_scale's distributed collector overrides this.
        """
