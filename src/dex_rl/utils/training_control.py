"""Host control at a shared training boundary, independent of collector and loop."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from types import MappingProxyType
from typing import Any, Protocol

from dex_rl.utils.distributed import DistributedContext, distributed_phase
from dex_rl.utils.logger import merge_controller_metrics

_CALLBACK_FAILURE_STATUS = 3


class StopAction(IntEnum):
    """Requested end-of-update behavior agreed across every rank.

    Any rank's stop request overrides peers returning ``CONTINUE``. Between
    competing stop requests, ``STOP_AND_SAVE`` overrides ``STOP_WITHOUT_SAVE``.
    """

    CONTINUE = 0
    STOP_WITHOUT_SAVE = 1
    STOP_AND_SAVE = 2


@dataclass(frozen=True)
class RolloutInfo:
    """Read-only host snapshot before the learner updates its sampled data.

    ``update`` counts completed learner updates. ``training_env_steps`` excludes
    evaluation samples. Hosts may supply episode data without exposing a live
    collector or algorithm to the callback; loops without episodes omit it.
    """

    update: int
    training_env_steps: int
    completed_episode_count: int = 0
    completed_episode_extras: Mapping[str, Sequence[float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "completed_episode_extras",
            MappingProxyType(
                {key: tuple(values) for key, values in self.completed_episode_extras.items()}
            ),
        )


@dataclass(frozen=True)
class ControlResult:
    """Explicit stop policy and additional metrics returned by a controller."""

    action: StopAction = StopAction.CONTINUE
    metrics: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.action, StopAction):
            raise TypeError(f"ControlResult.action must be StopAction, got {self.action!r}")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))


class TrainingController(ABC):
    """Host-owned control with one required callback and optional lifecycle hooks.

    Instantiate the same controller on every rank. Hooks may use collectives,
    but must coordinate errors before entering their own next collective; the
    driver can agree failures only after all ranks leave a hook. Resume results
    must be non-negative integers identical on every rank.

    Native training completion takes precedence over a requested stop. Controllers
    must account for that precedence before publishing external side effects.
    """

    @abstractmethod
    def after_rollout(self, rollout: RolloutInfo) -> ControlResult:
        """Return metrics and a stop request before the sampled learner update."""
        raise NotImplementedError

    def start(self, run_dir: str) -> None:
        """Initialize optional resources once every rank finishes local setup."""

    def checkpoint_extra_state(self) -> dict[str, Any] | None:
        """Return optional host-owned checkpoint data."""
        return None

    def restore_checkpoint_extra_state(self, state: dict[str, Any] | None) -> None:
        """Accept stateless checkpoints; require a restorer for saved host data."""
        if state:
            raise ValueError("Checkpoint contains host state but this controller has no restorer")

    def resume_update(self, checkpoint_update: int) -> int:
        """Preserve the checkpoint's learner clock unless the host rebases it."""
        return checkpoint_update

    def after_checkpoint(self, checkpoint_path: str, update: int) -> None:
        """Optionally observe a completed rank-zero checkpoint."""

    def close(self) -> None:
        """Release optional host resources before the distributed context closes."""


class CheckpointSelectionStore(Protocol):
    """Structural interface for optional checkpoint-selection persistence."""

    def load(self) -> dict[str, Any] | None:
        """Return previously persisted selection state, if it exists."""
        ...

    def persist(self, state: dict[str, Any]) -> None:
        """Persist changed selection state on rank zero."""
        ...


class TrainingControlDriver:
    """Coordinate host control for any loop that supplies rollout snapshots.

    Call collective methods on every rank at the same boundary. The host loop
    owns learner execution, evaluation, checkpoint I/O and final-save behavior;
    this driver owns callback ordering, result agreement and metric merging.
    """

    def __init__(self, controller: TrainingController, dist_ctx: DistributedContext) -> None:
        self.controller = controller
        self.dist_ctx = dist_ctx

    def start(self, run_dir: str) -> None:
        """Start the controller after local setup has completed on every rank."""
        with distributed_phase(self.dist_ctx, "training controller startup"):
            self.controller.start(run_dir)

    def after_rollout(
        self,
        snapshot_factory: Callable[[], RolloutInfo],
        *,
        native_terminal: bool,
    ) -> ControlResult:
        """Prepare inputs, run the host callback and agree its explicit action.

        ``native_terminal`` must already agree across ranks. Known completion
        skips both input preparation and callback side effects. The caller must
        also honor native completion discovered later, for example in evaluation.
        Any rank may stop the loop while peers return ``CONTINUE``; a save request
        wins when ranks request different stop kinds.
        """
        if native_terminal:
            return ControlResult()
        with distributed_phase(self.dist_ctx, "training controller snapshot"):
            snapshot = snapshot_factory()
            if not isinstance(snapshot, RolloutInfo):
                raise TypeError("Training control snapshot must be RolloutInfo")
        local_error: BaseException | None = None
        result: ControlResult | None = None
        status = _CALLBACK_FAILURE_STATUS
        try:
            result = self.controller.after_rollout(snapshot)
            if not isinstance(result, ControlResult):
                raise TypeError("Training controller.after_rollout must return ControlResult")
            status = int(result.action)
        except BaseException as error:
            local_error = error
        # Failure outranks every stop kind, so one vote agrees both errors and actions.
        status = self.dist_ctx.max_int(status)
        if local_error is not None:
            raise local_error
        if status == _CALLBACK_FAILURE_STATUS:
            raise RuntimeError("distributed training controller rollout failed on another rank")
        assert result is not None
        return ControlResult(StopAction(status), result.metrics)

    def merge_metrics(self, metrics: dict[str, float], result: ControlResult) -> None:
        """Merge local controller metrics without replacing loop-owned values."""
        merge_controller_metrics(
            metrics,
            dict(result.metrics),
            controller_name=type(self.controller).__name__,
        )

    @staticmethod
    def resolve_action(result: ControlResult | None, *, native_terminal: bool) -> StopAction:
        """Let completion discovered after the callback retain normal final saves."""
        if native_terminal or result is None:
            return StopAction.CONTINUE
        return result.action

    def resume_update(self, checkpoint_update: int) -> int:
        """Use rank zero's validated update and reject divergent host clocks."""
        with distributed_phase(self.dist_ctx, "training controller resume update"):
            local_update = self.controller.resume_update(checkpoint_update)
            if (
                isinstance(local_update, bool)
                or not isinstance(local_update, int)
                or local_update < 0
            ):
                raise ValueError(
                    "Training controller resume update must be a non-negative integer, "
                    f"got {local_update!r}"
                )
        resumed_update = self.dist_ctx.broadcast_object(local_update, src=0)
        with distributed_phase(self.dist_ctx, "training controller resume agreement"):
            if local_update != resumed_update:
                raise ValueError(
                    "Training controller resume update disagrees with rank zero: "
                    f"local={local_update}, rank_zero={resumed_update}"
                )
        return resumed_update

    def after_checkpoint(self, checkpoint_path: str, update: int) -> None:
        """Run the rank-zero hook inside the host's checkpoint error boundary."""
        self.controller.after_checkpoint(checkpoint_path, update)
