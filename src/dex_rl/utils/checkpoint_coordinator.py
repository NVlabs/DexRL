"""The checkpoint protocol a training host runs around a :class:`~dex_rl.utils.checkpoint.CheckpointManager`.

:class:`CheckpointCoordinator` is a small standalone object a host calls at its resume point, once per
update after its metrics, and at its end. It owns what must happen identically on every rank, whichever
loop drives training (:func:`dex_rl.utils.training.default_train_loop`, or a host's own loop such as
dex-scale's learner):

- resume order: training-loop state, shared file, rank-shard preflight, learner restore (with the host's
  local extra-state check), rank-shard restore, transition count, cadence cursor;
- startup agreement: one mode-independent exchange of the schedule digests before any collective whose
  shape depends on the cadence mode;
- periodic saves: rank 0 writes; the outcome, the shared file written and the committed cursor reach
  every rank in one broadcast before the matched rank-shard hook; save failures are agreed at the next
  :meth:`CheckpointCoordinator.settle`;
- retention: after every rank committed its shards, rank 0 prunes the shared files and every rank prunes
  its own shards to the generations whose shared file survived;
- the final save: outcome agreed before the shard hook, completion marker written last.

The host builds the manager on EVERY rank (it holds the cadence predicate; only rank 0 writes) and keeps
any collective host-state restore of its own outside the coordinator.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Optional, cast

import torch

from dex_rl.core.types import is_int_at_least
from dex_rl.utils.distributed import PhaseStatus, raise_if_distributed_phase_failed

if TYPE_CHECKING:
    from dex_rl.core.algorithm import Algorithm
    from dex_rl.utils.checkpoint import (
        CheckpointExtraStateRestorer,
        CheckpointManager,
        TrainingTransitionCounter,
    )
    from dex_rl.utils.distributed import DistributedContext

#: Inside the training-loop state of a rank-shard writer's checkpoints: ``{"world_size": N}`` of the saving run.
RANK_LAYOUT_KEY = "rank_layout"

#: Rank-0 callback after a save: ``(shared path or None, whether the manager's selection state changed)``.
SaveCallback = Callable[[Optional[str], bool], None]


def make_transition_counter(
    algo: "Algorithm", save_interval_transitions: int | None
) -> tuple[Callable[[], int] | None, "TrainingTransitionCounter | None"]:
    """The transition count ``save_interval_transitions`` reads, and the counter the coordinator advances.

    An algorithm-owned count (``global_transitions()`` returns an int) keeps precedence and needs no counter;
    otherwise an opt-in cadence gets a loop-owned :class:`TrainingTransitionCounter`.

    Returns:
        ``(transitions_provider, counter)`` for the manager and the coordinator; ``(None, None)`` when neither applies.
    """
    from dex_rl.utils.checkpoint import TrainingTransitionCounter

    owned = algo.global_transitions()
    if owned is not None and not is_int_at_least(owned, 0):
        raise TypeError(
            f"{type(algo).__name__}.global_transitions() must return a non-negative int or None, got {owned!r}"
        )
    if owned is not None:
        # the algorithm owns T and returns an int from here on; the manager validates every read
        return cast(Callable[[], int], algo.global_transitions), None
    if save_interval_transitions is None:
        return None, None
    counter = TrainingTransitionCounter()
    return counter, counter


@dataclass
class ResumedCheckpoint:
    """What :meth:`CheckpointCoordinator.resume` restored, for the host's own state."""

    start_update: int
    state: dict[str, Any]
    train_loop_state: dict[str, Any]


class CheckpointCoordinator:
    """Runs the checkpoint protocol for one training host (see the module docstring).

    Args:
        ckpt_mgr: The host-built manager, present on every rank. A rank-shard writer's manager is built with
            ``prune_on_save=False`` (retention runs after the shards commit) and without ``save_best``.
        algo: The algorithm being trained.
        dist_ctx: The learners' distributed context.
        group: Process group for the coordinator's own object collectives and failure votes, e.g. a host's CPU
            Gloo control group. It must hold exactly ``dist_ctx``'s ranks with the same rank numbers; ``None``
            uses the default group with the legacy agreement collectives. Collectives an algorithm runs inside
            its own hooks are the algorithm's.
        transition_counter: The loop-owned count from :func:`make_transition_counter`, advanced by :meth:`advance`.
    """

    def __init__(
        self,
        ckpt_mgr: "CheckpointManager",
        algo: "Algorithm",
        dist_ctx: "DistributedContext",
        *,
        group: Any = None,
        transition_counter: "TrainingTransitionCounter | None" = None,
    ) -> None:
        if group is not None:
            if dist_ctx.backend is not None:
                raise ValueError(
                    "a host collective backend owns its transport; pass group=None with it"
                )
            import torch.distributed as dist

            if (
                dist.get_world_size(group) != dist_ctx.world_size
                or dist.get_rank(group) != dist_ctx.global_rank
            ):
                raise ValueError(
                    "the checkpoint group must hold the learners' ranks with the same numbering: group rank "
                    f"{dist.get_rank(group)}/{dist.get_world_size(group)} vs context rank "
                    f"{dist_ctx.global_rank}/{dist_ctx.world_size}"
                )
        self.ckpt_mgr = ckpt_mgr
        self.algo = algo
        self.dist_ctx = dist_ctx
        self.group = group
        self.transition_counter = transition_counter
        self._pending_update: int | None = None
        self._pending_error: BaseException | None = None
        if algo.writes_rank_shards:
            if ckpt_mgr.save_best:
                # shard retention follows the periodic files; a best_* copy would outlive its generation's shards
                raise ValueError(
                    f"{type(algo).__name__} writes rank shards, which are retained with the periodic checkpoints "
                    "only; save_best is not supported with rank shards (a best_* file could not be resumed once "
                    "its generation is pruned)"
                )
            if ckpt_mgr.prune_on_save:
                # pruning inside the shared write would delete the previous generation before the new shards commit
                raise ValueError(
                    f"{type(algo).__name__} writes rank shards; the CheckpointManager must be built with "
                    "prune_on_save=False so older checkpoints are pruned only after every rank commits its shards"
                )

    # ── collectives ─────────────────────────────────────────────────────────

    @property
    def _distributed(self) -> bool:
        return self.dist_ctx.world_size > 1

    @property
    def _group_kw(self) -> dict[str, Any]:
        # the group travels only when given: with None every call is exactly the pre-coordinator one
        return {} if self.group is None else {"group": self.group}

    def _broadcast(self, value: Any) -> Any:
        return (
            self.dist_ctx.broadcast_object(value, **self._group_kw) if self._distributed else value
        )

    def _agree(self, phase: str, local_error: BaseException | None) -> None:
        """Agree a local failure on every rank; the failing rank keeps its own error, peers get the phase."""
        if self.group is None:
            raise_if_distributed_phase_failed(self.dist_ctx, phase, local_error)
            return
        if self._distributed:
            status = PhaseStatus.OK if local_error is None else PhaseStatus.ERROR
            detail = "" if local_error is None else f"{type(local_error).__name__}: {local_error}"
            outcome = self.dist_ctx.agree_phase_status(status, detail, **self._group_kw)
            if local_error is not None:
                raise local_error
            if not outcome.ok:
                raise RuntimeError(f"distributed {phase} failed on another rank")
        elif local_error is not None:
            raise local_error

    @contextmanager
    def _phase(self, phase: str) -> Iterator[None]:
        local_error: BaseException | None = None
        try:
            yield
        except BaseException as error:
            local_error = error
        self._agree(phase, local_error)

    def _vote(
        self, phase: str, status: PhaseStatus, detail: str, local_error: BaseException | None
    ) -> None:
        """One status exchange ending a step whose failure may follow its last collective on one rank only."""
        if self._distributed:
            outcome = self.dist_ctx.agree_phase_status(status, detail, **self._group_kw)
            if local_error is not None:
                raise local_error
            outcome.raise_if_failed(phase)
        elif local_error is not None:
            raise local_error

    # ── resume and startup ──────────────────────────────────────────────────

    def resume(
        self,
        resume_ref: str,
        *,
        resolve: Callable[[str], str] | None = None,
        extra_state_restorer: "CheckpointExtraStateRestorer | None" = None,
    ) -> ResumedCheckpoint:
        """Restore a checkpoint on every rank, in the protocol's order; each step's failure is agreed before the next.

        Args:
            resume_ref: The checkpoint to resume, passed to ``resolve`` when given.
            resolve: Rank-local resolution of ``resume_ref`` to a local path (no collectives).
            extra_state_restorer: The host's LOCAL check/restore of its extra state, run inside the learner restore.
                A host restore that needs collectives runs after this returns.
        """
        from dex_rl.utils.checkpoint import (
            CheckpointManager,
            checkpoint_update,
            restore_checkpoint_state,
        )

        with self._phase("checkpoint resume preparation"):
            resume_path = resolve(resume_ref) if resolve is not None else resume_ref
            train_loop_state = CheckpointManager.load_train_loop_state(resume_path)
            self._check_rank_layout(train_loop_state)
        with self._phase("checkpoint file load"):
            state = torch.load(resume_path, map_location=getattr(self.algo, "device", "cpu"))
        if self.algo.writes_rank_shards:
            # every rank validates its shard against the loaded shared state before anything is restored
            with self._phase("rank shard preflight"):
                self.algo.preflight_rank_shard(resume_path, state, checkpoint_update(state))
        with self._phase("checkpoint learner restore"):
            start_update = restore_checkpoint_state(
                state, self.algo, extra_state_restorer=extra_state_restorer
            )
        if self.algo.writes_rank_shards:
            with self._phase("rank shard restore"):
                self.algo.restore_rank_shard(resume_path, start_update)
        with self._phase("checkpoint schedule validation"):
            if self.transition_counter is not None:
                self.transition_counter.restore(train_loop_state, start_update=start_update)
            # strict: interval, saved T == restored T, cursor <= floor(T/I)
            ignored = self.ckpt_mgr.restore_schedule_state(train_loop_state)
        if ignored and self.dist_ctx.is_rank0:
            print(
                "[resume] save_interval_transitions is off in this run: the checkpoint's saved cadence cursor is "
                "ignored and periodic saves follow save_interval"
            )
        return ResumedCheckpoint(start_update, state, train_loop_state)

    def _check_rank_layout(self, train_loop_state: Mapping[str, Any]) -> None:
        """Rank shards are bound to the saving run's rank layout: refuse a different world size, before anything is
        restored. A checkpoint without the record leaves the check to the algorithm's preflight."""
        if not self.algo.writes_rank_shards:
            return
        layout = train_loop_state.get(RANK_LAYOUT_KEY)
        if layout is None:
            return
        saved = layout.get("world_size") if isinstance(layout, Mapping) else None
        if not is_int_at_least(saved, 1):
            raise ValueError(
                f"checkpoint {RANK_LAYOUT_KEY!r} must carry a positive int world_size, got {layout!r}"
            )
        if saved != self.dist_ctx.world_size:
            raise ValueError(
                f"the checkpoint's rank shards were written by {saved} rank(s) and this run has "
                f"{self.dist_ctx.world_size}; rank shards cannot be resumed at a different world size"
            )

    def agree_startup(self, *, restored: str | None = None) -> None:
        """Refuse to start when ranks hold different schedule state (the manager's save configuration and cursor,
        algorithm schedule, transition count) or restored different own-run recovery bundles (``restored``, each
        rank's ``"<update>:<manifest digest>"``; every rank looks its bundle up on its own). One exchange whose shape
        does not depend on the cadence mode, so a mismatch is refused on every rank instead of leaving ranks in
        different collectives."""
        if not self._distributed:
            return
        digest = {
            "ckpt": self.ckpt_mgr.schedule_digest(),
            "algo": self.algo.schedule_digest(),
            "transitions": self.transition_counter()
            if self.transition_counter is not None
            else None,
            "restored": restored,
        }
        if self.algo.writes_rank_shards:
            digest["shard_retention"] = (
                self.ckpt_mgr.keep_last
            )  # every rank takes the same retention branch
        digests = self.dist_ctx.all_gather_object(digest, **self._group_kw)
        if any(d != digests[0] for d in digests):
            raise RuntimeError(f"schedule state differs across ranks at startup/resume: {digests}")

    # ── per update ─────────────────────────────────────────────────────────

    def advance(self, collected_transitions: int) -> None:
        """Advance the loop-owned transition count by one update's collected transitions (before :meth:`periodic`)."""
        if self.transition_counter is not None:
            self.transition_counter.advance(collected_transitions)

    def train_loop_state(self, state: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """The host's training-loop state plus what the protocol stores beside it (the transition count; a shard
        writer's rank layout)."""
        from dex_rl.utils.checkpoint import TRAINING_TRANSITIONS_KEY

        merged = dict(state or {})
        if self.transition_counter is not None:
            merged[TRAINING_TRANSITIONS_KEY] = self.transition_counter()
        if self.algo.writes_rank_shards:
            merged[RANK_LAYOUT_KEY] = {"world_size": self.dist_ctx.world_size}
        return merged or None

    def settle(self) -> None:
        """Agree the outcome of the last periodic save. Call at the next point every rank reaches after it (the
        next rollout's start, or before :meth:`final`): a rank with a save error still finishes the work between."""
        if self._pending_update is None:
            return
        update, error = self._pending_update, self._pending_error
        self._pending_update, self._pending_error = None, None
        self._agree(f"checkpoint step {update}", error)

    def periodic(
        self,
        update: int,
        metrics: Mapping[str, float],
        loop_state: Mapping[str, Any] | None = None,
        *,
        on_saved: SaveCallback | None = None,
    ) -> None:
        """Run the update's save on every rank when ``ckpt_mgr.prepare_step`` reported it due.

        Rank 0 writes. In threshold mode, when the periodic gate was due (the same predicate on every rank), and for
        a rank-shard writer, the save outcome, the shared file written and rank 0's committed cursor reach every rank
        in one broadcast; every rank adopts the cursor, and a successful write runs the matched shard hook. A failure
        is agreed at :meth:`settle`.
        """
        mgr, dist_ctx = self.ckpt_mgr, self.dist_ctx
        self.algo.prepare_checkpoint()
        self._pending_update = update
        threshold_due = mgr.save_interval_transitions is not None and mgr.periodic_due(update)
        if dist_ctx.is_rank0:
            try:
                revision = mgr.selection_revision
                path = mgr.step(
                    update,
                    dict(metrics),
                    self.algo,
                    train_loop_state=self.train_loop_state(loop_state),
                )
                if on_saved is not None:
                    on_saved(path, mgr.selection_revision != revision)
            except BaseException as error:
                if dist_ctx.world_size == 1:
                    raise
                self._pending_error = error
        if not (threshold_due or self.algo.writes_rank_shards):
            return
        # a rank-0 save failure must not send rank 0 to failure agreement while its peers enter the shard hook
        outcome = self._broadcast(
            (self._pending_error is not None, mgr.written_path, mgr.committed_cursor)
            if dist_ctx.is_rank0
            else None
        )
        save_failed, written, cursor = outcome
        if threshold_due and not dist_ctx.is_rank0:
            mgr.adopt_committed_cursor(cursor)
        if self.algo.writes_rank_shards and not save_failed and written is not None:
            try:
                self._commit_rank_shards(update + 1, written)
            except BaseException as error:
                if dist_ctx.world_size == 1:
                    raise
                self._pending_error = self._pending_error or error

    def _commit_rank_shards(self, generation: int, shared_path: str) -> None:
        """Every rank's shards for the shared file rank 0 just wrote, voted, then retention on every rank.

        The vote stops retention everywhere when any rank's hook failed after its last collective: the previous
        generation stays resumable.
        """
        status, detail, local_error = PhaseStatus.OK, "", None
        try:
            self.algo.rank_shard_checkpoint(
                generation, shared_path if self.dist_ctx.is_rank0 else None
            )
        except BaseException as error:
            if not self._distributed:
                raise
            status, detail, local_error = (
                PhaseStatus.ERROR,
                f"{type(error).__name__}: {error}",
                error,
            )
        self._vote(f"rank shard checkpoint generation {generation}", status, detail, local_error)
        self._retain(generation)

    def _retain(self, generation: int) -> None:
        """Rank 0 prunes the shared files; every rank then prunes its own shards to the generations whose shared file
        is still present (read back after pruning). ``keep_last=0`` keeps every generation and prunes nothing."""
        if self.ckpt_mgr.keep_last <= 0:
            return
        kept, local_error = None, None
        if self.dist_ctx.is_rank0:
            try:
                kept = self.ckpt_mgr.prune_periodic()
            except BaseException as error:
                if not self._distributed:
                    raise
                local_error = error
        kept, failure = self._broadcast(
            (kept, None if local_error is None else f"{type(local_error).__name__}: {local_error}")
            if self.dist_ctx.is_rank0
            else None
        )
        if local_error is not None:
            raise local_error
        if failure is not None:
            raise RuntimeError(
                f"checkpoint retention after generation {generation} failed on rank 0: {failure}"
            )
        status, detail, local_error = PhaseStatus.OK, "", None
        try:
            self.algo.prune_rank_shards(list(kept))
        except BaseException as error:
            if not self._distributed:
                raise
            status, detail, local_error = (
                PhaseStatus.ERROR,
                f"{type(error).__name__}: {error}",
                error,
            )
        self._vote(
            f"rank shard retention after generation {generation}", status, detail, local_error
        )

    # ── end of training ────────────────────────────────────────────────────

    def final(
        self,
        completed_epoch: int,
        loop_state: Mapping[str, Any] | None = None,
        *,
        saving: bool = True,
        completed: bool = True,
        on_saved: SaveCallback | None = None,
    ) -> str | None:
        """The terminal save on every rank: rank 0 writes, the outcome is agreed before the shard hook, the hook runs
        only for a newly written file, and the completion marker is written last, only when ``completed``.

        Returns:
            The terminal checkpoint path on rank 0 when ``saving``; ``None`` elsewhere.
        """
        mgr, dist_ctx = self.ckpt_mgr, self.dist_ctx
        shards = self.algo.writes_rank_shards
        if saving:
            self.algo.prepare_checkpoint()
        final_path = None
        with self._phase("final checkpoint"):
            final_error: BaseException | None = None
            if dist_ctx.is_rank0 and saving:
                try:
                    # A resumed completed run still needs its marker in the new directory.
                    revision = mgr.selection_revision
                    final_path = mgr.save_final(
                        completed_epoch,
                        self.algo,
                        train_loop_state=self.train_loop_state(loop_state),
                    )
                    if on_saved is not None:
                        on_saved(final_path, mgr.selection_revision != revision)
                except BaseException as error:
                    if not self._distributed or not shards:
                        raise  # the enclosing phase agrees the failure (no matched hook follows)
                    final_error = error
            if saving and shards:
                # agree the final write outcome on every rank BEFORE the matched shard hook
                if self._distributed:
                    self._agree("final checkpoint write", final_error)
                # save_final hands back the last periodic file when the run ended on a save boundary: its shards are
                # committed and nothing new was written, so the hook runs only for a new file
                final_written = self._broadcast(mgr.written_path if dist_ctx.is_rank0 else None)
                if final_written is not None:
                    # raises on every rank when any rank's hook failed: the marker below is never written
                    self._commit_rank_shards(completed_epoch, final_written)
            if dist_ctx.is_rank0 and saving and completed:
                # completion is published LAST, after the shards committed; rank 0's save_final above
                # returned the path or raised
                assert final_path is not None
                mgr.mark_complete(final_path)
        return final_path
