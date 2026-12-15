"""Sync training loop + post-setup orchestration.

Two layers:

- :func:`default_train_loop` — the canonical inner loop (collector iter
  + ``algo.update`` + log + ckpt).
- :func:`run_sync_training` — the surrounding orchestration that's
  shared by training scripts: log dir
  creation, checkpoint manager, logger stack, optional metadata callback,
  weight broadcast, gc, resume, ``default_train_loop``, ``env.close()``.

Caller is responsible for everything *before* algo construction
(distributed context, seeding, env creation, algo creation).  Everything
*after* construction lives in :func:`run_sync_training`.

For async actor/learner architectures (e.g. dex-scale's distributed GPU
buffer with separate worker processes), implement the loop directly —
see ``dex_scale.agents.dex_rl.learner.DexRLPPOLearner.run`` for the async
variant.  This module assumes a synchronous collector that yields a
horizon at a time on the same process.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch

from dex_rl.utils.cleanup import close_on_exit
from dex_rl.utils.distributed import distributed_phase
from dex_rl.utils.logger import build_metrics_from_collector
from dex_rl.utils.training_control import (
    CheckpointSelectionStore,
    ControlResult,
    RolloutInfo,
    StopAction,
    TrainingControlDriver,
    TrainingController,
)


def write_wandb_run_sidecar(run_dir: str) -> Optional[str]:
    """Write ``wandb:entity/project/run_id`` to ``<run_dir>/wandb_run.txt``.

    Format matches :func:`resolve_checkpoint` so downstream tools (CI
    student phase, ``policy add``) can pass the file's contents verbatim
    as ``--teacher_ckpt``. Returns ``None`` when no wandb run is active.
    """
    import wandb as _wandb

    if _wandb.run is None:
        return None
    ref = f"wandb:{_wandb.run.entity}/{_wandb.run.project}/{_wandb.run.id}"
    with open(os.path.join(run_dir, "wandb_run.txt"), "w") as f:
        f.write(ref + "\n")
    return ref


if TYPE_CHECKING:
    from dex_rl.config import TrainingRunConfig
    from dex_rl.core.algorithm import Algorithm
    from dex_rl.core.collector import Collector
    from dex_rl.utils.checkpoint import (
        BestCheckpointPolicy,
        CheckpointAttachmentWriter,
        CheckpointManager,
        TrainingTransitionCounter,
    )
    from dex_rl.utils.checkpoint_coordinator import CheckpointCoordinator
    from dex_rl.utils.distributed import DistributedContext
    from dex_rl.utils.evaluation import EvaluationObserver, EvaluationRunner
    from dex_rl.utils.logger import CompositeLogger, PrintLogger, WandbConfig
    from dex_rl.utils.recovery import OwnRunRecovery


def run_periodic_evaluation(
    runner: "EvaluationRunner",
    collector: "Collector",
    duration_steps: int,
    episode_length_steps: int,
    dist_ctx: "DistributedContext",
    *,
    training_epoch: int,
    observer: "EvaluationObserver | None" = None,
) -> dict[str, float]:
    """Run and aggregate a play-mode evaluation segment."""
    max_env_steps = duration_steps * collector.num_envs
    # Evaluation and recorder callbacks are local; agree their failures before
    # any peer starts the metric reductions below.
    with distributed_phase(dist_ctx, "periodic evaluation segment"):
        try:
            if observer is not None:
                observer.before_evaluation(training_epoch=training_epoch)
            result = runner.run(
                max_env_steps=max_env_steps,
                progress_callback=(observer.after_env_step if observer is not None else None),
            )
            if observer is not None:
                observer.after_evaluation(
                    training_epoch=training_epoch,
                    result=result,
                )
        finally:
            collector.reset()

    metrics: dict[str, float] = {
        "Eval/duration_episodes": duration_steps / episode_length_steps,
        "Eval/env_steps_per_env": duration_steps,
        "Eval/Perf/fps": dist_ctx.mean_scalar(
            result.env_steps / max(result.elapsed_seconds, 1.0e-9)
        ),
    }
    global_episode_count = dist_ctx.sum_scalar(float(len(result.episode_returns)))
    if global_episode_count > 0:
        metrics["Eval/Env/ep_rew_mean"] = (
            dist_ctx.sum_scalar(sum(result.episode_returns)) / global_episode_count
        )
        metrics["Eval/Env/ep_len_mean"] = (
            dist_ctx.sum_scalar(sum(result.episode_lengths)) / global_episode_count
        )
    for key in dist_ctx.union_strings(result.info_sums):
        global_count = dist_ctx.sum_scalar(float(result.info_counts.get(key, 0)))
        if global_count <= 0:
            raise RuntimeError(f"Evaluation info key {key!r} has no values across ranks")
        global_sum = dist_ctx.sum_scalar(result.info_sums.get(key, 0.0))
        metrics[f"Eval/Info/{key}"] = global_sum / global_count
    return metrics


def _any_rank_hit_score(dist_ctx: "DistributedContext", ep_rew: float, score_to_win: float) -> bool:
    """Collective stop verdict: a rank-local break would leave its peers blocked in the next collective."""
    hit = not math.isnan(ep_rew) and ep_rew >= score_to_win
    return dist_ctx.any_bool(hit)


def _build_update_metrics(
    logs: dict[str, float | None],
    collector: Collector,
    dt: float,
    world_size: int,
    update: int,
    control: TrainingControlDriver | None,
    result: ControlResult | None,
) -> dict[str, float]:
    """Validate local learner outputs and merge owned metrics before agreement."""
    # Surface NaN/Inf losses immediately rather than letting
    # training continue with garbage gradients. ``algo.update``
    # has already done the optimizer step by this point — once
    # weights are NaN there's no recovery, so fail every rank
    # before any later training-loop collective.
    for k, v in logs.items():
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv):
            raise RuntimeError(
                f"Non-finite loss at update {update}: "
                f"{k}={fv}. Full logs: "
                f"{ {k2: float(v2) for k2, v2 in logs.items() if v2 is not None} }. "
                f"This usually means: blown-up advantages "
                f"(check normalize_value / value-loss clipping), "
                f"reward explosion (check shaping), or AMP "
                f"underflow (try amp=False)."
            )
    metrics = build_metrics_from_collector(logs, collector, dt, world_size)
    if control is not None:
        control.merge_metrics(metrics, result)
    return metrics


def default_train_loop(
    collector: "Collector",
    algo: "Algorithm",
    dist_ctx: "DistributedContext",
    exp: "TrainingRunConfig",
    start_update: int,
    print_logger: "PrintLogger | None",
    logger: "CompositeLogger",
    ckpt_mgr: "CheckpointManager",
    evaluation_runner: "EvaluationRunner | None" = None,
    evaluation_observer: "EvaluationObserver | None" = None,
    train_loop_state: dict[str, Any] | None = None,
    training_controller: "TrainingController | None" = None,
    checkpoint_selection_store: CheckpointSelectionStore | None = None,
    transition_counter: "TrainingTransitionCounter | None" = None,
    checkpoint_coordinator: "CheckpointCoordinator | None" = None,
) -> None:
    """Iterate the collector, run ``algo.update`` per horizon, log + checkpoint.

    Args:
        collector:    Iterable yielding horizons (each iteration = one rollout).
        algo:         Algorithm with ``.update()``, ``.close()`` methods.
        dist_ctx:     Distributed context (provides ``world_size``, ``is_rank0``).
        exp:          Resolved ``TrainingRunConfig``.
        start_update: First update index (non-zero on resume).
        print_logger: Optional :class:`PrintLogger` (rank-0 only; ``None`` else).
        logger:       :class:`CompositeLogger` (no-op on non-rank-0).
        ckpt_mgr:     :class:`CheckpointManager` for periodic + best saves.
        evaluation_runner: Shared play-mode runner. Required when periodic
            evaluation is configured.
        evaluation_observer: Optional side-effect observer for evaluation
            segments, such as observation-video recording.
        training_controller: Optional all-rank controller returning metrics and
            an explicit continue/stop-with-save/stop-without-save decision.
        checkpoint_selection_store: Optional storage for checkpoint selection
            history independent of learner restoration.
        transition_counter: The loop-owned training-transition count behind
            ``save_interval_transitions`` (set only when the algorithm's
            ``global_transitions()`` returns ``None``): advanced by each update's collected
            transitions and carried in every checkpoint's training-loop state.
        checkpoint_coordinator: The protocol around ``ckpt_mgr``, already agreed across ranks
            (:meth:`~dex_rl.utils.checkpoint_coordinator.CheckpointCoordinator.agree_startup`) by the
            caller. When omitted, the loop builds one from ``ckpt_mgr``, ``algo``, ``dist_ctx`` and
            ``transition_counter`` and runs the startup agreement itself before the first rollout.
    """
    from dex_rl.utils.checkpoint_coordinator import CheckpointCoordinator

    if algo.writes_rank_shards and (training_controller is not None or checkpoint_selection_store is not None):
        # both observe a checkpoint on rank 0 before its rank shards are committed
        raise ValueError(
            f"{type(algo).__name__} writes rank shards; a training_controller or checkpoint_selection_store "
            "would see a checkpoint before its shards commit, which this loop does not support"
        )
    if checkpoint_coordinator is None:
        coordinator = CheckpointCoordinator(
            ckpt_mgr, algo, dist_ctx, transition_counter=transition_counter
        )
        coordinator.agree_startup()  # a supplied coordinator is its host's to agree
    else:
        coordinator = checkpoint_coordinator
    samples = collector.rollout_horizon * collector.num_envs * dist_ctx.world_size
    total_steps = start_update * samples
    evaluation = exp.evaluation
    evaluation_schedule = exp.evaluation_schedule
    if evaluation.enabled and evaluation_schedule is None:
        raise ValueError("evaluation_schedule is required when evaluation.enabled=true")
    if evaluation.enabled and evaluation_runner is None:
        raise ValueError("evaluation_runner is required when evaluation.enabled=true")
    if not evaluation.enabled and evaluation_observer is not None:
        raise ValueError("evaluation_observer requires evaluation.enabled=true")
    if (
        evaluation.enabled
        and evaluation.video.enabled
        and dist_ctx.is_rank0
        and evaluation_observer is None
    ):
        raise ValueError("evaluation.video.enabled=true requires an evaluation_observer")
    early_stop = None
    if evaluation.enabled and evaluation.early_stop is not None:
        from dex_rl.utils.early_stop import EarlyStopMonitor

        early_stop = EarlyStopMonitor(evaluation.early_stop, reduce_scalar=dist_ctx.mean_scalar)
        if train_loop_state and "early_stop" in train_loop_state:
            early_stop.load_state_dict(train_loop_state["early_stop"])

    def loop_state() -> dict[str, Any] | None:
        # Rides in every checkpoint so a resume keeps the plateau evidence (the coordinator adds its own keys).
        return {"early_stop": early_stop.state_dict()} if early_stop is not None else None

    def after_periodic_save(path: str | None, selection_changed: bool) -> None:
        if control is not None and path is not None:
            control.after_checkpoint(path, completed_epoch)
        if checkpoint_selection_store is not None and selection_changed:
            checkpoint_selection_store.persist(ckpt_mgr.selection_state())

    def after_final_save(path: str | None, selection_changed: bool) -> None:
        if checkpoint_selection_store is not None and selection_changed:
            checkpoint_selection_store.persist(ckpt_mgr.selection_state())
    if evaluation.enabled:
        assert evaluation_schedule is not None
        completed_evaluations = evaluation_schedule.count_through(start_update)
        evaluation_samples = (
            evaluation_schedule.duration_steps * collector.num_envs * dist_ctx.world_size
        )
        total_steps += completed_evaluations * evaluation_samples

    if dist_ctx.is_rank0:
        from dex_rl.algos.registry import get_algorithm_config_family

        if get_algorithm_config_family(exp.algorithm) == "dagger":
            ac = exp.algo_cfg.get("actor_coef", 0)
            mode = "Pure BC" if ac == 0 else f"BC+RL (actor_coef={ac})"
            print(
                f"\nMode: {mode}  |  BC loss: {exp.algo_cfg.get('bc_loss_type')}  |  "
                f"BC weight: {exp.algo_cfg.get('bc_weight')}"
            )
        print(f"Samples/update: {samples:,}\n")

    completed_epoch = start_update
    already_complete = start_update >= exp.num_updates
    action = StopAction.CONTINUE
    control = (
        TrainingControlDriver(training_controller, dist_ctx)
        if training_controller is not None else None
    )
    training_failed = False
    if training_controller is not None:
        collector.collect_completed_episode_extras = True
    try:
        if already_complete and dist_ctx.is_rank0:
            print(
                f"[resume] Checkpoint already completed {start_update} updates "
                f"(configured limit: {exp.num_updates}); no rollout is required."
            )
        # Restored pending threshold/final events run BEFORE any further collection (every rank, same point; the
        # algorithm's ordered evaluation phase owns the collectives); an already-complete resume still re-exports.
        with distributed_phase(dist_ctx, "drain pending schedule"):
            algo.drain_pending_schedule(final=already_complete)
        updates = () if already_complete else enumerate(collector, start=start_update)
        for update, _ in updates:
            # Collection may itself use collectives. Even a rank with a save
            # error must finish this rollout before agreeing checkpoint failure.
            coordinator.settle()
            ep_rew = collector.mean_episode_reward
            reached_update_limit = update >= exp.num_updates - 1
            score_to_win = getattr(exp, "score_to_win", None)
            reached_score = (
                _any_rank_hit_score(dist_ctx, ep_rew, score_to_win)
                if score_to_win is not None else False
            )
            native_terminal = reached_update_limit or reached_score
            result = None
            if control is not None:
                result = control.after_rollout(
                    lambda: RolloutInfo(
                        update=update,
                        training_env_steps=update * samples,
                        completed_episode_count=collector.completed_episode_count,
                        completed_episode_extras=collector.completed_episode_extras,
                    ),
                    native_terminal=native_terminal,
                )

            # An algorithm failure may leave peers inside DDP; no different
            # collective is safe until all algorithm-owned collectives finish.
            t0 = time.perf_counter()
            logs = algo.update()
            dt = time.perf_counter() - t0
            completed_epoch = update + 1
            coordinator.advance(samples)   # before the cadence predicate reads T
            evaluate = evaluation.enabled and evaluation_schedule.is_scheduled(completed_epoch)
            total_steps += samples
            stop_reason = None
            if evaluate:
                with distributed_phase(dist_ctx, f"post-update validation {update}"):
                    metrics = _build_update_metrics(
                        logs, collector, dt, dist_ctx.world_size, update, control, result
                    )
                assert evaluation_runner is not None
                if dist_ctx.is_rank0:
                    print(
                        f"[eval] after epoch {completed_epoch}: collecting "
                        f"{evaluation_schedule.duration_episodes:g} episode lengths "
                        f"({evaluation_schedule.duration_steps} steps per env)"
                    )
                metrics.update(
                    run_periodic_evaluation(
                        evaluation_runner,
                        collector,
                        evaluation_schedule.duration_steps,
                        evaluation_schedule.episode_length_steps,
                        dist_ctx,
                        training_epoch=completed_epoch,
                        observer=evaluation_observer,
                    )
                )
                total_steps += (
                    evaluation_schedule.duration_steps * collector.num_envs * dist_ctx.world_size
                )
                if dist_ctx.is_rank0:
                    summary = {
                        key: value
                        for key, value in metrics.items()
                        if (key.startswith("Eval/Info/") or key.startswith("Eval/Env/"))
                    }
                    print(f"[eval] complete: {summary}")
                if early_stop is not None:
                    local_reason = early_stop.observe(
                        completed_epoch, algo.prepare_early_stop_metrics(metrics))
                    # Every rank saw the same reduced inputs, so the verdicts
                    # agree; the reduced vote guarantees the exit is joint
                    # even if they ever did not — no rank may leave alone.
                    votes = dist_ctx.sum_scalar(1.0 if local_reason is not None else 0.0)
                    if votes > 0.0:
                        stop_reason = local_reason or "another rank's evaluation plateaued"
            native_terminal = native_terminal or stop_reason is not None
            with distributed_phase(dist_ctx, f"post-update processing {update}"):
                if not evaluate:
                    metrics = _build_update_metrics(
                        logs, collector, dt, dist_ctx.world_size, update, control, result
                    )
                if stop_reason is not None and not reached_update_limit:
                    metrics["Train/early_stopped"] = 1.0
                metrics["Perf/env_steps"] = total_steps
                action = TrainingControlDriver.resolve_action(
                    result, native_terminal=native_terminal
                )
                if print_logger is not None:
                    print_logger.log(metrics, update)
                logger.log(metrics, update)
                checkpoint_due = (
                    action != StopAction.STOP_WITHOUT_SAVE
                    and ckpt_mgr.prepare_step(update, metrics)
                )

            if checkpoint_due:
                coordinator.periodic(update, metrics, loop_state(), on_saved=after_periodic_save)
            if native_terminal:
                if stop_reason is not None and not reached_update_limit and dist_ctx.is_rank0:
                    print(f"[early_stop] {stop_reason} — stopping after update {update}.")
                if reached_score and dist_ctx.is_rank0:
                    print(
                        f"[score_to_win] mean episode reward "
                        f"{ep_rew:.3f} >= target {score_to_win} — "
                        f"stopping after update {update}."
                    )
            if native_terminal or action != StopAction.CONTINUE:
                break

        # Terminal stops and exhausted iterators have no next rollout to drain.
        coordinator.settle()
        saving = action != StopAction.STOP_WITHOUT_SAVE
        coordinator.final(completed_epoch, loop_state(), saving=saving, completed=saving, on_saved=after_final_save)

    except BaseException as error:
        training_failed = True
        if isinstance(error, KeyboardInterrupt):
            print("\nInterrupted — shutting down cleanly...")
        raise
    finally:
        cleanup_error: BaseException | None = None
        # A failing closer must not strand later resources or hide the training
        # error. Teardown cannot introduce collectives: a peer may be unwinding.
        for name, resource in (
            ("training controller", training_controller),
            ("evaluation observer", evaluation_observer),
            ("collector", collector),
            ("algorithm", algo),
            ("logger", logger),
            ("distributed context", dist_ctx),
        ):
            if resource is None:
                continue
            try:
                resource.close()
            except BaseException as error:
                logging.getLogger(__name__).exception("Failed to close %s", name)
                if cleanup_error is None:
                    cleanup_error = error
        print(f"Done. Total env steps: {total_steps:,}")
        if cleanup_error is not None and not training_failed:
            raise cleanup_error


def run_sync_training(
    *,
    env: Any,
    algo: "Algorithm",
    collector: "Collector",
    exp: Any,  # any object exposing TrainingRunConfig-shaped fields
    dist_ctx: "DistributedContext",
    args: Any,  # argparse.Namespace-like (reads .resume + logger flags)
    log_dir_root: str = "logs/dex_rl",
    yaml_logging: Optional[dict] = None,
    wandb: Optional["WandbConfig"] = None,
    wandb_config_sections: dict[str, dict[str, Any]] | None = None,
    on_save_metadata: Optional[Callable[[str, "CompositeLogger"], None]] = None,
    checkpoint_attachment_writer: "CheckpointAttachmentWriter | None" = None,
    evaluation_observer: "EvaluationObserver | None" = None,
    training_controller: "TrainingController | None" = None,
    checkpoint_selection_store: CheckpointSelectionStore | None = None,
    print_arch: bool = True,
    best_policy: Optional["BestCheckpointPolicy"] = None,
    own_run: "OwnRunRecovery | None" = None,
) -> None:
    """Standard post-setup orchestration: log dir, ckpt mgr, loggers,
    optional metadata callback, broadcast, resume, train loop, env close.

    Shared wiring for training scripts;
    extract once so callers only own their config + env + algo construction.

    Args:
        env, algo, collector: standard inputs.  ``algo`` may have optional
            ``critic`` / ``aux_heads`` attributes; broadcast skips
            ``None`` values.
        exp: object with ``experiment_name``, ``num_envs``, ``num_updates``,
            ``algorithm``, ``algo_cfg``, ``save_interval``, ``save_best_after``,
            and ``to_dict()`` — :class:`dex_rl.config.TrainingRunConfig`
            satisfies this; custom run configs provide the same interface.
        dist_ctx: :class:`DistributedContext`.  Single-GPU is fine —
            ``broadcast_weights`` is a no-op when ``world_size == 1``.
        args: argparse namespace.  Reads ``args.resume`` plus the logger
            flags from :func:`add_logger_args` (``--wandb``, ``--no-print``,
            etc.) when constructing logger configs.
        log_dir_root: where to create the run dir, e.g. ``"logs/dex_rl"``.
        yaml_logging: optional dict matching the ``logging:`` block of a
            YAML config — sub-keys ``print``, ``tensorboard``, ``wandb``
            seed each :class:`PrintConfig` / :class:`TensorboardConfig` /
            :class:`WandbConfig`.  CLI flags override.
        wandb: legacy escape hatch — if set, replaces the wandb config
            built from ``args`` + ``yaml_logging``.  Prefer letting
            :func:`loggers_from_args` build it from CLI/YAML.
        wandb_config_sections: Resolved ``agent`` and ``env`` snapshots added
            alongside dex-rl's legacy root fields.
        on_save_metadata: optional rank-0 callback after
            ``ckpt_mgr.save_metadata`` runs.  Signature:
            ``(run_dir: str, logger: CompositeLogger) -> None``.
        checkpoint_attachment_writer: Optional rank-0 callback invoked after
            each checkpoint is written. It writes paired files and returns
            their ``{suffix: path}`` mapping for copying, upload, and pruning.
        evaluation_observer: Optional observer initialized with the final run
            directory and invoked only during scheduled evaluation segments.
        training_controller: Optional controller initialized on every rank. It also
            supplies/restores namespaced checkpoint state for the host env.
        checkpoint_selection_store: Optional external checkpoint selection
            history, loaded and persisted on rank zero.
        print_arch: print the policy architecture summary on rank 0.
        best_policy: optional :class:`BestCheckpointPolicy` defining "best"
            (score + optional per-bucket grouping). Takes precedence over
            the ``exp.best_selector`` name; defaults to highest mean reward.
        own_run: what :func:`dex_rl.utils.recovery.recover_own_run` returned; required
            when ``args.resume_own_wandb_run`` is set. Its identity must be the logger's,
            and every rank must have recovered the same bundle (agreed before the resume).
    """
    from dex_rl.utils.checkpoint import (
        BestCheckpointPolicy,
        CheckpointManager,
        get_best_selector,
        make_log_dir,
        resolve_checkpoint,
    )
    from dex_rl.utils.checkpoint_coordinator import CheckpointCoordinator, make_transition_counter
    from dex_rl.utils.logger import (
        PrintConfig,
        TensorboardConfig,
        WandbConfig,
        effective_run_identity,
        make_loggers,
        print_architecture,
        with_runtime_metadata,
    )

    y = yaml_logging or {}
    wandb_cfg = wandb if wandb is not None else WandbConfig.from_args(args, y.get("wandb"))
    if getattr(args, "resume_own_wandb_run", False) and own_run is None:
        raise ValueError(
            "--resume_own_wandb_run is set but the host passed no own_run: call "
            "dex_rl.utils.recovery.recover_own_run(args, exp) before reading args.resume "
            "and pass its result, or the flag would be silently ignored."
        )
    if own_run is not None and effective_run_identity(wandb_cfg) != own_run.identity:
        raise ValueError(
            f"own-run recovery resolved {own_run.identity.ref}, but the logger resolves "
            f"{effective_run_identity(wandb_cfg).ref}; own-run recovery reads the command line "
            "alone, so put the W&B settings there."
        )
    if own_run is not None and dist_ctx.is_distributed:
        # Every rank looks its bundle up on its own, so a save landing between two lookups can leave one
        # rank resuming (the resume phase's collectives) and another not; agree before either branch.
        recovered = dist_ctx.all_gather_object(own_run.restored)
        if any(r != recovered[0] for r in recovered):
            raise RuntimeError(
                f"own-run recovery: ranks recovered different bundles (by rank, \"<update>:<manifest digest>\" "
                f"or None): {recovered}; a save landed between their lookups, so relaunch."
            )

    # ── Logging ──────────────────────────────────────────────────────────
    print_logger = None
    logger = None
    with distributed_phase(dist_ctx, "local logging setup"):
        run_dir, nn_dir = make_log_dir(log_dir_root, exp.experiment_name)
        # Resolve the "best" selection policy: explicit arg > config (dict
        # → BestCheckpointPolicy.from_dict; str → registered name) > default
        # (highest mean reward, global bucket).
        if best_policy is None:
            sel = getattr(exp, "best_selector", None)
            if isinstance(sel, dict):
                best_policy = BestCheckpointPolicy.from_dict(sel)
            elif isinstance(sel, str):
                best_policy = get_best_selector(sel)
        # An algorithm-owned transition count keeps precedence; otherwise an opt-in transition cadence uses the loop's.
        transitions_provider, transition_counter = make_transition_counter(algo, exp.save_interval_transitions)
        ckpt_mgr = CheckpointManager(
            nn_dir,
            exp.experiment_name,
            save_interval=exp.save_interval,
            save_interval_transitions=exp.save_interval_transitions,
            transitions_provider=transitions_provider,
            save_best_after=exp.save_best_after,
            save_best=exp.save_best,
            keep_last=getattr(exp, "save_keep_last", 1),
            # with rank shards, older files are pruned only after the new generation's shards commit
            prune_on_save=not algo.writes_rank_shards,
            best_policy=best_policy,
            checkpoint_attachment_writer=checkpoint_attachment_writer,
            extra_state_provider=(
                training_controller.checkpoint_extra_state if training_controller is not None else None
            ),
        )
        print_logger, logger = make_loggers(
            exp,
            run_dir,
            dist_ctx,
            print_cfg=PrintConfig.from_args(args, y.get("print")),
            tb_cfg=TensorboardConfig.from_args(args, y.get("tensorboard")),
            wandb_cfg=wandb_cfg,
            wandb_config_sections=wandb_config_sections,
        )
        ckpt_mgr.set_logger(logger)
        coordinator = CheckpointCoordinator(ckpt_mgr, algo, dist_ctx, transition_counter=transition_counter)

    control = (
        TrainingControlDriver(training_controller, dist_ctx)
        if training_controller is not None else None
    )
    if control is not None:
        control.start(run_dir)
    with distributed_phase(dist_ctx, "logging/lifecycle setup"):
        if dist_ctx.is_rank0 and checkpoint_selection_store is not None:
            checkpoint_state = checkpoint_selection_store.load()
            if checkpoint_state is not None:
                ckpt_mgr.restore_selection_state(checkpoint_state)
        if dist_ctx.is_rank0:
            ref = write_wandb_run_sidecar(run_dir)
            if ref is not None:
                print(f"[training] wandb ref: {ref}")

            # save_metadata writes ``configs/dex_rl_exp.yaml`` *and* mirrors
            # it through ``ckpt_mgr._logger`` (set above) — no separate
            # ``logger.save_file`` needed here.
            ckpt_mgr.save_metadata(with_runtime_metadata(
                exp.to_dict(),
                world_size=dist_ctx.world_size,
                num_envs_per_process=exp.num_envs,
            ))
            if on_save_metadata is not None:
                on_save_metadata(run_dir, logger)
            if evaluation_observer is not None:
                evaluation_observer.start(run_dir)
            if print_arch:
                algo_cfg = getattr(exp, "algo_cfg", {}) or {}
                obs_shape = algo_cfg.get("obs_shape") or ()
                action_shape = algo_cfg.get("action_shape") or ()
                critic_shape = algo_cfg.get("critic_obs_shape") or ()
                print_architecture(
                    algo.policy,
                    critic=algo.critic,
                    aux_heads=algo.aux_heads,
                    num_envs=exp.num_envs,
                    obs_dim=obs_shape[0] if obs_shape else 0,
                    act_dim=action_shape[0] if action_shape else 0,
                    critic_obs_dim=critic_shape[0] if critic_shape else 0,
                    losses=getattr(algo, "losses", None),
                    exploration=getattr(algo, "exploration", None),
                )
    assert logger is not None

    # ── Train ────────────────────────────────────────────────────────────
    bcast_args = [algo.policy]
    if algo.critic is not None:
        bcast_args.append(algo.critic)
    if algo.aux_heads is not None:
        bcast_args.append(algo.aux_heads)
    dist_ctx.broadcast_weights(*bcast_args)

    gc.collect()
    if "cuda" in str(dist_ctx.device):
        torch.cuda.empty_cache()

    start_update = 0
    train_loop_state: dict[str, Any] = {}
    resuming = bool(getattr(args, "resume", None))
    if resuming:
        from dex_rl.utils.checkpoint import EXTRA_STATE_KEY

        # The coordinator restores in the protocol's order (loop state, file, shard preflight, learner, shard,
        # transition count, cadence cursor); the host (controller) restoration and its update rebase follow.
        resumed = coordinator.resume(
            args.resume, resolve=lambda ref: resolve_checkpoint(ref, dist_ctx=dist_ctx)
        )
        start_update, train_loop_state = resumed.start_update, resumed.train_loop_state
        if control is not None:
            with distributed_phase(dist_ctx, "checkpoint host restore"):
                training_controller.restore_checkpoint_extra_state(resumed.state.get(EXTRA_STATE_KEY))
            start_update = control.resume_update(start_update)
    coordinator.agree_startup(restored=own_run.restored if own_run is not None else None)
    if resuming and dist_ctx.is_rank0:
        print(f"[resume] Resuming from update {start_update}")

    evaluation_runner = None
    with distributed_phase(dist_ctx, "evaluation runner setup"):
        if exp.evaluation.enabled:
            from dex_rl.utils.distributed import unwrap_ddp
            from dex_rl.utils.evaluation import EvaluationRunner
            from dex_rl.utils.policy_runtime import PolicyRuntime

            runtime = PolicyRuntime(
                unwrap_ddp(algo.policy),
                device=exp.device,
                num_envs=exp.num_envs,
                clip_observations=exp.clip_observations,
                clip_actions=exp.clip_actions,
            )
            evaluation_runner = EvaluationRunner(
                runtime,
                collector.env,
                num_envs=exp.num_envs,
                device=exp.device,
                camera_observation_steps=(
                    exp.evaluation.video.num_timesteps_to_record
                    if dist_ctx.is_rank0
                    and exp.evaluation.video.enabled
                    and exp.evaluation.video.type == "observations"
                    and exp.evaluation.video.observations.render_every_step
                    else 0
                ),
            )

    with close_on_exit(env, name="environment"):
        default_train_loop(
            collector,
            algo,
            dist_ctx,
            exp,
            start_update,
            print_logger,
            logger,
            ckpt_mgr,
            evaluation_runner,
            evaluation_observer if dist_ctx.is_rank0 else None,
            train_loop_state=train_loop_state,
            training_controller=training_controller,
            checkpoint_selection_store=checkpoint_selection_store,
            transition_counter=transition_counter,
            checkpoint_coordinator=coordinator,
        )
