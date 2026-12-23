"""Algorithm ABC — the training interface.

An algorithm reads from a buffer and runs training updates; the collector
handles rollout independently. Subclasses register via
:func:`dex_rl.algos.registry.register_algorithm` and expose :meth:`setup`
and :meth:`build_policy`.

Beyond the abstract interface this holds the update machinery concrete algos
share — minibatch iteration over the buffer, per-window BPTT state save/restore,
the analytical-KL snapshot/compute, and the critic + recurrent buffer
wiring — so a new algorithm inherits it rather than re-deriving it. Subclasses
supply the resolved training knobs these methods read and override
``update`` / ``build_loss_context`` / ``register_losses``.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional

import torch
from torch import Tensor

from dex_rl.core.buffer import fresh_rows
from dex_rl.core.modification import Modification
from dex_rl.core.optimizer_step import OptimizerStep, bind_optimizer_steps, optimizer_step_specs
from dex_rl.core.planner import MinibatchPlanner, build_planner, extract_planner_metadata
from dex_rl.core.reward_statistics import RewardStatisticsSource
from dex_rl.core.step_runner import StepRunner
from dex_rl.core.types import (
    CRITIC_OBS_BUS_KEY,
    CRITIC_OBS_KEY,
    LearnerRecord,
    TensorSpec,
    WindowMode,
    rnn_state_key,
    validate_window_mode,
)
from dex_rl.utils.amp import needs_grad_scaler
from dex_rl.utils.checkpoint import TrackedCheckpoint
from dex_rl.utils.distributed import distributed_phase
from dex_rl.utils.metrics import MetricAccumulator
from dex_rl.utils.microbatch import (
    check_micro_batches_cut,
    merge_part_metrics,
    micro_batch_samples,
    split_minibatch,
)
from dex_rl.utils.optim import restore_optimizer_state
from dex_rl.utils.running_norm import (
    advance_obs_stats,
    collect_running_norms,
    merge_running_norms_across_ranks,
    skipped_batches,
)

_log = logging.getLogger(__name__)


def _trainable_blocks(module) -> list:
    """Names of blocks with at least one grad-enabled param."""
    # ``module`` is any network the algorithm wraps: a graph policy / critic (with ``blocks``)
    # or a plain nn.Module such as an exploration predictor (without), hence the default.
    return [n for n, b in getattr(module, "blocks", {}).items()
            if any(p.requires_grad for p in b.parameters())]


if TYPE_CHECKING:
    import torch.nn as nn

    from dex_rl.algos.exploration.base import IntrinsicRewardModule
    from dex_rl.algos.ppo.config import CriticConfig
    from dex_rl.core.buffer import Batch, Buffer
    from dex_rl.core.losses import LossRegistry
    from dex_rl.core.policy import Policy
    from dex_rl.core.replay_sampler import ReplaySampler
    from dex_rl.utils.distributed import DistributedConfig, DistributedContext
    from neural_blocks import BlockGraph


#: Whole-horizon sampling when ``algo_cfg.replay.sampling`` is unset: storage-order
#: FIFO for a rule that frees rows after one read, least-trained-first over a
#: retained pool. PPO and DAgger both point here, so the rule has one owner.
WHOLE_HORIZON_SAMPLING: Mapping[bool, str] = {False: "OldestFirst", True: "LeastTrainedFirst"}


#: The channel a policy step's output carries the pre-step distribution parameters on, for the
#: schedule's writeback to the view (``Algorithm._policy_step`` / ``_after_policy_step``); a metric
#: under this prefix is refused, so a loss metric named like a distribution parameter cannot be
#: mistaken for one.
PRE_STEP_PREFIX = "pre_step/"
#: The channel a critic step's output carries its step context on (the value and its target the
#: optimizer step hands back, for the once-per-update explained variance): a replayed step hands
#: the schedule the last minibatch's through its output, where a host-side stash would keep the
#: captured minibatch's (``Algorithm._critic_step`` / ``_critic_epochs``); a metric under this
#: prefix is refused.
CRITIC_CONTEXT_PREFIX = "critic_context/"


class Algorithm(ABC):
    """Abstract training algorithm. Only required method is ``update()``.

    Class-level ``None`` defaults below widen the contract so hosts read
    them as plain attributes instead of defensive ``getattr``.
    """

    policy: Policy
    # Legacy algorithms act once per control; chunk-capable assemblers declare
    # their resolved geometry explicitly before collection or buffer binding.
    action_chunk_size: int = 1
    decision_horizon: int
    decision_seq_length: int
    obs_clip: float | None
    dist: DistributedContext
    _update_count: int

    def prepare_modification(self, changes: dict[str, Any], *, checkpoint: dict | None = None,
                             restore_training_state: bool = False) -> Modification:
        """Validate without mutation at an update boundary; subclasses opt in."""
        raise ValueError(f"{type(self).__name__} does not support live learner modification")

    def apply_modification(self, modification: Modification) -> None:
        """Apply a prepared change after cohort validation; failure must stop the cohort."""
        raise ValueError(f"{type(self).__name__} does not support live learner modification")

    #: Asymmetric value network; ``None`` for vanilla PPO / pure DAgger BC.
    critic = None

    #: Auxiliary supervision heads (e.g. DAgger depth prediction); ``None`` when unset.
    aux_heads = None

    #: Intrinsic-reward exploration module (RND, …); ``None`` when
    #: ``algo_cfg.exploration`` is absent — the feature does not exist then.
    exploration = None

    #: Lagged target actor — PPO target-anchored surrogates and off-policy
    #: (SAC / MPO) target networks. ``None`` when the algorithm holds no
    #: target actor: vanilla PPO, hard-snap via the fp32 pre-pass, DAgger.
    target_policy: Policy | None = None
    #: The optional intrinsic-reward module (``algo_cfg.exploration``), built by
    #: :meth:`_init_exploration`; ``None`` without the block.
    exploration: "IntrinsicRewardModule | None" = None
    #: The registry ``@optimizer_step(apply_at=...)`` steps sum their losses from; built by the
    #: subclass's ``__init__`` before :meth:`_bind_optimizer_steps`, ``None`` until then.
    losses: "LossRegistry | None" = None
    #: The bound ``@optimizer_step`` objects by name (:meth:`_bind_optimizer_steps`).
    optimizer_steps: Dict[str, OptimizerStep]
    _planner_metadata: dict[str, Tensor] | None = None
    #: Samples per forward of the policy's gradient step (``algo_cfg.micro_batch_size``), read by
    #: the on-policy schedule; ``None`` for an algorithm whose config has no such knob.
    micro_batch_size: int | None = None

    #: Sampling strategy from ``algo_cfg.replay``. Window consumers declare
    #: theirs at construction; whole-horizon consumers choose the default
    #: from the backing's retention rules when binding.
    sampling: "ReplaySampler | None" = None

    consumer_granularity: str = "slot"
    min_draw_span: int = 0
    staleness_tolerant: bool = False
    buffer: "Buffer | None" = None
    obs_clip: float | None



    @property
    def collection_passthrough_keys(self) -> list[str]:
        """Environment fields needed by curiosity in addition to the policy observation group."""
        if self.exploration is None:
            return []
        from dex_rl.algos.exploration.base import exploration_passthrough_keys

        return exploration_passthrough_keys({"exploration": {"obs_specs": self.exploration.obs_specs}})



    def prepare_early_stop_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        """Return metric inputs for a joint early-stop decision."""
        return metrics

    supports_membership_change: bool = False

    @property
    def completed_updates(self) -> int:
        """Training progress at an idle boundary, including checkpoint restoration."""
        return self._update_count


    #: Runs the gradient step eager, with compiled forwards, or recorded (``compile_mode`` /
    #: ``cuda_graph``); built by :meth:`_init_step_runner`. ``None`` for an algorithm that
    #: declares no optimizer steps.
    step_runner: StepRunner | None = None

    @abstractmethod
    def update(self) -> Dict[str, float]:
        """Run one training update. Returns named scalar metrics."""

    def train_on(self, batch: "Batch") -> Dict[str, float]:
        """Train on one acquired batch — the inside of :meth:`update` for
        whole-horizon algorithms. A host that needs the batch after training
        (dex_scale reads ``batch.report``) acquires it and calls this itself."""
        raise NotImplementedError(f"{type(self).__name__} draws its own samples inside update()")

    def prepare_checkpoint(self) -> None:
        """Collect rank-local state before the synchronous rank-0 checkpoint write.

        Every rank calls this at the same checkpoint boundary. Algorithms with
        only replicated training state need no preparation.
        """

    #: Declares rank-local checkpoint state kept beside rank 0's shared file. The checkpoint
    #: coordinator calls :meth:`rank_shard_checkpoint`, :meth:`preflight_rank_shard`,
    #: :meth:`restore_rank_shard` and :meth:`prune_rank_shards` only when this is True; an algorithm
    #: that sets it overrides all four. Shards are bound to the saving run's rank layout: a resume at
    #: a different world size is refused.
    writes_rank_shards: bool = False

    def rank_shard_checkpoint(self, generation: int, shared_path: str | None) -> None:
        """Commit this rank's shards for the shared checkpoint rank 0 just wrote.

        Called on every rank, once per shared file written (``shared_path`` on rank 0,
        ``None`` on the others), after every rank agreed the write succeeded. The hook owns a
        fixed, matched collective sequence and raises the same error on every rank. The loop
        prunes older periodic files only after it returns, and publishes the completion marker
        only after the final call returned on every rank.
        """
        raise NotImplementedError(
            f"{type(self).__name__} sets writes_rank_shards but does not implement rank_shard_checkpoint"
        )

    def preflight_rank_shard(self, resume_path: str, state: Mapping[str, Any], start_update: int) -> None:
        """Validate this rank's shard for ``resume_path`` against the shared checkpoint ``state``.

        Called on every rank after the shared file is loaded and before any learner state is
        restored; ``start_update`` is the update the shared state will resume at. Local and
        read-only: no collectives (the loop agrees the outcome across ranks) and no mutation.
        Raise to refuse the resume; a refusal on any rank stops every rank with the receiver
        unchanged. Shards are bound to the saving run's rank layout: the coordinator refuses a
        different world size before this runs when the checkpoint records it; for a checkpoint
        without that record, refuse here.
        """
        raise NotImplementedError(
            f"{type(self).__name__} sets writes_rank_shards but does not implement preflight_rank_shard"
        )

    def restore_rank_shard(self, resume_path: str, start_update: int) -> None:
        """Restore this rank's shard for ``resume_path``.

        Called on every rank after :meth:`preflight_rank_shard` agreed on every rank and the
        shared learner state is restored, and before the checkpoint cadence cursor is validated.
        """
        raise NotImplementedError(
            f"{type(self).__name__} sets writes_rank_shards but does not implement restore_rank_shard"
        )

    def prune_rank_shards(self, kept_generations: list[int]) -> None:
        """Delete this rank's shards of every generation not in ``kept_generations``.

        Called on every rank after a commit was agreed on every rank and rank 0 pruned the shared
        files; ``kept_generations`` are the generations whose shared file is still present (read back
        after pruning, ascending), the same list on every rank. Never delete a shard of a kept
        generation, and only this rank's own files: on shared storage a peer prunes its own. The loop
        agrees a failure across ranks afterwards. Not called when the manager keeps every file.
        """
        raise NotImplementedError(
            f"{type(self).__name__} sets writes_rank_shards but does not implement prune_rank_shards"
        )

    def drain_pending_schedule(self, *, final: bool) -> None:
        """Run schedule events a restored checkpoint left pending.

        Called on every rank, at the same point, before any further collection; ``final`` is
        True for a resume of an already-complete run. Algorithms without an internal schedule
        have nothing pending.
        """

    def schedule_digest(self) -> dict[str, Any] | None:
        """Schedule state every rank must agree on at startup/resume; ``None`` without one.

        Data-parallel runs gather it from every rank and refuse to start when ranks differ.
        """
        return None

    def global_transitions(self) -> int | None:
        """The algorithm-owned persisted global training-transition count, or ``None``.

        Under ``save_interval_transitions`` the checkpoint cadence reads an owned count
        (a zero-argument call returning a non-negative int); with ``None`` the training loop
        keeps its own :class:`~dex_rl.utils.training.TrainingTransitionCounter`.
        """
        return None

    def checkpoint_state(self) -> dict[str, Any]:
        """Serialize the state needed to resume training.

        Algorithms using host checkpointing override this together with
        :meth:`restore_checkpoint`; serialization owns its schema and contents.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support checkpoints")

    def apply_startup_modifications(self) -> None:
        """Apply explicit startup-only changes after initial restore, never a live load/join."""

    def checkpoint_keys_without_reader(self) -> frozenset[str]:
        """Checkpoint keys a saved state carries for a reader other than
        :meth:`restore_training_state`, so :meth:`restore_checkpoint` does not report them as
        unread: ``update`` is the host's (:func:`dex_rl.utils.checkpoint.build_checkpoint_state`
        writes it, the host reads it back as the resume update). Subclasses add the keys they
        write for another reader.
        """
        return frozenset({"update"})

    def restore_checkpoint(self, state: Mapping[str, Any]) -> None:
        """Restore the training state produced by :meth:`checkpoint_state`.

        The state goes to :meth:`restore_training_state` as a :class:`TrackedCheckpoint`; a
        restore that read none of the checkpoint's keys is refused, since the implementations
        guard every key with a presence test and an unknown layout would otherwise resume
        nothing while reporting success. A key the file carries that nobody read and
        :meth:`checkpoint_keys_without_reader` does not declare is warned about by name: a
        renamed key or a component the resumed run no longer has would otherwise drop silently.
        """
        if "task" in state:
            # Refused before anything is written, so the receiver is left unchanged.
            raise ValueError(
                "checkpoint task: the checkpoint carries a per-task training block "
                "(algo_cfg.task); per-task training is not in this release, so a resume cannot "
                "drop it")
        tracked = TrackedCheckpoint(state)
        self.restore_training_state(tracked)
        if not tracked.read_keys:
            raise RuntimeError(
                f"{type(self).__name__}.restore_checkpoint read none of the checkpoint keys "
                f"{sorted(state)[:12]}: refusing a restore that would resume nothing "
                f"(wrong file or layout?)"
            )
        unread = sorted(set(state) - tracked.read_keys - self.checkpoint_keys_without_reader())
        if unread:
            _log.warning(
                "%s.restore_checkpoint left checkpoint keys unread: %s (present in the file, "
                "no reader in %s)", type(self).__name__, unread, type(self).__name__)

    def restore_training_state(self, state: Mapping[str, Any]) -> None:
        """Read the training state produced by :meth:`checkpoint_state` back into this algorithm.

        Called by :meth:`restore_checkpoint`, which refuses a restore that read nothing.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support checkpoints")

    @property
    def reward_statistics_config(self) -> dict | None:
        """Collector-statistics declaration; None means no external reward channel."""
        return None

    def bind_reward_statistics(self, source: RewardStatisticsSource) -> None:
        """Bind host transport before external-collection validation; restore may precede binding."""
        raise NotImplementedError(f"{type(self).__name__} does not consume collector reward statistics")

    def validate_external_collection(self) -> None:
        """Validate use with independently scheduled rollout workers.

        Override to reject features that require ordered updates from a local
        collector. Hosts call this before allocating storage or starting workers.
        """

    def validate_membership_change(self, world_size: int) -> None:
        """Validate before pausing a cohort or changing its communicators.

        Hosts also validate global batch partitioning and buffer geometry. This
        hook owns algorithm constraints; adding a new algorithm does not silently
        opt it into membership changes.
        """
        if not self.supports_membership_change:
            raise ValueError(f"{type(self).__name__} does not support membership changes")
        if type(world_size) is not int or world_size < 1:
            raise ValueError("world_size must be a positive integer")
        if self.step_runner is not None and (self.step_runner.records or self.step_runner.compile_mode is not None):
            raise ValueError("Membership changes require eager execution without CUDA graphs")
        for record in self._distributed_records:
            cfg = self.distributed_config(record["attr_name"])
            cfg.shard_strategy = self.shard_strategy
            cfg.validate_membership_change()
            self._refuse_static_graph_micro_batches(record["attr_name"], cfg, world_size)
        if self.reward_normalizer.mode == "return_std":
            raise ValueError("Elastic return_std needs explicit per-stream accumulator migration")
        if self.exploration is not None:
            self.exploration.validate_membership_change()

    def prepare_membership_change(self, world_size: int) -> None:
        """Finish old-member statistics before exporting state to joining learners.

        Every old learner calls this after its training update and before the
        host changes any group. This does not alter parameters, optimizer state,
        replay contents, or storage-scoped observation cursors.
        """
        self.validate_membership_change(world_size)
        self._merge_normalizers_across_ranks()
        self.reward_normalizer.merge_across_ranks(self.dist)
        if self.exploration is not None:
            self.exploration.merge_across_ranks(startup_check=False)
        self.dist.barrier()

    def finish_membership_change(self) -> None:
        """Rebuild every reducer after joining learners restore canonical state.

        The host first installs the new membership on the existing context.
        Keeping a trained reducer while a joiner constructs a fresh one can pair
        different bucket orders, silently reducing unrelated parameters together.
        Rewrapping keeps the original Parameters and optimizer references.
        """
        self.validate_membership_change(self.dist.world_size)
        self._rewrap_membership_modules()
        self._sync_targets_across_ranks()
        for norm in collect_running_norms(*self._running_norm_holders()):
            self.dist.broadcast(norm.mean)
            self.dist.broadcast(norm.var)
            self.dist.broadcast(norm.count)
            norm.rebase_merge_snapshot()
        # Local IPC checks run after all reducer/target collectives. Agree on failure
        # before any rank returns to training or the host's next boundary collective.
        with distributed_phase(self.dist, "Membership post-rewrap check"):
            for record in self._distributed_records:
                for hook in self.post_rewrap_hooks:
                    hook(record["attr_name"], self._current_update_count())
        self.dist.barrier()

    def _rewrap_membership_modules(self) -> None:
        """Rebuild reducers before target synchronization and host alignment checks."""
        for record in self._distributed_records:
            self._rewrap_distributed_record(record, self._current_update_count())
        if self.critic is not None:
            self.critic.rewrap_distributed()
        if self.exploration is not None:
            self.exploration.rewrap_distributed()

    def _sync_targets_across_ranks(self) -> None:
        """Synchronize canonical targets after all membership reducers are rebuilt."""
        if self.target_policy is not None:
            self.dist.broadcast_weights(self.target_policy)

    def close(self) -> None:
        """Release resources: retire the recorded graphs and drop the bound optimizer steps. The
        graphs go first -- a process that replayed a graph holding an NCCL collective hangs in
        ``destroy_process_group`` otherwise. The steps go with them: each holds parameters, an
        optimizer and a bound method of its owner, so a closed algorithm the caller still holds
        would otherwise keep all of it alive. Subclasses drop their own references and call this.
        """
        if self.step_runner is not None:
            self.step_runner.retire()
            for step in self.optimizer_steps.values():  # bound as <owner>.<name>_opt_step
                setattr(step.owner, f"{step.name}_opt_step", None)
            self.optimizer_steps.clear()

    def _merge_normalizers_across_ranks(self) -> None:
        """All-reduce every reachable :class:`RunningNorm` across DDP ranks in
        one batched call (3 allreduces, not 3×N). No-op when ``world_size <= 1``."""
        merge_running_norms_across_ranks(collect_running_norms(
            getattr(self, "policy", None),
            getattr(self, "critic", None),
            getattr(self, "aux_heads", None),
        ), dist_ctx=self.dist)

    def _running_norm_holders(self) -> tuple:
        """Every owner of a :class:`RunningNorm`: what the cross-rank merge walks, plus the
        reward normalizer and the exploration module's two normalizers (they merge on their
        own). The exploration module is not an ``nn.Module`` — ``collect_running_norms``
        would look for a bare ``.obs_normalizer`` RunningNorm on it and find a
        ``RunningNormDict`` instead — so its whitening dict and its reward normalizer are
        passed as tops themselves; both are Modules and are walked through ``.modules()``.
        A subclass with another owner (off-policy's ``q_critic``) extends the tuple."""
        exploration = getattr(self, "exploration", None)
        return (getattr(self, "policy", None), getattr(self, "critic", None),
                getattr(self, "aux_heads", None),
                getattr(exploration, "obs_normalizer", None),
                getattr(exploration, "reward_normalizer", None),
                getattr(self, "reward_normalizer", None))

    def normalizer_skipped_batches(self) -> float:
        """Batches every owned normalizer skipped as non-finite since construction, summed
        (``RunningNorm.skipped``). One host read, meant for the update metrics: the skip
        itself is decided on the device, so this count is the only trace a poisoned
        stream leaves on a learner without dex-rl's non-finite scan of the update logs.
        Rank-local: each rank counts the batches it skipped, and both hosts log only rank
        0's update dict, so a poisoned stream on another rank shows only in its own logs."""
        return float(skipped_batches(collect_running_norms(*self._running_norm_holders())))

    def _init_step_runner(
        self,
        *,
        compile_mode: Optional[str],
        cuda_graph: bool,
        amp: bool,
        amp_dtype: torch.dtype,
        device: str,
    ) -> None:
        """Build the runner every optimizer step and the gradient step run under. Call after the
        config parse and before :meth:`_bind_optimizer_steps`; the mode refusals fire here."""
        if self.dist.backend is not None and (compile_mode is not None or cuda_graph):
            raise ValueError("Host membership requires eager execution without CUDA graphs")
        self.step_runner = StepRunner(
            compile_mode=compile_mode,
            cuda_graph=cuda_graph,
            amp=amp,
            amp_dtype=amp_dtype,
            device=device,
            dist=self.dist,
            networks=self.networks,
        )
        self.optimizer_steps = {}  # filled by _bind_optimizer_steps, emptied by close()

    def _bind_optimizer_steps(self, *, max_grad_norm: float) -> None:
        """Bind every ``@optimizer_step`` method and ``accumulated_step`` declaration on this
        algorithm, on its exploration module and on its asymmetric critic as ``<owner>.<name>_opt_step``
        (``self.critic_opt_step``, ``self.trunk_opt_step``, ``self.exploration.rnd_opt_step``,
        ``self.critic.critic_opt_step``); the built ones are listed in ``self.optimizer_steps``. The
        last act of ``__init__``, after the optimizers exist: the specs' attribute paths resolve here
        and a wrong one raises, and the runner's device check ends it, so every refusal made before
        -- the optimizer contract, the modes, an algorithm's own -- is reachable without a GPU. Under a
        distributed recording the networks the bound steps train are then compiled in place
        (``StepRunner.compile_networks``: the steps' forwards stay eager there)."""
        if self.step_runner is None:
            raise RuntimeError(
                f"{type(self).__name__}._bind_optimizer_steps called before _init_step_runner."
            )
        if (
            self.step_runner.records
            and self.exploration is not None
            and not optimizer_step_specs(self.exploration)
        ):
            # The module's training runs inside a recorded step, and a recording learns what a
            # module draws from and mutates only through a declared @optimizer_step (generators=,
            # extra_state=).
            raise ValueError(
                f"algo_cfg.cuda_graph is set with exploration = {type(self.exploration).__name__}, "
                f"which declares no optimizer step; the recording cannot register what its step "
                f"draws from or put back what it mutates. Only a module with an @optimizer_step "
                f"(RND) is recorded -- leave cuda_graph false for this one."
            )
        taken: Dict[str, str] = {}
        for owner, registry in self.optimizer_step_owners():
            bound = bind_optimizer_steps(
                owner, self.step_runner, registry=registry, max_grad_norm=max_grad_norm, taken=taken
            )
            self.optimizer_steps.update({name: s for name, s in bound.items() if s is not None})
        if self.consumer_granularity == "slot" and getattr(self, "policy_opt_step", None) is None:
            # The on-policy schedule (_policy_epochs) steps `policy_opt_step`; without it the first
            # update, not the construction, would fail. (`policy_opt_step` exists only once bound:
            # bind_optimizer_steps sets the slots it binds and no other.)
            raise ValueError(
                f"{type(self).__name__} runs the on-policy schedule, which steps `policy_opt_step`, and binds "
                f"none: declare @optimizer_step('policy', ...) on the method that builds the policy's loss "
                f"context (PPO's build_policy_context)."
            )
        self._refuse_a_freeze_schedule_under_a_recording()
        self.step_runner.compile_networks(self.networks().values())
        self.step_runner.validate_device(type(self).__name__)

    def optimizer_step_owners(self) -> list[tuple[Any, LossRegistry | None]]:
        """The objects whose ``@optimizer_step`` methods and ``accumulated_step`` declarations the
        bind visits, each with the ``LossRegistry`` that sums its ``apply_at`` contexts (``None`` for
        an owner whose steps return their own loss): the algorithm, its exploration module and its
        asymmetric critic. An algorithm with another step-owning component (a world model, a second
        critic family) appends it here. Step names stay unique across owners: a name is the metric
        prefix (``<name>_grad_norm``) and the slot ``<owner>.<name>_opt_step``, so two owners
        declaring ``critic`` are refused at the bind naming both."""
        owners = [(self, self.losses)]
        if self.exploration is not None:
            owners.append((self.exploration, None))
        if self.critic is not None:
            owners.append((self.critic, self.critic.losses))
        return owners

    def _refuse_a_freeze_schedule_under_a_recording(self) -> None:
        """A freeze schedule that makes a module trainable after update 0 cannot run under a
        recording: a replay re-runs the kernels it recorded, so the newly trainable parameters would
        never be trained, and under DDP the recording holds the old wrapper's reducer besides.
        Refused here, at construction (the wraps precede the bind), naming the module; the check at
        the transition update (:meth:`_maybe_rewrap_distributed`) stays as the backstop."""
        if not self.step_runner.records:
            return
        for record in getattr(self, "_distributed_records", []):
            cfg = self.distributed_config(record["attr_name"])
            late = sorted(
                {tm.finetune_after for tm in cfg.trainable_modules or () if tm.finetune_after > 0}
            )
            if late:
                raise ValueError(
                    f"algo_cfg.cuda_graph is set with a freeze schedule on {record['attr_name']} that advances "
                    f"after update 0 (modules become trainable at updates {late}): a replayed gradient step "
                    f"re-runs the kernels it recorded, so the newly trainable parameters would never be trained "
                    f"(and under DDP the recording holds the old wrapper's reducer). Leave cuda_graph false for "
                    f"a run with a warm-up schedule, or schedule every module from update 0."
                )

    def _init_exploration(self, cfg: dict) -> None:
        """Build the optional intrinsic-reward module from ``cfg['exploration']``.

        Shared glue for every algorithm (PPO and the off-policy family): type
        dispatch, scoped runtime-dim resolution, and validation live in
        :func:`dex_rl.algos.exploration.build_exploration_module`; the resolved
        block is written back into ``cfg`` so the serialized run config
        documents the effective settings. Requires ``self.num_envs`` /
        ``self.gamma`` / ``self.device`` / ``self.dist`` to be set. Whether every
        declared curiosity field is produced is checked where the data is, not
        here: the local collector's ``_check_producers`` at the first rollout, and
        on dex-scale's writers -- which have no such check -- the module's own
        constant-rows guard at the first fresh read.
        """
        expl_cfg = cfg.get("exploration")
        if not expl_cfg:
            self.exploration = None
            return
        from dex_rl.algos.exploration import build_exploration_module
        # Intrinsic return statistics advance once per decision endpoint;
        # convert the control-step gamma to that cadence.
        module = build_exploration_module(
            expl_cfg, algo_cfg=cfg, num_envs=self.num_envs,
            gamma=self.gamma ** self.action_chunk_size,
            device=self.device, dist_ctx=self.dist)
        cfg["exploration"] = module.resolved_cfg
        self.exploration = module

    @staticmethod
    def _refuse_task_block(cfg: Mapping[str, Any]) -> None:
        """Recorded run configs carry ``algo_cfg.task: null``, which loads; a task block is
        refused by name rather than trained pooled without notice."""
        if cfg.get("task") is not None:
            raise ValueError(
                "algo_cfg.task: per-task training (task weights, per-task normalization and "
                "diagnostics) is not in this release; the key admits only null")

    #: Names of active features that key on ``_batch_idx`` being a permutation
    #: of the view (see :mod:`dex_rl.core.planner`). Subclasses populate this in
    #: their cfg parse, before :meth:`_init_planner` runs the check.
    requires_full_coverage: frozenset = frozenset()

    #: Set by :meth:`_init_planner`. Deliberately no shared default instance:
    #: planners can carry state (``shuffle``), and a class-level object would
    #: be shared across every algorithm in the process.
    planner: "MinibatchPlanner"

    #: Whether the bound replay rule can hand a row back for a second update.
    #: Recorded by :meth:`bind_buffer`; True until then so an unbound algorithm
    #: still masks.
    _replay_retains: bool = True

    #: The algorithm's replay rules for every key ``algo_cfg.replay`` omits. Each
    #: algorithm file declares its table at the top (``REPLAY_DEFAULTS``);
    #: :meth:`resolve_replay_config` merges an explicit block over it and the
    #: constructor writes the result back into ``algo_cfg``, so the saved config
    #: and W&B show the rules in force rather than the YAML's silence.
    REPLAY_DEFAULTS: Mapping[str, Any] = {}
    #: Whole-horizon algorithms take the sampling default from the retention rule
    #: (``{False: <non-retaining default>, True: <retaining default>}``); PPO and
    #: DAgger point at :data:`WHOLE_HORIZON_SAMPLING`.
    SAMPLING_BY_RETENTION: Optional[Mapping[bool, str]] = None
    #: ``algo_cfg.planner`` when absent.
    PLANNER_DEFAULT: str = "EpochPermutation"

    #: The algorithm's authored config surface: the dataclass whose fields are its
    #: knobs, plus the few keys its assembly reads outside that class. Together
    #: with :attr:`RUNTIME_CONFIG_KEYS` this is every top-level ``algo_cfg`` key
    #: the algorithm reads; ``TrainingRunConfig`` rejects any other key at
    #: construction, so a block an override created by typo dies at config load
    #: while a legally omitted block (``replay`` on a YAML without one) is just
    #: the algorithm's own knob being set. A subclass inherits its parent's surface
    #: (``EXTRA_CONFIG_KEYS`` unions along the MRO) and declares only the keys it or
    #: its run config adds.
    CONFIG_CLASS: Optional[type] = None
    EXTRA_CONFIG_KEYS: frozenset = frozenset()
    #: Pre-rename spellings of this algorithm's keys, so a stale config gets the
    #: rename instead of "unknown key".
    RENAMED_CONFIG_KEYS: Mapping[str, str] = {}
    #: Keys the run injects at resolution or resolves itself.
    RUNTIME_CONFIG_KEYS: frozenset = frozenset({
        "num_envs", "device", "obs_shape", "action_shape", "critic_obs_shape", "env_obs_shapes",
        "obs_keys_shapes", "amp", "replay", "planner"})

    @classmethod
    def config_keys(cls, variant_keys=()) -> frozenset:
        """Every top-level ``algo_cfg`` key this algorithm reads."""
        from dataclasses import fields, is_dataclass
        declared = {f.name for f in fields(cls.CONFIG_CLASS)} if cls.CONFIG_CLASS and is_dataclass(cls.CONFIG_CLASS) else set()
        extras = set().union(*(getattr(klass, "EXTRA_CONFIG_KEYS", ()) for klass in cls.__mro__))
        return frozenset(declared | extras | set(cls.RUNTIME_CONFIG_KEYS) | set(variant_keys))

    @classmethod
    def validate_config_keys(cls, algo_cfg: Mapping[str, Any], *, variant_keys=()) -> None:
        """Refuse an ``algo_cfg`` key nothing reads, naming the algorithm's surface."""
        if cls.CONFIG_CLASS is None:
            # Only an algorithm with no declared surface anywhere in its MRO keeps the old
            # leniency; a subclass inherits its parent's CONFIG_CLASS and is judged on it.
            return
        unknown = sorted(set(algo_cfg) - cls.config_keys(variant_keys))
        renamed = [k for k in unknown if k in cls.RENAMED_CONFIG_KEYS]
        if renamed:
            renames = ", ".join(f"algo_cfg.{k} -> algo_cfg.{cls.RENAMED_CONFIG_KEYS[k]}" for k in renamed)
            raise ValueError(f"Renamed config key(s): {renames}. Update the config.")
        if unknown:
            raise ValueError(
                f"algo_cfg has key(s) {cls.__name__} does not read: {unknown}. A block or knob the YAML "
                f"omits may be set by an override only when the algorithm reads it; check the spelling. "
                f"{cls.__name__} reads {sorted(cls.config_keys(variant_keys))}.")

    @classmethod
    def resolve_replay_config(cls, replay: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        """``algo_cfg.replay`` with every omitted key filled from :attr:`REPLAY_DEFAULTS`.

        Explicit keys win and ``None`` counts as omitted. ``min_complete_slots`` has
        no default: a per-draw algorithm states its intake. The standalone assembly,
        the dex-scale host and the serialized run config all read this one result.
        """
        from dex_rl.buffers.slot_table import ReplayRules

        explicit = {k: v for k, v in dict(replay or {}).items() if v is not None}
        unknown = set(explicit) - ReplayRules.REPLAY_KEYS
        if unknown:
            raise ValueError(
                f"algo_cfg.replay has unknown key(s) {sorted(unknown)}; it takes "
                f"{sorted(ReplayRules.REPLAY_KEYS)}.")
        resolved: Dict[str, Any] = {**cls.REPLAY_DEFAULTS, **explicit}
        if "sampling" not in resolved and cls.SAMPLING_BY_RETENTION is not None:
            resolved["sampling"] = cls.SAMPLING_BY_RETENTION[ReplayRules.from_config(resolved).retaining]
        return resolved

    def _resolve_replay_cfg(self, cfg: dict) -> Dict[str, Any]:
        """Resolve ``cfg['replay']`` in place: the caller's dict IS the effective config.
        ``TrainingRunConfig`` already did this for every host that goes through it;
        here it also covers algorithms constructed from a bare dict."""
        cfg["replay"] = type(self).resolve_replay_config(cfg.get("replay"))
        return cfg["replay"]

    def _init_buffer_geometry(
        self,
        buffer: "Buffer | None",
        rollout_horizon: int | None,
        *,
        action_chunk_size: int,
        decision_seq_length: int,
    ) -> None:
        """Record collection geometry before any storage or read is needed."""
        from dex_rl.utils.action_chunks import resolve_decision_horizon

        if rollout_horizon is None:
            if buffer is None:
                raise ValueError("rollout_horizon is required when constructing without a buffer")
            rollout_horizon = buffer.T * action_chunk_size
        self.rollout_horizon = rollout_horizon
        self.decision_horizon = resolve_decision_horizon(
            rollout_horizon, action_chunk_size, decision_seq_length
        )
        if buffer is not None and buffer.T != self.decision_horizon:
            raise ValueError(
                f"buffer horizon={buffer.T} differs from decision horizon={self.decision_horizon}"
            )
        self.buffer = None

    def _declare_buffer_tensors(self) -> None:
        """Capture declarations while networks still hold their initial recurrent state."""
        self._obs_shapes = {key: spec.shape for key, spec in self.policy.obs_specs.items()}
        self._tensor_specs: tuple[TensorSpec, ...] = (
            tuple(self.policy.obs_specs.values()) + tuple(self.algo_tensor_specs()))

    def tensor_specs(self, window_mode: WindowMode = "default") -> list[TensorSpec]:
        """Declare storage fields after environment discovery, without allocating them."""
        mode = validate_window_mode(window_mode)
        if self.consumer_granularity == "slot" and mode != "default":
            raise ValueError("buffer.window_mode requires an off-policy window consumer")
        return list(self._tensor_specs)

    def bind_buffer(self, buffer: "Buffer") -> None:
        """Validate and initialize a ready backing, then make it available for training."""
        from dex_rl.buffers.sampling import build_strategy

        if self.buffer is not None:
            raise RuntimeError("algorithm buffer is already bound")
        if buffer.T != self.decision_horizon:
            raise ValueError(
                f"buffer horizon={buffer.T} differs from decision_horizon={self.decision_horizon}"
            )
        specs = self.tensor_specs(buffer.window_mode)
        if self.consumer_granularity == "slot":
            self.sampling = build_strategy(self._cfg["replay"]["sampling"], granularity="slot")
        buffer.check_composition(
            self.sampling, self.consumer_granularity, min_draw_span=self.min_draw_span,
            staleness_tolerant=self.staleness_tolerant,
            consumer=type(self).__name__, specs=specs)
        if self.consumer_granularity == "slot":
            self._resolve_null_minibatches(buffer)
        buffer.create_from_specs(specs)
        self.buffer = buffer
        self._replay_retains = buffer.replay_rules.retaining
        if (
            self.consumer_granularity == "slot"
            and self._replay_retains
            and self.step_runner is not None
            and self.step_runner.records
        ):
            # The on-policy normalizers advance over each minibatch's fresh rows; a window
            # consumer advances from the ring's published rows outside its steps.
            raise ValueError(
                f"algo_cfg.cuda_graph with the retaining replay rule "
                f"{type(buffer.replay_rules.retention).__name__}: the normalizers advance over a "
                f"minibatch's fresh rows, a data-dependent gather no recording can hold. Use "
                f"FreeAfterUse (the default), or leave cuda_graph false."
            )
        if (
            self.consumer_granularity == "slot"
            and self.step_runner is not None
            and self.step_runner.records
        ):
            self._refuse_shorter_last_minibatch(buffer)
        if self.consumer_granularity == "slot":
            self._check_micro_batches(buffer)

    def _check_micro_batches(self, buffer: "Buffer") -> None:
        """Micro-batches (``micro_batch_size`` on the policy's or the critic's block) must cut
        every minibatch of the update into equal parts, the shorter last one included, and need
        steps that run as written and take their own optimizer step: a compiled or recorded step
        and an fp16 GradScaler each hold one backward's gradient. The critic's need loss terms
        that are means over rows, its schedule handing a micro-batch nothing of the whole
        minibatch's."""
        owners = [("algo_cfg", self)]
        if self.critic is not None:
            owners.append(("critic", self.critic))
        # Whether the block's step runs under a GradScaler is read off the owner's resolved
        # autocast, as the owner builds its scaler: the optimizer steps are bound after the buffer
        # when the constructor takes one, so the runner's list is empty here on that route.
        blocks = [
            (where, owner.minibatch_size, owner.micro_batch_size,
             owner.amp and needs_grad_scaler(owner.amp_dtype))
            for where, owner in owners if owner.micro_batch_size is not None
        ]
        if not blocks:
            return
        samples = buffer.batch_slots * (buffer.T // self.decision_seq_length)
        for where, minibatch, micro, scaled in blocks:
            micro_samples = micro_batch_samples(
                micro, minibatch_size=minibatch, seq_length=self.decision_seq_length, where=where)
            if not self.step_runner.eager:
                raise ValueError(
                    f"{where}.micro_batch_size with algo_cfg.compile_mode or cuda_graph: a compiled "
                    f"or recorded step's gradient is one replay's output, and micro-batches "
                    f"accumulate it over several. Leave both off, or drop micro_batch_size.")
            if scaled:
                raise ValueError(
                    f"{where}.micro_batch_size with {where}.amp on and algo_cfg.amp_dtype fp16: the "
                    f"step's GradScaler unscales one backward's gradient, and micro-batches "
                    f"accumulate it over several. Use algo_cfg.amp_dtype bf16, turn {where}.amp "
                    f"off, or drop {where}.micro_batch_size.")
            check_micro_batches_cut(
                samples, minibatch_samples=max(minibatch // self.decision_seq_length, 1),
                micro_samples=micro_samples, where=where)
        if self.critic is not None and self.critic.micro_batch_size is not None:
            # The critic's schedule hands its micro-batches nothing (_critic_epochs), which is
            # the whole minibatch's update only while every term its step sums is a mean over
            # rows: a term that defines a count or a statistic over the whole minibatch would
            # take each part's instead, a different update that raises nowhere.
            defined_whole = [
                f"{type(loss).__name__} {loss.name!r}"
                for loss in self.critic.losses.whole_minibatch_terms("critic")
            ]
            if defined_whole:
                raise ValueError(
                    f"critic.micro_batch_size with {', '.join(defined_whole)} among the critic's "
                    f"loss terms: such a term defines entries over the whole minibatch "
                    f"(Loss.whole_minibatch), and the critic's schedule hands its micro-batches "
                    f"none, so each would weigh the term by its own rows. Drop "
                    f"critic.micro_batch_size, or make the term a mean over rows.")

    def _resolve_null_minibatches(self, buffer: "Buffer") -> None:
        """Resolve an explicit ``minibatch_size: null`` from the batch this rank binds.

        The batch is ``buffer.batch_slots * buffer.T`` decision rows, before SAPG donor
        augmentation; a host's env count need not equal the slots one rank trains on. The epoch
        count must divide the batch's recurrent windows (rows at ``seq_length`` 1) and is never
        rewritten. Both schedules resolve before either is written back, so a refusal leaves the
        run config as authored.
        """
        blocks = [("algo_cfg", self.minibatch_size, self.num_epochs)]
        if self.critic is not None:
            blocks.append(("critic", self.critic.minibatch_size, self.critic.num_epochs))
        nulls = [(section, epochs) for section, minibatch, epochs in blocks if minibatch is None]
        if not nulls:
            return
        # bind_buffer has checked buffer.T == decision_horizon, a multiple of decision_seq_length
        # (resolve_decision_horizon), so the window count and the row arithmetic agree.
        samples = buffer.batch_slots * (buffer.T // self.decision_seq_length)
        if samples < 1:
            raise ValueError(
                f"minibatch_size=null needs a non-empty batch; this rank binds "
                f"{buffer.batch_slots} slots"
            )
        if self.decision_seq_length > 1:
            unit = f"windows of {self.decision_seq_length}"
        else:
            unit = "rows"
        resolved: dict[str, int] = {}
        reports: list[str] = []
        for section, epochs in nulls:
            if type(epochs) is not int or epochs < 1:
                raise ValueError(
                    f"{section}.num_epochs must be a positive integer, got {epochs!r}"
                )
            if samples % epochs:
                divisors = [n for n in range(1, samples + 1) if samples % n == 0]
                raise ValueError(
                    f"{section}.minibatch_size=null: {section}.num_epochs={epochs} does not divide "
                    f"this rank's {samples} {unit}; valid num_epochs: {divisors}"
                )
            resolved[section] = buffer.batch_slots * buffer.T // epochs
            reports.append(
                f"[INFO] {section}.minibatch_size=null -> {resolved[section]} "
                f"({buffer.batch_slots} slots x {buffer.T} decision rows / {epochs} epochs)"
            )
        for report in reports:
            print(report)
        if "algo_cfg" in resolved:
            self.minibatch_size = self._cfg["minibatch_size"] = resolved["algo_cfg"]
        if "critic" in resolved:
            self.critic.resolve_minibatch_size(resolved["critic"])
            if self._critic_section is not None:
                self._critic_section["minibatch_size"] = resolved["critic"]

    def _refuse_shorter_last_minibatch(self, buffer: "Buffer") -> None:
        """Under a recording an on-policy batch must cut into whole minibatches, for the policy's
        schedule and the critic's alike. A recording replays one input shape; recording the
        shorter last minibatch as a second one means every step is recorded twice, and its
        warm-up runs the step's whole transient while the first graph already holds its pool: the
        run's peak reserved memory on the bench's dextrah config (16-step windows) was 5616 MiB at
        minibatch 24576 over 4096 windows against 4312 at 16384, which divides them, at the same
        update time (the CI teachers window 24 steps, where 24576 divides and 16384 does not). Dropping
        the shorter minibatch instead would leave the pre-step parameters the KL reads one epoch
        stale for its windows (the writeback requires every window each epoch), so the sizes that
        divide are named rather than a drop offered. A minibatch at least the batch's size passes:
        every cutter yields the one minibatch of the whole batch, one input signature."""
        # Windows per slot times slots (each slot's horizon is windowed on its own, as Batch.windows
        # does), or rows at seq_length 1.
        samples = buffer.batch_slots * (buffer.T // self.decision_seq_length)
        unit = f"windows of {self.decision_seq_length}" if self.decision_seq_length > 1 else "rows"
        blocks = [("algo_cfg.minibatch_size", self.minibatch_size)]
        if self.critic is not None:
            blocks.append(("critic.minibatch_size", self.critic.minibatch_size))
        for name, minibatch in blocks:
            chunk = max(minibatch // self.decision_seq_length, 1)
            if chunk >= samples or samples % chunk == 0:
                continue
            divisors = [c for c in range(1, samples + 1) if samples % c == 0]
            below = max(c for c in divisors if c <= chunk) * self.decision_seq_length
            above = min(c for c in divisors if c >= chunk) * self.decision_seq_length
            raise ValueError(
                f"algo_cfg.cuda_graph: {name}={minibatch} cuts the update's {samples} {unit} into "
                f"minibatches of {chunk} and a shorter last one of {samples % chunk}. A recording replays "
                f"one input shape, and the shorter minibatch would record every step a second time and raise "
                f"the recording's memory peak. Use a size that divides the batch ({below} or {above} rows)."
            )

    def _fresh_rows(self, batch: Dict[str, Tensor]) -> Optional[Tensor]:
        """Mask of the rows in ``batch`` no update has trained on, or ``None``
        when every row is fresh. A non-retaining rule reads no row twice, so
        the mask is never materialized under it."""
        return fresh_rows(batch) if self._replay_retains else None

    def _init_planner(self, cfg: dict) -> None:
        """Build the minibatch planner from ``cfg['planner']`` and check it
        against :attr:`requires_full_coverage`.

        Absent block -> the default epoch permutation with ``shuffle_data``.
        A planner that does not cover every sample once per epoch is refused
        here, naming the features that need the permutation, rather than
        producing a snapshot read uninitialized several epochs into the run.
        """
        cfg["planner"] = cfg.get("planner") or self.PLANNER_DEFAULT    # written back: the saved config names it
        self.planner = build_planner(cfg["planner"], shuffle=self.shuffle_data)
        if not self.planner.covers_all_once and self.requires_full_coverage:
            raise ValueError(
                f"algo_cfg.planner {type(self.planner).__name__} does not visit "
                f"every sample once per epoch (covers_all_once=False), but these "
                f"active features key on '_batch_idx' being a permutation: "
                f"{sorted(self.requires_full_coverage)}. Disable them or use a "
                f"covering planner.")

    def _exploration_state(self) -> dict:
        """Checkpoint entries for the exploration module (``{}`` when unset)."""
        if self.exploration is None:
            return {}
        state = {"exploration": self.exploration.state_dict()}
        if self.exploration.optimizer is not None:
            state["exploration_optimizer"] = self.exploration.optimizer.state_dict()
        return state

    def _restore_exploration_state(self, state: dict) -> None:
        """Restore :meth:`_exploration_state` entries; keys are ``if``-guarded
        so checkpoints from runs without the module resume unchanged."""
        if self.exploration is None:
            return
        if "exploration" in state:
            self.exploration.load_state_dict(state["exploration"])
        if "exploration_optimizer" in state and self.exploration.optimizer is not None:
            restore_optimizer_state(self.exploration.optimizer, state["exploration_optimizer"])

    def networks_for_sharing(self) -> Dict[str, "nn.Module"]:
        """Networks to sync from learner → inference processes via IPC.

        Default shares only ``self.policy`` under key ``"model"``; algos with
        extra trainable nets (critic, target nets, Q heads) override.
        """
        return {"model": self.policy}

    def networks(self) -> Dict[str, "nn.Module"]:
        """All learner-side networks this algorithm owns.

        Superset of :meth:`networks_for_sharing` (default returns the same
        dict); subclasses with learner-only modules override to include them.
        The step runner reads it for the modules its steps mutate -- what a
        recording snapshots before its warm-up and puts back, and the networks a
        distributed recording compiles in place -- so an override lists every
        one, whatever the IPC selection (``share_networks``) leaves out.
        """
        return self.networks_for_sharing()

    def optimizers(self) -> dict[str, torch.optim.Optimizer]:
        """Named optimizers owned by this algorithm, for host diagnostics.

        Empty when none are exposed. Checkpoint serialization remains the
        algorithm's responsibility and does not depend on this enumeration.
        """
        return {}

    def distributed_config(self, attr_name: str) -> "DistributedConfig":
        """Declare distributed-training options for ``attr_name``.

        ``attr_name`` lets subclasses return per-module configs (e.g. DAgger's
        ``"policy"`` carries a backbone phase schedule, ``"aux_heads"`` doesn't).
        """
        from dex_rl.utils.distributed import DistributedConfig
        return DistributedConfig()

    def _wrap_distributed(self, attr_name: str) -> None:
        """Apply freeze schedule, DDP-wrap, and record ``self.<attr_name>``.

        No-op when the attribute is ``None`` so call sites needn't guard
        optional modules (``aux_heads``).
        """
        module = getattr(self, attr_name, None)
        if module is None:
            return

        if not hasattr(self, "_distributed_records"):
            self._distributed_records = []

        cfg = self.distributed_config(attr_name)
        self._refuse_static_graph_micro_batches(attr_name, cfg, self.dist.world_size)
        cfg.shard_strategy = getattr(self, "shard_strategy", "ddp")
        active_set = self._apply_distributed_freeze(module, cfg, self._current_update_count())
        wrapped = self.dist.wrap_for_training(module, cfg, name=attr_name)
        setattr(self, attr_name, wrapped)

        print(f"[wrap] {attr_name} @ iter {self._current_update_count()}: "
              f"{len(active_set)} trainable params; blocks: {_trainable_blocks(module)}")

        self._distributed_records.append({
            "attr_name": attr_name,
            "active_set": active_set,
        })

    def _refuse_static_graph_micro_batches(
        self, attr_name: str, cfg: "DistributedConfig", world_size: int
    ) -> None:
        """Refuse the policy's micro-batches beside a static-graph DDP wrap of ``attr_name`` on
        ``world_size`` ranks: at the wrap, and before a membership change that would grow a
        cohort into one (on one rank nothing is wrapped, so the construction passes).

        Raises:
            ValueError: ``cfg`` wraps with ``static_graph``, ``algo_cfg.micro_batch_size`` is
                set and ``world_size`` is more than one.
        """
        if not cfg.static_graph or self.micro_batch_size is None or world_size <= 1:
            return
        # A static-graph wrap learns its graph from the first backward after each wrap,
        # which must be a synchronized one; a micro-batched minibatch's first is not.
        raise ValueError(
            f"algo_cfg.micro_batch_size with a static_graph DDP wrap of {attr_name!r} on "
            f"{world_size} ranks: algo_cfg.warmup (and DAgger's cuda_graph) wraps "
            f"the policy with static_graph, whose first backward after each wrap must "
            f"synchronize, and micro-batches keep every backward but a minibatch's last on "
            f"its rank. Drop micro_batch_size or the warmup schedule, or train on one rank.")

    @property
    def post_rewrap_hooks(self) -> list:
        """Hooks invoked after every successful re-wrap.

        Lazily initialized so subclasses overriding ``__init__`` without
        ``super().__init__`` still work.
        """
        if "_post_rewrap_hooks" not in self.__dict__:
            self._post_rewrap_hooks = []
        return self._post_rewrap_hooks

    def add_post_rewrap_hook(self, hook) -> None:
        """Register ``hook(attr_name: str, iter_count: int) -> None`` for actual
        freeze-schedule and membership transitions.

        Contract for external IPC layers: a re-wrap can have cuDNN re-flatten an
        unfrozen LSTM's weights, re-allocating storage and breaking any external
        alias — the hook lets the caller re-verify its handles immediately.
        """
        self.post_rewrap_hooks.append(hook)

    def _maybe_rewrap_distributed(self, iter_count: int) -> None:
        """Re-wrap any registered module whose freeze schedule has advanced.

        On a transition, DDP must be re-wrapped fresh: its reducer is fixed at
        construction, so newly-trainable params can't otherwise register. The
        optimizer is unaffected — it holds the inner ``nn.Parameter`` refs, which
        keep identity across re-wrap. Fires :meth:`add_post_rewrap_hook` hooks
        after each transition; cheap (set comparison) on the common no-op path.
        """
        from dex_rl.utils.distributed import unwrap_ddp

        if not getattr(self, "_distributed_records", None):
            return

        for record in self._distributed_records:
            attr_name = record["attr_name"]
            cfg = self.distributed_config(attr_name)
            if cfg.trainable_modules is None:
                continue

            wrapped = getattr(self, attr_name)
            inner = unwrap_ddp(wrapped)
            new_active = self._compute_active_set(inner, cfg, iter_count)
            if new_active == record["active_set"]:
                continue
            if self.step_runner is not None and self.step_runner.captured:
                # A replay re-runs the recorded kernels, not autograd: a parameter that turns trainable
                # here would never be trained by the recorded steps, and under DDP the recording holds
                # the old wrapper's reducer besides. Nothing is re-wrapped yet, so raising leaves no debris.
                raise RuntimeError(
                    f"{attr_name}'s freeze schedule advances at update {iter_count}, after the first recording: a "
                    f"replayed gradient step re-runs the kernels it recorded, so the newly trainable parameters "
                    f"would never be trained (and under DDP the recording holds the old wrapper's reducer). A run "
                    f"with algo_cfg.cuda_graph cannot carry a freeze schedule that changes after the first "
                    f"update; leave cuda_graph false for it."
                )

            self._rewrap_distributed_record(record, iter_count)
            self._notify_rewrap_hooks(attr_name, iter_count)

    # --- internal helpers -------------------------------------------------

    def _rewrap_distributed_record(self, record: dict[str, Any], iter_count: int) -> None:
        """Rebuild one reducer around live Parameters using the current freeze recipe."""
        from dex_rl.utils.distributed import unwrap_ddp

        attr_name = record["attr_name"]
        inner = unwrap_ddp(getattr(self, attr_name))
        cfg = self.distributed_config(attr_name)
        cfg.shard_strategy = getattr(self, "shard_strategy", "ddp")
        new_active = self._apply_distributed_freeze(inner, cfg, iter_count)
        wrapped = self.dist.wrap_for_training(inner, cfg, name=attr_name)
        setattr(self, attr_name, wrapped)
        if attr_name == "policy" and getattr(self, "rollout_policy", None) is not None:
            self.rollout_policy.policy = wrapped
        print(f"[rewrap] {attr_name} @ iter {iter_count}: "
              f"{len(record['active_set'])}→{len(new_active)} trainable params; "
              f"blocks: {_trainable_blocks(inner)}")
        record["active_set"] = new_active

    def _notify_rewrap_hooks(self, attr_name: str, iter_count: int) -> None:
        """Fire post-rewrap hooks; a raising hook is logged, not fatal."""
        for hook in self.post_rewrap_hooks:
            try:
                hook(attr_name, iter_count)
            except Exception:
                _log.exception(
                    "[Algorithm] post-rewrap hook raised on %r at iter %d; "
                    "continuing.", attr_name, iter_count)

    def _current_update_count(self) -> int:
        """Best-effort read of the training iter for scheduling; defaults to 0."""
        return getattr(self, "_update_count", 0)

    def _apply_distributed_freeze(self, module, cfg, iter_count: int):
        """Set ``requires_grad`` per cfg; return the active param-id set for
        re-wrap change detection.

        ``trainable_modules is None`` leaves requires_grad untouched. Otherwise
        uncovered params are frozen, then each ``TrainableModule`` applies in
        order (later entries win on overlap), then ``frozen_modules`` force-freeze
        last. Returned set reflects the final state, respecting later-wins overlap.
        """
        if cfg.trainable_modules is not None:
            covered = set()
            for tm in cfg.trainable_modules:
                for p in tm.module.parameters():
                    covered.add(id(p))
            for p in module.parameters():
                if id(p) not in covered:
                    p.requires_grad = False

            for tm in cfg.trainable_modules:
                active = tm.finetune_after <= iter_count
                for p in tm.module.parameters():
                    p.requires_grad = active

        for frozen in cfg.frozen_modules:
            if frozen is None:
                continue
            for p in frozen.parameters():
                p.requires_grad = False

        # Re-sync mode-dependent blocks with the new requires_grad state: blocks
        # whose train()/eval() rule depends on being frozen (e.g. a frozen
        # ImageEncoderBlock under bn_running_stats: follow_freeze) re-evaluate it here,
        # since this pass flips parameters directly, not via block.unfreeze().
        # Blocks only: the attached normalizers keep the mode the algorithm set.
        for block in getattr(module, "blocks", {}).values():   # plain nn.Modules have no blocks
            block.train(block.training)
        return {id(p) for p in module.parameters() if p.requires_grad}

    def _compute_active_set(self, module, cfg, iter_count: int):
        """Active param-id set the cfg would produce at ``iter_count`` *without*
        mutating requires_grad; ``None`` when ``trainable_modules is None``.

        Same precedence as :meth:`_apply_distributed_freeze`, used to decide
        whether a re-wrap is needed before doing the work.
        """
        if cfg.trainable_modules is None:
            return None
        # id -> active; declaration order so later entries win on overlap.
        state: dict = {}
        covered = set()
        for tm in cfg.trainable_modules:
            for p in tm.module.parameters():
                covered.add(id(p))
        for p in module.parameters():
            if id(p) not in covered:
                state[id(p)] = False
        for tm in cfg.trainable_modules:
            active = tm.finetune_after <= iter_count
            for p in tm.module.parameters():
                state[id(p)] = active
        for frozen in cfg.frozen_modules or []:
            if frozen is None:
                continue
            for p in frozen.parameters():
                state[id(p)] = False
        return {pid for pid, active in state.items() if active}

    # ------------------------------------------------------------------
    # Shared forward-pass helpers — depend only on ``self.policy``, so any
    # algorithm (on- or off-policy) that forwards a graph policy can use them.
    # ------------------------------------------------------------------

    def _set_policy_rnn_state(self, batch: Dict[str, Tensor]) -> None:
        """Load per-window RNN initial states from the batch into the policy.

        Delegates to ``policy.load_rnn_state`` — the policy owns its key scheme,
        state arity, and layout conversion, so this stays agnostic to the
        recurrent architecture (LSTM / GRU / SSM / hierarchical). Caller
        saves/restores rollout-time hidden state around this.
        """
        self.policy.load_rnn_state(batch)

    @contextmanager
    def _bptt_window_state(self, batch: Dict[str, Tensor]):
        """Run a training forward under the batch's per-window BPTT initial states.

        Saves the rollout-time actor and critic hidden states (so they survive
        across minibatch updates), loads the per-window initials from ``batch``,
        yields for the forward, then restores the rollout states so the next env
        step resumes from the right point. Replaces the save/set/forward/restore
        dance that was duplicated across every training forward.
        """
        saved_actor  = self.policy.get_hidden_states()
        saved_critic = self.policy.get_critic_hidden_states()
        self._set_policy_rnn_state(batch)
        try:
            yield
        finally:
            if saved_actor  is not None:
                self.policy.set_hidden_states(*saved_actor)
            if saved_critic is not None:
                self.policy.set_critic_hidden_states(*saved_critic)

    def _build_bus(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Assemble the forward-pass bus from a training batch: the policy's obs
        keys, plus ``_critic_obs`` for an in-graph value-head encoder and
        ``_dones`` for recurrent blocks (both read via their YAML input wiring)."""
        bus = {k: batch[k] for k in self.policy.obs_keys if k in batch}
        if CRITIC_OBS_KEY in batch:
            # (B,T,D) or (N,D) — kept as-is; the in-graph value-head encoder
            # reads it from the underscore-prefixed bus key.
            bus[CRITIC_OBS_BUS_KEY] = batch[CRITIC_OBS_KEY]
        if "done" in batch:
            bus["_dones"] = batch["done"]
        return bus

    def _add_head_context(self, context: dict[str, Tensor], outputs: dict[str, Tensor]) -> None:
        head = self.policy.action_head
        if head is None:
            return
        for key in head.distribution_context_keys:
            if key in context:
                raise ValueError(
                    f"Action-head conditioning key {key!r} conflicts with a loss-context key"
                )
            context[key] = outputs[key]

    def _snapshot_kl(
        self, batch: dict[str, Tensor], emb: Tensor, context: dict[str, Tensor]
    ) -> dict[str, Tensor] | None:
        """Snapshot the pre-step distribution params for analytical KL.

        Builds a fresh Distribution from the current minibatch's
        embedding and asks the head to extract its params.  Shape matches
        the minibatch: ``(B, *event)`` flat or ``(B, T, *event)`` seq —
        distinct from ``head.get_dist_params()`` which holds rollout-time
        ``(N, *event)`` cached buffers.

        Returns a dict matching ``head.dist_param_specs`` names so the
        post-step KL compute can rebuild a Distribution and the
        writeback can update those buffer slots between minibatches.
        Returns ``None`` when the head's spec keys aren't all in the
        batch (no analytical KL available; falls back to log-prob).
        """
        head = self.policy.action_head
        if head is None:
            return None
        spec_names = [s.name for s in head.dist_param_specs]
        if not spec_names or any(n not in batch for n in spec_names):
            return None
        # fp32 whatever the update's autocast: the snapshot is the KL's reference distribution.
        with torch.no_grad(), torch.autocast(emb.device.type, enabled=False):
            conditioning = {key: context[key].float() for key in head.distribution_context_keys}
            dist = head.distribution_from_context(emb.float(), conditioning)
            params = head.params_from_distribution(dist)
        return {n: params[n].detach() for n in spec_names if n in params}

    def _mask_action_statistics(
        self,
        output: Dict[str, Tensor],
        batch: Dict[str, Tensor],
        action: Tensor,
    ) -> None:
        """Replace distribution statistics with those of the executed prefix."""
        action_valid_mask = batch.get("action_valid_mask")
        if action_valid_mask is None:
            return
        head = self.policy.action_head
        params = {spec.name: output[spec.name] for spec in head.dist_param_specs}
        output.update(
            head.action_statistics_from_params(
                params,
                action,
                action_valid_mask,
            )
        )

    def _compute_kl(self, batch: Dict[str, Tensor], log_prob_new: Tensor, kl_snap) -> Tensor:
        """The KL between the rollout-time and pre-step distributions, a 0-dim device tensor (read
        on the host by the caller that needs it: the ``legacy`` KL-adaptive schedule once per
        minibatch, the ``standard`` one once per epoch, the metrics once per update).

        Uses ``torch.distributions.kl_divergence`` for any pair the head
        emits (Normal/Normal, Categorical/Categorical, …).  Falls back to
        the Schulman log-prob estimator when ``kl_snap`` is ``None``
        (head without buffer-stored params, or hierarchical case where
        the head's distribution is over a latent that's already covered
        elsewhere).

        rl_games-style refresh: when params are present, the batch
        reference distribution is rebuilt from the buffer's current
        slots (which may be live pre-step params after a writeback).
        """
        if kl_snap is None:
            return (batch["log_prob"] - log_prob_new).mean().detach()
        head = self.policy.action_head
        assert head is not None
        # Each parameter owns its event rank; snapshot and log-probability
        # shapes retain the current forward pass's flat or sequence batch axes.
        ref_params = {n: batch[n].reshape(kl_snap[n].shape) for n in kl_snap}
        action_valid_mask = batch.get("action_valid_mask")
        if action_valid_mask is not None:
            mask = action_valid_mask.reshape(*log_prob_new.shape, action_valid_mask.shape[-1])
            return head.kl_from_params(ref_params, kl_snap, mask).mean().detach()
        # Pre-step distribution from the snapshot (frozen current params
        # *before* this minibatch's gradient step).
        pre_dist = head.distribution_from_params(kl_snap)
        # Reference distribution from the buffer slots (refreshed after
        # each minibatch via _writeback_dist_params).
        ref_dist = head.distribution_from_params(ref_params)
        kl = torch.distributions.kl_divergence(ref_dist, pre_dist)
        if kl.ndim > log_prob_new.ndim:
            kl = kl.sum(dim=tuple(range(log_prob_new.ndim, kl.ndim)))
        return kl.mean().detach()

    # ------------------------------------------------------------------
    # Critic construction — builds the state-value :class:`Critic`. Reads the
    # algo's resolved knobs (device / clip_eps / obs_clip / amp / num_updates); the
    # clip bound reaches the critic's optimizer step at the bind
    # (_bind_optimizer_steps). A Q-critic algorithm needs its own builder.
    # ------------------------------------------------------------------

    def _init_critic(
        self,
        critic: "Optional[BlockGraph]",
        critic_cfg: "CriticConfig | dict | None",
        cfg: dict,
    ) -> None:
        """Build the critic wrapper (:meth:`_build_critic`), or set ``self.critic = None``.

        Reads the algo's resolved training knobs (``device``, ``clip_eps``,
        ``obs_clip``, ``lr``, ``dist``, ``amp``, ``num_updates``) — subclasses set
        these in their cfg parse before calling.
        ``max_grad_norm`` is not among them: the critic's optimizer step takes the clip bound
        when it is bound (:meth:`_bind_optimizer_steps`). ``cfg`` supplies ``num_envs`` for the
        critic's lazy RNN-state init.
        """
        if critic is None:
            self.critic = None
        else:
            self._build_critic(critic, critic_cfg, cfg)

    def _build_critic(
        self,
        critic: "BlockGraph",
        critic_cfg: "CriticConfig | dict | None",
        cfg: dict,
    ) -> None:
        """The critic wrapper over ``critic`` (:meth:`_init_critic` with a critic)."""
        from dataclasses import asdict

        from dex_rl.algos.ppo.config import CriticConfig
        from dex_rl.models.critics.critic import Critic
        from dex_rl.utils.weight_init import DEFAULT_WEIGHT_INIT
        if isinstance(critic_cfg, dict):
            # Filled IN PLACE, where the section lives (``exp.critic``): the saved run
            # config then records the effective init, and the constructor below gets a
            # copy it does not mutate. A CriticConfig carries the field itself.
            critic_cfg.setdefault("weight_init", DEFAULT_WEIGHT_INIT)
        if isinstance(critic_cfg, CriticConfig):
            pc_cfg = asdict(critic_cfg)
        elif isinstance(critic_cfg, dict):
            pc_cfg = dict(critic_cfg)
        else:
            raise ValueError(
                "critic_cfg must be provided when critic is set.")
        # The run config's critic section (a CriticConfig is none): bind_buffer writes a resolved
        # null minibatch into it, so the run snapshot written after binding records the size.
        self._critic_section = critic_cfg if isinstance(critic_cfg, dict) else None
        # Propagate num_updates for the critic's linear LR schedule.
        self._critic_scheduler_cfg = pc_cfg.get("lr_scheduler")
        self._critic_horizon_from_budget = "num_updates" not in pc_cfg
        pc_cfg.setdefault("num_updates", self.num_updates)
        self.critic = Critic(
            graph=critic,
            cfg=pc_cfg,
            device=self.device,
            clip_eps=self.clip_eps,
            obs_clip=self.obs_clip,
            num_envs=cfg["num_envs"],  # for lazy RNN state init before first forward
            dist_ctx=self.dist,
            amp=self.amp,
            amp_dtype=self.amp_dtype,
        )
        if isinstance(critic_cfg, dict):
            resolved = asdict(self.critic.resolved_config)
            if "num_updates" not in critic_cfg:
                resolved.pop("num_updates")
            critic_cfg.update(resolved)

    # ------------------------------------------------------------------
    # Rollout-buffer helpers — require an on-policy ``(T, N)`` rollout buffer and
    # the update-schedule knobs: ``buffer``, ``seq_length``, ``minibatch_size``,
    # ``num_epochs``, ``shuffle_data``, ``_flat_view``, ``_rnn_initials`` and the
    # learner's whole-rollout tensors (``_advantages``, ``_returns``, ``_norm_values``,
    # ``_norm_returns``). A replay-based algorithm samples batches instead and does not use these.
    # ------------------------------------------------------------------

    def learner_record(self) -> LearnerRecord:
        """Return the learner's whole-rollout ``(T, N, *)`` tensors.

        **Override point.**  Mirror of the rollout-side :class:`RolloutRecord`:
        produced once per ``update()`` after the returns are computed, merged
        into the per-minibatch batch by the flatten/window slicing alongside
        the buffer's rollout data. Carries ``advantage`` / ``returns`` and the
        optional value-normalized variants. Subclasses extend the ``extras``
        dict without touching the rollout buffer::

            class MyPPO(PPO):
                def learner_record(self):
                    rec = super().learner_record()
                    rec.extras["my_target"] = self._my_target
                    return rec
        """
        return LearnerRecord(
            advantage=self._advantages,
            returns=self._returns,
            norm_value=self._norm_values,
            norm_returns=self._norm_returns,
        )

    def _recurrent_tensor_specs(self) -> List[TensorSpec]:
        """RNN state tensors at BPTT window boundaries (one spec per state).

        Loops the arity reported by each component's ``get_hidden_states``
        — LSTM produces 2 specs (``_0``=h, ``_1``=c), GRU 1, Mamba N.
        """
        rnn_components = dict(self.policy.rnn_components())
        if self.critic is not None:
            rnn_components["priv"] = self.critic.get_hidden_states
        num_windows = max(self.decision_horizon // self.decision_seq_length, 1)
        specs: List[TensorSpec] = []
        for name, get_states in rnn_components.items():
            states = get_states()
            if states is None:
                continue
            for i, s in enumerate(states):
                per_env = (s.shape[0], s.shape[2])
                specs.append(TensorSpec(rnn_state_key(name, i), per_env,
                                        time_steps=num_windows))
        return specs

    def _seq_window_rows(self, window_idx: Tensor) -> Tensor:
        """Flat ``(T*N)`` row indices covered by the given sequence windows.

        Both training views are env-major (env outer, time inner):
        ``Batch.flat`` flattens ``(T, N)`` transposed, and
        ``Batch.windows``' window ``w`` is chunk ``w % windows_per_env`` of
        env ``w // windows_per_env`` — so a window covers the contiguous flat
        rows ``[w*L, (w+1)*L)``. The exploration module lays its next-obs
        cache out the same way, which is what lets it be trained on the
        policy's own flat- and seq-path minibatches.
        """
        L = self.decision_seq_length
        j = torch.arange(L, device=window_idx.device)
        return (window_idx.unsqueeze(1) * L + j).reshape(-1)

    def _get_planner_metadata(self, view: dict[str, Tensor]) -> dict[str, Tensor]:
        """Share one validated metadata view across actor, critic and target passes."""
        if self._planner_metadata is None:
            total = next(iter(view.values())).shape[0]
            self._planner_metadata = extract_planner_metadata(view, total)
        return self._planner_metadata

    def _iter_minibatch_plan(self, num_epochs: Optional[int] = None):
        """Yield ``(epoch, idx)`` per minibatch of the update: the planner's composition, with
        the view's samples (flat steps, or windows) each minibatch holds, before any gather
        (:meth:`_gather_minibatch`).

        Composition (which samples, what order, how many epochs) is ``self.planner``'s.
        ``num_epochs`` overrides ``self.num_epochs`` for a caller that wants fewer passes (the
        target pre-pass takes one) and is handed to the planner unchanged.

        Flat (``seq_length == 1``): each "sample" is one ``(T, N)`` step flattened to
        ``(T*N,)``. Sequence (``seq_length > 1``): each sample is one ``(seq_length, *)``
        window — the buffer pre-windowed these in ``update()``. The non-shuffle flat path
        yields a Python ``slice`` instead of indices, which is cheaper for direct tensor
        indexing; other paths always yield indices to gather.
        """
        planner = getattr(self, "planner", None)
        if planner is None:
            raise RuntimeError(
                f"{type(self).__name__} reached _iter_minibatch_plan without a "
                f"planner. Call self._init_planner(cfg) in __init__ after the "
                f"cfg parse (PPO and DAgger do), so a bad planner block fails at "
                f"construction rather than here.")
        flat   = self._flat_view
        is_seq = self.decision_seq_length > 1
        # Sized from the view, not buffer.T * buffer.N: a multi-round acquire
        # hands over every round it holds, and one round is only the minimum.
        total = next(iter(flat.values())).shape[0]  # flat steps or windows
        decision_rows = total * self.decision_seq_length if is_seq else total
        if self.action_chunk_size > 1 and self.minibatch_size > decision_rows:
            raise ValueError(
                f"minibatch_size={self.minibatch_size} counts decision rows and exceeds "
                f"the acquired batch's {decision_rows} decision rows."
            )
        chunk  = max(self.minibatch_size // self.decision_seq_length, 1) if is_seq else self.minibatch_size

        device    = next(iter(flat.values())).device
        can_slice = not self.shuffle_data and not is_seq

        # Metadata columns for the planner, one value per sample. The data
        # plane broadcasts slot metadata per-sample as (T, N), so in sequence
        # mode a window's L steps all carry the same value and element 0 is
        # exact — the planner sees (total,) either way and never learns
        # seq_length. That uniformity is an invariant of the producer, so it
        # is checked (one host read per column per update, not per minibatch)
        # rather than assumed.
        meta = self._get_planner_metadata(flat)

        # Composition — WHICH samples, in what order — is the planner's. Each
        # rank holds 1/world_size slice and plans independently. The loop
        # keeps the gather, the RNN initials and the index bookkeeping. The
        # algorithms key their per-epoch work (normalizer freeze and merge,
        # per-epoch LR step, the target pre-pass) on the ``_epoch`` stamp,
        # which is only meaningful if epochs arrive in order — so that much
        # of the plan's shape is checked here; the minibatch count is not.
        epochs = self.num_epochs if num_epochs is None else num_epochs
        cur_epoch = 0
        for ep, idx in planner.plan(
                total, chunk, epochs,
                device=device, can_slice=can_slice, meta=meta):
            if ep < cur_epoch or ep >= epochs:
                raise RuntimeError(
                    f"{type(planner).__name__} yielded epoch {ep} after epoch "
                    f"{cur_epoch} with num_epochs={epochs}; epochs must "
                    f"arrive in order 0..{epochs - 1}, never interleaved "
                    f"— the algorithms key their per-epoch work on the transition.")
            cur_epoch = ep
            yield ep, idx

    def _gather_minibatch(self, epoch: int, idx) -> Dict[str, Any]:
        """The view's samples at ``idx`` with their RNN initials, stamped with the loop's
        bookkeeping (``_batch_idx``, ``_epoch``).

        The RNN initials are per sample on both paths — per window, and on the flat path per
        (env, step), shape ``(T*N, layers, units)`` — so a minibatch of indices slices state in
        lockstep with obs: this is what lets ``minibatch_size != num_envs`` work on recurrent
        policies / critics without breaking the cached step-mode state. Empty dict for
        feed-forward setups.
        """
        batch = {name: tensor[idx] for name, tensor in self._flat_view.items()}
        for k, v in (self._rnn_initials or {}).items():
            # Batch-first; permute once at _set_policy_rnn_state.
            batch[k] = v[idx]
        batch["_batch_idx"] = idx
        batch["_epoch"] = epoch
        return batch

    def _micro_batch_samples(self) -> Optional[int]:
        """Samples per micro-batch of the policy's minibatches (``algo_cfg.micro_batch_size``),
        or None without micro-batching."""
        return micro_batch_samples(
            self.micro_batch_size, minibatch_size=self.minibatch_size,
            seq_length=self.decision_seq_length, where="algo_cfg")

    def _writeback_dist_params(self, idx, params: Dict[str, Tensor]) -> None:
        """Write the pre-step distribution params of the minibatch at ``idx`` (its
        ``_batch_idx``) back into the view, so subsequent minibatches (and epochs) see the
        current policy's distribution as the reference, matching rl_games update_mu_sigma.
        """
        if self._flat_view is None:
            return
        for name, tensor in params.items():
            if name in self._flat_view:
                self._flat_view[name][idx] = tensor.detach().reshape_as(
                    self._flat_view[name][idx])

    # ------------------------------------------------------------------
    # The on-policy update's steps and schedules, run through the StepRunner -- require a bound
    # ``policy_opt_step`` (the algorithm's ``@optimizer_step("policy", ...)`` context builder),
    # ``value_normalizer``, and the knobs above. PPO and DAgger share the schedules too
    # (``_policy_epochs``, ``_critic_epochs``); PPO adds its target and exploration steps
    # through the hooks.
    # ------------------------------------------------------------------

    @staticmethod
    def _step_inputs(batch: Dict[str, Any]) -> tuple:
        """Split a minibatch the loop yielded into ``(idx, epoch, inputs)``: the loop's bookkeeping
        (``_batch_idx``, ``_epoch``) belongs to the schedule, the tensors to the step."""
        inputs = dict(batch)
        return inputs.pop("_batch_idx"), inputs.pop("_epoch"), inputs

    def _obs_stats_step(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """The policy's observation statistics advance from
        its fresh rows (every row under a non-retaining rule). The schedule runs it only when
        the policy has a normalizer."""
        advance_obs_stats(self.policy.obs_normalizer, batch, self._fresh_rows(batch))
        return {}

    def _policy_step(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """One minibatch step of the policy: its optimizer step (the loss context, the registry's
        ``policy`` losses, backward, clip, step), then -- when the context
        snapshotted the pre-step distribution under ``kl_snap``
        -- the KL of the stored distribution from it, reported as ``kl``; the snapshot's parameters
        ride in the output under :data:`PRE_STEP_PREFIX` for the schedule's writeback (a metric
        under that prefix is refused: the channel is explicit)."""
        metrics, ctx = self.policy_opt_step(batch)
        # Reserved whether or not this step snapshots: the schedule pops every key under the prefix
        # and writes it into the view, so a metric there would land in a view column.
        claimed = sorted(k for k in metrics if k.startswith(PRE_STEP_PREFIX))
        if claimed:
            raise ValueError(
                f"{type(self).__name__}: the policy step reports metrics {claimed} under the prefix "
                f"{PRE_STEP_PREFIX!r}, which is reserved for the pre-step distribution parameters "
                f"the schedule writes back to the view."
            )
        if "kl_snap" in ctx:
            snapshot = ctx["kl_snap"]
            metrics["kl"] = self._compute_kl(batch, ctx["log_prob_new"], snapshot)
            if snapshot is not None:
                metrics.update({PRE_STEP_PREFIX + name: value for name, value in snapshot.items()})
        return metrics

    def _writeback_pre_step(self, idx, out: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """The pre-step distribution params a policy step carried in its output under
        :data:`PRE_STEP_PREFIX`, popped out and written back to the view rows ``idx`` the step
        read. Returns the metrics left."""
        carried = [k for k in out if k.startswith(PRE_STEP_PREFIX)]
        self._writeback_dist_params(idx, {k[len(PRE_STEP_PREFIX) :]: out.pop(k) for k in carried})
        return out

    def _after_policy_step(self, out: Dict[str, Tensor], kls: list[Tensor]) -> Dict[str, Tensor]:
        """The schedule's bookkeeping after a minibatch's policy step: the KL joins the epoch's
        list and, under the ``legacy`` KL-adaptive schedule, steps the LR (one host read per
        minibatch: the decision is per minibatch). Returns the metrics."""
        if "kl" in out:
            kls.append(out["kl"])
            if self._lr_adaptive and self.lr_scheduler.schedule_type == "legacy":
                self._adaptive_lr_step(self.dist.mean_scalar(float(out["kl"])))
        return out

    def _policy_epochs(self, totals: MetricAccumulator) -> None:
        """The policy's minibatch schedule over the planner's epochs, one ``run_gradient_step`` block
        per minibatch: observation statistics advance at their configured cadence, the subclass's steps before
        (:meth:`_before_policy_step`) and after (:meth:`_extra_policy_steps`) the policy step run,
        then the pre-step distribution params are written back and the KL-adaptive LR steps
        (``legacy`` per minibatch, ``standard`` per epoch). The cadence decisions sit here, on the
        host, between the steps; the epoch boundary is detected once, in one place.

        Under ``micro_batch_size`` a minibatch's steps run once per micro-batch, each gathered on
        its own, inside the minibatch's one gradient-step block: every optimizer step accumulates
        its gradient over them and steps after the last (``StepRunner.minibatch_part``), and the
        minibatch reports the mean of their metrics. What is defined over the whole minibatch is
        computed here, once, before its first forward, and handed to every micro-batch
        (:meth:`_whole_minibatch_inputs`, and the observation statistics' pass), so the step
        taken is the minibatch's whatever it is cut into."""
        self._begin_policy_epochs()
        kls: list[Tensor] = []
        cur_epoch = 0
        micro_samples = self._micro_batch_samples()
        total = next(iter(self._flat_view.values())).shape[0]
        for epoch, minibatch_idx in self._iter_minibatch_plan():
            if epoch != cur_epoch:
                self._end_epoch(cur_epoch, kls)
                cur_epoch = epoch
            parts = split_minibatch(minibatch_idx, micro_samples, total)
            advance_stats = epoch == 0 and self.policy.obs_normalizer is not None
            handed = None
            if len(parts) > 1:
                handed = self._whole_minibatch_inputs(minibatch_idx, epoch, len(parts))
            outs: list[Dict[str, Tensor]] = []
            with self.step_runner.run_gradient_step() as run:
                if advance_stats and len(parts) > 1:
                    # The whole minibatch's statistics before any part's forward, so that every
                    # part is normalized as the minibatch taken in one would be. A part's rows
                    # are judged on their own: one that is not finite leaves its part's rows
                    # out (RunningNorm.update), where the minibatch taken whole leaves out all.
                    for stats_idx in parts:
                        run(self._obs_stats_step,
                            self._step_inputs(self._gather_minibatch(epoch, stats_idx))[2])
                for part, idx in enumerate(parts):
                    _, _, inputs = self._step_inputs(self._gather_minibatch(epoch, idx))
                    if handed is not None:
                        inputs.update(handed[part])
                    with self.step_runner.minibatch_part(part, len(parts)):
                        if advance_stats and len(parts) == 1:
                            # A minibatch taken whole advances them from the inputs its step
                            # reads next, gathered once: the pass above would gather it twice.
                            run(self._obs_stats_step, inputs)
                        self._before_policy_step(run, idx, epoch, inputs)
                        out = run(self._policy_step, inputs)
                        self._extra_policy_steps(run, idx, epoch, out)
                    outs.append(self._writeback_pre_step(idx, out))
            totals.add(self._after_policy_step(merge_part_metrics(outs), kls))
        self._end_epoch(cur_epoch, kls)

    def _adaptive_lr_step(self, kl_in: float) -> None:
        """One decision of the KL-adaptive LR scheduler on the all-rank KL ``kl_in`` (PPO wraps it
        to log the scheduler's inputs and moves)."""
        self.lr_scheduler.step(kl_in)

    def _whole_minibatch_inputs(
        self, idx: Tensor | slice, epoch: int, parts: int
    ) -> list[Dict[str, Tensor]]:
        """The step inputs that are defined over a whole minibatch -- the view's samples ``idx``,
        which the schedule cuts into ``parts`` micro-batches -- computed once on the host before
        its first forward: one dict per micro-batch, in order, which the schedule adds to that
        micro-batch's inputs. Here what the policy's loss terms declare (``Loss.whole_minibatch``:
        a usable-row count, statistics that advance once per minibatch), the same for every
        micro-batch; a subclass adds its own, a per-row tensor cut with ``part_rows`` (PPO: the
        advantages normalized over the minibatch, the exploration module's loss weights). Every
        rank calls it once per cut minibatch, so a collective inside it stays aligned."""
        shared = self.losses.whole_minibatch("policy", self._flat_view, idx, parts)
        return [dict(shared) for _ in range(parts)]

    def _begin_policy_epochs(self) -> None:
        """Before the first minibatch of the policy's epochs (PPO: the target log-prob snapshot and
        its pre-pass). Nothing by default."""

    def _before_policy_step(self, run, idx, epoch: int, inputs: Dict[str, Tensor]) -> None:
        """Steps that precede the policy step on a minibatch and the inputs they add to it (PPO:
        the target actor's log-prob). Nothing by default."""

    def _extra_policy_steps(self, run, idx, epoch: int, out: Dict[str, Tensor]) -> None:
        """Steps that follow the policy step on a minibatch, their metrics merged into ``out``
        (PPO: the exploration module's predictor step). Nothing by default."""

    def _end_epoch(self, epoch: int, kls: list[Tensor]) -> None:
        """An epoch boundary of the policy's minibatch loop: the ``standard`` KL-adaptive schedule
        steps on the epoch's mean KL (the per-minibatch KLs averaged in fp64, one host read per
        epoch) and, after epoch 0, the normalizer statistics merge across ranks."""
        if kls and self._lr_adaptive and self.lr_scheduler.schedule_type == "standard":
            # fp64, as the host loop this replaced summed its .item()-ed floats: the mean is what the
            # scheduler holds against kl_threshold, and an fp32 mean lands a few ULP off it.
            self._adaptive_lr_step(self.dist.mean_scalar(float(torch.stack(kls).double().mean())))
        kls.clear()
        if epoch == 0:
            self._merge_normalizers_across_ranks()

    def _critic_epochs(self, totals: MetricAccumulator) -> None:
        """The asymmetric critic's update on the shared view: its own epochs and minibatch size
        (``Critic.minibatch_plan``), its observation statistics advancing from every epoch-0
        minibatch, one step per minibatch through the runner, the last minibatch's explained
        variance, its per-update LR step at the end."""
        critic = self.critic
        assert critic is not None
        view = self._flat_view
        last_context: Dict[str, Tensor] = {}
        micro_samples = micro_batch_samples(
            critic.micro_batch_size, minibatch_size=critic.minibatch_size,
            seq_length=self.decision_seq_length, where="critic")
        total = next(iter(view.values())).shape[0]
        for epoch, minibatch_idx in critic.minibatch_plan(
            view, self.decision_seq_length, metadata=self._get_planner_metadata(view),
        ):
            # Under critic.micro_batch_size the critic step accumulates its gradient over the
            # minibatch's micro-batches, as the policy's does (_policy_epochs).
            parts = split_minibatch(minibatch_idx, micro_samples, total)
            advance_stats = epoch == 0 and critic.obs_normalizer is not None
            outs: list[Dict[str, Tensor]] = []
            contexts: list[Dict[str, Tensor]] = []
            with self.step_runner.run_gradient_step() as run:
                if advance_stats and len(parts) > 1:
                    # Before any part's forward and a part at a time, as the policy's
                    # statistics advance (_policy_epochs).
                    for stats_idx in parts:
                        run(self._critic_stats_step,
                            critic.gather_minibatch(view, self._rnn_initials, stats_idx))
                for part, idx in enumerate(parts):
                    minibatch = critic.gather_minibatch(view, self._rnn_initials, idx)
                    with self.step_runner.minibatch_part(part, len(parts)):
                        if advance_stats and len(parts) == 1:
                            # Taken whole: from the one gather its step reads next.
                            run(self._critic_stats_step, minibatch)
                        out = run(self._critic_step, minibatch)
                    carried = [k for k in out if k.startswith(CRITIC_CONTEXT_PREFIX)]
                    contexts.append({k[len(CRITIC_CONTEXT_PREFIX):]: out.pop(k) for k in carried})
                    outs.append(out)
            # The minibatch's context is its parts' rows together, so the once-per-update
            # diagnostics read the whole last minibatch whatever it was cut into.
            last_context = contexts[0] if len(contexts) == 1 else {
                name: torch.cat([context[name] for context in contexts]) for name in contexts[0]}
            totals.add(merge_part_metrics(outs))
        # once per update, outside the recorded step: the last minibatch's explained variance
        totals.add(critic.update_diagnostics(last_context))
        critic.finish_update()

    def _critic_stats_step(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Epoch 0's first step on a critic minibatch: the critic-obs statistics advance from its
        fresh rows."""
        self.critic.advance_obs_stats(batch, self._fresh_rows(batch))
        return {}

    def _critic_step(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """One minibatch step of the critic: the minibatch prepared (critic obs and value targets
        normalized), then its optimizer step; the step's context (the value and its target) rides
        in the output under :data:`CRITIC_CONTEXT_PREFIX` for the schedule's once-per-update
        diagnostics, so a replay hands back the last minibatch's (a metric under that prefix is
        refused: the channel is explicit)."""
        metrics, ctx = self.critic.critic_opt_step(self.critic.prepare(batch, self.value_normalizer))
        claimed = sorted(k for k in metrics if k.startswith(CRITIC_CONTEXT_PREFIX))
        if claimed:
            raise ValueError(
                f"{type(self).__name__}: the critic step reports metrics {claimed} under the prefix "
                f"{CRITIC_CONTEXT_PREFIX!r}, which is reserved for the step context the schedule "
                f"reads its once-per-update diagnostics from."
            )
        metrics.update({CRITIC_CONTEXT_PREFIX + name: value for name, value in ctx.items()})
        return metrics
