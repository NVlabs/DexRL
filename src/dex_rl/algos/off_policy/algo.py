"""Off-policy actor-critic — one algorithm, config-selected policy and value losses.

SAC and TD3 differ in three places, each a config field rather than a code path:

===================  =========================  ==================
                     ``policy_loss: sac``       ``policy_loss: td3``
===================  =========================  ==================
actor objective      ``α·log π − min_i Q_i``    ``−Q_1(s, π(s))``
target action        sample from the live π     mode of a lagged π', smoothed
entropy temperature  tuned toward ``H̄``         absent
===================  =========================  ==================

Everything else — the replay ring, the n-step window, the twin critics and their
Polyak targets, the TD regression — is shared. The knobs stay orthogonal on
purpose: target smoothing is available under SAC, and the ensemble reduction is
not tied to either algorithm.

The actor must be a **squashed** Gaussian head (``squash: tanh`` for SAC,
``squash: truncated`` + ``tanh_loc`` for TD3): an unbounded Gaussian would hand
the critic actions the environment never executes, and its log-probability would
not be the log-probability of the action that was applied.
"""
import copy
import math
from dataclasses import asdict, fields, replace
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions import Distribution

from dex_rl.algos.losses import (
    ENSEMBLE_REDUCTIONS,
    CategoricalQValueLoss,
    PreTanhPenalty,
    QValueLoss,
    SACActorLoss,
    TD3ActorLoss,
    TemperatureLoss,
)
from dex_rl.algos.off_policy.config import (
    OffPolicyConfig,
    SharedTrunkConfig,
    parse_pre_tanh_penalty_cfg,
)
from dex_rl.algos.registry import register_algorithm
from dex_rl.buffers.compose import probe_window_starts
from dex_rl.buffers.sampling import build_strategy
from dex_rl.buffers.slot_table import ReplayRules
from dex_rl.core.algorithm import Algorithm
from dex_rl.core.buffer import Buffer
from dex_rl.core.losses import LossRegistry
from dex_rl.core.modification import Modification
from dex_rl.core.optimizer_step import accumulated_step, optimizer_step
from dex_rl.core.reward_statistics import RewardStatisticsSource
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.types import RolloutRecord, TensorSpec, WindowMode
from dex_rl.models.critics.q_critic import ACTION_KEY, QCritic
from dex_rl.models.factory import load_policy
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.nn.blocks.action_heads.gaussian import GaussianActionHeadBlock
from dex_rl.utils.amp import needs_grad_scaler, resolve_amp_dtype, restore_grad_scaler_state
from dex_rl.utils.distributed import (
    DistributedConfig,
    DistributedContext,
    unwrap_ddp,
)
from dex_rl.utils.distributions import TruncatedGaussian
from dex_rl.utils.lr_scheduler import AdaptiveLRScheduler, build_lr_scheduler, set_update_horizon
from dex_rl.utils.metrics import Metric, MetricAccumulator
from dex_rl.utils.normalization import (
    parse_normalization_cfg,
    require_choice,
    require_explicit,
)
from dex_rl.utils.optim import (
    build_optimizer,
    current_lr,
    restore_optimizer_state,
    soft_update,
)
from dex_rl.utils.returns import (
    TRUNCATION_BOOTSTRAPS,
    bootstrap_offset,
    compute_n_step_rewards,
    nstep_window_boundary,
    reduce_intermediate_steps,
)
from dex_rl.utils.reward_norm import RewardNormalizer
from dex_rl.utils.running_norm import (
    RunningNormDict,
    collect_running_norms,
    merge_running_norms_across_ranks,
)
from dex_rl.utils.weight_init import DEFAULT_WEIGHT_INIT
from neural_blocks.core.block import StatefulBlock
from neural_blocks.core.spec import bus_keys

#: Which actor objective to use. Also fixes the target action's source
#: (a sample from the live policy vs. the mode of a lagged one).
POLICY_LOSSES = ("sac", "td3")
# TD3 maximizes Q at the deterministic action, or at a fresh draw around it with the
# critic target's smoothing noise (``_actor_objective_action``).
TD3_ACTOR_ACTIONS = ("mode", "sample")
#: Actions during the warm-up: the (untrained) actor, or uniform draws over the action bounds.
WARMUP_ACTIONS = ("policy", "uniform")


def reject_uniform_warmup_for_external_collection(warmup_actions: str) -> None:
    """``warmup_actions: uniform`` needs the learner's ring in the process that acts: the rollout
    policy reads ``OffPolicy.warming_up`` every step. A distributed rollout worker has no view of
    that ring, so it could not tell when the warm-up ends and would silently keep executing the
    actor's own draws. One message for the learner (``validate_external_collection``, before any
    worker boots a simulator) and the worker-side assembler alike."""
    if warmup_actions == "uniform":
        raise NotImplementedError(
            "algo_cfg.warmup_actions='uniform' replaces the executed action with a uniform draw "
            "while the learner's replay ring is below algo_cfg.replay.min_complete_slots. The "
            "distributed rollout worker has no view of that ring, so a worker-built rollout "
            "policy could not tell when the warm-up ends and would silently keep executing the "
            "actor's own draws. Use warmup_actions='policy' for distributed rollouts, or run "
            "single-process where the learner's own rollout policy holds the ring.")
#: Whether a multi-step SAC target carries its interior entropy terms, and from
#: which log-probability. ``none`` is the common approximation: exact at
#: n_step=1, biased low above it.
N_STEP_ENTROPY_MODES = ("none", "stored")
#: Where the target action comes from: the live actor, or a Polyak-lagged copy.
TARGET_POLICY_SOURCES = ("live", "lagged")
#: How a sampled window's recurrent **actor** state is initialized. ``stored``
#: replays the snapshot the collector took there (R2D2's stored state); ``zero``
#: starts from nothing and relies on the burn-in prefix alone.
STATE_INITS = ("stored", "zero")
#: The same choice for the critics, defaulting to ``zero``. ``zero`` keeps the
#: historical behaviour — the critics never run during rollout, so no state is
#: collected and each window starts them from zero. ``stored`` opts them into the
#: actor's rollout-snapshot path: the critic is run during collection purely to
#: advance its recurrent state, which is snapshotted and replayed here.
CRITIC_STATE_INITS = ("zero", "stored")
#: Bus key carrying episode starts, which recurrent encoders segment on.
DONES_KEY = "_dones"


def smooth_target_action(
    action: Tensor,
    *,
    noise_std: float,
    noise_clip: float,
    low: Union[float, Tensor],
    high: Union[float, Tensor],
) -> Tensor:
    """Target-policy smoothing: ``clip(a' + clip(ε, −c, c), low, high)``, ``ε ~ N(0, σ²)``.

    Fujimoto et al. 2018 §5.3 — fitting the target to a small region around
    ``a'`` rather than a single point stops the critic from developing a sharp
    peak for the actor to exploit. Standard in TD3, optional elsewhere.

    ``noise_std`` and ``noise_clip`` are expressed in units of the action
    half-range ``(high − low)/2``, so the paper's σ=0.2 / c=0.5 carry over
    unchanged to a non-unit action box. Both reference implementations do the
    same thing by pre-multiplying the two by ``max_action``.

    Raises:
        ValueError: If *noise_std* is negative or *noise_clip* is not positive.
    """
    if noise_std < 0.0:
        raise ValueError(f"noise_std must be >= 0, got {noise_std}")
    if noise_clip <= 0.0:
        raise ValueError(f"noise_clip must be > 0, got {noise_clip}")
    half_range = (torch.as_tensor(high, dtype=action.dtype, device=action.device)
                  - torch.as_tensor(low, dtype=action.dtype, device=action.device)) / 2
    noise = (torch.randn_like(action) * noise_std).clamp(-noise_clip, noise_clip)
    return (action + noise * half_range).clamp(low, high)


#: ``truncation_bootstrap: terminal_obs`` under external (dex-scale) collection — refused on the
#: learner (``validate_external_collection``) and on the rollout worker (the assembler), one text.
TERMINAL_OBS_NEEDS_LOCAL_COLLECTOR = (
    "algo_cfg.truncation_bootstrap='terminal_obs' stores the observation each transition led "
    "to as final_<key>: TrainingEnv(final_keys=...) emits it under info['fields'] and dex-rl's "
    "LocalCollector forwards it by declared name. dex-scale's rollout worker gets its TrainingEnv "
    "from create_isaac_env but never hands it the declared final_keys, and its fill path forwards "
    "record extras, aux_<k> and dummy-step-discovered info_<k> scalars -- none by declared name -- "
    "so the column would stay all-zero and every truncated target would bootstrap from it with "
    "nothing raising. Use truncation_bootstrap='pre_timeout' for distributed "
    "rollouts, or run single-process.")

#: SAC/TD3 replay rules for every key ``algo_cfg.replay`` omits. ``min_complete_slots``
#: (COMPLETE slots before the first gradient step; the former ``warmup_transitions``
#: in slot units) has no default and must be stated. The constructor writes the
#: resolved block back into ``algo_cfg`` for the saved run config and W&B.
#:
#:   sampling      UniformWindows   uniform over drawable window starts. PrioritizedWindows {alpha}.
#:   retention     RecycleOldest    a replay pool: rows stay until capacity recycles the oldest.
#:   flow_control  NoFlowControl    the writer never waits on the learner (standalone requires this).
#:                                  ReplayRatio {ratio} | MinFreshFraction {fraction} need a concurrent host.
REPLAY_DEFAULTS: dict[str, str] = {
    "sampling": "UniformWindows", "retention": "RecycleOldest",
    "flow_control": ReplayRules.RAW_CONSUMER_RULES["flow_control"]}      # NoFlowControl


class _UniformWarmupRolloutPolicy(RolloutPolicy):
    """``algo_cfg.warmup_actions: uniform``: while ``warming_up()`` holds, the action in the
    record is replaced by a uniform draw over the action bounds. The actor still runs, so its
    recurrent rollout state advances as usual. Two stored fields would describe the actor's
    draw rather than the executed one — the record's ``log_prob`` (stored only under SAC's
    ``entropy.n_step_correction: stored``) and the Q critics' rollout state, which
    ``RolloutPolicy.act`` advances with the actor's action before the replacement (stored only
    under ``critic_state_init: stored``) — and both pairings are rejected at construction, so
    no stored field goes stale with the replaced action."""

    def __init__(self, *, warming_up: Callable[[], bool], low: Tensor, high: Tensor,
                 **kwargs: Any) -> None:
        """Bind the ``warming_up`` predicate (read every step, no collective) and the action
        bounds the uniform draws span; ``kwargs`` go to :class:`RolloutPolicy`."""
        super().__init__(**kwargs)
        self.warming_up = warming_up
        self._low, self._high = low, high

    def act(self, obs: Dict[str, Tensor],
            critic_obs: Optional[Tensor] = None) -> RolloutRecord:
        """The actor's record with its action replaced by a uniform draw over the bounds while
        the warm-up holds; the actor still ran, so its rollout state advanced as usual."""
        record = super().act(obs, critic_obs=critic_obs)
        if self.warming_up():
            record.action = self._low + (self._high - self._low) * torch.rand_like(record.action)
        return record


@register_algorithm("sac")
@register_algorithm("td3")
class OffPolicy(Algorithm):
    """Replay-based actor-critic with twin Q networks and Polyak targets."""

    consumer_granularity = "window"
    staleness_tolerant = True
    supports_membership_change = True

    def validate_membership_change(self, world_size: int) -> None:
        super().validate_membership_change(world_size)
        if self._reward_statistics_source is not None:
            raise ValueError("Membership changes with collector reward statistics are not supported")

    def _rewrap_membership_modules(self) -> None:
        """Rebuild the actor, auxiliary owners and every Q-critic reducer."""
        super()._rewrap_membership_modules()
        self.q_critic.rewrap_distributed()

    # ------------------------------------------------------------------
    # Registry classmethods — see :mod:`dex_rl.algos.registry`.
    # ------------------------------------------------------------------

    @classmethod
    def setup(
        cls,
        *,
        exp: Any,
        policy: ComposedPolicy,
        buffer: Buffer | None = None,
        dist_ctx: Optional[DistributedContext] = None,
        **_: Any,
    ) -> "OffPolicy":
        """Training-time construction from a resolved run config."""
        algo = cls(policy, buffer, exp.algo_cfg,
                   rollout_horizon=exp.rollout_horizon,
                   q_critic_cfg=exp.q_critic, dist_ctx=dist_ctx)
        if algo.warmup_actions == "uniform" and exp.init_policy_ckpt:
            # The registry applies the weights-only warm start right after this returns;
            # under `uniform` the seeded actor's draws would then be replaced for the
            # whole fill up to algo_cfg.replay.min_complete_slots — the opposite of what the
            # warm start is for.
            raise ValueError(
                "algo_cfg.warmup_actions='uniform' together with init_policy_ckpt "
                f"({exp.init_policy_ckpt!r}): the warm-started actor would be replaced by "
                "uniform draws for the whole fill up to algo_cfg.replay.min_complete_slots. Use "
                "warmup_actions='policy' with a warm start, or drop init_policy_ckpt.")
        return algo

    @classmethod
    def load_policy(
        cls,
        *,
        ckpt_path: str,
        cfg: Any,
        num_envs: int,
        device: str,
    ) -> ComposedPolicy:
        """Eval-time actor reconstruction from a checkpoint. The critics are
        learner-only, so deployment restores the actor alone."""
        policy_cfg = cfg["policy"] if isinstance(cfg, dict) else cfg.policy
        algo_cfg = cfg["algo_cfg"] if isinstance(cfg, dict) else cfg.algo_cfg
        return load_policy(ckpt_path, policy_cfg,
                           num_envs=num_envs, device=device, frozen=True,
                           normalization=parse_normalization_cfg(algo_cfg))

    def networks_for_sharing(self) -> Dict[str, nn.Module]:
        """Only the actor reaches the rollout side — Q values are never needed
        to act, so the critics stay on the learner."""
        return {"model": unwrap_ddp(self.policy)}

    def networks(self) -> Dict[str, nn.Module]:
        """Every learner-side network, including the critics and their targets (the shared
        trunk's lagged copy too: a recording puts every one of these back after its warm-up)."""
        nets: Dict[str, nn.Module] = {"model": unwrap_ddp(self.policy)}
        for i, graph in enumerate(self.q_critic.graphs):
            nets[f"q_critic_{i}"] = graph
        for i, target in enumerate(self.q_critic.targets):
            nets[f"target_q_critic_{i}"] = target
        if self.q_critic.trunk is not None:
            nets["q_critic_trunk"] = self.q_critic.trunk
            nets["target_q_critic_trunk"] = self.q_critic.target_trunk
        if self.target_policy is not None:
            nets["target_model"] = self.target_policy
        if self._target_trunk is not None:
            nets["target_trunk"] = self._target_trunk
        if self.exploration is not None:
            nets.update(self.exploration.networks())
        return nets

    def optimizers(self) -> dict[str, torch.optim.Optimizer]:
        """Actor, Q critics, and optional temperature/shared-encoder/exploration
        predictor optimizers."""
        optimizers = {"policy": self.optimizer, "critic": self.q_critic.optimizer}
        if self.alpha_optimizer is not None:
            optimizers["temperature"] = self.alpha_optimizer
        if self.trunk_optimizer is not None:
            optimizers["trunk"] = self.trunk_optimizer
        if self.exploration is not None and self.exploration.optimizer is not None:
            optimizers["exploration"] = self.exploration.optimizer
        return optimizers

    _reward_statistics_source: RewardStatisticsSource | None = None
    _reward_statistics_baseline: Tensor | None = None
    _reward_statistics_min_count: Tensor | None = None
    #: ``collector_reward_statistics`` of a checkpoint restored before a bind; the bind adopts it.
    _restored_collector_statistics: dict | None = None

    @property
    def reward_statistics_config(self) -> dict | None:
        if not self.reward_normalizer.has_running_stats:
            return None
        return self.reward_normalizer.statistics_config

    def bind_reward_statistics(self, source: RewardStatisticsSource) -> None:
        if self.dist.backend is not None:
            raise ValueError("Host membership with collector reward statistics is not supported")
        import torch.distributed as dist

        # Rank-local faults travel inside the gathered declaration so every rank
        # enters the collective and fails with the same message; a raise before it
        # would leave the peers waiting in all_gather_object.
        valid_source = isinstance(source, RewardStatisticsSource)
        session_id = source.session_id if valid_source else None
        declaration = (session_id, self.reward_statistics_config,
                       self._reward_statistics_source is not None, not session_id, valid_source)
        declarations = [declaration]
        if dist.is_available() and dist.is_initialized():
            declarations = [None] * dist.get_world_size()
            dist.all_gather_object(declarations, declaration)
        if any(not item[4] for item in declarations):
            raise TypeError("source must implement RewardStatisticsSource on every learner rank")
        if any(item[1] is None for item in declarations):
            raise ValueError("scalar rewards do not need a statistics source")
        if any(item[2] for item in declarations):
            raise RuntimeError("collector reward statistics are already bound")
        if any(item[3] for item in declarations):
            raise ValueError("collector reward statistics need an experiment session id")
        if any(item != declaration for item in declarations):
            raise ValueError("learner ranks disagree on collector reward statistics configuration/session")
        self._reward_statistics_source = source
        if self._restored_collector_statistics is not None:
            self._adopt_checkpoint_statistics(self._restored_collector_statistics)
            self._restored_collector_statistics = None

    def _adopt_checkpoint_statistics(self, previous: dict | None) -> None:
        """Seed the baseline from a restored checkpoint so collector history is counted once.

        Same session: the saved baseline plus the cumulative source; the restored
        count arms the lost-history guard. Another session, or none recorded: the
        restored moments become the baseline for new collection.
        """
        if previous and previous.get("session_id") == self._reward_statistics_source.session_id:
            self._reward_statistics_baseline = previous["baseline"].to(self.device).clone()
            self._reward_statistics_min_count = self.reward_normalizer.moments()[0].clone()
        else:
            self._reward_statistics_baseline = self.reward_normalizer.moments()

    @torch.no_grad()
    def _advance_external_reward_statistics(self) -> None:
        from dex_rl.core.reward_statistics import combine_reward_moments, global_reward_moments

        if self.dist.backend is not None:
            raise ValueError("collector reward statistics do not support a host collective backend")
        if self._reward_statistics_baseline is None:
            self._reward_statistics_baseline = self.reward_normalizer.moments()
        try:
            local = self._reward_statistics_source.read().to(device=self.device, dtype=torch.float64)
            if local.shape != (4,):
                raise ValueError("reward statistics source must return four moments")
        except Exception as error:
            print(f"[reward statistics] source read failed: {error}", flush=True)
            # Every rank enters the same collective even if its local store failed.
            # The shared invalid snapshot verdict below aborts all ranks together.
            local = torch.full((4,), float("nan"), dtype=torch.float64, device=self.device)
        merged = combine_reward_moments(
            self._reward_statistics_baseline, global_reward_moments(local))
        if self._reward_statistics_min_count is not None:
            # One check on resume, shared by all ranks after the collective. A
            # deleted statistics store cannot silently replace checkpoint history.
            if bool(merged[0] < self._reward_statistics_min_count):
                raise RuntimeError("collector reward statistics lost since checkpoint; "
                                   "restore the experiment statistics store or start a new experiment")
            self._reward_statistics_min_count = None
        self.reward_normalizer.replace_moments(merged)

    def prepare_modification(self, changes: dict[str, Any], *, checkpoint: dict[str, Any] | None = None,
                             restore_training_state: bool = False) -> Modification:
        from dex_rl.core.modification import positive, prepare_checkpoint

        if self.step_runner.compile_mode is not None and (changes or checkpoint is not None):
            raise ValueError("algo_cfg.compile_mode: live modification requires uncompiled execution")
        integers = {"gradient_steps", "policy_delay", "num_updates", "target.update_freq"}
        scalars = {"max_grad_norm", "target.tau"}
        for path, value in changes.items():
            if path not in integers | scalars | {"optimizer.lr"}:
                raise ValueError(f"algo_cfg.{path}: not supported by live modification; restart required")
            if path == "optimizer.lr" and self.lr_scheduler is not None:
                raise ValueError("algo_cfg.optimizer.lr: scheduler owns LR; restart to change its configuration")
            positive(value, f"algo_cfg.{path}", integer=path in integers,
                     maximum=1.0 if path == "target.tau" else None,
                     infinite=path == "max_grad_norm")
        if "num_updates" in changes and changes["num_updates"] <= self._update_count:
            raise ValueError("algo_cfg.num_updates must exceed completed updates")
        state = prepare_checkpoint(self, checkpoint, restore_training_state)
        return Modification(dict(changes), state, restore_training_state)

    def apply_modification(self, change: Modification) -> None:
        from dex_rl.core.modification import apply_checkpoint, set_config_value
        from dex_rl.utils.optim import set_lr

        self.step_runner.invalidate_recordings()
        apply_checkpoint(self, change)
        attributes = {"target.tau": "target_tau", "target.update_freq": "target_update_freq"}
        for path, value in change.changes.items():
            if path == "optimizer.lr":
                set_lr(self.optimizer, value)
                self._opt_cfg["lr"] = value
                self.lr = value
            else:
                setattr(self, attributes.get(path, path), value)
            set_config_value(self._cfg, path, value)
        if "num_updates" in change.changes:
            for scheduler, cfg in ((self.lr_scheduler, self._sched_cfg),
                                   (self.alpha_lr_scheduler, self._alpha_sched_cfg)):
                set_update_horizon(scheduler, self.num_updates, cfg=cfg)
            if self._critic_horizon_from_budget:
                set_update_horizon(self.q_critic.lr_scheduler, self.num_updates, cfg=self._critic_scheduler_cfg)
        if change.checkpoint is not None and not change.restore_training_state and self._target_trunk is not None:
            soft_update(self._target_trunk, self._trunk, 1.0)
        if "max_grad_norm" in change.changes:
            for step in self.step_runner.optimizer_steps:
                if step.clip:
                    step.max_grad_norm = self.max_grad_norm

    def validate_external_collection(self) -> None:
        """Require external reward transport and reject local-only collection features."""
        if self._reward_statistics_source is None:
            self.reward_normalizer.validate_external_collection()
        reject_uniform_warmup_for_external_collection(self.warmup_actions)
        if self.truncation_bootstrap == "terminal_obs":
            raise NotImplementedError(TERMINAL_OBS_NEEDS_LOCAL_COLLECTOR)

    @property
    def warming_up(self) -> bool:
        """The uniform warm-up phase: no gradient step taken yet — literally "ends for good at
        the first gradient step". ``_grad_steps`` advances only on the branch of ``update()``
        that every rank takes together (its readiness gate is the MIN consensus
        ``dist.all_ranks``), so the predicate is rank-consistent without a collective here,
        where the rollout policy reads it every step; a rank-local ``ready_to_draw()`` would
        end the phase early on the rank whose shard fills first and hand its ring the
        untrained actor's draws until consensus. Single-process the difference is at most
        one collection round of uniform draws after the ring is ready. The ring is not
        checkpointed, so a resumed run refills it from empty; ``_grad_steps`` restores, so the
        trained actor does the refilling — as ``policy_update_after`` skips its phase on
        resume."""
        return self._grad_steps == 0

    def bind_buffer(self, buffer: Buffer) -> None:
        """Bind the replay backing. A recurrent update first probes the sampler's
        ``window_starts`` at its configured ``stride``: the host probes only at stride 1, and
        ``snapshot_at`` indexes this grid with no per-draw check.
        """
        # The host probes at stride 1; snapshot_at indexes this stride's grid with no
        # per-draw check, so probe it here (grid arithmetic is device-independent).
        if self.stride > 1:
            probe_window_starts(self.sampling, max_start=buffer.T - 1, device="cpu", stride=self.stride)
        super().bind_buffer(buffer)

    REPLAY_DEFAULTS = REPLAY_DEFAULTS                  # declared at the top of this file
    CONFIG_CLASS = OffPolicyConfig
    RENAMED_CONFIG_KEYS = {"raw_mean_bounds": "pre_tanh_penalty"}

    #: The shared trunk's optimizer step, with no forward of its own: zeroed at the top of the critic
    #: step and stepped in ``_trunk_step``, on the gradient the critic backward and (when not
    #: detached) the actor backward leave on the trunk. All-reduced by hand: the trunk's parameters
    #: are out of the policy's DDP reducer (``DistributedConfig.ignored_parameters``, declared in
    #: ``distributed_config`` -- a gradient more than one recorded step touches is owned by no
    #: reducer), so nothing else averages that gradient across ranks; the treatment ``log_alpha``
    #: gets, for the same reason. Bound ``None`` without a trunk (``trunk_optimizer`` is ``None``).
    trunk_opt_step = accumulated_step("trunk", optimizer="trunk_optimizer", allreduce_grads=True)

    def __init__(
        self,
        policy: ComposedPolicy,
        buffer: Buffer | None,
        cfg: Union[OffPolicyConfig, dict],
        q_critic_cfg: Optional[dict] = None,
        dist_ctx: Optional[DistributedContext] = None,
        *,
        rollout_horizon: int | None = None,
    ) -> None:
        """Bind the actor, parse the config and build the replay actor-critic in dependency
        order.

        The Q critic is built and validated (distribution, recurrence, shared
        trunk, action path) before the buffer declarations, since what it emits decides the
        legal TD objective and the fields to store; the exploration module, when configured, follows
        the critic and precedes those declarations, since a dedicated curiosity key is a
        ring field; temperature, targets and losses precede the DDP
        wrap, the optimizer follows it, the rollout policy is the uniform warm-up variant
        under ``warmup_actions: uniform``, and the optimizer steps (``@optimizer_step``, the
        trunk's ``accumulated_step``) are bound last because they resolve everything above --
        under ``cuda_graph`` their optimizers then take the tensor lr a replayed step reads, and
        the bind ends with the runner's device check. Resolved defaults are backfilled into
        ``cfg`` for the saved run config.
        """
        if isinstance(cfg, OffPolicyConfig):
            cfg = asdict(cfg)
        self._cfg = cfg
        self._resolve_replay_cfg(cfg)

        self.policy: ComposedPolicy = policy
        self._init_buffer_geometry(
            buffer, rollout_horizon, action_chunk_size=1, decision_seq_length=1
        )
        self.losses = LossRegistry()
        self.dist = dist_ctx or DistributedContext()

        self._parse_cfg(cfg)
        # Straight after the parse: the runner's own refusals (an unknown compile mode,
        # cudagraph trees with a recording or under DDP, an fp16 scaler with a recording).
        self._init_step_runner(
            compile_mode=self.compile_mode,
            cuda_graph=self.cuda_graph,
            amp=self.amp,
            amp_dtype=self.amp_dtype,
            device=self.device,
        )
        # The window reduction is compiled under compile_mode in every mode that compiles, a
        # distributed recording included (no module inside, so dynamo has no DDP wrapper to break
        # on): a dozen elementwise kernels over (B, n_step) that inductor fuses into two, which is
        # what the critic step then records under cuda_graph (the recorded shadow-hand step is
        # GPU-bound, so its kernels count).
        self.reduce_windows = self.step_runner.compile_function(self._reduce_windows)
        self._backfill_resolved_cfg()
        self._validate_policy()
        self._attach_obs_normalizer()
        self.reward_normalizer = RewardNormalizer.from_config(
            self._reward_norm_cfg, num_envs=self.num_envs, gamma=self.gamma,
            device=self.device, where="algo_cfg.normalization.reward")

        self._init_q_critic(q_critic_cfg)
        # Straight after the critic is built: what it emits decides which TD
        # objective is legal, and a rejected combination should be reported
        # before anything else is constructed against it.
        self._validate_critic_distribution()
        # Same reason: ``critic_state_init: stored`` needs a recurrent critic to
        # have state to snapshot.
        self._validate_recurrent()
        if self.truncation_bootstrap == "terminal_obs" and self.is_recurrent:
            raise NotImplementedError(
                "algo_cfg.truncation_bootstrap='terminal_obs' is implemented for the flat "
                "(non-recurrent) sampler only; the sequence sampler bootstraps pre-timeout.")
        # Before the ring is declared: a dedicated curiosity key is a ring field, and the
        # declaration dedupes curiosity keys against the critic's stored ones.
        expl_cfg = cfg.get("exploration")
        if expl_cfg and "predictor_update" in expl_cfg:
            raise ValueError(
                "algo_cfg.exploration.predictor_update is the on-policy loop's epoch gate; the "
                "off-policy path steps the module once per sampled batch and never reads it. "
                "Remove the key (IntrinsicRewardModule.predictor_update states the rule).")
        self._init_exploration(cfg)
        # Before the DDP wrap and the optimizer: the trunk is a policy submodule
        # whose parameters the actor optimizer must then exclude.
        self._init_shared_trunk()
        # After the trunk: with one shared, the probe takes the critic's input
        # width from it rather than from the (now empty) q_critic.obs_specs.
        self._validate_critic_action_path()
        self._declare_buffer_tensors()
        if buffer is not None:
            self.bind_buffer(buffer)
        self._init_temperature()

        # Deep-copied before the DDP wrap so the target carries the bare policy.
        self._init_target_policy()
        self._init_target_bounds()
        self.register_losses()
        if self.pre_tanh_penalty is not None and "pre_tanh_penalty" not in self.losses:
            raise ValueError(
                "algo_cfg.pre_tanh_penalty is enabled but register_losses() did not register "
                "the pre_tanh_penalty loss; extend super().register_losses() or disable it")
        self._wrap_distributed("policy")
        self._init_optimizer()

        # ``critic_obs_keys`` tells the collector which raw env fields to
        # assemble for a critic; ``None`` when the critic reads the
        # very observations the actor already stores. ``q_critic`` is passed only
        # under ``critic_state_init: stored``, where the rollout advances the
        # critics' recurrent state — the learner still owns them for IPC.
        rollout_kwargs = dict(
            policy=self.policy, critic_obs_keys=self._external_critic_obs_keys,
            q_critic=(self.q_critic if self.critic_state_init == "stored" else None))
        if self.warmup_actions == "uniform":
            low, high = self._action_bounds_tensors()
            self.rollout_policy = _UniformWarmupRolloutPolicy(
                warming_up=lambda: self.warming_up, low=low, high=high, **rollout_kwargs)
        else:
            self.rollout_policy = RolloutPolicy(**rollout_kwargs)
        self.rollout_policy.decision_horizon = self.decision_horizon
        self.rollout_policy.decision_seq_length = self.decision_seq_length
        self.rollout_policy.decision_snapshot_stride = self.stride

        # Last: the optimizer steps (the trunk's declared on the class included) resolve the
        # losses, the critic, the trunk, the temperature and the exploration module, so
        # everything they name has to exist first. Under cuda_graph every optimizer must be
        # capturable + fused and takes the tensor lr a replayed step reads (StepRunner.register);
        # the bind ends with the runner's device check, so every refusal above is reachable
        # without a GPU.
        self._bind_optimizer_steps(max_grad_norm=self.max_grad_norm)

        self._update_count = 0
        self._grad_steps = 0
        self._normalizer_cursor = 0

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    def _parse_cfg(self, cfg: dict) -> None:
        """Read ``algo_cfg`` onto attributes with the dataclass defaults as fallbacks;
        :meth:`_backfill_resolved_cfg` writes the effective values back afterwards.

        Keys that moved into ``algo_cfg.replay`` or the host ``buffer`` block raise naming
        their new home; the window sampler is built from the resolved replay block;
        ``warmup_actions`` and ``truncation_bootstrap`` take the dataclass defaults and are
        range-checked; ``actor_action: sample`` requires ``target.action_noise`` with
        ``std > 0``; ``max_grad_norm: null`` is refused (``.inf`` disables clipping);
        on-policy value and advantage normalization are rejected.
        Sets ``min_draw_span = n_step + 1`` before the recurrent block may widen it.
        """
        self.policy_loss = require_choice(
            cfg, "policy_loss", POLICY_LOSSES, where="algo_cfg")

        self._parse_actor_action_cfg(cfg)
        if "raw_mean_bounds" in cfg:
            self.validate_config_keys(cfg)
        self.pre_tanh_penalty = parse_pre_tanh_penalty_cfg(
            cfg.setdefault("pre_tanh_penalty", OffPolicyConfig.pre_tanh_penalty))
        if self.pre_tanh_penalty is not None and self.policy_loss != "td3":
            raise ValueError("algo_cfg.pre_tanh_penalty requires policy_loss='td3'")
        #: How the actor objective collapses the critic ensemble. Separate from
        #: `target.reduction`: the min is a target correction, and whether it
        #: also belongs in the policy gradient is a different question.
        self.actor_q_reduction = require_choice(
            cfg, "actor_q_reduction", ENSEMBLE_REDUCTIONS, where="algo_cfg")

        self.gamma         = cfg.get("gamma",         0.99)
        self.n_step        = int(cfg.get("n_step",    1))
        self.batch_size    = int(cfg.get("batch_size", 256))
        for moved, home in (("sampling", "algo_cfg.replay.sampling"),
                            ("warmup_transitions", "algo_cfg.replay.min_complete_slots (in slots: transitions / T)"),
                            ("replay_capacity", "buffer.capacity_slots (in slots: transitions / T)")):
            if moved in cfg:
                raise ValueError(f"algo_cfg.{moved} has moved to {home}.")
        replay = cfg["replay"]                       # resolved by __init__ before _parse_cfg
        self.sampling      = build_strategy(replay["sampling"], granularity="window")
        self.gradient_steps = int(cfg.get("gradient_steps", 1))
        # Defaulted in the `weight_init` form: the dataclass field is the one source,
        # `setdefault` writes the effective name into the saved run config, and
        # `require_choice` range-checks it like every other mode knob here.
        cfg.setdefault("warmup_actions", OffPolicyConfig.warmup_actions)
        self.warmup_actions = require_choice(
            cfg, "warmup_actions", WARMUP_ACTIONS, where="algo_cfg")

        cfg.setdefault("truncation_bootstrap", OffPolicyConfig.truncation_bootstrap)
        self.truncation_bootstrap = require_choice(
            cfg, "truncation_bootstrap", TRUNCATION_BOOTSTRAPS, where="algo_cfg")
        self.policy_delay  = int(cfg.get("policy_delay", 1))
        self._ready_skew_warned = False
        self._targets_synced = False
        self.max_grad_norm = cfg.get("max_grad_norm", 1.0)
        if self.max_grad_norm is None:
            # `null` reads like "no clipping" but reaches clip_grad_norm_ and
            # dies on float(None) at the first gradient step — after the sim has
            # booted. `.inf` is how the configs express no clipping.
            raise ValueError(
                "algo_cfg.max_grad_norm is null; use .inf to disable clipping, "
                "or a positive float to enable it.")
        self.max_grad_norm = float(self.max_grad_norm)
        if not self.max_grad_norm > 0.0:
            raise ValueError(
                f"algo_cfg.max_grad_norm must be > 0 (.inf disables clipping), "
                f"got {self.max_grad_norm}")
        self.q_loss_type   = str(cfg.get("q_loss_type", "mse")).lower()
        self.num_envs      = cfg.get("num_envs", 1)
        self.device        = cfg.get("device",   "cpu")
        self.compile_mode = self._parse_compile_mode(cfg)
        self.cuda_graph = bool(cfg.get("cuda_graph", False))
        self.amp = cfg.get("amp", False) and "cuda" in str(self.device)
        # `amp_dtype` is the one config field whose attribute is not of the
        # declared type: the config names a dtype, this holds the dtype itself.
        # `_backfill_resolved_cfg` copies every unset field off the instance, so
        # left absent it would write a `torch.dtype` into the config that
        # `save_metadata` serializes — and yaml cannot represent one, which kills
        # the run at startup. `setdefault` puts the *name* there instead.
        self.amp_dtype = resolve_amp_dtype(
            str(cfg.setdefault("amp_dtype", "fp16")),
            enabled=self.amp, where="algo_cfg")
        self.shard_strategy = str(cfg.get("shard_strategy", "ddp")).lower()
        self.nan_guard = cfg.get("nan_guard", False)
        #: Abort once |q_mean| passes this. A diverging critic stays finite —
        #: values of 1e10 have been observed while nan_guard saw nothing — so it
        #: needs its own ceiling, set far above any healthy magnitude. ``None``
        #: disables it.
        limit = cfg.get("q_divergence_limit")
        self.q_divergence_limit = None if limit is None else float(limit)
        if self.q_divergence_limit is not None and self.q_divergence_limit <= 0.0:
            raise ValueError(
                f"algo_cfg.q_divergence_limit must be > 0 or null, got "
                f"{self.q_divergence_limit}")

        if self.n_step < 1:
            raise ValueError(f"algo_cfg.n_step must be >= 1, got {self.n_step}")
        if self.gradient_steps < 1:
            raise ValueError(
                f"algo_cfg.gradient_steps must be >= 1, got {self.gradient_steps}")
        if self.policy_delay < 1:
            raise ValueError(
                f"algo_cfg.policy_delay must be >= 1, got {self.policy_delay}")
        self.min_draw_span = self.n_step + 1

        norm = parse_normalization_cfg(cfg)
        self.normalize_obs = norm["normalize_obs"]
        self.obs_clip      = norm["obs_clip"]
        self._ignore_keys_normalize: list = norm["ignore_keys_normalize"]
        self._reward_norm_cfg = norm["reward"]
        if norm["normalize_value"] or norm["normalize_advantage"]:
            raise ValueError(
                "algo_cfg.normalization.value / .advantage are on-policy settings: "
                "there is no value head to normalize and no advantage to standardize. "
                "Q targets are bootstrapped from the critics — disable both.")
        self._refuse_task_block(cfg)

        if not cfg.get("optimizer"):
            raise ValueError("algo_cfg must declare an 'optimizer' block for the actor, "
                             "e.g. {type: torch.optim.Adam, lr: 3.0e-4}")
        self._opt_cfg = dict(cfg["optimizer"])
        self.lr = float(self._opt_cfg["lr"])
        self._sched_cfg = dict(cfg["lr_scheduler"]) if cfg.get("lr_scheduler") else None
        self.num_updates = int(cfg.get("num_updates", 0))

        self._parse_target_cfg(cfg)
        if self.actor_action == "sample" and not self.target_noise_std:
            raise ValueError(
                "algo_cfg.actor_action='sample' evaluates the actor loss at a draw with "
                "the critic target's smoothing noise, so algo_cfg.target.action_noise "
                "{std > 0, clip} must be set (got std="
                f"{'null' if self.target_noise_std is None else self.target_noise_std}): "
                "the icdf sampler divides by that std, and a zero draws nothing -- use "
                "actor_action='mode' for the same objective.")
        self._parse_entropy_cfg(cfg)
        self._parse_recurrent_cfg(cfg)

    @staticmethod
    def _parse_compile_mode(cfg: dict) -> Optional[str]:
        """``algo_cfg.compile_mode``: a torch.compile mode, or ``None`` for eager. The
        :class:`~dex_rl.core.step_runner.StepRunner` checks it against the modes torch
        documents (``_init_step_runner``, at construction) rather than handing it to
        ``torch.compile``, which would only reject it on the first gradient step -- after the
        simulator has booted.
        """
        mode = cfg.get("compile_mode")
        return None if mode is None else str(mode)

    def _parse_actor_action_cfg(self, cfg: dict) -> None:
        """Which action the deterministic-policy objective maximizes Q at.

        ``mode`` is TD3 as published: the gradient reaches Q through the
        deterministic action. ``sample`` evaluates Q at a fresh draw around the
        head's ``loc`` — the mode under ``tanh_loc``, the raw mean otherwise — with
        the critic target's smoothing noise — ``target.action_noise`` std and clip —
        taken through the head's own sampler (its
        ``sampling_mode``: a renormalized truncated draw, or the clamped draw with
        its straight-through gradient), so the objective averages over the noise
        the target is smoothed with rather than its centre; under the clamp
        sampler this is URL Benchmark's actor update. It is a draw of its own:
        not the stored action, and not the head's exploration draw, whose σ and
        ``noise_clip`` govern acting only.

        SAC has no such choice — its objective needs a reparameterized sample
        and that sample's log-probability — so declaring one there is a
        misconfiguration rather than a no-op.
        """
        if self.policy_loss != "td3":
            # ``asdict(OffPolicyConfig)`` materializes every default, so the
            # guard compares against the default rather than testing for the
            # key's presence — same convention as ``q_loss_type``.
            if cfg.get("actor_action", "mode") != "mode":
                raise ValueError(
                    f"algo_cfg.actor_action is only meaningful for "
                    f"policy_loss='td3'; {self.policy_loss!r} always "
                    f"differentiates through a reparameterized sample.")
            self.actor_action = None
            return

        self.actor_action = require_choice(
            cfg, "actor_action", TD3_ACTOR_ACTIONS, where="algo_cfg")

    def _actor_objective_action(self, dist: Distribution) -> Tensor:
        """The action the TD3 actor loss evaluates Q at."""
        if self.actor_action == "mode":
            return dist.mode
        if self.actor_action == "sample":
            # ``_validate_policy`` admits ``sample`` on a truncated head only, and the noise
            # tensors exist whenever the target noise does (``_parse_cfg`` requires it).
            assert isinstance(dist, TruncatedGaussian)
            assert self._actor_noise_scale is not None and self._actor_noise_clip is not None
            return dist.with_noise(self._actor_noise_scale, self._actor_noise_clip).rsample()
        raise ValueError(f"unhandled actor_action {self.actor_action!r}")

    def _actor_action_and_context(
        self, dist: Distribution,
    ) -> Tuple[Tensor, Dict[str, Any]]:
        """The action the actor objective maximizes Q at, and its loss context.

        SAC needs a reparameterized sample and that sample's log-probability;
        TD3's action depends on ``actor_action`` and carries no log-probability
        into its loss.
        """
        ctx: Dict[str, Any] = {}
        if self.policy_loss == "td3":
            if self.pre_tanh_penalty is not None:
                # The action-space mean has zero derivative once tanh saturates.
                ctx["pre_tanh_loc"] = dist.raw_loc
            action_pi = self._actor_objective_action(dist)
        else:
            action_pi = dist.rsample()
            # Squashing forbids full covariance, so the event dim is diagonal
            # and the head's own reduction is a sum over actions.
            ctx["log_prob_pi"] = dist.log_prob(action_pi).sum(-1)
        if self.entropy_enabled:
            ctx["alpha"] = self.alpha
        return action_pi, ctx

    def _critic_obs(self, batch: Dict[str, Tensor], *, prefix: str = "",
                    target: bool = False, detach: bool = False) -> Dict[str, Tensor]:
        """What the critic graph reads: its own normalized observations, or the
        shared trunk's embedding of the actor's.

        ``target`` selects the lagged trunk for the bootstrap; ``detach`` cuts
        the actor loss's path into the live one. Both are ignored without a
        shared trunk, where the critic owns its encoder and the target ensemble
        carries its own copy of it.
        """
        if self.shared_trunk is not None:
            return self._trunk_emb(batch, prefix=prefix, target=target, detach=detach)
        return self.q_critic.normalize_obs(
            {key: batch[f"{prefix}{key}"] for key in self.q_critic.obs_keys})

    def _critic_ctx(self, q_values: Tensor, next_q_values: Tensor,
                    next_log_prob: Optional[Tensor],
                    batch: Dict[str, Tensor]) -> Dict[str, Any]:
        """The TD regression context: scored values plus the target's parts.

        The target itself is assembled by :class:`QValueLoss`, so the entropy
        terms are passed through only when a temperature exists — their absence
        is what makes the target a plain Q rather than a soft one.
        """
        ctx: Dict[str, Any] = {
            "q_values":       q_values,
            "next_q_values":  next_q_values,
            "nstep_reward":   batch["nstep_reward"],
            "discount":       batch["discount"],
            "bootstrap_mask": batch["bootstrap_mask"],
        }
        if self.entropy_enabled:
            ctx["alpha"] = self.alpha
            ctx["next_log_prob"] = next_log_prob
            if self.n_step_entropy == "stored":
                ctx["nstep_log_prob"] = batch["nstep_log_prob"]
        return ctx

    def _parse_recurrent_cfg(self, cfg: dict) -> None:
        """Parse the ``recurrent`` block. Required for a recurrent policy and
        rejected for a feed-forward one, so the two can never disagree."""
        recurrent = dict(cfg.get("recurrent") or {})
        self.seq_length = 1
        self.decision_seq_length = 1
        self.burn_in = 0
        self.stride = 1
        self.state_init = None
        self.critic_state_init = "zero"
        if not recurrent:
            return
        where = "algo_cfg.recurrent"
        self.seq_length = int(require_explicit(recurrent, "seq_length", where=where))
        self.decision_seq_length = self.seq_length
        if self.seq_length < 1:
            raise ValueError(f"{where}.seq_length must be >= 1, got {self.seq_length}")
        self.burn_in = int(require_explicit(recurrent, "burn_in", where=where))
        if self.burn_in < 0:
            raise ValueError(f"{where}.burn_in must be >= 0, got {self.burn_in}")
        if dict(cfg.get("entropy") or {}).get("n_step_correction") == "stored":
            raise ValueError(
                f"{where}: entropy.n_step_correction='stored' is not implemented "
                "for the recurrent update — its window reduction never produces the "
                "stored nstep_log_prob the target reads (only the flat one does), "
                "so the first gradient step would KeyError after the simulator has "
                "booted. Use 'none'."
            )
        self.state_init = require_choice(
            recurrent, "state_init", STATE_INITS, where=where)
        # Window starts advance by `stride`. Equal to `seq_length` they tile, and
        # each transition is scored at exactly one within-window position;
        # smaller they overlap, as R2D2's adjacent sequences do. Optional and
        # equal to `seq_length` by default, which tiles.
        self.stride = int(recurrent.get("stride", self.seq_length))
        if self.stride < 1 or self.seq_length % self.stride:
            raise ValueError(
                f"{where}.stride must be >= 1 and divide seq_length="
                f"{self.seq_length}, got {self.stride}. Window starts sit on the "
                f"stride grid and stored-state snapshots are written on it, so a "
                f"stride that does not divide the window would ask for a snapshot "
                f"where none exists.")
        # Optional, defaulting to ``zero`` — no critic state is collected.
        # ``stored`` opts the critics into the actor's rollout-snapshot path; it
        # requires a recurrent critic, checked in _validate_recurrent once the
        # critic is built.
        critic_init = str(recurrent.get("critic_state_init", "zero")).lower()
        if critic_init not in CRITIC_STATE_INITS:
            raise ValueError(
                f"{where}.critic_state_init must be one of "
                f"{CRITIC_STATE_INITS}, got {critic_init!r}")
        self.critic_state_init = critic_init
        if critic_init == "stored" and self.warmup_actions == "uniform":
            # RolloutPolicy.act advances the Q critics' recurrent state with the
            # actor's own draw before the warm-up policy replaces the executed
            # action, so every stored critic init state would summarize an action
            # history the ring does not hold — the stale-stored-field class the
            # n_step_correction='stored' pairing is rejected for.
            raise ValueError(
                f"{where}.critic_state_init='stored' cannot pair with "
                f"algo_cfg.warmup_actions='uniform': the rollout advances the Q critics' "
                f"recurrent state with the actor's draw before the warm-up replaces the "
                f"executed action, so the stored critic init states would describe an "
                f"action history the ring does not hold. Use critic_state_init='zero' "
                f"with a uniform warm-up, or warmup_actions='policy'.")
        # A sequence draws a whole window, not a single transition, so the ring
        # must hold one before the first gradient step.
        self.min_draw_span = self.burn_in + self.seq_length + self.n_step

    def _validate_recurrent(self) -> None:
        """Cross-check the recurrent settings against the built critic.

        ``critic_state_init: stored`` runs the critic during rollout to advance
        its recurrent state; a feed-forward critic has none to advance, so the
        setting is a misconfiguration rather than a silent no-op.

        A **feed-forward critic under a recurrent actor is allowed**, and is the
        right shape whenever the critic is privileged: it reads the true state
        the actor is inferring, so it has nothing to remember, and asking it to
        fit Q over a *learned* recurrent state instead is strictly harder for no
        gain. The reverse — a recurrent critic under a feed-forward update — is
        rejected: only the sequence update unrolls a critic over a window, and
        the flat update would hand it single transitions with no time axis.
        """
        if self.critic_state_init == "stored" and not self.q_critic.is_recurrent:
            raise ValueError(
                "algo_cfg.recurrent.critic_state_init='stored' snapshots the Q "
                "critics' recurrent state during rollout, but the q_critic graph "
                "is feed-forward and has no state to store. Use "
                "critic_state_init='zero' (the default), or give the critic a "
                "recurrent encoder.")
        if self.critic_state_init == "stored" and self.q_critic.trunk is not None:
            raise ValueError(
                "algo_cfg.recurrent.critic_state_init='stored' snapshots one recurrent "
                "state per ensemble member, but q_critic.trunk puts the recurrence in a "
                "prefix the members share, whose state is never collected during rollout. "
                "Use critic_state_init='zero' with a trunk (every window burns in from zero).")
        if self.q_critic.is_recurrent and not self.is_recurrent:
            raise ValueError(
                "the q_critic graph is recurrent but the update is not. A "
                "recurrent critic is only ever unrolled by the sequence update, "
                "which algo_cfg.recurrent enables; the flat update would hand it "
                "single transitions with no time axis. Declare algo_cfg.recurrent "
                "alongside a recurrent policy, or give the critic a feed-forward "
                "encoder.")

    def _parse_target_cfg(self, cfg: dict) -> None:
        """Parse the required ``target`` block (no hidden defaults)."""
        target = cfg.get("target")
        if not target:
            raise ValueError(
                "algo_cfg must declare a 'target' block: {tau, update_freq, "
                "reduction, policy_source, action_noise}")
        where = "algo_cfg.target"
        self.target_tau = float(require_explicit(target, "tau", where=where))
        if not 0.0 < self.target_tau <= 1.0:
            raise ValueError(f"{where}.tau must be in (0, 1], got {self.target_tau}")
        self.target_update_freq = int(
            require_explicit(target, "update_freq", where=where))
        if self.target_update_freq < 1:
            raise ValueError(
                f"{where}.update_freq must be >= 1, got {self.target_update_freq}")
        self.target_reduction = require_choice(
            target, "reduction", ENSEMBLE_REDUCTIONS, where=where)
        self.target_policy_source = require_choice(
            target, "policy_source", TARGET_POLICY_SOURCES, where=where)

        # null disables smoothing; when present both parameters are required.
        noise = require_explicit(target, "action_noise", where=where)
        if noise is None:
            self.target_noise_std = None
            self.target_noise_clip = None
        else:
            self.target_noise_std = float(
                require_explicit(noise, "std", where=f"{where}.action_noise"))
            self.target_noise_clip = float(
                require_explicit(noise, "clip", where=f"{where}.action_noise"))
            if not (math.isfinite(self.target_noise_std) and self.target_noise_std >= 0.0
                    and math.isfinite(self.target_noise_clip) and self.target_noise_clip > 0.0):
                # ``nan < 0`` is False and ``.inf`` would disable the clip, so finiteness is
                # part of the range.
                raise ValueError(
                    f"{where}.action_noise needs std >= 0 and clip > 0, both finite, got "
                    f"std={self.target_noise_std}, clip={self.target_noise_clip}.")

    def _parse_entropy_cfg(self, cfg: dict) -> None:
        """Parse the ``entropy`` block. Absent or ``enabled: false`` means no
        temperature at all — which also drops the entropy term from the target,
        turning the soft Q value back into a plain one."""
        entropy = dict(cfg.get("entropy") or {})
        self.entropy_enabled = bool(entropy.get("enabled", False))
        self.tune_entropy = False
        self.init_alpha = None
        self.target_entropy = None
        self._alpha_opt_cfg = None
        self._alpha_sched_cfg = None
        self.alpha_max = None
        # No temperature means no entropy term anywhere, interior steps included.
        self.n_step_entropy = "none"

        if self.policy_loss == "sac" and not self.entropy_enabled:
            raise ValueError(
                "policy_loss='sac' is maximum-entropy RL and needs "
                "algo_cfg.entropy.enabled=true. Use policy_loss='td3' for a "
                "deterministic actor without a temperature.")
        if self.policy_loss == "td3" and self.entropy_enabled:
            raise ValueError(
                "policy_loss='td3' has no entropy term; set "
                "algo_cfg.entropy.enabled=false.")
        if not self.entropy_enabled:
            return

        where = "algo_cfg.entropy with enabled=true"
        self.init_alpha = float(require_explicit(entropy, "init_alpha", where=where))
        if self.init_alpha <= 0.0:
            raise ValueError(f"{where}: init_alpha must be > 0, got {self.init_alpha}")
        cap = require_explicit(entropy, "alpha_max", where=where)
        self.alpha_max = None if cap is None else float(cap)
        if self.alpha_max is not None:
            if self.alpha_max <= 0.0:
                raise ValueError(
                    f"{where}: alpha_max must be > 0 or null, got {self.alpha_max}")
            if self.alpha_max < self.init_alpha:
                raise ValueError(
                    f"{where}: alpha_max ({self.alpha_max}) is below init_alpha "
                    f"({self.init_alpha}), so the temperature would be clamped "
                    f"before its first update.")
            self._log_alpha_max = math.log(self.alpha_max)
        #: Whether the multi-step target carries the entropy terms of its
        #: interior steps. Unrolling the soft Bellman equation puts one at every
        #: step from t+1 on; omitting them biases an n_step > 1 target low.
        #: `stored` uses the log-probability the behaviour policy recorded — the
        #: trajectory is already off-policy, so the actions are stale either way,
        #: but the density is the old policy's rather than the current one's.
        self.n_step_entropy = require_choice(
            entropy, "n_step_correction", N_STEP_ENTROPY_MODES, where=where)
        if self.n_step_entropy == "stored" and self.n_step == 1:
            raise ValueError(
                f"{where}: n_step_correction='stored' has nothing to correct at "
                f"n_step=1 — a one-step target's only entropy term is the "
                f"bootstrap's, which is always applied. Use 'none'.")
        if self.n_step_entropy == "stored" and self.warmup_actions == "uniform":
            raise ValueError(
                f"{where}: n_step_correction='stored' cannot pair with "
                f"algo_cfg.warmup_actions='uniform'. The ring's log_prob is the "
                f"actor's density of its own draw, but a warm-up row executes and "
                f"stores a uniform action in its place, so the log-probability "
                f"reduced into nstep_log_prob and subtracted from the soft-Q target "
                f"describes an action that was never taken and biases every window "
                f"whose interior holds a warm-up row. Use n_step_correction='none' "
                f"or warmup_actions='policy'.")
        self.tune_entropy = bool(require_explicit(entropy, "tune", where=where))
        if not self.tune_entropy:
            return

        # null means the SAC convention, −dim(A).
        target_entropy = require_explicit(entropy, "target_entropy", where=where)
        if target_entropy is None:
            action_shape = self._cfg.get("action_shape")
            if not action_shape:
                raise ValueError(
                    "algo_cfg.entropy.target_entropy is null (meaning −dim(A)) but "
                    "algo_cfg.action_shape is unset — resolve_env_info fills it, or "
                    "state target_entropy explicitly.")
            target_entropy = -float(action_shape[0])
        self.target_entropy = float(target_entropy)
        self._alpha_opt_cfg = dict(
            require_explicit(entropy, "optimizer", where=where))
        # The temperature takes its own lr_scheduler block, like the actor's and
        # the critics' — without one, a run annealing "the learning rates" would
        # silently leave alpha's constant. Optional and null-by-default, like
        # the other two.
        sched = entropy.get("lr_scheduler")
        self._alpha_sched_cfg = dict(sched) if sched else None

    def _backfill_resolved_cfg(self) -> None:
        """Write resolved defaults back into ``self._cfg`` so the serialized
        ``dex_rl_exp.yaml`` documents the full effective config."""
        for f in fields(OffPolicyConfig):
            if f.name not in self._cfg and hasattr(self, f.name):
                self._cfg[f.name] = getattr(self, f.name)

    def _validate_policy(self) -> None:
        """Reject actor configurations this update rule cannot serve."""
        head = self.policy.action_head
        if head is None:
            raise ValueError(
                "off-policy training needs an action head in the policy graph.")
        if head.action_chunk_size != 1:
            raise ValueError(
                "SAC and TD3 currently support action_chunk_size=1 only. "
                "Macro-action replay and bootstrap targets for larger chunks "
                "have not been implemented.")
        if self.pre_tanh_penalty is not None:
            if (not isinstance(head, GaussianActionHeadBlock)
                    or head.cfg.squash != "truncated" or not head.cfg.tanh_loc):
                raise ValueError(
                    "algo_cfg.pre_tanh_penalty requires a Gaussian head with "
                    "squash='truncated' and tanh_loc=true")
        if self.policy.is_recurrent and self.state_init is None:
            raise ValueError(
                "a recurrent policy requires an algo_cfg.recurrent block "
                "{seq_length, burn_in, state_init} — sequence replay is a "
                "different read path from the flat one and cannot be inferred.")
        if self.state_init is not None and not self.policy.is_recurrent:
            raise ValueError(
                "algo_cfg.recurrent is set but the policy graph is feed-forward; "
                "there is no recurrent state to sample sequences for.")
        squash = getattr(head.cfg, "squash", "none")
        if squash == "none":
            raise ValueError(
                "off-policy actors must be bounded: set squash='tanh' (SAC) or "
                "squash='truncated' with tanh_loc (TD3) on the action head. An "
                "unbounded Gaussian feeds the critic actions the environment "
                "clips away, so Q would be trained on actions never executed.")
        if self.actor_action == "sample" and squash != "truncated":
            raise ValueError(
                "algo_cfg.actor_action='sample' draws around the head's loc in action space "
                "with the critic target's noise through the head's own sampler, which "
                "only squash='truncated' provides (sampling_mode icdf | clamp); a "
                "tanh-squashed head has no action-space noise family. Use "
                "actor_action='mode' or squash='truncated'.")
        if (self.policy_loss == "sac"
                and getattr(head.cfg, "noise_clip", None) is not None):
            # The head's own guard rejects noise_clip for squash='tanh'; the
            # squash='truncated' pairing is only decidable here, where the
            # actor objective is known.
            raise ValueError(
                "noise_clip clamps the sampled draw around the mean without "
                "changing log_prob, so the density SAC consumes — the actor's "
                "entropy bonus and the target's next_log_prob — no longer "
                "describes the actions actually drawn; alpha and the soft "
                "target mis-tune with every metric finite. It is a TD3/DrQ-v2 "
                "exploration knob: remove it from the action head for SAC.")
        if self.policy_loss == "sac" and head.cfg.sampling_mode == "clamp":
            raise ValueError(
                "sampling_mode='clamp' draws mean + noise hard-clamped onto the box: "
                "the law has point masses on the bounds and its log_prob is the "
                "pre-clamp Gaussian's, so the density SAC consumes — the actor's "
                "entropy bonus and the target's next_log_prob — does not describe the "
                "actions drawn. It is a TD3 exploration knob: use sampling_mode='icdf' "
                "or squash='tanh' for SAC.")
        if not isinstance(head.inputs, dict) or "emb" not in head.inputs:
            raise ValueError(
                f"action head must declare a dict 'inputs' with an 'emb' entry; "
                f"got {head.inputs!r}")
        self._emb_key = head.inputs["emb"]
        missing = {spec.name for spec in head.dist_param_specs} - set(head.outputs)
        if missing:
            raise ValueError(f"Off-policy action heads must emit their distribution parameters; "
                             f"missing {sorted(missing)}, declared outputs {head.outputs!r}")
        self._dist_param_outputs = {
            spec.name: head.outputs[spec.name] if isinstance(head.outputs, dict) else spec.name
            for spec in head.dist_param_specs
        }

    def _attach_obs_normalizer(self) -> None:
        """Attach the actor's obs normalizer as a sub-module (rides state_dict).

        It stays in eval mode: statistics advance only over freshly collected
        steps (see :meth:`_advance_normalizer_stats`), never over replayed ones.
        """
        if self.normalize_obs:
            self.policy.set_obs_normalizer(RunningNormDict(
                {k: spec.shape for k, spec in self.policy.obs_specs.items()},
                ignore_keys=self._ignore_keys_normalize,
                clip=self.obs_clip, initial_count=1.0,
            ).to(self.device))
        if self.policy.obs_normalizer is not None:
            self.policy.obs_normalizer.eval()

    def _init_q_critic(self, q_critic_cfg: Optional[dict]) -> None:
        """Build the :class:`QCritic` ensemble from the required ``q_critic`` section.

        ``num_updates`` is inherited from the algorithm unless the block states it, and
        ``weight_init`` is filled in place so the saved run config records it. Also derives
        the critic obs the collector must assemble separately (``_external_critic_obs_keys``)
        and every field needed at the bootstrap state (``_next_keys``).
        """
        if not q_critic_cfg:
            raise ValueError(
                "off-policy training requires a 'q_critic' config section "
                "declaring the Q network graph and its obs_specs.")
        # The critic's schedule runs over the same horizon the algorithm does, so
        # the count comes from there rather than being restated in the q_critic
        # block where the two could drift. An explicit value still wins.
        # ``weight_init`` is filled IN PLACE, where the section lives (``exp.q_critic``):
        # the saved run config then records the effective init; the merged copy below
        # is what the constructor sees.
        q_critic_cfg.setdefault("weight_init", DEFAULT_WEIGHT_INIT)
        self._critic_scheduler_cfg = q_critic_cfg.get("lr_scheduler")
        self._critic_horizon_from_budget = "num_updates" not in q_critic_cfg
        q_critic_cfg = {"num_updates": self.num_updates, **q_critic_cfg}
        self.q_critic = self._build_q_critic(q_critic_cfg)
        # The critic's rollout-state getters eager-init at this width, so it must
        # be set before ``algo_tensor_specs`` reads their shapes (stored mode).
        self.q_critic.set_rollout_num_envs(self.num_envs)
        # Fields the critic reads that the actor does not already store — the
        # collector has to assemble those separately (critic obs).
        external = [k for k in self.q_critic.obs_keys
                    if k not in self.policy.obs_specs]
        self._external_critic_obs_keys = external or None
        # Every field either side needs at the bootstrap state.
        self._next_keys = list(dict.fromkeys(
            list(self.policy.obs_keys) + list(self.q_critic.obs_keys)))

    def _build_q_critic(self, cfg: dict) -> QCritic:
        """Construct the critic ensemble from its merged section (``num_updates`` and
        ``weight_init`` filled). **Override point** — the one construction seam: a subclass
        that runs the ensemble as another :class:`QCritic` (one graph of members-first blocks,
        say) returns it from here and keeps the bookkeeping ``_init_q_critic`` does afterwards
        (the rollout width, the external critic obs, the bootstrap fields) without copying it.
        """
        return QCritic(
            cfg, device=self.device, obs_clip=self.obs_clip,
            dist_ctx=self.dist, amp=self.amp, amp_dtype=self.amp_dtype)

    def _init_shared_trunk(self) -> None:
        """Resolve the shared encoder, its Polyak target and its own optimizer.

        Absent from the config this is a no-op and every path below short-circuits
        on ``self.shared_trunk is None``, so a separate-critic run is untouched.
        """
        self.shared_trunk: Optional[SharedTrunkConfig] = self.q_critic.shared_trunk
        self._trunk: Optional[nn.Module] = None
        self._target_trunk: Optional[nn.Module] = None
        self.trunk_optimizer: Optional[torch.optim.Optimizer] = None
        if self.shared_trunk is None:
            return
        head = self.policy.action_head
        assert head is not None
        if self.shared_trunk.detach and head.distribution_context_keys:
            raise ValueError("External action-head conditioning is incompatible with shared_trunk.detach")

        blocks = self.policy.blocks
        if self.shared_trunk.block not in blocks:
            raise ValueError(
                f"q_critic.shared_trunk.block {self.shared_trunk.block!r} is not "
                f"in the policy graph; available blocks are {sorted(blocks)}.")
        trunk = blocks[self.shared_trunk.block]
        if self.shared_trunk.output not in bus_keys(trunk.outputs):
            raise ValueError(
                f"q_critic.shared_trunk.output {self.shared_trunk.output!r} is "
                f"not written by policy block {self.shared_trunk.block!r}, which "
                f"writes {sorted(bus_keys(trunk.outputs))}.")
        if any(isinstance(m, StatefulBlock) for m in trunk.modules()):
            raise ValueError(
                f"q_critic.shared_trunk.block {self.shared_trunk.block!r} is "
                f"recurrent. Sharing a recurrent trunk means the critics inherit "
                f"the actor's state and burn-in, which is not implemented — and "
                f"it is the arrangement Ni et al. (2110.05038) report failing to "
                f"learn at all. Use a separate q_critic graph for recurrent runs.")
        if self.is_recurrent:
            raise ValueError(
                "q_critic.shared_trunk is not supported for a recurrent update: "
                "the critics would need the trunk unrolled over the same window "
                "with its own burn-in, which is not implemented.")
        if self.amp and needs_grad_scaler(self.amp_dtype):
            raise ValueError(
                "q_critic.shared_trunk does not support amp at amp_dtype='fp16'. "
                "The trunk is stepped by its own optimizer, and neither the "
                "actor's GradScaler nor the critic's would unscale its gradients "
                "— it would be clipped and stepped at the loss scale. "
                "amp_dtype='bf16' builds no scaler and is supported.")

        self._trunk = trunk
        self._trunk_params = list(trunk.parameters())
        self._trunk_param_ids = {id(p) for p in self._trunk_params}
        # The critics' bootstrap needs a trunk that lags with them, on the same
        # tau — a live trunk would move the target under the regression.
        self._target_trunk = copy.deepcopy(trunk)
        self._target_trunk.eval()
        self._target_trunk.requires_grad_(False)
        self.trunk_optimizer = build_optimizer(
            self._trunk_params, self.shared_trunk.optimizer)

    def _trunk_emb(self, batch: Dict[str, Tensor], *, prefix: str = "",
                   target: bool = False, detach: bool = False) -> Dict[str, Tensor]:
        """Run the shared trunk and return its output as the critic's bus.

        The policy's normalizer is applied here because the trunk sits behind it
        in the actor's own forward; the critic has none of its own.
        """
        obs = self.policy.normalize_obs(
            {key: batch[f"{prefix}{key}"] for key in self.policy.obs_keys})
        trunk = self._target_trunk if target else self._trunk
        if target:
            with torch.no_grad():
                emb = trunk.forward(obs)[self.shared_trunk.output]
        else:
            emb = trunk.forward(obs)[self.shared_trunk.output]
            if detach:
                emb = emb.detach()
        return {self.shared_trunk.output: emb}

    def _validate_critic_distribution(self) -> None:
        """Reject the combinations a distributional critic does not support.

        ``q_loss_type`` selects between two *regression* losses and has no
        meaning against a cross-entropy objective, so a config that asks for one
        alongside a categorical head has stated something that will not happen.
        Compared against the dataclass default rather than tested for presence:
        ``asdict(OffPolicyConfig)`` materializes every field, so a config built
        that way always carries the key whether or not anyone chose it.
        """
        if not self.q_critic.is_distributional:
            return
        default_q_loss = OffPolicyConfig.q_loss_type
        if self._cfg.get("q_loss_type", default_q_loss) != default_q_loss:
            raise ValueError(
                f"algo_cfg.q_loss_type={self._cfg['q_loss_type']!r} is a "
                f"regression loss, but the q_critic graph ends in a categorical "
                f"value head whose objective is cross-entropy against a "
                f"projected target. Drop q_loss_type, or use "
                f"blocks/value_heads/linear.yaml for a scalar critic.")

    def _validate_critic_action_path(self) -> None:
        """Require Q to depend on the action *nonlinearly*.

        Wired from the action's fusion straight into a linear value head, Q comes
        out affine in the action, so ``dQ/da`` is one constant vector for every
        state: the actor is handed the same ascent direction everywhere and the
        best policy it can express is a single constant action. Put a hidden
        layer between the fusion and the head.

        Every graph is probed, whatever its shape. Fusing the action at the
        graph's input does leave Q nonlinear in it, but that is a property of the
        graphs shipped today rather than of the schema:
        ``obs -> mlp -> concat(emb, action) -> value_head`` is expressible and
        feed-forward, and carries exactly this defect.

        Nothing downstream notices otherwise — the TD loss still converges, the
        targets are still right and every logged metric stays healthy — so this
        is checked here rather than left to show up as a flat learning curve.
        """
        probe = 4
        if self.shared_trunk is not None:
            # The trunk is upstream of the fusion and cannot affect dQ/da, so it
            # is enough — and simpler — to probe the critic graph at a random
            # embedding of the width the trunk actually produces.
            obs = {key: torch.randn(probe, *spec.shape, device=self.device)
                   for key, spec in self.policy.obs_specs.items()}
            with torch.no_grad():
                emb = self._trunk.forward(obs)[self.shared_trunk.output]
            bus = {self.shared_trunk.output: torch.randn_like(emb).unsqueeze(1)}
        else:
            bus = {key: torch.randn(probe, 1, *spec.shape, device=self.device)
                   for key, spec in self.q_critic.obs_specs.items()}
        bus[DONES_KEY] = torch.zeros(probe, 1, dtype=torch.bool, device=self.device)
        action = torch.zeros(probe, 1, self.policy.action_head.cfg.action_dim,
                             device=self.device, requires_grad=True)
        bus[ACTION_KEY] = action
        # autograd.grad, not backward: the probe must not leave anything in the
        # critics' .grad before the first real optimizer step. The expectation
        # matters for a categorical head — differentiating a sum of logits is
        # not dQ/da. Note the softmax makes such a head nonlinear in the action
        # on its own, so the probe keeps its exact-equality discriminator (it
        # never fires falsely) but has less to catch there.
        q_values = self.q_critic.expected_value(self.q_critic.policy_q_values(bus))
        grads = torch.autograd.grad(q_values.sum(), action)[0].squeeze(1)

        # An affine path returns the head's action weights for every row, bit
        # for bit; any hidden layer makes the rows differ.
        if torch.equal(grads, grads[:1].expand_as(grads)):
            raise ValueError(
                "q_critic graph is affine in the action: dQ/da came back "
                "identical for every probe state, so the actor loss would push "
                "every state's action in one fixed direction and the policy "
                "would collapse to a constant. Wherever the action joins the "
                "graph, it must still pass through a hidden layer before the "
                "value head — wire "
                "obs -> encoder -> concat(emb, action) -> mlp -> value_head, "
                "not concat(emb, action) -> value_head.")

        # The probe's forward left recurrent state at the probe batch size; drop
        # it so the rollout snapshot re-inits at num_envs (like the actor's,
        # which infer_predict_bus_specs clears at policy construction).
        self.q_critic.clear_rollout_state()

    def _action_bounds_tensors(self) -> Tuple[Tensor, Tensor]:
        """``policy.action_head.cfg.action_bounds`` as float32 tensors on the algorithm's
        device. The bounds are config data (a scalar or a per-dim list); this is the one
        place they are materialized, read by the target smoothing and by the uniform
        warm-up draws alike."""
        low, high = self.policy.action_head.cfg.action_bounds
        return (torch.as_tensor(low, dtype=torch.float32, device=self.device),
                torch.as_tensor(high, dtype=torch.float32, device=self.device))

    def _init_target_bounds(self) -> None:
        """Materialize the smoothing bounds once, as device tensors.

        ``action_bounds`` is config data — a scalar or a per-dim list — so
        reading it per call made ``smooth_target_action`` convert it on every
        gradient step. Two host-to-device copies per step is the smaller half of
        the problem: CUDA refuses one outright on a capturing stream, so a
        captured TD3 update died in ``torch.cuda.graph`` with "operation not
        permitted when stream is capturing". A *compiled* capture survived it —
        Dynamo hoists the transfer out of its region — which is why the arm that
        failed was capture without ``compile_mode``, and TD3 only: SAC does not
        smooth.
        """
        self._target_bounds: Optional[Tuple[Tensor, Tensor]] = None
        self._actor_noise_scale: Optional[Tensor] = None
        self._actor_noise_clip: Optional[Tensor] = None
        std, clip = self.target_noise_std, self.target_noise_clip
        if std is None or clip is None:
            return
        low, high = self._action_bounds_tensors()
        self._target_bounds = (low, high)
        # ``actor_action: sample`` draws with the same noise, in the same half-range
        # units, through the head's own sampler (``TruncatedGaussian.with_noise``);
        # its scale and clip are materialized here for the same capture reason.
        half_range = (high - low) / 2
        self._actor_noise_scale = std * half_range
        self._actor_noise_clip = clip * half_range

    def tensor_specs(self, window_mode: WindowMode = "default") -> list[TensorSpec]:
        """Declare target context from the configured networks before storage exists."""
        specs = super().tensor_specs(window_mode)
        if window_mode == "trailing":
            if self.is_recurrent or self.q_critic.is_recurrent:
                raise ValueError("window_mode=trailing currently supports feed-forward SAC/TD3 only")
            specs = self.trailing_tensor_specs(specs)
        return specs

    def trailing_tensor_specs(self, specs: List[TensorSpec]) -> List[TensorSpec]:
        """Raw target inputs only, deduplicated by their declared field keys."""
        observations = set(self.policy.obs_specs) | set(self.q_critic.obs_specs)
        transition_fields = {"reward", "terminated", "truncated"}
        if self.n_step_entropy == "stored":
            transition_fields.add("log_prob")
        if self.truncation_bootstrap == "terminal_obs":
            # ``draw_nstep`` reads a truncated window's ``final_<key>`` at ``rows + K - 1``,
            # up to ``n_step - 1`` rows past the slot end: the same reach as the other
            # per-step transition fields, carried by ``LocalCollector._write_trailing_rows``.
            transition_fields |= {f"final_{key}" for key in self.policy.obs_keys}
        declared = []
        for spec in specs:
            steps = 0
            if spec.name in observations:
                steps = self.n_step
            elif spec.name in transition_fields:
                steps = self.n_step - 1
            declared.append(replace(spec, trailing_steps=steps))
        return declared

    def algo_tensor_specs(self) -> List[TensorSpec]:
        """Non-obs replay fields. ``terminated`` and ``truncated`` are stored
        separately (not folded into one ``done``) because they mean opposite
        things to a bootstrapped target: one ends the value, the other only ends
        the trajectory."""
        specs: List[TensorSpec] = [self.policy.predict_bus_specs["action"]]
        specs += [
            TensorSpec("reward",     ()),
            TensorSpec("done",       (), dtype="bool"),
            TensorSpec("terminated", (), dtype="bool"),
            TensorSpec("truncated",  (), dtype="bool"),
        ]
        if self.n_step_entropy == "stored":
            specs.append(self.policy.predict_bus_specs["log_prob"])
        for key in self.q_critic.obs_keys:
            if key not in self.policy.obs_specs:
                specs.append(TensorSpec(key, self.q_critic.obs_specs[key].shape))
        if self.truncation_bootstrap == "terminal_obs":
            # The observation each transition led to (the env's ``info["final_obs"]`` at a
            # truncated step): a per-step field named ``final_<key>`` after its source, not
            # ``terminal_<key>`` — that is the per-slot boundary row of the ``terminal_value``
            # / ``terminal_done`` family, the name dex-scale's data plane ships as a batch
            # tensor. Only the policy's own keys: a privileged critic observation has no
            # counterpart in ``info["final_obs"]``.
            for key in self.policy.obs_keys:
                spec = self.policy.obs_specs[key]
                specs.append(TensorSpec(f"final_{key}", tuple(spec.shape), dtype=spec.dtype))
            missing = [k for k in self._next_keys if k not in self.policy.obs_keys]
            if missing:
                raise NotImplementedError(
                    f"truncation_bootstrap='terminal_obs' bootstraps every next-key from a "
                    f"stored terminal observation, but {missing} are critic-only keys the "
                    f"collector cannot pair with info['final_obs'].")
        if self.exploration is not None:
            # Curiosity keys the ring already stores (policy obs; the critic's critic_obs)
            # are not re-declared — ``_resolve_exploration_cfg`` matched their shapes against
            # the same env info the networks were built from — and a dedicated env-exposed
            # key becomes its own ring field. No ``terminal_<key>`` boundary slots: the
            # off-policy path scores each transition's own observation, which the ring holds.
            stored = {s.name for s in specs} | set(self.policy.obs_specs)
            for key, spec in self.exploration.obs_specs.items():
                if key not in stored:
                    specs.append(TensorSpec(key, spec.shape, dtype=spec.dtype))
        # Actor and critic stored-state snapshots are independent knobs: the
        # actor's are collected for free (it acts), the critics' only when
        # ``critic_state_init: stored`` opts them into the same path.
        if self.state_init == "stored":
            specs += self._recurrent_tensor_specs(self.policy.rnn_components())
        if self.critic_state_init == "stored":
            specs += self._recurrent_tensor_specs(self.q_critic.rnn_components())
        return specs

    def _recurrent_tensor_specs(self, components: Dict[str, Any]) -> List[TensorSpec]:
        """One state snapshot per window (not per step) for each recurrent
        component — actor encoders (``actor`` / ``critic``) or Q-critic members
        (``qcritic{c}``). The getters yield each block's flat ``(h, c, …)``
        state; ``state.shape`` is ``(layers, batch, units)``.
        """
        # One snapshot per window START, and starts advance by `stride` — so
        # overlap costs proportionally more of them.
        num_windows = self.rollout_horizon // self.stride
        specs: List[TensorSpec] = []
        for name, get_states in components.items():
            states = get_states()
            if states is None:
                continue
            for i, state in enumerate(states):
                specs.append(TensorSpec(f"_rnn_{name}_{i}",
                                        (state.shape[0], state.shape[2]),
                                        time_steps=num_windows))
        return specs

    def _init_temperature(self) -> None:
        """Build ``log α`` (optimizing the log keeps α positive unconstrained)."""
        self.log_alpha: Optional[Tensor] = None
        self.alpha_optimizer = None
        self.alpha_lr_scheduler = None
        if not self.entropy_enabled:
            return
        self.log_alpha = torch.tensor(
            math.log(self.init_alpha), device=self.device,
            requires_grad=self.tune_entropy)
        if self.tune_entropy:
            self.alpha_optimizer = build_optimizer([self.log_alpha], self._alpha_opt_cfg)
            self.alpha_lr_scheduler = build_lr_scheduler(
                self.alpha_optimizer, self._alpha_sched_cfg,
                dist_ctx=self.dist, num_updates=self.num_updates)
            if isinstance(self.alpha_lr_scheduler, AdaptiveLRScheduler):
                raise ValueError(
                    "AdaptiveLRScheduler adapts on the policy KL of an on-policy "
                    "update; the temperature has no such signal. Use a fixed LR "
                    "or a per-update schedule.")

    def _sync_targets_across_ranks(self) -> None:
        """Broadcast from rank 0 once, before the first gradient step: the target networks and
        the live shared trunk.

        DDP synced the live policy and critics at wrap time -- minus the trunk, whose
        parameters the policy's wrapper does not own (``distributed_config``), so DDP's
        wrap-time broadcast skipped them too. The targets were deep-copied from each rank's
        own initialization before the wrap -- the critic ensemble's ``target_trunk`` too: DDP
        broadcast the live ``q_critic.trunk`` at wrap time, but its Polyak copy was deep-copied
        from this rank's own init before that. Without this, every rank would train its own
        trunk and bootstrap from a different network until Polyak averaging washed the
        difference out. (``run_sync_training`` also broadcasts the whole policy before its
        loop; the algorithm does not rely on that.) Pinned on two GPUs with rank 1's trunk
        perturbed; the ensemble trunk's inclusion is pinned in ``tests/test_q_critic_trunk.py``.
        """
        modules = [
            m
            for m in (self._trunk, self.target_policy, self._target_trunk,
                      self.q_critic.target_trunk, *self.q_critic.targets)
            if m is not None
        ]
        if modules:
            self.dist.broadcast_weights(*modules)
        self._targets_synced = True

    def _init_target_policy(self) -> None:
        """Deep-copy the pre-DDP actor as the frozen Polyak target under
        ``target.policy_source: lagged``; ``None`` under ``live``, where the bootstrap
        samples the current policy.
        """
        self.target_policy: Optional[ComposedPolicy] = None
        if self.target_policy_source == "live":
            return
        self.target_policy = copy.deepcopy(self.policy)
        self.target_policy.eval()
        for p in self.target_policy.parameters():
            p.requires_grad_(False)

    def distributed_config(self, attr_name: str) -> DistributedConfig:
        """The shared trunk stays out of the policy's DDP wrapper.

        The trunk is stepped by its own optimizer and all-reduced by hand (``trunk_opt_step``), so
        the policy's reducer must not own it: it would reduce the trunk a second time during the
        actor backward and -- what a recording cannot have -- re-point the trunk's gradient into
        a bucket view during the actor step's warm-ups, after the critic step had recorded the
        gradient's old address. Left out (``DistributedConfig.ignored_parameters``), the gradient
        is one plain tensor at one address, where the critic step accumulates, the actor step
        adds and the trunk step reads. Left out of the wrapper, the trunk is left out of DDP's
        wrap-time broadcast from rank 0 as well; ``_sync_targets_across_ranks`` broadcasts it
        before the first gradient step.

        A detached trunk needs nothing more: the parameters the actor backward leaves out are
        the trunk's, which the reducer no longer expects, so DDP's search for unused parameters
        (a per-parameter traversal each backward that copies a host-side used-map, which no
        recording can hold) is off for it too. Pinned on two GPUs, recorded and eager.
        """
        cfg = super().distributed_config(attr_name)
        if attr_name == "policy" and self.shared_trunk is not None:
            policy = unwrap_ddp(self.policy)
            cfg.ignored_parameters = tuple(
                name for name, p in policy.named_parameters() if id(p) in self._trunk_param_ids
            )
        return cfg

    def _actor_parameters(self) -> List[nn.Parameter]:
        """Policy parameters the actor optimizer owns.

        A shared trunk is excluded: it has its own optimizer because each of the
        other two zeroes its gradients at the start of its own backward, and
        whichever ran second would wipe the first's contribution to the trunk.
        """
        if self.shared_trunk is None:
            return list(self.policy.parameters())
        return [p for p in self.policy.parameters()
                if id(p) not in self._trunk_param_ids]

    def _init_optimizer(self) -> None:
        """Build the actor optimizer over the non-trunk parameters, its ``GradScaler`` (fp16
        AMP only) and the LR scheduler; a KL-adaptive schedule is refused, there being no
        policy KL here.
        """
        self.optimizer = build_optimizer(self._actor_parameters(), self._opt_cfg)
        self._scaler = torch.amp.GradScaler(
            "cuda", enabled=self.amp and needs_grad_scaler(self.amp_dtype))
        self.lr_scheduler = build_lr_scheduler(
            self.optimizer, self._sched_cfg,
            dist_ctx=self.dist, num_updates=self.num_updates)
        if isinstance(self.lr_scheduler, AdaptiveLRScheduler):
            raise ValueError(
                "AdaptiveLRScheduler adapts on the policy KL of an on-policy "
                "update; there is no such signal here. Use a fixed LR or a "
                "per-update schedule.")

    def register_losses(self) -> None:
        """Register the loss terms. **Override point** — subclasses call
        ``super()`` and add their own."""
        if self.q_critic.is_distributional:
            self.losses.add(CategoricalQValueLoss(
                name="q_loss", weight=1.0, apply_at="critic",
                support=self.q_critic.support, reduction=self.target_reduction))
        else:
            self.losses.add(QValueLoss(
                name="q_loss", weight=1.0, apply_at="critic",
                loss_type=self.q_loss_type, reduction=self.target_reduction))
        if self.policy_loss == "sac":
            self.losses.add(SACActorLoss(name="actor_loss", weight=1.0,
                                         apply_at="policy",
                                         reduction=self.actor_q_reduction))
        else:
            self.losses.add(TD3ActorLoss(name="actor_loss", weight=1.0,
                                         apply_at="policy",
                                         reduction=self.actor_q_reduction))
            if self.pre_tanh_penalty is not None:
                self.losses.add(PreTanhPenalty(
                    name="pre_tanh_penalty", weight=self.pre_tanh_penalty.coef,
                    apply_at="policy", penalty=self.pre_tanh_penalty.type,
                    soft_bound=self.pre_tanh_penalty.soft_bound))
        if self.tune_entropy:
            self.losses.add(TemperatureLoss(
                name="alpha_loss", weight=1.0, apply_at="alpha",
                log_alpha=self.log_alpha, target_entropy=self.target_entropy))

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def alpha(self) -> Optional[Tensor]:
        """Current entropy temperature (detached), or ``None`` when disabled."""
        if self.log_alpha is None:
            return None
        return self.log_alpha.exp().detach()

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def _running_norm_holders(self) -> tuple:
        """The base holders plus the Q critics' obs normalizer, so its skipped batches count
        in ``normalizer_skipped_batches``."""
        return (*super()._running_norm_holders(), self.q_critic.obs_normalizer)

    def _merge_normalizers_across_ranks(self) -> None:
        """All-reduce every reachable ``RunningNorm``, including the critic's."""
        merge_running_norms_across_ranks(collect_running_norms(
            self.policy, self.q_critic.obs_normalizer), dist_ctx=self.dist)
        # The TARGET policy's normalizer copies these buffers only on the
        # target cadence (soft_update copies buffers outright), so its
        # statistics lag by up to target.update_freq updates. Benign at the
        # shipped update_freq of 1; visible with hard updates.

    def _advance_normalizer_stats(self) -> None:
        """Advance obs statistics — and the exploration module's — from newly
        published, still-resident rows.

        The buffer snapshots publication progress with its selected payloads.
        Claims and replay draws do not advance it; out-of-order publication is
        independent of claim age. Rows evicted before this read are unavailable.
        """
        keys = list(self._next_keys)
        if self.exploration is None:
            if self.policy.obs_normalizer is None and self.q_critic.obs_normalizer is None:
                return
            # The two-argument read is the contract every host implements; the obs
            # normalizers reduce over every leading dim and need no fold.
            cursor, fresh = self.buffer.read_since(self._normalizer_cursor, keys)
        else:
            keys += [k for k in self.exploration.obs_keys if k not in keys]
            # The exploration module's statistics want time-ordered per-env rows, so the
            # read folds whole rounds to (rounds * T, N, *feature) — and refuses a round
            # that a retention rule left partial. Asked for here only: a host that has not
            # grown the keyword keeps serving plain runs and fails loud on this one.
            cursor, fresh = self.buffer.read_since(
                self._normalizer_cursor, keys, rounds=True)
        if fresh:
            if self.policy.obs_normalizer is not None:
                self.policy.obs_normalizer.update(
                    {k: fresh[k] for k in self.policy.obs_keys})
            self.q_critic.update_obs_stats(
                {k: fresh[k] for k in self.q_critic.obs_keys})
            if self.exploration is not None:
                # Local advance only; ``update`` merges the module across ranks right after,
                # on every rank, since ``fresh`` is per shard.
                self.exploration.advance_stats(
                    {k: fresh[k] for k in self.exploration.obs_keys})
        self._normalizer_cursor = cursor

    def update(self) -> Dict[str, float]:
        """One update: advance normalizer statistics from freshly published rows, merge them
        -- the exploration module's too -- across ranks, then run ``gradient_steps`` replay
        steps once intake is met.

        Readiness is ``Buffer.ready_to_draw()``; under DDP it is a MIN all-reduce so no rank
        enters the gradient loop's collectives alone, and the targets are broadcast from
        rank 0 once before the first step. Below ``min_complete_slots`` the metrics report
        ``warming_up`` and no step runs. LR schedules step once per update and the reported
        lrs are host values (``current_lr``); every report carries
        ``normalizer_skipped_batches``. ``nan_guard`` and ``q_divergence_limit`` abort on a
        corrupted or runaway critic.
        """
        self._advance_normalizer_stats()
        self._merge_normalizers_across_ranks()
        if self.exploration is not None:
            # Once per update on every rank, whatever this rank's shard published: the
            # module's collectives must not sit behind the per-shard ``fresh`` test in
            # ``_advance_normalizer_stats`` (a shard with nothing new would leave its peers
            # waiting in the all-reduce).
            self.exploration.merge_across_ranks()
        self._maybe_rewrap_distributed(self._update_count)
        self._update_count += 1

        stored = self.buffer.num_transitions
        ready = self.buffer.ready_to_draw()
        if self.dist.is_distributed:
            # The gradient loop below runs DDP allreduces: every rank must take
            # the same branch, or the ranks that proceed wait in NCCL forever.
            consensus = self.dist.all_ranks(ready)
            if ready and not consensus and not self._ready_skew_warned:
                self._ready_skew_warned = True
                print("[OffPolicy] replay readiness differs across ranks; this rank waits for the others")
            ready = consensus
            if ready and not self._targets_synced:
                self._sync_targets_across_ranks()
        # Collectors publish moments before completing their replay horizon. Read
        # after readiness so the first drawable batch cannot outrun its statistics.
        if self._reward_statistics_source is None:
            self.reward_normalizer.merge_across_ranks(self.dist)
        else:
            self._advance_external_reward_statistics()
        if not ready:
            # Below algo_cfg.replay.min_complete_slots: collect, do not learn.
            return {"replay_transitions": float(stored), "warming_up": 1.0,
                    "warmup_frac": self.buffer.complete_slots / self.buffer.min_complete_slots,
                    "normalizer_skipped_batches": self.normalizer_skipped_batches()}

        # Per-key counts, not one divisor: policy_delay means the actor and
        # temperature metrics land on only some of the gradient steps.
        totals = MetricAccumulator()
        for _ in range(self.gradient_steps):
            totals.add(self._sampled_gradient_step())

        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        if self.q_critic.lr_scheduler is not None:
            self.q_critic.lr_scheduler.step()
        if self.alpha_lr_scheduler is not None:
            self.alpha_lr_scheduler.step()

        result = totals.mean()
        result["replay_transitions"] = float(stored)
        result["lr"] = current_lr(self.optimizer, self.lr_scheduler)
        result["critic_lr"] = current_lr(self.q_critic.optimizer, self.q_critic.lr_scheduler)
        if self.alpha_optimizer is not None:
            result["alpha_lr"] = current_lr(self.alpha_optimizer, self.alpha_lr_scheduler)
        result["normalizer_skipped_batches"] = self.normalizer_skipped_batches()

        if self.nan_guard:
            nonfinite = {k: v for k, v in result.items()
                         if isinstance(v, float) and not math.isfinite(v)}
            if nonfinite:
                raise RuntimeError(
                    f"nan_guard: non-finite training metric(s) {nonfinite} — the "
                    f"update corrupted the policy or the critics.")
        if self.q_divergence_limit is not None:
            q_mean = result.get("q_mean")
            if q_mean is not None and abs(q_mean) > self.q_divergence_limit:
                raise RuntimeError(
                    f"q_mean reached {q_mean:.4g}, past the "
                    f"algo_cfg.q_divergence_limit of "
                    f"{self.q_divergence_limit:g}. A critic that runs away stays "
                    f"finite, so nan_guard does not see it, and the run would "
                    f"otherwise spend its full budget and report a number.")
        return result

    @property
    def is_recurrent(self) -> bool:
        """Whether the sequence update is configured (``algo_cfg.recurrent`` present);
        :meth:`_validate_policy` ties this to the policy's own recurrence.
        """
        return self.state_init is not None

    def _sample(self) -> Dict[str, Tensor]:
        """Draw a training batch: flat n-step windows, or sequences when recurrent.

        The draw (:mod:`dex_rl.algos.off_policy.replay`) chooses rows over the
        buffer's generic primitives — the buffer holds no n-step knowledge — and
        returns them as drawn; reducing them into the target's parts is the critic
        step's (:meth:`_reduce_windows`)."""
        from dex_rl.algos.off_policy import replay

        if self.is_recurrent:
            return replay.draw_sequences(
                self.buffer,
                self.batch_size,
                strategy=self.sampling,
                seq_length=self.seq_length,
                burn_in=self.burn_in,
                n_step=self.n_step,
                stride=self.stride,
            )
        return replay.draw_nstep(
            self.buffer,
            self.batch_size,
            strategy=self.sampling,
            n_step=self.n_step,
            next_keys=self._next_keys,
            window_keys=("log_prob",) if self.n_step_entropy == "stored" else (),
            truncation_bootstrap=self.truncation_bootstrap,
        )

    def _reduce_windows(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Reduce the drawn transition windows into the target's parts — ``nstep_reward``,
        ``discount``, ``bootstrap_mask`` and the stored entropy correction's ``nstep_log_prob``,
        which the critic step writes into its dict for :meth:`_critic_ctx` to read, plus, for a
        recurrent window, the ``bootstrap_index`` of every training step, which
        :meth:`_recurrent_critic_context` gathers the bootstrap values at.

        The first act of the critic step, called through ``self.reduce_windows`` -- the attribute
        the constructor binds to this method wrapped by ``step_runner.compile_function``, so under
        ``compile_mode`` it is compiled in every mode that compiles, a distributed recording
        included -- so it runs where the update runs: recorded and replayed under ``cuda_graph``,
        as PPO computes its advantages in the update. The draw
        (:meth:`_sample`) chose the rows and, for a flat window, found its boundary
        (``window_steps`` / ``window_terminated``) to pick the bootstrap row — reused here
        rather than searched again; a sequence draw is the whole span, so its sub-windows'
        boundaries are searched here. The reward normalizer's transform applies before the
        discounting.
        """
        rewards = self.reward_normalizer.normalize(batch["reward"])
        if not self.is_recurrent:
            nstep_reward, discount, bootstrap_mask, step_weights = compute_n_step_rewards(
                rewards, batch["window_steps"], batch["window_terminated"], self.gamma
            )
            parts = {
                "nstep_reward": nstep_reward,
                "discount": discount,
                "bootstrap_mask": bootstrap_mask,
            }
            if self.n_step_entropy == "stored":
                parts["nstep_log_prob"] = reduce_intermediate_steps(batch["log_prob"], step_weights)
            return parts
        # Training step ``t`` of a window reads its own n-step sub-window at span positions
        # ``[burn_in + t, burn_in + t + n_step)``; the sub-windows reduce as one flat batch.
        device = rewards.device
        scored = self.burn_in + torch.arange(self.seq_length, device=device)
        offsets = scored.unsqueeze(1) + torch.arange(self.n_step, device=device).unsqueeze(0)
        flat = (rewards.shape[0] * self.seq_length, self.n_step)
        steps, ended_terminated, ended_truncated = nstep_window_boundary(
            batch["terminated"][:, offsets].reshape(flat),
            batch["truncated"][:, offsets].reshape(flat),
        )
        nstep_reward, discount, bootstrap_mask, _ = compute_n_step_rewards(
            rewards[:, offsets].reshape(flat), steps, ended_terminated, self.gamma
        )
        offset = bootstrap_offset(
            steps, ended_truncated, truncation_bootstrap=self.truncation_bootstrap
        )
        shape = (rewards.shape[0], self.seq_length)
        return {
            "nstep_reward": nstep_reward.reshape(shape),
            "discount": discount.reshape(shape),
            "bootstrap_mask": bootstrap_mask.reshape(shape),
            "bootstrap_index": scored + offset.reshape(shape),
        }

    def _mix_intrinsic_reward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Score the sampled transitions with the current module and add
        ``weight · bonus`` to ``nstep_reward``.

        The bonus is each transition's own observation scored after the predictor
        stepped on it — URL Benchmark's ``update_rnd(obs)`` then
        ``compute_intr_reward(obs)`` — added to the n-step extrinsic sum as one
        term, as their reward-free update does (a reward-free run here zeroes the
        extrinsic stream with ``normalization.reward`` at ``scale: 0.0``, applied
        where the ring is sampled). Scored here rather than at collection because
        the bonus decays as the module learns; a stored bonus would freeze stale
        novelty into the ring. A recurrent window is cut to its scored positions
        first — the ``seq_length`` rows after ``burn_in`` that ``nstep_reward`` covers —
        so the predictor steps on, and ``reward_std`` counts, exactly the rows that are
        mixed; burn-in and n-step tail rows overlap neighbouring windows and are not
        scored.
        """
        if self.exploration is None:
            return {}
        obs = {k: batch[k] for k in self.exploration.obs_keys}
        if self.is_recurrent:
            scored = slice(self.burn_in, self.burn_in + self.seq_length)
            obs = {k: v[:, scored] for k, v in obs.items()}
        bonus, metrics = self.exploration.score_batch(obs)
        batch["nstep_reward"] = batch["nstep_reward"] + self.exploration.weight * bonus
        return metrics

    def _sampled_gradient_step(self) -> Dict[str, Metric]:
        """Draw a batch and take one gradient step on it: the critic step every time, the actor step
        every ``policy_delay`` gradient steps, the trunk step, the target step every
        ``target.update_freq`` gradient steps.

        Each step is a plain method written once for every mode: ``step_runner.run`` calls it as
        written, with each optimizer step's forward compiled under ``compile_mode``, or -- under
        ``cuda_graph`` -- records it once and replays it. The steps run inside one
        ``step_runner.run_gradient_step()`` block (cudagraph trees free the previous gradient
        step's buffers at its start, and only there, since the steps of one gradient step share
        them; a step run outside a block is refused). The cadence decisions are taken here,
        between the steps, on the host, so no recorded region holds one (a recording would freeze
        the side taken); a step's one obligation is to never read the device
        (``dex_rl.core.step_runner`` states the contract and checks it on the warm-up). The
        counter is read before the gradient step and advances after it.

        Training forwards run the same modules the collector acts with, so the rollout's live
        recurrent state is saved and put back afterwards. Under stored critic seeding the
        critics act during rollout too, and the unrolls overwrite their state with sampled
        windows -- so theirs is saved and restored exactly as the actor's.
        """
        batch = self._sample()
        rollout_state = self.policy.get_hidden_states() if self.is_recurrent else None
        critic_rollout_state = (
            [graph.get_state() for graph in self.q_critic.graphs]
            if self.critic_state_init == "stored" else None)
        with self.step_runner.run_gradient_step() as run:
            metrics = run(self._critic_step, batch)
            if self._grad_steps % self.policy_delay == 0:
                metrics.update(run(self._actor_step, batch))
            if self.trunk_opt_step is not None:
                metrics.update(run(self._trunk_step, {}))
            if self._grad_steps % self.target_update_freq == 0:
                run(self._target_step, {})
        self._grad_steps += 1
        if rollout_state is not None:
            self.policy.set_hidden_states(*rollout_state)
        if critic_rollout_state is not None:
            for graph, state in zip(self.q_critic.graphs, critic_rollout_state):
                graph.set_state(state)
        return metrics

    def _critic_step(self, batch: Dict[str, Tensor]) -> Dict[str, Metric]:
        """Every gradient step's first step: the drawn windows reduced into the target's parts, the
        exploration module's predictor update and bonus mixed into the reward, the shared trunk's
        gradient zeroed, the critic's optimizer step, the critic diagnostics."""
        metrics: Dict[str, Metric] = {}
        batch.update(self.reduce_windows(batch))
        # Before the critic's optimizer step, which reads the mixed reward: the module steps its
        # predictor on this batch and scores it under the stepped predictor.
        metrics.update(self._mix_intrinsic_reward(batch))
        if self.trunk_opt_step is not None:
            # Zeroed once, here, so the trunk accumulates from the critic backward and (when
            # not detached) the actor backward before its single step in ``_trunk_step``.
            self.trunk_opt_step.zero_grad()
        # Each step reports its pre-clip gradient norm as <name>_grad_norm: which of
        # max_grad_norm and the learning rate is setting the step. A recurrent critic
        # backpropagates through the whole window and a feed-forward one does not, so the
        # two are not comparable on learning rate alone.
        critic_metrics, critic_ctx = self.critic_opt_step(batch)
        metrics.update(critic_metrics)
        metrics.update(self.compute_training_diagnostics(critic_ctx))
        return metrics

    def _actor_step(self, batch: Dict[str, Tensor]) -> Dict[str, Metric]:
        """The delayed step (every ``policy_delay`` gradient steps): the actor's optimizer step, then
        the temperature's on its log-probabilities, capped right after."""
        metrics: Dict[str, Metric] = {}
        actor_metrics, actor_ctx = self.actor_opt_step(batch)
        metrics.update(actor_metrics)
        if self.temperature_opt_step is not None:
            # The temperature reads the actor's log-probabilities (TemperatureLoss detaches them).
            temperature_metrics, _ = self.temperature_opt_step(actor_ctx)
            metrics.update(temperature_metrics)
            if self.alpha_max is not None:
                # After the step: hold log α at alpha_max. The temperature and the critic can drive
                # each other: a critic that starts to diverge sharpens the policy, log pi rises, the
                # tuner raises alpha, and the +alpha*H the target carries inflates it further. Capping
                # the parameter itself (not a read of it) leaves the tuner free to come back down
                # once the cause passes.
                with torch.no_grad():
                    self.log_alpha.clamp_(max=self._log_alpha_max)
        if self.entropy_enabled:
            # Already detached, and 0-dim: no reason to read it on the host once per
            # gradient step when the accumulator reads once.
            metrics["alpha"] = self.alpha
        return metrics

    def _trunk_step(self, inputs: Dict[str, Tensor]) -> Dict[str, Metric]:
        """The shared trunk's optimizer step, on the gradient the critic and actor steps left on it.
        Reads module state only; the runner hands every step an inputs dict, this one's is empty."""
        assert self.trunk_opt_step is not None
        return self.trunk_opt_step.step()

    def _target_step(self, inputs: Dict[str, Tensor]) -> Dict[str, Metric]:
        """The target moves (every ``target.update_freq`` gradient steps): the critic targets, the
        trunk's lagged copy, the lagged actor. Reads module state only, as ``_trunk_step``."""
        self.q_critic.soft_update_targets(self.target_tau)
        if self._target_trunk is not None:
            soft_update(self._target_trunk, self._trunk, self.target_tau)
        if self.target_policy is not None:
            soft_update(self.target_policy, unwrap_ddp(self.policy), self.target_tau)
        return {}

    # ------------------------------------------------------------------
    # Recurrent path
    # ------------------------------------------------------------------

    def _seed_actor(self, policy: ComposedPolicy, batch: Dict[str, Tensor]) -> None:
        """Initialize a window's actor state: the collected snapshot, or zeros.

        The stored snapshot was written by the policy that collected the window,
        so by replay time it is stale — that is exactly the drift the burn-in
        prefix then works off. Zeros drop the pre-window history entirely and
        lean on the prefix alone.

        The snapshot entries are ``clone()``d first, as ``load_rnn_state``'s
        contract requires: with a size-1 layers dim the load's
        permute→contiguous ALIASES the batch tensor, and the target unroll's
        no_grad forward updates state in place — writing through the alias and
        handing the online pass the target's end-of-window state instead of the
        collected snapshot. PPO's target seeding clones for the same reason.
        """
        if self.state_init == "stored":
            policy.load_rnn_state({k: v.clone() for k, v in batch.items()
                                   if k.startswith("_rnn_")})
        else:
            # Cleared state lazily re-inits to zeros at the batch size of the
            # next forward, so windows of any width are handled.
            policy.clear_state()

    @staticmethod
    def _time_major(embedding: Tensor) -> Tensor:
        """Restore a time axis the encoder collapsed.

        A recurrent encoder squeezes a length-1 time dim — that is its step
        mode, and how the collector drives it — but every window computation
        downstream indexes time, so a one-row slice must not change the rank.
        """
        return embedding.unsqueeze(1) if embedding.dim() == 2 else embedding

    def _critic_bus(self, batch: Dict[str, Tensor], action: Tensor,
                    *, end: Optional[int] = None) -> Dict[str, Tensor]:
        """Time-major critic bus over the span, optionally truncated."""
        bus = self.q_critic.normalize_obs(
            {key: batch[key][:, :end] for key in self.q_critic.obs_keys})
        bus[ACTION_KEY] = action
        bus[DONES_KEY] = batch["done"][:, :end]
        return bus

    def _actor_bus(self, batch: Dict[str, Tensor], *, start: int = 0,
                   end: Optional[int] = None) -> Dict[str, Tensor]:
        """Time-major actor bus over a slice of the span."""
        bus = {key: batch[key][:, start:end] for key in self.policy.obs_keys}
        bus[ACTION_KEY] = batch[ACTION_KEY][:, start:end]
        bus[DONES_KEY] = batch["done"][:, start:end]
        return bus

    @torch.no_grad()
    def _recurrent_target_actions(
        self, batch: Dict[str, Tensor],
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """``a'`` at every span position, plus its log-probability for SAC.

        One unroll: the whole pass is grad-free, so the burn-in needs no separate
        forward — positions before it are simply discarded by the caller, having
        served only to build up the state.
        """
        source = self.target_policy if self.target_policy is not None else self.policy
        self._seed_actor(source, batch)
        out = source(self._actor_bus(batch))
        head = source.action_head
        assert head is not None
        conditioning = {key: self._time_major(out[key]) for key in head.distribution_context_keys}
        dist = head.distribution_from_context(self._time_major(out[self._emb_key]), conditioning)

        if self.policy_loss == "td3":
            action, log_prob = dist.mode, None
        else:
            action = dist.rsample()
            log_prob = dist.log_prob(action).sum(-1)
        if self.target_noise_std is not None:
            low, high = self._target_bounds
            action = smooth_target_action(
                action, noise_std=self.target_noise_std,
                noise_clip=self.target_noise_clip, low=low, high=high)
        return action, log_prob

    def _recurrent_critic_context(self, batch: Dict[str, Tensor]) -> Dict[str, Any]:
        """TD regression over a window, bootstrapping from the same unroll."""
        burn_in, seq = self.burn_in, self.seq_length
        # Under stored seeding, the online member, its Polyak target and (below)
        # the actor pass all start the window from the same collected snapshot;
        # ``None`` reproduces the zero-start behaviour.
        init_states = self._critic_init_states(batch)
        next_action, next_log_prob = self._recurrent_target_actions(batch)

        # Targets unroll the whole span; each training step then reads its own
        # bootstrap position out of that single pass.
        target_values = self.q_critic.target_q_values(
            self._critic_bus(batch, next_action), burn_in=burn_in,
            init_states=init_states)
        index = batch["bootstrap_index"] - burn_in
        gather = index.unsqueeze(0).expand(target_values.shape[0], -1, -1)
        if self.q_critic.is_distributional:
            # A categorical head carries a trailing atom axis, and the whole
            # distribution at the bootstrap position is what gets projected.
            gather = gather.unsqueeze(-1).expand(
                *gather.shape, target_values.shape[-1])
        next_q_values = target_values.gather(2, gather)

        if next_log_prob is not None:
            next_log_prob = next_log_prob[:, burn_in:].gather(1, index)
        # The scored region needs no bootstrap tail, so it stops at seq.
        end = burn_in + seq
        q_values = self.q_critic.q_values(
            self._critic_bus(batch, batch[ACTION_KEY][:, :end], end=end),
            burn_in=burn_in, init_states=init_states)
        return self._critic_ctx(q_values, next_q_values, next_log_prob, batch)

    def _critic_init_states(self, batch: Dict[str, Tensor]):
        """Per-member stored window-start states, or ``None`` under zero-init."""
        if self.critic_state_init != "stored":
            return None
        return self.q_critic.stored_rnn_states(batch)

    def _recurrent_actor_context(self, batch: Dict[str, Tensor]) -> Dict[str, Any]:
        """Actor objective over a window: burn in without gradients, then train."""
        burn_in, seq = self.burn_in, self.seq_length

        self._seed_actor(self.policy, batch)
        if burn_in:
            with torch.no_grad():
                self.policy(self._actor_bus(batch, end=burn_in))
        out = self.policy(self._actor_bus(batch, start=burn_in, end=burn_in + seq))

        dist = self.policy.action_head.distribution_from_params({
            name: self._time_major(out[key]) for name, key in self._dist_param_outputs.items()})

        action_pi, ctx = self._actor_action_and_context(dist)

        # The critic bus spans the burn-in too, so the action input must cover it.
        # The prefix keeps the stored actions: it carries no gradient, and the
        # critic's state ignores the action anyway (enforced at construction).
        action = torch.cat([batch[ACTION_KEY][:, :burn_in], action_pi], dim=1)
        # The expectation is taken here, so the actor objectives keep reading the
        # (K, B, T) scalars they always have whichever critic is configured.
        ctx["q_values_pi"] = self.q_critic.expected_value(
            self.q_critic.policy_q_values(
                self._critic_bus(batch, action, end=burn_in + seq),
                burn_in=burn_in,
                init_states=self._critic_init_states(batch),
            )
        )
        return ctx

    @optimizer_step(
        "critic", apply_at="critic", optimizer="q_critic.optimizer", scaler="q_critic.scaler",
        amp="q_critic.amp", diagnostics=("q_values",),
    )
    def build_critic_context(self, batch: Dict[str, Tensor]) -> Dict[str, Any]:
        """Assemble the TD regression context. **Override point.**"""
        if self.is_recurrent:
            return self._recurrent_critic_context(batch)
        next_action, next_log_prob = self._target_action(batch)
        next_q_values = self.q_critic.target_q_values(
            {**self._critic_obs(batch, prefix="next_", target=True), ACTION_KEY: next_action}
        )
        q_values = self.q_critic.q_values(
            {**self._critic_obs(batch), ACTION_KEY: batch[ACTION_KEY]}
        )
        return self._critic_ctx(q_values, next_q_values, next_log_prob, batch)

    def _target_action(self, batch: Dict[str, Tensor]) -> Tuple[Tensor, Optional[Tensor]]:
        """The action the bootstrap value is taken at, and its log-probability.

        SAC samples from the current policy; TD3 takes the mode of the lagged
        one. When smoothing is on, the noise perturbs only the action Q is
        queried at — the entropy term keeps the log-probability of the policy's
        own sample, since that is what estimates the soft value at ``s'``.
        """
        source = self.target_policy if self.target_policy is not None else self.policy
        next_obs = {k: batch[f"next_{k}"] for k in self.policy.obs_keys}
        with torch.no_grad():
            out = source.predict(next_obs)

        if self.policy_loss == "td3":
            action, log_prob = out["mode"], None
        else:
            action, log_prob = out["action"], out["log_prob"]

        if self.target_noise_std is not None:
            low, high = self._target_bounds
            action = smooth_target_action(
                action, noise_std=self.target_noise_std,
                noise_clip=self.target_noise_clip, low=low, high=high)
        return action, log_prob

    @optimizer_step("actor", apply_at="policy", optimizer="optimizer", scaler="_scaler", amp="amp",
                    diagnostics=("log_prob_pi",))
    def build_actor_context(self, batch: Dict[str, Tensor]) -> Dict[str, Any]:
        """Assemble the actor context; the temperature reads its ``log_prob_pi``.
        **Override point.**

        Use the distribution parameters returned by the wrapped forward. Recomputing
        the action head outside it can bypass DDP's backward, particularly when a
        shared encoder's embedding is detached. Detach inside the forward instead.
        """
        if self.is_recurrent:
            return self._recurrent_actor_context(batch)
        bus = {k: batch[k] for k in self.policy.obs_keys}
        bus[ACTION_KEY] = batch[ACTION_KEY]
        detach = self.shared_trunk is not None and self.shared_trunk.detach
        if detach:
            out = self.policy(bus, detach_block=self.shared_trunk.block)
        else:
            out = self.policy(bus)
        dist = self.policy.action_head.distribution_from_params({
            name: out[key] for name, key in self._dist_param_outputs.items()})

        action_pi, ctx = self._actor_action_and_context(dist)
        # The expectation is taken here, so the actor objectives keep reading the
        # (K, B) scalars they always have whichever critic is configured.
        ctx["q_values_pi"] = self.q_critic.expected_value(
            self.q_critic.policy_q_values(
                {**self._critic_obs(batch, detach=detach), ACTION_KEY: action_pi}))
        return ctx

    @optimizer_step(
        "temperature",
        apply_at="alpha",
        optimizer="alpha_optimizer",
        amp="amp",
        clip=False,
        allreduce_grads=True,
    )
    def build_temperature_context(self, actor_ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Assemble the temperature context from the actor step's context. **Override point.**

        ``log α`` belongs to no module, so DDP cannot sync it: the step averages its gradient
        across ranks by hand (``allreduce_grads``) and never clips it. ``alpha_optimizer`` is
        ``None`` unless ``entropy.tune``, and so then is ``temperature_opt_step``.
        """
        return {"log_prob_pi": actor_ctx["log_prob_pi"]}

    def compute_training_diagnostics(self, ctx: Dict[str, Any]) -> Dict[str, Tensor]:
        """Per-step diagnostic scalars (no autograd). **Override point.**

        Only what no loss owns. `q_target_mean` and `support_saturation` come
        from the critic loss, which is where the target is built — rebuilding the
        C51 projection here to read its mean cost 9.7% of an ant C51 step at
        8192, and put a second call site outside the autocast region.

        `q_mean` stays: it reads the critic's own output through the critic's own
        API, and no loss computes it.
        """
        with torch.no_grad():
            return {"q_mean": self.q_critic.expected_value(ctx["q_values"]).mean()}

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def checkpoint_state(self) -> dict:
        """Full resumable state: actor, critics with targets, reward normalizer, counters, and
        whichever of the schedulers, temperature, target actor, shared trunk and exploration
        module (with its optimizer) exist.
        """
        state = {
            "policy":       unwrap_ddp(self.policy).state_dict(),
            "optimizer":    self.optimizer.state_dict(),
            "q_critic":     self.q_critic.state_dict(),
            "reward_normalizer": self.reward_normalizer.state_dict(),
            "update_count": self._update_count,
            "grad_steps":   self._grad_steps,
        }
        if self._reward_statistics_source is not None:
            state["collector_reward_statistics"] = {
                "session_id": self._reward_statistics_source.session_id,
                "baseline": (self._reward_statistics_baseline
                             if self._reward_statistics_baseline is not None
                             else self.reward_normalizer.moments()),
            }
        if self.lr_scheduler is not None:
            state["lr_scheduler"] = self.lr_scheduler.state_dict()
        if self._scaler.is_enabled():
            state["scaler"] = self._scaler.state_dict()
        if self.log_alpha is not None:
            state["log_alpha"] = self.log_alpha.detach().clone()
        if self.alpha_optimizer is not None:
            state["alpha_optimizer"] = self.alpha_optimizer.state_dict()
        if self.alpha_lr_scheduler is not None:
            state["alpha_lr_scheduler"] = self.alpha_lr_scheduler.state_dict()
        if self.target_policy is not None:
            state["target_policy"] = self.target_policy.state_dict()
        if self._target_trunk is not None:
            # The trunk's own weights ride along inside "policy"; only its lagged
            # copy and its optimizer are unreachable from there.
            state["target_trunk"] = self._target_trunk.state_dict()
            state["trunk_optimizer"] = self.trunk_optimizer.state_dict()
        # The frozen target + normalizer statistics define the intrinsic reward
        # function, so a resume must restore them.
        state.update(self._exploration_state())
        return state

    def restore_training_state(self, state: dict) -> None:
        """Restore :meth:`checkpoint_state` output; refused once the gradient step has been
        recorded, since the recorded graphs keep reading the optimizer tensors they captured.

        Every key is guarded, so a checkpoint from a run without a temperature, target actor,
        trunk or exploration module loads into one that has them, and the reverse silently
        skips the extra entries. Optimizer state goes through ``restore_optimizer_state`` so a group's live
        tensor lr is written in place rather than rebound.
        """
        if self.step_runner.captured:
            # A recorded graph replays with the tensors it recorded -- the optimizer
            # moments, the lr -- and load_state_dict allocates new ones, so a restore
            # after the first recorded update would leave the graph stepping on stale
            # operands with nothing saying so. Restore precedes the recording (dex-scale's
            # learner does so; docs/design_record.md records the order).
            raise RuntimeError(
                "OffPolicy.restore_checkpoint after a recorded update: the recorded graphs "
                "keep reading the optimizer tensors they captured. Restore before the first "
                "update, or run with algo_cfg.cuda_graph: false.")
        if "policy" in state:
            unwrap_ddp(self.policy).load_state_dict(state["policy"])
        if "optimizer" in state:
            restore_optimizer_state(self.optimizer, state["optimizer"])
        if "scaler" in state:
            assert self._scaler is not None
            restore_grad_scaler_state(self._scaler, state["scaler"], checkpoint_key="scaler")
        if "q_critic" in state:
            self.q_critic.load_state_dict(state["q_critic"])
        if "reward_normalizer" in state:
            self.reward_normalizer.load_state_dict(state["reward_normalizer"])
            previous = state.get("collector_reward_statistics")
            if self._reward_statistics_source is not None:
                self._adopt_checkpoint_statistics(previous)
            else:
                # Restore before bind: hold the entry for the bind (or a local collector
                # that never binds) instead of double-counting it at the first merge.
                self._restored_collector_statistics = previous

        if "update_count" in state:
            self._update_count = state["update_count"]
        if "grad_steps" in state:
            self._grad_steps = state["grad_steps"]
        if self.lr_scheduler is not None and "lr_scheduler" in state:
            self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        if self.log_alpha is not None and "log_alpha" in state:
            with torch.no_grad():
                self.log_alpha.copy_(state["log_alpha"].to(self.log_alpha.device))
        if self.alpha_optimizer is not None and "alpha_optimizer" in state:
            restore_optimizer_state(self.alpha_optimizer, state["alpha_optimizer"])
        if self.alpha_lr_scheduler is not None and "alpha_lr_scheduler" in state:
            self.alpha_lr_scheduler.load_state_dict(state["alpha_lr_scheduler"])
        if self.target_policy is not None and "target_policy" in state:
            self.target_policy.load_state_dict(state["target_policy"])
        if self._target_trunk is not None and "target_trunk" in state:
            self._target_trunk.load_state_dict(state["target_trunk"])
        if self.trunk_optimizer is not None and "trunk_optimizer" in state:
            restore_optimizer_state(self.trunk_optimizer, state["trunk_optimizer"])
        self._restore_exploration_state(state)

    def close(self) -> None:
        """Retire the recorded graphs and the optimizer steps (``Algorithm.close``), close the
        bound buffer and drop the actor, critics, targets, trunk, exploration module and optimizer
        references: ``policy = None`` alone would leave the rest rooted for as long as the caller
        keeps the closed algorithm.
        """
        super().close()
        if self.buffer is not None:
            self.buffer.close()
        self.policy = None
        self.optimizer = None
        self.lr_scheduler = None  # holds the optimizer, which holds the actor's parameters
        self._scaler = None
        self.q_critic = None
        self.target_policy = None
        self.exploration = None
        self._trunk = None
        self._target_trunk = None
        self.trunk_optimizer = None
        self.log_alpha = None
        self.alpha_optimizer = None
        self.alpha_lr_scheduler = None
        self.rollout_policy = None
