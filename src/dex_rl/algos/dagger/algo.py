"""DAgger (Dataset Aggregation) distillation algorithm.

Online teacher-student distillation: the teacher runs during rollout on
the student's trajectory, providing action targets. Teacher mu/sigma are
stored in the buffer and used by BCLoss during the gradient update.

Two modes:
    **Pure DAgger** (``actor_coef=0``): the actor trains on the BC loss alone — no
    PPO surrogate, no KL tracking. A configured ``critic:`` block still trains on
    GAE returns every update, so a pure-BC checkpoint can seed a later
    ``actor_coef > 0`` fine-tune with a warm critic; a run that will never be
    fine-tuned should omit the block, which skips GAE and the critic update entirely.
    **DAgger + RL** (``actor_coef>0``): BC loss + PPO surrogate losses with GAE.
"""
from dataclasses import asdict, replace
from typing import Any, Callable, Dict, List, Mapping, Optional

import torch
from torch import Tensor

from dex_rl.algos.dagger.rollout_policy import (
    DAggerRolloutPolicy,
    rollout_action_mode_from_cfg,
)
from dex_rl.algos.dagger.surgery import ObsSpan, has_value_normalizer, perform_surgery
from dex_rl.algos.losses import (
    AuxLoss,
    AuxLossConfig,
    BCLoss,
    BoundsLoss,
    EntropyLoss,
    PPOClipLoss,
    ValueLoss,
)
from dex_rl.algos.ppo.config import RENAMED_UPDATE_BLOCK_KEYS, DAggerConfig, reject_renamed_keys
from dex_rl.algos.registry import register_algorithm
from dex_rl.buffers.slot_table import ReplayRules
from dex_rl.core.algorithm import WHOLE_HORIZON_SAMPLING, Algorithm
from dex_rl.core.buffer import Batch, Buffer
from dex_rl.core.losses import LossRegistry
from dex_rl.core.optimizer_step import optimizer_step
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.types import CRITIC_OBS_KEY, TensorSpec
from dex_rl.models.factory import load_policy
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.nn.blocks.action_heads.gaussian import GaussianActionHeadBlock
from dex_rl.utils.action_chunks import (
    action_chunk_tensor_specs,
    chunk_gae_discounts,
    configure_action_chunking,
)
from dex_rl.utils.amp import needs_grad_scaler, resolve_amp_dtype, restore_grad_scaler_state
from dex_rl.utils.batch import flatten_seq
from dex_rl.utils.distributed import (
    DistributedConfig,
    DistributedContext,
    TrainableModule,
    unwrap_ddp,
)
from dex_rl.utils.env import TEACHER_OBS_SLICES
from dex_rl.utils.lr_scheduler import (
    AdaptiveLRScheduler,
    LinearLRScheduler,
    build_lr_scheduler,
)
from dex_rl.utils.metrics import MetricAccumulator
from dex_rl.utils.microbatch import whole_minibatch_entries
from dex_rl.utils.normalization import parse_normalization_cfg
from dex_rl.utils.optim import build_optimizer, current_lr, restore_optimizer_state, set_lr
from dex_rl.utils.returns import compute_gae, normalize_advantages, normalize_value_targets
from dex_rl.utils.reward_norm import RewardNormalizer
from dex_rl.utils.running_norm import RunningNorm, RunningNormDict
from neural_blocks import BlockGraph

#: DAgger's replay rules for every key ``algo_cfg.replay`` omits — the same
#: whole-horizon read as PPO (see ``src/dex_rl/algos/ppo/algo.py`` for the table);
#: the constructor writes the resolved block back into ``algo_cfg``.
REPLAY_DEFAULTS = ReplayRules.RAW_CONSUMER_RULES              # the same whole-horizon read as PPO
SAMPLING_BY_RETENTION = WHOLE_HORIZON_SAMPLING


@register_algorithm("dagger")
class DAgger(Algorithm):
    """Teacher-to-student behavioral cloning algorithm.

    Registers a :class:`BCLoss` when the RUN has a teacher (``has_teacher``,
    derived in :meth:`setup` from ``exp.teacher_ckpt`` or a learner-local teacher)
    and declares the ``teacher_<param>`` buffer fields only then, so a run
    without a teacher never waits on fields nothing produces. Such a run is an
    actor/aux-only fine-tune and must set ``actor_coef > 0``. When
    ``actor_coef > 0`` the PPO surrogate losses are registered as well.

    Note on IPC: only the student policy + optional critic are
    shared with rollout workers (via the inherited
    :meth:`Algorithm.networks_for_sharing`). The teacher is frozen and
    lives only on the rollout side, loaded from ``exp.teacher_ckpt`` —
    no learner-side updates, so nothing to publish.
    """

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
        critic: Optional[BlockGraph] = None,
        teacher: Optional[ComposedPolicy] = None,
        teacher_obs_keys: Optional[List[str]] = None,
        load_teacher_state: Callable[[], Dict[str, Any]] | None = None,
        obs_transform: Optional[Any] = None,
        aux_spec: Optional[List[AuxLossConfig]] = None,
        dist_ctx: Optional[Any] = None,
        **_: Any,
    ) -> "DAgger":
        """Training-time construction from a resolved run config.

        Derives the run-level ``has_teacher`` from a local teacher or ``exp.teacher_ckpt``
        (distributed learners build without one while their rollout side holds it) and
        refuses a mean rollout-action mode on a run with no teacher anywhere. A learner
        without a local teacher passes ``load_teacher_state``, which reads its checkpoint's
        state dict for the surgery.
        """
        # Mean rollout modes need a teacher somewhere in the RUN — the local
        # ``teacher`` may legitimately be None (distributed learners build
        # with build_teacher=False; their rollout processes own the live
        # teacher), so key the check on the run config.
        mode = rollout_action_mode_from_cfg(exp.algo_cfg)
        if mode != "student_sample" and not exp.teacher_ckpt:
            raise ValueError(
                f"rollout_action_mode={mode!r} needs a teacher, but the run "
                f"has no teacher_ckpt — without one every rollout executes "
                f"the student's sample.")
        return cls(policy, buffer, exp.algo_cfg,
                   rollout_horizon=exp.rollout_horizon,
                   num_updates=exp.num_updates,
                   has_teacher=teacher is not None or bool(exp.teacher_ckpt),
                   teacher_obs_slices=exp.env_info.extras.get(TEACHER_OBS_SLICES),
                   teacher_policy=teacher, teacher_obs_keys=teacher_obs_keys,
                   load_teacher_state=load_teacher_state,
                   critic=critic,
                   critic_cfg=exp.critic,
                   obs_transform=obs_transform,
                   aux_spec=aux_spec,
                   dist_ctx=dist_ctx)

    @classmethod
    def load_policy(
        cls,
        *,
        ckpt_path: str,
        cfg: Any,
        num_envs: int,
        device: str,
        **_: Any,
    ) -> Any:
        """Eval-time student policy reconstruction from a checkpoint.

        Same shape as :meth:`PPO.load_policy` — reads ``cfg["policy"]``
        and delegates to :func:`dex_rl.models.factory.load_policy`.
        Teacher isn't reloaded at eval; only the trained student matters.
        """
        policy_cfg = cfg["policy"] if isinstance(cfg, dict) else cfg.policy
        algo_cfg = cfg["algo_cfg"] if isinstance(cfg, dict) else cfg.algo_cfg
        # ``strict=True`` (load_policy's default) — same reasoning as
        # PPO.load_policy: silent partial loads hide real bugs.
        return load_policy(ckpt_path, policy_cfg,
                           num_envs=num_envs, device=device,
                           frozen=True, normalization=parse_normalization_cfg(algo_cfg))

    def networks_for_sharing(self) -> Dict[str, torch.nn.Module]:
        """Share the student policy + critic with rollout/IPC.

        Same shape as :meth:`PPO.networks_for_sharing`. The teacher is
        rollout-only and not shared.
        """
        from dex_rl.utils.distributed import unwrap_ddp
        roles = self._cfg.get("share_networks") or ["model", "central_value_net"]
        nets: Dict[str, torch.nn.Module] = {}
        for role in roles:
            if role == "model":
                nets[role] = unwrap_ddp(self.policy)
            elif role == "central_value_net":
                if self.critic is not None:
                    # Share the bare BlockGraph (carries ``_obs_norm_module``
                    # in its state_dict); the critic wrapper is not a Module.
                    nets[role] = self.critic.graph
            else:
                raise KeyError(
                    f"Unknown share_networks role {role!r}; override "
                    f"networks_for_sharing() in your Algorithm subclass.")
        return nets

    def networks(self) -> Dict[str, torch.nn.Module]:
        """Every net DAgger owns on the learner side, whatever ``share_networks``
        selects for IPC: the student and the critic's graph when there is one
        (the teacher is frozen and rollout-only). The step runner reads this for
        what its steps mutate -- the recording's snapshot, the networks a
        distributed recording compiles -- so it cannot follow the sharing
        selection, as :meth:`PPO.networks` cannot."""
        from dex_rl.utils.distributed import unwrap_ddp

        nets: Dict[str, torch.nn.Module] = {"model": unwrap_ddp(self.policy)}
        if self.critic is not None:
            nets["central_value_net"] = self.critic.graph
        return nets

    def optimizers(self) -> dict[str, torch.optim.Optimizer]:
        """Student policy and optional value-critic optimizers."""
        optimizers = {"policy": self.optimizer}
        if self.critic is not None:
            optimizers["critic"] = self.critic.optimizer
        return optimizers

    def validate_external_collection(self) -> None:
        """Extrinsic reward statistics must not require local collector updates."""
        self.reward_normalizer.validate_external_collection()

    REPLAY_DEFAULTS = REPLAY_DEFAULTS                  # declared at the top of this file
    SAMPLING_BY_RETENTION = SAMPLING_BY_RETENTION
    CONFIG_CLASS = DAggerConfig
    RENAMED_CONFIG_KEYS = RENAMED_UPDATE_BLOCK_KEYS
    EXTRA_CONFIG_KEYS = frozenset({                    # read by the assembly / rollout policy, not by DAggerConfig
        "aux_specs", "vision_obs_keys", "rollout_action_mode"})

    def __init__(
        self,
        policy: ComposedPolicy,
        buffer: Buffer | None,
        cfg: dict,
        teacher_policy: Optional[ComposedPolicy] = None,
        teacher_obs_keys: Optional[List[str]] = None,
        critic: Optional[BlockGraph] = None,
        critic_cfg: Optional[dict] = None,
        obs_transform: Optional[Any] = None,
        aux_spec: Optional[List[AuxLossConfig]] = None,
        dist_ctx: Optional[DistributedContext] = None,
        num_updates: int = 0,
        *,
        rollout_horizon: int | None = None,
        has_teacher: bool = True,
        teacher_obs_slices: Mapping[str, ObsSpan | None] | None = None,
        load_teacher_state: Callable[[], Dict[str, Any]] | None = None,
    ) -> None:
        """Bind the student, resolve the config and build the training components in
        dependency order.

        The caller's ``cfg`` is filled in place from ``DAggerConfig`` and the resolved replay
        block. A run with neither a teacher nor ``actor_coef > 0`` has nothing to train and
        raises. Unless ``algo_cfg.perform_surgery`` is false, teacher-to-student surgery
        (normalizer stats, sigma) runs once the student's normalizers exist and before the DDP
        wrap. The rollout policy is a :class:`DAggerRolloutPolicy` only when a local teacher is
        present.

        Args:
            teacher_obs_slices: Each student obs channel's ``[role, start, stop]`` columns of
                a packed teacher input (``EnvInfo.extras[TEACHER_OBS_SLICES]``). The surgery
                reads the role through ``algo_cfg.teacher_roles``.
            load_teacher_state: Returns the teacher checkpoint's state dict. A learner that
                holds no live teacher (dex_scale) passes it, and the surgery calls it only
                when it runs. The state is not kept.
        """
        # Training-loop length, from the run config. Doubles as the default
        # LR-schedule horizon so the two cannot drift apart.
        self._loop_num_updates = int(num_updates)
        # Run-level: the teacher may live on the rollout side (dex_scale learners
        # build with teacher_policy=None), so presence is a config fact, not this
        # process's. Direct constructors default to a teacher somewhere in the run.
        self.has_teacher = bool(has_teacher)
        self.policy: ComposedPolicy = policy
        self.losses = LossRegistry()
        self.dist = dist_ctx or DistributedContext()
        # Fill defaults from the single source of truth (DAggerConfig) once,
        # preserving task overrides + extra keys; _parse_cfg reads directly.
        reject_renamed_keys(cfg, "algo_cfg")
        if cfg.get("mirror_loss"):
            # Inherited from PPOConfig's surface, read only by PPO: an accepted-but-unread
            # knob is the silent shape the repo rejects.
            raise ValueError("algo_cfg.mirror_loss is PPO's reflection loss; DAgger has no "
                             "policy-gradient surrogate to regularize. Remove the block.")
        for k, v in asdict(DAggerConfig()).items():     # in place: the caller's
            cfg.setdefault(k, v)                        # dict IS the effective config
        self._cfg = cfg
        self._resolve_replay_cfg(cfg)
        self._aux_specs: Optional[List[AuxLossConfig]] = aux_spec or None

        self._parse_cfg(cfg)
        self.action_chunk_size, self.decision_seq_length = configure_action_chunking(
            self.policy, self.control_seq_length
        )
        if self._aux_specs:
            self.policy.configure_auxiliary_predictions(
                tuple(c.prediction_key for c in self._aux_specs), self.action_chunk_size
            )
        self._init_buffer_geometry(
            buffer,
            rollout_horizon,
            action_chunk_size=self.action_chunk_size,
            decision_seq_length=self.decision_seq_length,
        )
        # Straight after the parse: the runner's own refusals (an unknown compile mode,
        # cudagraph trees with a recording or under DDP, an fp16 scaler with a recording).
        self._init_step_runner(
            compile_mode=self.compile_mode,
            cuda_graph=self.cuda_graph,
            amp=self.amp,
            amp_dtype=self.amp_dtype,
            device=self.device,
        )
        self._init_critic(critic, critic_cfg, cfg)
        # DAgger writes dist params back to the flat view per minibatch; that
        # is the one feature here that keys on a per-epoch permutation.
        self.requires_full_coverage = frozenset({"dist_param_writeback"})
        self.staleness_tolerant = self.actor_coef == 0
        if not self.has_teacher and self.actor_coef == 0:
            raise ValueError(
                "DAgger without a teacher has nothing to train: pure BC (actor_coef=0) needs "
                "teacher_ckpt on the run; set actor_coef > 0 for an actor/aux-only fine-tune.")
        self._init_planner(cfg)
        self._declare_buffer_tensors()
        if buffer is not None:
            self.bind_buffer(buffer)
        self._attach_obs_normalizer()

        self._norm_values = None
        self._norm_returns = None
        self._flat_view = None
        self._planner_metadata = None
        self._rnn_initials = None
        # Seed so pure-BC ``learner_record()`` doesn't AttributeError.
        self._advantages = None
        self._returns = None

        if self.normalize_value:
            self.policy.set_value_normalizer(
                RunningNorm((1,), clip=self.value_clip, initial_count=1.0).to(self.device))
        self.reward_normalizer = RewardNormalizer.from_config(
            self._reward_norm_cfg, num_envs=self.num_envs, gamma=self.gamma, device=self.device,
            where="algo_cfg.normalization.reward")

        # Teacher → student surgery: copy normalizer stats and action-head sigma.
        # Runs after _attach_obs_normalizer so the student has empty placeholders
        # to copy stats into.  Value stats are copied iff both normalize values
        # (the student starts from the teacher's learned value scale).
        if self.perform_surgery and (teacher_policy is not None or load_teacher_state is not None):
            teacher_source = teacher_policy if teacher_policy is not None else load_teacher_state()
            perform_surgery(
                self.policy, teacher_source,
                copy_obs_stats=self.normalize_obs,
                copy_sigma=self.copy_sigma,
                copy_value_stats=self.normalize_value and has_value_normalizer(teacher_source),
                obs_slices=teacher_obs_slices,
                teacher_roles=cfg["teacher_roles"],
            )

        self.register_losses()

        # Wrap AFTER normalizer/surgery, BEFORE optimizer.
        # Critic owns the DDP wrap of its inner ``self.net``
        # (see Critic.__init__) — wrapping it here would bypass
        # DDP hooks in its mini-epoch ``self.net(bus)`` forward.
        self._wrap_distributed("policy")

        self._init_optimizer()

        if teacher_policy is not None:
            self.rollout_policy = DAggerRolloutPolicy(
                policy=self.policy,
                teacher_policy=teacher_policy,
                teacher_obs_keys=teacher_obs_keys,
                teacher_roles=self._cfg["teacher_roles"],
                critic=self.critic,
                obs_transform=obs_transform,
                rollout_action_mode=self.rollout_action_mode,
                discount=self.gamma,
                vision_obs_keys=cfg.get("vision_obs_keys"),
            )
        else:
            # teacher_policy=None does NOT mean the run has no teacher:
            # distributed learners (dex_scale) build with build_teacher=False
            # while their rollout processes own the live teacher and apply
            # rollout_action_mode there. Run-level teacher presence is
            # validated in setup().
            self.rollout_policy = RolloutPolicy(
                policy=self.policy, critic=self.critic, discount=self.gamma
            )
        self.rollout_policy.decision_horizon = self.decision_horizon
        self.rollout_policy.decision_seq_length = self.decision_seq_length
        self.rollout_policy.decision_snapshot_stride = self.decision_seq_length
        if self._aux_specs:
            self.rollout_policy.aux_target_shapes = {
                c.target_key: self.policy.predict_bus_specs[c.prediction_key].shape
                for c in self._aux_specs
            }
        # Last: the optimizer steps -- the student's (``build_policy_context``) and the critic's
        # -- resolve the optimizers built above; under cuda_graph every optimizer must be
        # capturable + fused, and the bind ends with the runner's device check.
        self._bind_optimizer_steps(max_grad_norm=self.max_grad_norm)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _parse_cfg(self, cfg: dict) -> None:
        """Read the resolved ``algo_cfg`` onto attributes with no per-field defaults.

        ``optimizer`` is required. A mean ``rollout_action_mode`` is pure-BC only: the stored
        log-prob then no longer describes the executed action the PG losses would score.
        ``num_updates`` falls back to the loop budget; ``warmup`` maps block names to the
        update they unfreeze at.
        """
        # optimizer is required — DAggerConfig.optimizer=None was merged in.
        if not cfg["optimizer"]:
            raise ValueError("algo_cfg must declare an 'optimizer' block, "
                             "e.g. {type: adam, lr: 3.0e-4}")
        # cfg is fully resolved (DAggerConfig defaults filled in __init__) —
        # read keys directly, no per-field default (single source of truth).
        self._opt_cfg = dict(cfg["optimizer"])
        self.lr = float(self._opt_cfg["lr"])
        self.max_grad_norm = cfg["max_grad_norm"]
        self.minibatch_size    = cfg["minibatch_size"]
        self.micro_batch_size  = cfg["micro_batch_size"]
        self.num_epochs   = cfg["num_epochs"]
        self.num_envs      = cfg["num_envs"]
        self.device        = cfg["device"]

        # BC config
        self.bc_loss_type = cfg["bc_loss_type"]
        self.bc_weight    = cfg["bc_weight"]
        self.actor_coef   = cfg["actor_coef"]

        # Teacher -> student surgery switches, read by truthiness otherwise: ``null`` would skip
        # the copy and ``"false"`` run it.
        for key in ("perform_surgery", "copy_sigma"):
            if not isinstance(cfg[key], bool):
                raise TypeError(f"algo_cfg.{key} must be a bool, got {cfg[key]!r}")
        self.perform_surgery = cfg["perform_surgery"]
        self.copy_sigma      = cfg["copy_sigma"]

        # Which action drives the env during rollout (mode set + semantics in
        # DAggerRolloutPolicy). Mean modes invalidate the stored log_prob for
        # PG losses, so they are pure-BC only.
        self.rollout_action_mode = rollout_action_mode_from_cfg(cfg)
        if (self.rollout_action_mode != "student_sample"
                and self.actor_coef != 0.0):
            raise ValueError(
                f"rollout_action_mode={self.rollout_action_mode!r} executes "
                f"distribution means, so the stored log_prob no longer "
                f"describes the executed action — incompatible with the PG "
                f"losses that actor_coef={self.actor_coef} registers. Use "
                f"actor_coef: 0.0 (pure BC) or rollout_action_mode: "
                f"student_sample.")

        # Obs / value / reward / advantage normalization
        _norm = parse_normalization_cfg(cfg)
        self.normalize_obs   = _norm["normalize_obs"]
        self.obs_clip        = _norm["obs_clip"]
        self.normalize_value = _norm["normalize_value"]
        self.value_clip      = _norm["value_clip"]
        self._ignore_keys_normalize = _norm["ignore_keys_normalize"]
        self._value_update_from   = _norm["value_update_from"]
        self._reward_norm_cfg     = _norm["reward"]
        self.normalize_advantage  = _norm["normalize_advantage"]
        self.advantage_scope      = _norm["advantage_scope"]
        self.advantage_cross_rank = _norm["advantage_cross_rank"]
        self.advantage_eps        = _norm["advantage_eps"]

        # PPO params (only used when actor_coef > 0)
        self.gamma         = cfg["gamma"]
        self.lam           = cfg["lam"]
        self.gae_impl      = cfg["gae_impl"]
        self.clip_eps      = cfg["clip_eps"]
        self.value_coef    = cfg["value_coef"]
        self.entropy_coef  = cfg["entropy_coef"]
        self.clip_value    = cfg["clip_value"]
        self.bounds_loss_coef = cfg["bounds_loss_coef"]
        self.bounds_soft      = float(cfg["bounds_soft"])
        self.bound_loss_type  = str(cfg["bound_loss_type"]).lower()

        # Recurrent
        self.control_seq_length = cfg["seq_length"] if self.policy.is_recurrent else 1
        self.seq_length = self.control_seq_length
        self.shuffle_data = cfg["shuffle_data"]

        # LR schedule
        self._sched_cfg = dict(cfg["lr_scheduler"]) if cfg.get("lr_scheduler") else None
        # ``num_updates`` is the algorithm's budget: it sets both how long the
        # training loop runs and, by default, the LR-decay horizon, so the two
        # cannot drift apart. The run config derives its loop length from here.
        # ``or``, not a .get default: the resolved cfg always carries the key, and
        # PPOConfig defaults it to 0. A 0 horizon is meaningless, so an unset
        # value falls back to the training-loop length.
        self.num_updates = int(cfg.get("num_updates") or self._loop_num_updates)
        self._update_count = 0

        self.amp = cfg.get("amp", False) and "cuda" in self.device
        self.amp_dtype = resolve_amp_dtype(
            cfg.get("amp_dtype", "fp16"), enabled=self.amp, where="algo_cfg")
        self.shard_strategy = str(cfg.get("shard_strategy", "ddp")).lower()
        # How the update's steps run (eager / compiled forwards / recorded).
        self.compile_mode = cfg["compile_mode"]
        self.cuda_graph = bool(cfg["cuda_graph"])

        # block name -> update-iter it unfreezes at; {} = all train from iter 0.
        self._warmup_schedule: Dict[str, int] = {
            name: int(after) for name, after in (cfg["warmup"] or {}).items()   # null = none
        }

        self._refuse_task_block(cfg)

    def algo_tensor_specs(self) -> List[TensorSpec]:
        """Non-obs buffer fields. Student dist params mirrored as ``teacher_<name>``."""
        bs = self.policy.predict_bus_specs
        head = self.policy.action_head
        # The clamp sampler is sampling-only: its log_prob / entropy are the
        # pre-clamp Gaussian's and the truncated KL raises on it. DAgger consumes
        # the density — the kl BC loss, the student_sample log_prob the PG losses
        # score, the per-update KL — so reject here rather than at the first update.
        if isinstance(head, GaussianActionHeadBlock) and head.cfg.sampling_mode == "clamp":
            raise ValueError(
                "DAgger cannot train a squash='truncated' head with sampling_mode='clamp': "
                "its objective consumes the density — the kl BC loss, the student_sample "
                "log_prob the PG losses score and the analytical KL — and under clamp the "
                "log_prob is the pre-clamp Gaussian's, which does not describe the clamped "
                "action drawn, while the truncated KL raises. Use sampling_mode='icdf'.")
        specs: List[TensorSpec] = [bs[k] for k in ("action", "log_prob", "value") if k in bs]
        specs += [
            TensorSpec("reward",    ()),
            TensorSpec("done",      (), dtype="bool"),
            TensorSpec("truncated", ()),
            # GAE bootstrap value at obs[T]; one per env per rollout.
            TensorSpec("terminal_value", (), per_timestep=False),
            TensorSpec("terminal_done",  (), dtype="bool", per_timestep=False),
        ]
        specs += list(head.dist_param_specs)
        specs += action_chunk_tensor_specs(head.action_chunk_size)
        if self.has_teacher:
            specs += [replace(s, name=f"teacher_{s.name}") for s in head.dist_param_specs]
        if self.critic is not None:
            specs.append(TensorSpec(CRITIC_OBS_KEY,
                                    self.critic.obs_specs[CRITIC_OBS_KEY].shape))
        if self._aux_specs is not None:
            for c in self._aux_specs:
                if c.prediction_key not in bs:
                    raise ValueError(
                        f"aux_spec prediction_key '{c.prediction_key}' not found in "
                        f"policy predict_bus_specs. Available: {sorted(bs.keys())}"
                    )
                specs.append(TensorSpec(c.target_key, bs[c.prediction_key].shape))
            mask_shape = bs[self._aux_specs[0].prediction_key].shape[:-1]
            specs.append(TensorSpec("aux_valid_mask", mask_shape, dtype="bool"))
        if self.policy.is_recurrent:
            specs += self._recurrent_tensor_specs()
        return specs

    def _attach_obs_normalizer(self) -> None:
        """Attach the student's obs normalizer as a sub-module (rides ``state_dict``) and hold
        it in eval mode; statistics advance explicitly over epoch-0 fresh rows.
        """
        if self.normalize_obs:
            obs_norm = RunningNormDict(
                self._obs_shapes,
                ignore_keys=self._ignore_keys_normalize,
                clip=self.obs_clip, initial_count=1.0,
            ).to(self.device)
            self.policy.set_obs_normalizer(obs_norm)
        if self.policy.obs_normalizer is not None:
            self.policy.obs_normalizer.eval()

    # ------------------------------------------------------------------
    # ── Subclass override points ──────────────────────────────────────
    # The following methods are public *because* they are designed for
    # subclasses to override (e.g. BC+RL DAgger variants, hierarchical
    # student stacks).  See the same-named methods on :class:`PPO` for
    # the fuller hook documentation; DAgger's implementations follow the
    # same contracts.
    # ------------------------------------------------------------------

    def distributed_config(self, attr_name: str) -> DistributedConfig:
        """Declare what DAgger trains, plus an optional warmup schedule.

        Reads :attr:`_warmup_schedule` (sourced from
        ``algo_cfg.warmup``) and gates the listed blocks on a phase
        transition. **No hardcoded block names** — every block lookup
        comes from the YAML.

        YAML schema (block name -> update-iter it unfreezes at)::

            warmup:
              vision_encoder: 500
              aux_head_kp: 2000

        Semantics:

        * When ``_warmup_schedule`` is empty (the default), nothing is
          gated on an update. Eagerly no trainable set is declared and DDP
          searches for unused parameters every iteration
          (``find_unused_parameters``: pure BC leaves the value head
          without a gradient, trainable but never stepped). Under
          ``cuda_graph`` the search's host-side used-map cannot be
          recorded, so the declaration below is returned with an empty
          schedule -- every trainable block from iter 0, the value head
          left out under pure BC and frozen by the ABC's freeze pass --
          and DDP's static graph finds the unused set once, in the first
          warm-up. A block the config froze (``freeze: true``) stays out
          of the declaration, so it stays frozen: the execution mode
          must not change which network trains.
        * With a schedule the declaration is returned eagerly as well, so a
          frozen block the schedule does not name stays frozen there too --
          the earlier closed union un-froze it at update 0. ``is_frozen`` is
          the live ``requires_grad`` state, which the previous freeze pass
          left: schedule-named blocks are always declared, a block once left
          out stays frozen and left out, so the set is stable across the
          re-wrap checks.
        * When non-empty, the trainable set is the **closed** union of
          the policy's trainable blocks plus the blocks the schedule
          names: each becomes a :class:`TrainableModule`, with
          ``finetune_after=N`` on the ones named in the schedule (a
          frozen block named there joins training at N: the warm-up's
          purpose) and ``finetune_after=0`` on the rest. This is what
          makes the warmup schedule work without accidentally freezing
          blocks the user didn't list (the ABC's freeze pass would freeze
          any params not covered by some :class:`TrainableModule`), and
          without un-freezing the ones the config froze.

        """
        if attr_name != "policy":
            return DistributedConfig()
        if not self._warmup_schedule and not self.cuda_graph:
            # Pure-BC: value_head dangles; unused set varies per iter.
            return DistributedConfig(find_unused_parameters=True)

        unknown = set(self._warmup_schedule) - set(self.policy.blocks)
        if unknown:
            raise KeyError(
                f"algo_cfg.warmup references unknown blocks {sorted(unknown)}. "
                f"Known policy blocks: {sorted(self.policy.blocks.keys())}.")

        # value_head trains only with PPO; frozen in pure-BC (else DDP static_graph trips on it). A
        # block the config froze stays out unless the schedule names it (then it joins at its update).
        value_head = getattr(self.policy, "_value_head", None)
        trainable = [
            TrainableModule(block, finetune_after=self._warmup_schedule.get(name, 0))
            for name, block in self.policy.blocks.items()
            if (self._use_ppo or block is not value_head)
            and (name in self._warmup_schedule or not block.is_frozen)
        ]

        # static_graph: vision encoders carry optional sub-heads not
        # always consumed; DDP discovers unused once on iter 1, then
        # caches. _maybe_rewrap_distributed re-runs discovery per phase.
        return DistributedConfig(
            trainable_modules=trainable,
            static_graph=True,
        )

    def register_losses(self) -> None:
        """Register BC + optional aux + optional PPO surrogate losses.

        **Override point.**  See :meth:`PPO.register_losses` for the
        extension pattern.
        """
        if self.has_teacher:
            self.losses.add(BCLoss(
                name="bc_loss",
                weight=self.bc_weight,
                student_action_head=self.policy.action_head,
                loss_type=self.bc_loss_type,
                dist_ctx=self.dist,
            ))

        if self._aux_specs is not None:
            self.losses.add(
                AuxLoss(
                    name="aux_loss",
                    weight=1.0,
                    specs=self._aux_specs,
                    mask_key="aux_valid_mask",
                    dist_ctx=self.dist,
                )
            )

        if self.actor_coef > 0:
            self.losses.add(PPOClipLoss(
                name="policy_loss", weight=self.actor_coef,
                clip_eps=self.clip_eps))
            self.losses.add(ValueLoss(
                name="value_loss", weight=self.value_coef,
                clip_value=self.clip_value, clip_eps=self.clip_eps))
            self.losses.add(EntropyLoss(
                name="entropy_loss", weight=self.entropy_coef))
            # BoundsLoss is Gaussian-mean-specific; only add for Gaussian heads.
            # It reads `loc` from the loss context, which is already on the bus
            # from the policy(bus) call in build_loss_context — no extra forward pass.
            head = self.policy.action_head
            if self.bounds_loss_coef > 0.0 and isinstance(head, GaussianActionHeadBlock):
                self.losses.add(BoundsLoss(
                    name="bounds_loss", weight=self.bounds_loss_coef,
                    bound_loss_type=self.bound_loss_type,
                    soft_bound=self.bounds_soft))

    def _init_optimizer(self) -> None:
        """Build the student optimizer, its ``GradScaler`` (fp16 AMP only) and the LR scheduler
        over ``num_updates``; record whether the schedule is KL-adaptive or per-update.
        """
        self.optimizer = build_optimizer(self.policy.parameters(), self._opt_cfg)
        # ``GradScaler`` is a no-op when ``enabled=False``; constructing it
        # unconditionally keeps the backward_step call site simple.
        self._scaler = torch.amp.GradScaler(
            "cuda", enabled=self.amp and needs_grad_scaler(self.amp_dtype))
        self.lr_scheduler = build_lr_scheduler(
            self.optimizer, self._sched_cfg,
            dist_ctx=self.dist, num_updates=self.num_updates)
        self._lr_adaptive   = isinstance(self.lr_scheduler, AdaptiveLRScheduler)
        self._lr_per_update = self.lr_scheduler is not None and not self._lr_adaptive

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def value_normalizer(self):
        """The student's value-target normalizer (``None`` unless ``normalization.value`` is on)."""
        return self.policy.value_normalizer

    @property
    def _use_ppo(self) -> bool:
        """Whether the PPO surrogate losses are active (``actor_coef > 0``); gates GAE, KL
        tracking and the value head's trainability.
        """
        return self.actor_coef > 0

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def rollout_rewards(self, data: Dict[str, Tensor]) -> Tensor:
        """Return the reward signal that feeds GAE.

        **Override point.**  See :meth:`PPO.rollout_rewards`.  Subclasses
        override to apply shaping or inject intrinsic rewards (e.g.
        teacher-aligned bonuses for BC+RL).
        """
        return self.reward_normalizer.normalize(data["reward"])

    def update(self) -> Dict[str, float]:
        """One update: acquire the oldest complete rounds under the buffer's lease and train on
        them; the ``with`` block releases them through the retention rule on exit.
        """
        with self.buffer.acquire() as batch:
            return self.train_on(batch)

    def train_on(self, batch: Batch) -> Dict[str, float]:
        """Train on one acquired whole-horizon batch and return the update's metrics.

        GAE and value targets are computed whenever a critic is present or
        ``actor_coef > 0`` (a critic trains on returns even under pure BC); the views are
        built once and shared with the critic; the minibatch epochs then run the BC/aux
        losses, adding the PPO losses, KL tracking and adaptive LR only under
        :attr:`_use_ppo`. Statistics advance over fresh rows alone.
        """
        data = batch.data

        # Merge reward stats before GAE so normalized rewards are rank-consistent.
        self.reward_normalizer.merge_across_ranks(self.dist)

        # Re-wrap any DDP-managed module whose phase schedule advanced
        # this iteration. When ``_update_count`` crosses a warmup
        # ``finetune_after``, the framework destroys the DDP wrap,
        # flips ``requires_grad=True`` on the gated block's params, and
        # rebuilds DDP so its reducer registers them. Cheap on the
        # common path; only does real work on transitions.
        self._maybe_rewrap_distributed(self._update_count)

        # GAE — always compute when critic is present (even pure BC)
        # so the central value network can be trained on returns.
        # Bootstrap value + terminal-done semantics come from the
        # rollout-side collector (single source of truth) via
        # ``terminal_value`` (per-env value at obs[T]) +
        # ``terminal_done`` (per-env done at obs[T-1] → T transition).
        has_cv = self.critic is not None
        if self._use_ppo or has_cv:
            with torch.no_grad():
                decision_gamma, decision_lam, timeout_discount = chunk_gae_discounts(
                    self.gamma, self.lam, self.action_chunk_size, data.get("action_valid_mask")
                )
                self._advantages, self._returns = compute_gae(
                    values=data["value"], rewards=self.rollout_rewards(data),
                    dones=data["done"], terminal_value=data["terminal_value"],
                    terminal_done=data["terminal_done"],
                    gamma=decision_gamma,
                    lam=decision_lam,
                    truncated=data.get("truncated"),
                    truncation_discount=timeout_discount,
                    gae_impl=self.gae_impl,
                )
            if self.normalize_advantage and self.advantage_scope == "rollout":
                self._advantages = normalize_advantages(
                    self._advantages, eps=self.advantage_eps,
                    cross_rank=self.advantage_cross_rank, dist_ctx=self.dist)
            self._norm_values = None
            self._norm_returns = None
            if self.value_normalizer is not None:
                self._norm_values, self._norm_returns = normalize_value_targets(
                    data["value"], self._returns, self.value_normalizer,
                    update_from=self._value_update_from, fresh=self._fresh_rows(data))

        # Flatten/window ONCE — shared by DAgger and critic. Buffer owns
        # pre-allocated caches and copy_()s rollout data into them in place,
        # so this is a write to existing memory (no per-update allocation).
        extra = self.learner_record().to_dict() if (self._use_ppo or has_cv) else {}
        if self.decision_seq_length > 1:
            self._flat_view, self._rnn_initials = batch.windows(
                self.decision_seq_length, extra=extra)
        else:
            self._flat_view, self._rnn_initials = batch.flat(
                extra=extra)
        self._planner_metadata = None
        del data, extra  # caches still owned by the buffer

        # Per-key counts: the critic's and the student's metrics land on their own minibatches.
        totals = MetricAccumulator()
        # Asymmetric critic — always trained when present (even pure BC).
        if self.critic is not None:
            self._critic_epochs(totals)

        # The student's minibatch schedule (``Algorithm._policy_epochs``): on epoch 0 the observation
        # statistics advance, then the policy step -- BC / aux losses, plus the PPO losses, KL tracking
        # and the dist-param writeback under ``_use_ppo``; the KL-adaptive LR steps per minibatch
        # (``legacy``) or per epoch (``standard``).
        self._policy_epochs(totals)

        self._update_count += 1
        if self._lr_per_update:
            self.lr_scheduler.step()

        # Free intermediates
        self._flat_view = None
        self._planner_metadata = None
        self._rnn_initials = None
        self._norm_values = None
        self._norm_returns = None

        pooled_metrics = []
        for name in ("bc_loss", "aux_loss"):
            if name in self.losses:
                loss = self.losses[name]
                pooled_metrics.append(loss.name)
                pooled_metrics.extend(loss.produces)
        result = totals.mean(
            dist_ctx=self.dist,
            distributed_keys=tuple(pooled_metrics),
        )
        result["lr"] = current_lr(self.optimizer, self.lr_scheduler)
        result["normalizer_skipped_batches"] = self.normalizer_skipped_batches()
        return result

    # ------------------------------------------------------------------
    # Minibatch helpers
    # ------------------------------------------------------------------

    def build_loss_context(
        self,
        batch: Dict[str, Tensor],
        bus: Dict[str, Tensor],
    ) -> Dict[str, Any]:
        """Assemble the per-minibatch context for the loss registry.

        **Override point.**  Runs the policy forward pass on the bus,
        then mirrors the teacher's distribution params under
        ``teacher_<name>`` keys — one entry per
        :attr:`ActionHead.dist_param_specs` (e.g. ``teacher_loc`` /
        ``teacher_scale`` for Gaussian, ``teacher_logits`` for
        Categorical).  Also adds the optional PPO surrogate fields
        (when ``actor_coef > 0`` or a critic is present)
        and aux supervision targets.

        Subclasses extend by calling super() and adding fields::

            class MyDAgger(DAgger):
                def build_loss_context(self, batch, bus):
                    ctx = super().build_loss_context(batch, bus)
                    ctx["my_extra"] = self._compute_my_extra(batch)
                    return ctx
        """
        head = self.policy.action_head
        pg_key = head.pg_action_key
        # Training forward pass under the batch's per-window BPTT initial states.
        with self._bptt_window_state(batch):
            bus["action"] = batch[pg_key]  # (B,T,action_dim) or (N,action_dim)
            # __call__ (not .forward) so DDP autograd hooks fire on backward.
            out = self.policy(bus)
            self._mask_action_statistics(out, batch, batch[pg_key])
        ctx: Dict[str, Any] = {
            "log_prob_new": out["log_prob"],
            "entropy":      out["entropy"],
            "value_new":    out["value"],
            # Actor embedding via the head's declared routing (BCLoss consumes it).
            "emb":          out[emb_key] if (emb_key := self.policy.action_emb_key) is not None else None,
        }
        # Mirror teacher dist params as teacher_<name>.
        for spec in head.dist_param_specs:
            tk = f"teacher_{spec.name}"
            if tk in batch:
                ctx[tk] = batch[tk]
        if "action_valid_mask" in batch:
            ctx["action_valid_mask"] = batch["action_valid_mask"]
        if self._use_ppo:
            # PPO clip ratio anchors on the behavior policy (standard PPO).
            ctx["log_prob_behavior"] = batch["log_prob"]
            ctx["advantage"]    = batch["advantage"]
            ctx["returns"]      = batch["return"]
            ctx["old_value"]    = batch.get("old_value")
        if self.bounds_loss_coef > 0.0 and isinstance(head, GaussianActionHeadBlock):
            ctx["loc"] = out["loc"]
        if self._aux_specs is not None:
            for c in self._aux_specs:
                ctx[c.prediction_key] = out[c.prediction_key]
                ctx[c.target_key]     = batch[c.target_key]
            ctx["aux_valid_mask"] = batch["aux_valid_mask"]
        self._add_head_context(ctx, out)
        return ctx

    # ------------------------------------------------------------------
    # PPO-parity helpers (only consulted when ``actor_coef > 0``)
    # ------------------------------------------------------------------


    @optimizer_step("policy", apply_at="policy", optimizer="optimizer", scaler="_scaler", amp="amp",
                    diagnostics=("kl_snap", "log_prob_new"))
    def build_policy_context(self, batch: Dict[str, Tensor]) -> Dict[str, Any]:
        """The student step's forward: the minibatch prepared, the loss context built
        (:meth:`build_loss_context`, the override point) and, under ``_use_ppo``, the pre-step
        distribution snapshotted under ``kl_snap`` for the KL that follows the optimizer step.
        """
        batch = self._prepare_batch(batch)
        ctx = self.build_loss_context(batch, self._build_bus(batch))
        ctx.update(whole_minibatch_entries(batch))
        if self._use_ppo:
            ctx["kl_snap"] = self._snapshot_kl(batch, ctx["emb"], ctx)
        return ctx

    def _prepare_batch(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """A copy of the minibatch with ``old_value`` / ``return`` for the PPO losses when
        active. The observation statistics advance in :meth:`_obs_stats_step`, never here."""
        out = dict(batch)
        if self._use_ppo and "_norm_value" in batch:
            out["old_value"] = batch["_norm_value"]
            out["return"] = batch["_norm_return"]
        elif self._use_ppo:
            out["old_value"] = batch["value"]
        return out

    def _flat(self, batch: Dict[str, Tensor], key: str) -> Tensor:
        """``batch[key]`` with its ``(B, T, *)`` sequence windows folded to ``(B*T, *)`` rows when
        ``decision_seq_length > 1`` (``flatten_seq``), unchanged otherwise — the row layout the losses
        read; for subclass ``build_loss_context`` extensions.
        """
        return flatten_seq(batch[key], self.decision_seq_length)

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def checkpoint_keys_without_reader(self) -> frozenset[str]:
        # ``lr`` is read only by a checkpoint without ``lr_scheduler`` state; with one, the
        # scheduler's own state carries the rate and ``lr`` stays unread
        return super().checkpoint_keys_without_reader() | {"lr"}

    def checkpoint_state(self) -> dict:
        """Return full training state for checkpointing.

        ``unwrap_ddp`` keeps the on-disk format identical to the
        non-distributed case (no ``module.`` prefix). See
        :meth:`PPO.checkpoint_state` for the full rationale.
        """
        state = {
            "policy": unwrap_ddp(self.policy).state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "lr": current_lr(self.optimizer, self.lr_scheduler),
            "update_count": self._update_count,
        }
        if self.lr_scheduler is not None:
            state["lr_scheduler"] = self.lr_scheduler.state_dict()
        if self._scaler.is_enabled():
            state["grad_scaler"] = self._scaler.state_dict()
        state["reward_normalizer"] = self.reward_normalizer.state_dict()
        if self.critic is not None:
            state.update(self.critic.checkpoint_state())
        return state

    def restore_training_state(self, state: dict) -> None:
        """Restore :meth:`checkpoint_state` output. Every key is guarded so older checkpoints
        load; a pre-scheduler ``lr`` entry is pushed onto the optimizer and the ramp position
        re-seeded from ``update_count``.
        """
        if self.step_runner.captured:
            raise RuntimeError(
                "DAgger.restore_checkpoint after a recorded update: the recorded graphs keep "
                "reading the optimizer tensors they captured. Restore before the first update, "
                "or run with algo_cfg.cuda_graph: false."
            )
        if "policy" in state:
            unwrap_ddp(self.policy).load_state_dict(state["policy"])
        if "optimizer" in state:
            restore_optimizer_state(self.optimizer, state["optimizer"])
        if "update_count" in state:
            self._update_count = state["update_count"]
        if "reward_normalizer" in state:
            self.reward_normalizer.load_state_dict(state["reward_normalizer"])
        if self.lr_scheduler is not None and "lr_scheduler" in state:
            self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        elif "lr" in state:
            # In place for a capturable optimizer: a float here would undo the tensorize_lr above.
            set_lr(self.optimizer, state["lr"])
            if isinstance(self.lr_scheduler, LinearLRScheduler):
                self.lr_scheduler._last_lr = state["lr"]
                self.lr_scheduler._step_count = state.get("update_count", 0)
            elif self.lr_scheduler is not None:
                self.lr_scheduler._last_lr = state["lr"]
        if self.critic is not None:
            self.critic.restore_checkpoint(state)
        if "grad_scaler" in state:
            restore_grad_scaler_state(
                self._scaler, state["grad_scaler"], checkpoint_key="grad_scaler")

    def close(self) -> None:
        """Close the bound buffer and drop the student, optimizer, critic and rollout-policy
        references, after ``Algorithm.close`` (the runner's recordings and bound steps, once
        DAgger declares any).
        """
        super().close()
        if self.buffer is not None:
            self.buffer.close()
        self.policy = None
        self.optimizer = None
        self.critic = None
        self.rollout_policy = None
