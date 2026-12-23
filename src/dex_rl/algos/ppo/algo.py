import copy
import math
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.algos.losses import (
    AuxLoss,
    AuxLossConfig,
    BoundsLoss,
    DecoupledPPOLoss,
    EntropyLoss,
    MirrorLoss,
    PPOClipLoss,
    PPOClipLossWithTarget,
    ValueLoss,
)
from dex_rl.algos.ppo.config import (
    RENAMED_UPDATE_BLOCK_KEYS,
    TARGET_SURROGATE_KNOBS,
    CriticConfig,
    PPOConfig,
    reject_renamed_keys,
)
from dex_rl.algos.registry import register_algorithm
from dex_rl.buffers.slot_table import ReplayRules
from dex_rl.core.algorithm import WHOLE_HORIZON_SAMPLING, Algorithm
from dex_rl.core.buffer import Batch, Buffer
from dex_rl.core.losses import LossRegistry
from dex_rl.core.modification import Modification
from dex_rl.core.optimizer_step import optimizer_step
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.symmetry import PolicyReflection
from dex_rl.core.types import (
    CRITIC_OBS_BUS_KEY,
    CRITIC_OBS_KEY,
    TensorSpec,
    is_rnn_state_key,
)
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
from dex_rl.utils.imports import import_class
from dex_rl.utils.lr_scheduler import (
    AdaptiveLRScheduler,
    LinearLRScheduler,
    _BaseLRScheduler,
    build_lr_scheduler,
    reapply_configured_optimizer_lr,
    set_update_horizon,
    validate_configured_optimizer_lr,
)
from dex_rl.utils.metrics import Metric, MetricAccumulator
from dex_rl.utils.microbatch import (
    WHOLE_MINIBATCH_PREFIX,
    part_rows,
    split_minibatch,
    whole_minibatch_entries,
)
from dex_rl.utils.normalization import parse_normalization_cfg
from dex_rl.utils.optim import (
    build_optimizer,
    build_param_groups,
    current_lr,
    restore_optimizer_state,
    set_lr,
)
from dex_rl.utils.returns import normalize_advantages, normalize_value_targets
from dex_rl.utils.reward_norm import RewardNormalizer
from dex_rl.utils.running_norm import RunningNorm, RunningNormDict
from neural_blocks import BlockGraph

#: PPO's replay rules for every key ``algo_cfg.replay`` omits. A YAML states only
#: what differs; the constructor writes the resolved block back into ``algo_cfg``,
#: so the saved run config and W&B show the rules in force.
#:
#:   sampling      OldestFirst        storage-order FIFO: the on-policy read of one fresh round.
#:                                    LeastTrainedFirst once the retention rule retains rows.
#:   retention     FreeAfterUse       every row trains once, then its slot frees.
#:                                    KeepKUses {k} | KeepUntilStale {max_version_gap} | RecycleOldest
#:   flow_control  NoFlowControl      the writer never waits on the learner (standalone requires this).
#:                                    ReplayRatio {ratio} | MinFreshFraction {fraction} need a concurrent host.
#:   planner       EpochPermutation   ``algo_cfg.planner``: one permutation per epoch, shuffle from
#:                                    shuffle_data. VersionStratifiedBatchSampler under a versioned data plane.
REPLAY_DEFAULTS = ReplayRules.RAW_CONSUMER_RULES              # {"retention": "FreeAfterUse", "flow_control": "NoFlowControl"}
SAMPLING_BY_RETENTION = WHOLE_HORIZON_SAMPLING               # {False: "OldestFirst", True: "LeastTrainedFirst"}

#: A micro-batch's rows of the advantages the schedule normalized over its whole minibatch
#: (``normalization.advantage.scope: minibatch``), in its step inputs.
MINIBATCH_ADVANTAGE_KEY = WHOLE_MINIBATCH_PREFIX + "advantage"



@register_algorithm("ppo")
class PPO(Algorithm):
    """
    Proximal Policy Optimization.

    AMP (mixed precision) is supported via torch.amp.autocast.

    Extra losses via algo.losses.register(...) are supported.
    """

    supports_membership_change = True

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
        aux_spec: Optional[List[AuxLossConfig]] = None,
        dist_ctx: Optional[DistributedContext] = None,
        **_: Any,
    ) -> "PPO":
        """Training-time construction. ``teacher`` / ``teacher_obs_keys`` /
        ``obs_transform`` are absorbed by ``**_``."""
        return cls(policy, buffer, exp.algo_cfg,
                   rollout_horizon=exp.rollout_horizon,
                   num_updates=exp.num_updates,
                   critic=critic,
                   critic_cfg=exp.critic,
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
    ) -> ComposedPolicy:
        """Eval-time policy reconstruction from a checkpoint.

        Reads ``cfg["policy"]`` (the saved ``dex_rl_exp.yaml`` policy
        section) and delegates construction + state restoration to
        :func:`dex_rl.models.factory.load_policy`.  ``frozen=True`` so
        eval / deployment doesn't update normalizer running stats.

        Named ``load_*`` (not ``build_*``) to make the input source
        explicit: "load" everywhere means restoring from a checkpoint;
        "build" means constructing fresh from a config spec (see
        :func:`dex_rl.models.factory.build_policy`).
        """
        policy_cfg = cfg["policy"] if isinstance(cfg, dict) else cfg.policy
        algo_cfg = cfg["algo_cfg"] if isinstance(cfg, dict) else cfg.algo_cfg
        # ``strict=True`` (load_policy's default) surfaces missing /
        # unexpected keys loudly — silent partial loads have been the
        # source of bugs that look like "training works but converges
        # weirdly" because random weights are silently kept for
        # mismatched modules.
        return load_policy(ckpt_path, policy_cfg,
                           num_envs=num_envs, device=device,
                           frozen=True, normalization=parse_normalization_cfg(algo_cfg))

    def networks_for_sharing(self) -> Dict[str, nn.Module]:
        """Share the actor + critic with rollout/IPC consumers.

        Driven by ``algo_cfg.share_networks: [...]``; defaults to
        ``['model', 'central_value_net']``. ``unwrap_ddp`` strips the
        ``module.`` prefix so IPC consumers (dex_scale's
        ``GPUPolicyManager``) see the underlying parameter storage
        directly. ``central_value_net`` is skipped when no critic
        is configured.
        """
        roles = self._cfg.get("share_networks") or ["model", "central_value_net"]
        nets: Dict[str, nn.Module] = {}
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

    def networks(self) -> Dict[str, nn.Module]:
        """Every net PPO owns on the learner side, whatever ``share_networks``
        selects for IPC: the policy, the critic's graph when there is one, the
        lagged target policy when a target surrogate keeps one, and the
        exploration module's nets (learner-only — never IPC-synced to
        rollouts, which is the point of computing the bonus at update time).
        The step runner reads this for what its steps mutate (the recording's
        snapshot, the networks a distributed recording compiles), so it cannot
        follow the sharing selection: ``share_networks: [model]`` would leave
        the critic out of both.
        """
        nets: Dict[str, nn.Module] = {"model": unwrap_ddp(self.policy)}
        if self.critic is not None:
            nets["central_value_net"] = self.critic.graph
        if self.target_policy is not None:
            nets["target_model"] = (
                self.target_policy
            )  # runs inside the recorded target log-prob step
        if self.exploration is not None:
            nets.update(self.exploration.networks())
        return nets

    def optimizers(self) -> dict[str, torch.optim.Optimizer]:
        """Actor, optional value critic, and exploration predictor optimizers."""
        optimizers = {"policy": self.optimizer}
        if self.critic is not None:
            optimizers["critic"] = self.critic.optimizer
        if self.exploration is not None and self.exploration.optimizer is not None:
            optimizers["exploration"] = self.exploration.optimizer
        return optimizers

    def prepare_modification(self, changes: dict[str, Any], *, checkpoint: dict[str, Any] | None = None,
                             restore_training_state: bool = False) -> Modification:
        from dex_rl.core.modification import positive, prepare_checkpoint

        if self.step_runner.compile_mode is not None and (changes or checkpoint is not None):
            raise ValueError("algo_cfg.compile_mode: live modification requires uncompiled execution")
        integers = {"num_epochs", "num_updates", "target_update_freq"}
        scalars = {"entropy_coef", "value_coef", "bounds_loss_coef", "clip_eps", "max_grad_norm", "target_tau"}
        for path, value in changes.items():
            if path not in integers | scalars | {"optimizer.lr"}:
                raise ValueError(f"algo_cfg.{path}: not supported by live modification; restart required")
            if path == "optimizer.lr" and self.lr_scheduler is not None:
                raise ValueError("algo_cfg.optimizer.lr: scheduler owns LR; restart to change its configuration")
            if path in {"entropy_coef", "value_coef", "bounds_loss_coef"} and value == 0 and type(value) in (int, float):
                continue
            positive(value, f"algo_cfg.{path}", integer=path in integers,
                     maximum=1.0 if path == "target_tau" else None,
                     infinite=path == "max_grad_norm")
            if path in {"target_tau", "target_update_freq"} and self.target_policy is None:
                raise ValueError(f"algo_cfg.{path}: no independently allocated target; restart required")
        if "num_updates" in changes and changes["num_updates"] <= max(self.policy_update_after, self._update_count):
            # Below the frozen phase or the completed count the schedule parks at its floor and
            # the host's loop bound decides; refuse so the outcome does not depend on the host.
            raise ValueError(f"algo_cfg.num_updates: {changes['num_updates']} must exceed policy_update_after "
                             f"{self.policy_update_after} and the {self._update_count} completed updates")
        state = prepare_checkpoint(self, checkpoint, restore_training_state)
        return Modification(dict(changes), state, restore_training_state)

    def apply_modification(self, change: Modification) -> None:
        from dex_rl.core.modification import apply_checkpoint, set_config_value
        from dex_rl.utils.optim import set_lr

        self.step_runner.invalidate_recordings()
        apply_checkpoint(self, change)
        for path, value in change.changes.items():
            if path == "optimizer.lr":
                set_lr(self.optimizer, value)
                self._opt_cfg["lr"] = value
                self.lr = value
            else:
                setattr(self, path, value)
            set_config_value(self._cfg, path, value)
        # ``LossRegistry.add`` only adds or replaces by name, so a term the new
        # coefficients no longer want (bounds_loss at 0) must be dropped first. The
        # same object stays: the bound optimizer steps sum from it.
        self.losses.clear()
        self.register_losses()
        if "clip_eps" in change.changes and self.critic is not None:
            self.critic.clip_eps = self.clip_eps   # the asymmetric critic's value clip
        if "num_updates" in change.changes:
            set_update_horizon(self.lr_scheduler, self.num_updates, cfg=self._sched_cfg)
            if self.critic is not None and self._critic_horizon_from_budget:
                set_update_horizon(self.critic.lr_scheduler, self.num_updates, cfg=self._critic_scheduler_cfg)
        if "max_grad_norm" in change.changes:
            for step in self.step_runner.optimizer_steps:
                if step.clip:
                    step.max_grad_norm = self.max_grad_norm

    def validate_external_collection(self) -> None:
        """Extrinsic reward statistics must not require local collector updates."""
        self.reward_normalizer.validate_external_collection()

    REPLAY_DEFAULTS = REPLAY_DEFAULTS                  # declared at the top of this file
    SAMPLING_BY_RETENTION = SAMPLING_BY_RETENTION
    CONFIG_CLASS = PPOConfig
    EXTRA_CONFIG_KEYS = frozenset({"aux_specs"})     # read by the assembly, not by PPOConfig
    RENAMED_CONFIG_KEYS = RENAMED_UPDATE_BLOCK_KEYS

    def __init__(
        self,
        policy: ComposedPolicy,
        buffer: Buffer | None,
        cfg: Union[PPOConfig, dict],
        critic: Optional[BlockGraph] = None,
        critic_cfg: Union[CriticConfig, dict, None] = None,
        aux_spec: Optional[List[AuxLossConfig]] = None,
        dist_ctx: Optional[DistributedContext] = None,
        num_updates: int = 0,
        *,
        rollout_horizon: int | None = None,
    ) -> None:
        """Bind the policy, resolve the config and build the training components in
        dependency order.

        The caller's ``cfg`` dict is filled in place with ``PPOConfig`` defaults (target-
        surrogate knobs excluded) and the resolved replay block, so it stays the effective
        config. Geometry, critic, exploration and planner precede the buffer declarations and
        the bind; normalizers and the target actor are attached before the DDP wrap, the
        optimizer after it. Rejects ``policy_update_after`` without a critic or with
        exploration.
        """
        # Training-loop length, from the run config. Doubles as the default
        # LR-schedule horizon so the two cannot drift apart.
        self._loop_num_updates = int(num_updates)
        if isinstance(cfg, PPOConfig):
            cfg = asdict(cfg)
        else:
            reject_renamed_keys(cfg, "algo_cfg")
            # Fill defaults from the single source of truth (the PPOConfig
            # dataclass) exactly once, preserving task overrides + extra keys
            # (obs_specs, share_networks, aux_specs, ...). _parse_cfg then reads
            # resolved values directly — no second set of defaults to drift.
            #
            # Target-surrogate knobs are EXCLUDED: they're required-when-a-
            # surrogate-is-selected and must be provided explicitly, so the raw
            # config's key presence has to survive (absent -> raise, explicit
            # null -> valid). A merged None default would collapse that.
            #
            # Filled IN PLACE: ``self._cfg`` stays the caller's dict, so
            # ``exp.algo_cfg`` — what ``save_metadata`` writes to
            # ``dex_rl_exp.yaml`` and W&B records — is the effective config, not
            # the thinner YAML. OffPolicy reaches the same end by backfilling.
            for k, v in asdict(PPOConfig()).items():
                if k not in TARGET_SURROGATE_KNOBS:
                    cfg.setdefault(k, v)
        self._cfg = cfg
        self._resolve_replay_cfg(cfg)
        self._aux_specs: Optional[List[AuxLossConfig]] = aux_spec or None

        self.policy: ComposedPolicy = policy
        self.losses = LossRegistry()
        self.dist = dist_ctx or DistributedContext()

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
        self.resume_perturb: dict | None = None
        self._applied_resume_perturb: dict | None = None
        self._init_critic(critic, critic_cfg, cfg)
        if self.policy_update_after > 0 and self.critic is None:
            raise ValueError(
                "policy_update_after requires a critic: the frozen phase "
                "trains only the critic, so without one it would train nothing.")
        # Built from algo_cfg (not assembler kwargs) so subclasses that forward
        # only the cfg inherit the module unchanged. Must
        # precede _declare_buffer_tensors: the module declares buffer fields.
        expl_cfg = cfg.get("exploration")
        if expl_cfg and expl_cfg.get("predictor_update") is None:
            # Absent or null alike: PPO's minibatch loop reads the value, and a module
            # built without it would run on the contract's default while the saved run
            # config says nothing or ``null`` (IntrinsicRewardModule.predictor_update).
            raise ValueError(
                "algo_cfg.exploration.predictor_update is required on the on-policy path "
                "(first_epoch | every_epoch): PPO's minibatch loop gates the module's training "
                f"step on it; got {expl_cfg.get('predictor_update')!r}.")
        self._init_exploration(cfg)
        if self.policy_update_after > 0 and self.exploration is not None:
            raise ValueError(
                "policy_update_after > 0 is not supported with "
                "algo_cfg.exploration: the exploration predictor trains only "
                "inside the policy epoch loop the warm-up skips, so the critic "
                "would fit a stale-novelty bonus.")
        # After exploration and the target flag are known: the planner check
        # needs the full set of features that key on a per-epoch permutation.
        self.requires_full_coverage = frozenset(
            name for name, active in (
                # Epoch-0 snapshot of the target/proximal log-prob, read at
                # later epochs — a skipped sample is read uninitialized.
                ("target_anchor", self._use_target),
                # RND trains on visited rows and reads nothing it did not write.
                # In-place dist-param writeback to the flat view.
                ("dist_param_writeback", True),
            ) if active)
        self.staleness_tolerant = self._use_target
        self._init_planner(cfg)
        self._declare_buffer_tensors()
        if buffer is not None:
            self.bind_buffer(buffer)

        # --- Augment policy with normalizers (sub-modules → in state_dict) ---
        self._attach_obs_normalizer()
        self._norm_values = None
        self._norm_returns = None
        self._flat_view = None
        self._planner_metadata = None
        self._rnn_initials = None
        # What the exploration module defined over the minibatch being cut into micro-batches,
        # from the schedule's hook to the predictor's steps on its parts. Never another
        # minibatch's: the hook writes it before the first part of every cut minibatch of an
        # epoch the predictor trains on, and only such a minibatch's parts read it.
        self._exploration_minibatch: Dict[str, Tensor] = {}
        if self.normalize_value:
            self.policy.set_value_normalizer(
                RunningNorm((1,), clip=self.value_clip, initial_count=1.0).to(self.device))
        self.reward_normalizer = RewardNormalizer.from_config(
            self._reward_norm_cfg, num_envs=self.num_envs, gamma=self.gamma, device=self.device,
            where="algo_cfg.normalization.reward")

        # --- Target actor for target-anchored surrogates (deepcopy BEFORE the
        # DDP wrap so it copies the bare policy + its normalizers). No-op for
        # vanilla PPO (policy_surrogate="ppo"). ---
        self._init_target_policy()

        # --- Register all losses ---
        self._init_mirror_loss()
        self.register_losses()

        # Wrap AFTER normalizer/losses, BEFORE optimizer.
        # Critic is NOT wrapped here — it owns the DDP wrap of
        # its inner ``self.net`` (see Critic.__init__). Wrapping
        # the whole critic and calling ``self.forward`` in its mini-epoch
        # would bypass DDP hooks and silently skip cross-rank grad sync.
        self._wrap_distributed("policy")

        # --- Optimizer (policy only — aux is loss-only, no extra params) ---
        self._init_optimizer()

        # --- Rollout policy (wraps policy for data collection) ---
        # ``RolloutPolicy.predict`` calls ``policy.predict(obs)`` which is a
        # non-forward method, routed through DDP's attribute proxy to the
        # underlying module. No grads in rollout → no DDP machinery needed.
        self.rollout_policy = RolloutPolicy(
            policy=self.policy,
            critic=self.critic,
            discount=self.gamma,
        )
        self.rollout_policy.decision_horizon = self.decision_horizon
        self.rollout_policy.decision_seq_length = self.decision_seq_length
        self.rollout_policy.decision_snapshot_stride = self.decision_seq_length
        if self._aux_specs:
            self.rollout_policy.aux_target_shapes = {
                c.target_key: self.policy.predict_bus_specs[c.prediction_key].shape
                for c in self._aux_specs
            }
        # Last: the optimizer steps -- the policy's (``build_policy_context``), the critic's and
        # the exploration module's -- resolve the optimizers built above. Under cuda_graph every
        # optimizer must be capturable + fused and takes the tensor lr a replayed step reads; the
        # bind ends with the runner's device check, so every refusal above is reachable without
        # a GPU.
        self._bind_optimizer_steps(max_grad_norm=self.max_grad_norm)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _parse_cfg(self, cfg: dict) -> None:
        """Read the resolved ``algo_cfg`` onto attributes with no per-field defaults; the
        dataclass fill in ``__init__`` is the single source.

        ``optimizer`` is required. ``num_updates`` falls back to the loop budget so the LR
        ramp and the loop share one horizon; ``policy_update_after`` must leave the policy
        time to train; a target surrogate has its knobs validated by
        :meth:`_parse_target_surrogate_cfg`.
        """
        # cfg is fully resolved (defaults filled from PPOConfig in __init__), so
        # read keys directly — no per-field default here (single source of truth).
        self.gamma         = cfg["gamma"]
        self.lam           = cfg["lam"]
        self.gae_impl      = cfg["gae_impl"]
        self.clip_eps      = cfg["clip_eps"]
        self.value_coef    = cfg["value_coef"]
        self.entropy_coef  = cfg["entropy_coef"]
        self.max_grad_norm = cfg["max_grad_norm"]
        self.minibatch_size    = cfg["minibatch_size"]
        self.micro_batch_size  = cfg["micro_batch_size"]
        self.num_epochs   = cfg["num_epochs"]
        self.num_envs      = cfg["num_envs"]
        self.device        = cfg["device"]

        norm = parse_normalization_cfg(cfg)
        self.normalize_obs   = norm["normalize_obs"]
        self.obs_clip        = norm["obs_clip"]
        self.normalize_value = norm["normalize_value"]
        self.value_clip      = norm["value_clip"]
        self._ignore_keys_normalize: list = norm["ignore_keys_normalize"]
        self._value_update_from   = norm["value_update_from"]
        self._reward_norm_cfg     = norm["reward"]
        self.normalize_advantage  = norm["normalize_advantage"]
        self.advantage_scope      = norm["advantage_scope"]
        self.advantage_cross_rank = norm["advantage_cross_rank"]
        self.advantage_eps        = norm["advantage_eps"]
        self.clip_value      = cfg["clip_value"]
        # ENCODER WARM-UP (stereo-actor lanes): policy block name -> update at
        # which it joins training; {} = everything trains from update 0.
        self._warmup_schedule: Dict[str, int] = {
            name: int(after) for name, after in (cfg["warmup"] or {}).items()}
        # vision actor: the image obs keys
        self.vision_obs_keys: List[str] = list(cfg["vision_obs_keys"] or [])
        unknown_vision = [k for k in self.vision_obs_keys if k not in self.policy.obs_specs]
        if unknown_vision:
            raise ValueError(
                f"algo_cfg.vision_obs_keys names keys the policy does not observe: "
                f"{unknown_vision}; policy obs keys: {sorted(self.policy.obs_specs)}")

        self._refuse_task_block(cfg)

        # optimizer is required — no default was merged (PPOConfig.optimizer=None).
        if not cfg["optimizer"]:
            raise ValueError("algo_cfg must declare an 'optimizer' block, "
                             "e.g. {type: adam, lr: 3.0e-4}")
        self._opt_cfg = dict(cfg["optimizer"])
        self.lr = float(self._opt_cfg["lr"])
        self._sched_cfg = dict(cfg["lr_scheduler"]) if cfg.get("lr_scheduler") else None
        # ``num_updates`` is the algorithm's budget: it sets both how long the
        # training loop runs and, by default, the LR-decay horizon, so the two
        # cannot drift apart. The run config derives its loop length from here.
        # ``or``, not a .get default: the resolved cfg always carries the key, and
        # PPOConfig defaults it to 0. A 0 horizon is meaningless, so an unset
        # value falls back to the training-loop length.
        self.num_updates = int(cfg.get("num_updates") or self._loop_num_updates)
        self._update_count = 0

        self.bounds_loss_coef = cfg["bounds_loss_coef"]
        self.bounds_soft      = float(cfg["bounds_soft"])
        self.bound_loss_type  = str(cfg["bound_loss_type"]).lower()

        # seq_length > 1 is only meaningful for recurrent policies
        self.control_seq_length = cfg["seq_length"] if self.policy.is_recurrent else 1
        self.seq_length = self.control_seq_length

        self.policy_update_after = int(cfg["policy_update_after"])
        if self.policy_update_after < 0:
            raise ValueError(
                f"policy_update_after must be >= 0, got {self.policy_update_after}")
        # num_updates is 0 only when neither the cfg nor the loop set a budget.
        if self.num_updates and self.policy_update_after >= self.num_updates:
            raise ValueError(
                f"policy_update_after={self.policy_update_after} must be below "
                f"num_updates={self.num_updates}: the policy would never train.")

        self.shuffle_data = cfg.get("shuffle_data", False)
        self.amp = cfg.get("amp", False) and "cuda" in self.device
        # `amp_dtype` is the one config field whose attribute is not of the
        # declared type: the config names a dtype (a string the dataclass default
        # seeded into cfg in __init__, so `save_metadata` serializes a name), and
        # this attribute holds the resolved torch.dtype.
        self.amp_dtype = resolve_amp_dtype(
            str(cfg["amp_dtype"]), enabled=self.amp, where="algo_cfg")
        self.shard_strategy = str(cfg.get("shard_strategy", "ddp")).lower()
        # How the update's steps run (eager / compiled forwards / recorded); the StepRunner
        # checks the mode at construction.
        self.compile_mode = cfg["compile_mode"]
        self.cuda_graph = bool(cfg["cuda_graph"])

        # Opt-in fail-fast on a non-finite training metric (NaN weights). Off by
        # default — backward_step already skips non-finite-grad steps, so a
        # transient spike rides through instead of killing the run.
        self.nan_guard = cfg["nan_guard"]

        # ── policy surrogate (target-anchored losses) ──────────────────
        # "ppo" (default) → behaviour-anchored PPOClipLoss, unchanged. A target
        # surrogate builds an EMA target actor and feeds the loss a lagged
        # ``log_prob_target``; its hyperparameters are required (fail loud).
        self.policy_surrogate = str(cfg["policy_surrogate"]).lower()
        _valid_surrogates = ("ppo", "ppo_with_target", "decoupled")
        if self.policy_surrogate not in _valid_surrogates:
            raise ValueError(
                f"policy_surrogate must be one of {_valid_surrogates}, "
                f"got {self.policy_surrogate!r}")
        self._use_target = self.policy_surrogate in ("ppo_with_target", "decoupled")
        if self._use_target:
            self._parse_target_surrogate_cfg(cfg)

    def _require_surrogate_cfg(self, cfg: dict, key: str, allow_none: bool = False):
        """Fetch a required target-surrogate config value or raise.

        Fail loud with no hidden defaults: a target surrogate must declare every
        knob it uses. ``allow_none=True`` permits an explicit ``null`` (a
        meaningful value, e.g. disabling the hard mask) but still rejects an
        absent key. Both the YAML-dict path (key absent) and the
        ``asdict(PPOConfig)`` path (key present but ``None``) are caught."""
        if key not in cfg or (not allow_none and cfg[key] is None):
            raise ValueError(
                f"policy_surrogate={self.policy_surrogate!r} requires "
                f"algo_cfg.{key} to be set explicitly (no hidden default).")
        return cfg[key]

    def _parse_target_surrogate_cfg(self, cfg: dict) -> None:
        """Parse + validate the EMA-target surrogate hyperparameters.

        ``clip_eps`` is reused from PPO (single source of truth). Everything
        else the selected surrogate consumes is required via
        :meth:`_require_surrogate_cfg`."""
        self.target_tau = float(self._require_surrogate_cfg(cfg, "target_tau"))
        if not 0.0 < self.target_tau <= 1.0:
            raise ValueError(f"target_tau must be in (0, 1], got {self.target_tau}")
        self.target_update_freq = int(
            self._require_surrogate_cfg(cfg, "target_update_freq"))
        if self.target_update_freq < 1:
            raise ValueError(
                f"target_update_freq must be >= 1, got {self.target_update_freq}")
        self.surrogate_clip = str(
            self._require_surrogate_cfg(cfg, "surrogate_clip")).lower()
        if self.surrogate_clip not in ("standard", "dual_clip"):
            raise ValueError(
                f"surrogate_clip must be 'standard' or 'dual_clip', "
                f"got {self.surrogate_clip!r}")
        # dual_clip_c only matters (and is only required) under dual-clip.
        self.dual_clip_c = (float(self._require_surrogate_cfg(cfg, "dual_clip_c"))
                            if self.surrogate_clip == "dual_clip" else None)
        # ── ppo_with_target-only knob ──
        self.target_ratio_clip = None
        if self.policy_surrogate == "ppo_with_target":
            self.target_ratio_clip = float(
                self._require_surrogate_cfg(cfg, "target_ratio_clip"))
        # ── decoupled-only knobs ──
        self.behave_weight_threshold = None
        self.clip_eps_high = None
        self.imp_samp_max = None
        if self.policy_surrogate == "decoupled":
            # Required-present, but null is a valid value (disables the mask).
            _bwt = self._require_surrogate_cfg(
                cfg, "behave_weight_threshold", allow_none=True)
            self.behave_weight_threshold = None if _bwt is None else float(_bwt)
            # Genuinely optional (disable / fall back to clip_eps).
            _ceh = cfg.get("clip_eps_high")
            self.clip_eps_high = None if _ceh is None else float(_ceh)
            _ism = cfg.get("imp_samp_max")
            self.imp_samp_max = None if _ism is None else float(_ism)

    def _check_micro_batches(self, buffer: Buffer) -> None:
        """The shared refusals, and the decoupled surrogate's hard mask: it averages over the
        rows it keeps, which each forward decides from its own rows' log-probs, so a
        micro-batch cannot be handed the minibatch's count before its first forward."""
        super()._check_micro_batches(buffer)
        if (
            self.micro_batch_size is not None
            and self.policy_surrogate == "decoupled"
            and self.behave_weight_threshold is not None
        ):
            raise ValueError(
                "algo_cfg.behave_weight_threshold with algo_cfg.micro_batch_size: the decoupled "
                "surrogate averages over the rows its hard mask keeps, a count each micro-batch's "
                "forward would take over its own rows, so the accumulated step would not be the "
                "minibatch's. Set behave_weight_threshold to null, or drop micro_batch_size."
            )

    # ------------------------------------------------------------------
    # ── Subclass override points ──────────────────────────────────────
    # The following methods are public *because* they are designed for
    # subclasses to override (e.g. BC+RL DAgger). Calling them
    # directly from outside the algorithm is fine but unusual; the typical
    # entry point is ``update()``.
    # ------------------------------------------------------------------

    def _init_mirror_loss(self) -> None:
        self._reflection: PolicyReflection | None = None
        cfg = self._cfg["mirror_loss"]
        if cfg is None:
            return
        if not isinstance(cfg, dict) or set(cfg) != {"type", "weight"}:
            raise ValueError("mirror_loss requires exactly 'type' and 'weight'")
        weight = float(cfg["weight"])
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("mirror_loss.weight must be finite and positive")
        if self.policy.is_recurrent:
            raise ValueError("mirror_loss does not support recurrent policies")
        if self.critic is not None:
            raise ValueError("mirror_loss does not support a separate critic")
        for block in self.policy.blocks.values():
            inputs = block.cfg.inputs or ()   # a positional list of bus keys or a name -> key mapping
            if CRITIC_OBS_BUS_KEY in (inputs.values() if isinstance(inputs, dict) else inputs):
                # paired_bus forwards declared policy inputs only; an in-graph value encoder
                # reading the privileged observation would lose its input on the paired pass.
                raise ValueError("mirror_loss does not support a policy graph reading _critic_obs")
        head = self.policy.action_head
        if not isinstance(head, GaussianActionHeadBlock) or head.cfg.squash != "none":
            raise ValueError("mirror_loss requires unsquashed Gaussian actions")
        if not isinstance(head.cfg.outputs, dict) or "loc" not in head.cfg.outputs:
            raise ValueError("mirror_loss requires the Gaussian head to expose its 'loc' output")
        self._mirror_mean_key = head.cfg.outputs["loc"]
        reflection_type = import_class(cfg["type"], expected_base=PolicyReflection)
        self._reflection = reflection_type(device=self.device)
        if not self._cfg["action_shape"]:
            raise ValueError("mirror_loss requires a resolved environment action_shape")
        self._reflection.validate(
            {key: tuple(spec.shape) for key, spec in self.policy.obs_specs.items()},
            tuple(self._cfg["action_shape"]),
        )
        self._mirror_weight = weight

    def distributed_config(self, attr_name: str) -> DistributedConfig:
        """Declare what PPO trains, plus the optional encoder warm-up schedule.

        Without ``algo_cfg.warmup`` (the default) this is the empty
        :class:`DistributedConfig`: every policy parameter trains from update 0
        and a block built with ``freeze: true`` stays frozen for the whole run.
        With a schedule ``{block: N}`` the trainable set is the CLOSED union of
        all policy blocks (so nothing outside the schedule is frozen by the
        freeze pass), the listed blocks joining at update N; the base class
        re-wraps DDP on each transition (``_maybe_rewrap_distributed``).
        """
        if attr_name != "policy" or not self._warmup_schedule:
            return DistributedConfig()
        unknown = set(self._warmup_schedule) - set(self.policy.blocks)
        if unknown:
            raise KeyError(
                f"algo_cfg.warmup references unknown blocks {sorted(unknown)}. "
                f"Known policy blocks: {sorted(self.policy.blocks.keys())}.")
        trainable = [
            TrainableModule(block, finetune_after=self._warmup_schedule.get(name, 0))
            for name, block in self.policy.blocks.items()
        ]
        # static_graph: the stereo encoder carries token outputs not consumed
        # by every head; DDP discovers the unused set once per phase.
        return DistributedConfig(trainable_modules=trainable, static_graph=True)

    def register_losses(self) -> None:
        """Register all loss terms in the :class:`LossRegistry`.

        **Override point.**  Subclasses extend by calling ``super()`` and
        adding their own losses::

            class MyPPO(PPO):
                def register_losses(self):
                    super().register_losses()
                    self.losses.add(MyAuxLoss(name="aux", weight=...))

        Called from ``__init__`` and after a validated live modification.
        """
        self._register_policy_surrogate()
        self.losses.add(ValueLoss(
            name="value_loss", weight=self.value_coef,
            clip_value=self.clip_value, clip_eps=self.clip_eps))
        self.losses.add(EntropyLoss(
            name="entropy_loss", weight=self.entropy_coef))
        if self._reflection is not None:
            self.losses.add(MirrorLoss(name="mirror_loss", weight=self._mirror_weight))
        # BoundsLoss is Gaussian-specific (penalises mean actions outside a
        # soft box).  Only register when the head emits a Normal — checked
        # via the head's distribution class, not via a Gaussian-specific
        # ``is_continuous`` flag, so future Beta heads can opt out cleanly.
        # Reads `loc` from the loss context, already on the bus from
        # the policy(bus) call in build_loss_context — no extra forward pass.
        if self._wants_bounds_loss():
            self.losses.add(BoundsLoss(
                name="bounds_loss", weight=self.bounds_loss_coef,
                bound_loss_type=self.bound_loss_type,
                soft_bound=self.bounds_soft))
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

    def _register_policy_surrogate(self) -> None:
        """Register the policy-gradient surrogate as ``policy_loss``.

        Vanilla PPO uses the behaviour-anchored clip. A target surrogate
        (``policy_surrogate`` ∈ {ppo_with_target, decoupled}) anchors the clip to
        the EMA target actor π_t and is fed ``log_prob_target`` in
        :meth:`build_loss_context`. With matching clipping settings, both
        reproduce :class:`PPOClipLoss` when the target equals the behaviour
        policy; a hard-snap target alone does not ensure this for async data."""
        if self.policy_surrogate == "ppo":
            self.losses.add(PPOClipLoss(
                name="policy_loss", weight=1.0, clip_eps=self.clip_eps))
        elif self.policy_surrogate == "ppo_with_target":
            self.losses.add(PPOClipLossWithTarget(
                name="policy_loss", weight=1.0, clip_eps=self.clip_eps,
                target_ratio_clip=self.target_ratio_clip,
                surrogate_clip=self.surrogate_clip, dual_clip_c=self.dual_clip_c))
        elif self.policy_surrogate == "decoupled":
            self.losses.add(DecoupledPPOLoss(
                name="policy_loss", weight=1.0, clip_eps=self.clip_eps,
                clip_eps_high=self.clip_eps_high,
                behave_weight_threshold=self.behave_weight_threshold,
                surrogate_clip=self.surrogate_clip, dual_clip_c=self.dual_clip_c,
                imp_samp_max=self.imp_samp_max))

    # ------------------------------------------------------------------
    # Target actor (EMA proximal) — supplies ``log_prob_target``
    # ------------------------------------------------------------------

    def _init_target_policy(self) -> None:
        """Build the target actor for target-anchored surrogates.

        A genuinely lagged target (``target_tau<1`` EMA, or
        ``target_update_freq>1``) is a ``deepcopy`` of the (pre-DDP) policy —
        including its normalizers — held fixed through each update's epochs and
        nudged toward the policy by :meth:`_update_target`. A hard-snap target
        refreshed every update (``target_tau==1`` and ``target_update_freq==1``)
        equals the update-start policy, so its log-prob is recomputed by the fp32
        pre-pass (:meth:`_target_prepass`) rather than held as a second network
        — same value, no deepcopy. ``None`` for vanilla PPO."""
        self.target_policy: Optional[ComposedPolicy] = None
        # Per-sample snapshot of the target's log-prob (constant across an
        # update's epochs): filled once by the pre-pass (hard-snap) or the
        # epoch-0 deepcopy forward (lagged), then read back in later epochs.
        self._log_prob_target_snapshot: Optional[Tensor] = None
        # Hard-snap-every-update target == update-start policy → recompute via the
        # fp32 pre-pass, no snapshot network held.
        self._target_via_prepass = (
            self._use_target and self.target_tau >= 1.0
            and self.target_update_freq == 1)
        if not self._use_target or self._target_via_prepass:
            return
        self.target_policy = copy.deepcopy(self.policy)
        self.target_policy.eval()
        for p in self.target_policy.parameters():
            p.requires_grad_(False)
        # DDP synchronizes the live policy after this copy. Seed every target
        # from rank zero too, so its EMA never retains another rank's random init.
        self.dist.broadcast_weights(self.target_policy)

    def _update_target(self) -> None:
        """EMA / hard-snap the target actor toward the current policy.

        Called once per :meth:`train_on` (before the epoch loop), so the target
        is frozen through the minibatch loop. ``target_tau=1`` with
        ``target_update_freq=1`` copies the policy at every update start.
        This reproduces PPO only when that policy also equals the behaviour
        policy and the clipping settings match. Asynchronous data can have an
        older behaviour policy even with this hard-snap target; a smaller tau
        or larger update frequency adds further target lag."""
        if self.target_policy is None:
            return
        if self._update_count % self.target_update_freq != 0:
            return
        policy = unwrap_ddp(self.policy)
        with torch.no_grad():
            if self.target_tau >= 1.0:
                self.target_policy.load_state_dict(policy.state_dict())
            else:
                tau = self.target_tau
                for tp, p in zip(self.target_policy.parameters(), policy.parameters()):
                    tp.mul_(1.0 - tau).add_(p.detach(), alpha=tau)
                # Non-parameter buffers (e.g. normalizer running stats) track the
                # current policy so the target normalizes with matching stats.
                for tb, b in zip(self.target_policy.buffers(), policy.buffers()):
                    tb.copy_(b)

    def _target_log_prob_step(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """The target actor's log-probability of the stored action, as a step: no grad, fp32
        (``autocast`` off -- the value is a ratio *denominator*, so fp16 rounding in it is a
        fixed per-sample bias SGD cannot average out). The lagged deepcopy target, or -- for the
        hard-snap target refreshed every update (``_target_via_prepass``) -- the live policy
        itself, which at the pre-pass is the update-start policy. Recurrent seeding rides the
        same per-window initials the policy forward uses; the batch's ``_rnn_*`` entries are
        cloned first, since under ``no_grad`` a stateful block updates its state in place and the
        flat non-shuffle path hands slice views of the stored initials.
        """
        head = self.policy.action_head
        pg_key = head.pg_action_key if head is not None else "action"
        batch = {k: v.clone() if is_rnn_state_key(k) else v for k, v in batch.items()}
        bus = self._build_bus(batch)
        bus["action"] = batch[pg_key]
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            if self._target_via_prepass:
                with self._bptt_window_state(batch):
                    out = unwrap_ddp(self.policy)(bus)  # no grad-sync hooks under no_grad
            else:
                saved = self.target_policy.get_hidden_states()
                self.target_policy.load_rnn_state(batch)
                out = self.target_policy(bus)
                if saved is not None:
                    self.target_policy.set_hidden_states(*saved)
            self._mask_action_statistics(out, batch, batch[pg_key])
        return {"log_prob_target": out["log_prob"].float()}

    def _wants_bounds_loss(self) -> bool:
        """Whether to register the Gaussian-mean :class:`BoundsLoss`.

        Bounds penalty operates on the Gaussian mean, so it only makes
        sense for heads whose distribution is :class:`torch.distributions.Normal`.
        Probed via a tiny dummy forward — avoids hardcoding ``is_continuous``
        and lets future continuous distributions (Beta, TanhNormal) opt in
        or out by what they emit.
        """
        if self.bounds_loss_coef <= 0.0:
            return False
        head = self.policy.action_head
        if head is None or not isinstance(head, GaussianActionHeadBlock):
            return False
        return True

    def _init_optimizer(self) -> None:
        """Build the actor optimizer, its ``GradScaler`` (enabled only for fp16 AMP) and the LR
        scheduler over ``num_updates``; record whether the schedule is KL-adaptive or
        stepped once per update.
        """
        # per-block lr scales (optimizer.block_lr_scales {block: multiplier} -> param
        # groups); group 0 (scale 1) is what Train/lr reports
        params, opt_cfg = build_param_groups(self.policy, self._opt_cfg)
        self.optimizer = build_optimizer(params, opt_cfg)
        # ``GradScaler`` is a no-op when ``enabled=False``; constructing it
        # unconditionally keeps the backward_step call site simple.
        self._scaler = torch.amp.GradScaler(
            "cuda", enabled=self.amp and needs_grad_scaler(self.amp_dtype))
        self.lr_scheduler = build_lr_scheduler(
            self.optimizer, self._sched_cfg,
            dist_ctx=self.dist, num_updates=self.num_updates)
        self._lr_adaptive   = isinstance(self.lr_scheduler, AdaptiveLRScheduler)
        self._lr_per_update = self.lr_scheduler is not None and not self._lr_adaptive
        self._sched_inputs: list = []
        self._sched_moves = (0, 0)

    # ------------------------------------------------------------------
    # Tensor spec composition — overridable in subclasses.
    # ------------------------------------------------------------------

    def algo_tensor_specs(self) -> List[TensorSpec]:
        """All non-obs buffer fields the algorithm reads/writes.

        **Override point.**  Subclasses extend by calling ``super()`` and
        adding their own :class:`TensorSpec` entries.

        Called from ``__init__`` to declare storage. Per-field shapes
        must match what the rollout policy writes into ``record.extras``
        (or what :meth:`learner_record` adds via ``extras``).

        Action/log_prob/value/dist-param specs are sourced from
        ``policy.predict_bus_specs``, which is populated at policy construction
        via a dummy predict pass when ``obs_specs`` is declared.
        """
        bs = self.policy.predict_bus_specs
        specs: List[TensorSpec] = [bs[k] for k in ("action", "log_prob", "value") if k in bs]
        specs += [
            TensorSpec("reward",    ()),
            TensorSpec("done",      (), dtype="bool"),
            TensorSpec("truncated", ()),
            # Per-env value at the boundary obs[T]; written once per
            # rollout at horizon-end (not per timestep) and consumed by
            # the GAE bootstrap in ``update()``.
            TensorSpec("terminal_value", (), per_timestep=False),
            TensorSpec("terminal_done",  (), dtype="bool", per_timestep=False),
        ]
        # Distribution params from the action head (e.g. ``loc``/``scale``
        # for Gaussian, ``logits`` for Categorical).  PPO is agnostic to
        # the distribution type — it just stores whatever the head says
        # it produces.  ``head.distribution_from_params(batch)`` rebuilds
        # the same distribution at update time, so analytical KL via
        # ``torch.distributions.kl_divergence`` works for any registered
        # pair (Normal/Normal, Categorical/Categorical, …).
        #
        # Hierarchical heads whose PG
        # action is a latent rather than the env action also declare a
        # separate slot via ``pg_action_specs`` so the buffer holds the
        # latent that PPO's clip surrogate scores against.
        head = self.policy.action_head
        # Hierarchical-head sanity: when the PG action ≠ env action
        # the head MUST declare a buffer slot for it via
        # ``pg_action_specs``.  Without this check the misconfig
        # would only surface at update time as a cryptic
        # ``KeyError: <pg_action_key>`` deep in
        # ``build_loss_context`` — fail loudly at construction
        # instead.
        if head.pg_action_key != "action" and not head.pg_action_specs:
            raise ValueError(
                f"{type(head).__name__}.pg_action_key is "
                f"{head.pg_action_key!r} (≠ 'action'), but "
                f"pg_action_specs is empty.  Hierarchical heads "
                f"whose PG action differs from the env action must "
                f"declare a TensorSpec for it so the rollout buffer "
                f"allocates a slot — otherwise PPO's clip surrogate "
                f"can't read batch[{head.pg_action_key!r}].")
        # The clamp sampler is sampling-only: its log_prob / entropy are the
        # pre-clamp Gaussian's and the truncated KL raises on it. PPO consumes
        # all three, so the first update would optimize an objective that does
        # not describe the drawn action and then crash in the KL — reject here.
        if isinstance(head, GaussianActionHeadBlock) and head.cfg.sampling_mode == "clamp":
            raise ValueError(
                "PPO cannot train a squash='truncated' head with sampling_mode='clamp': "
                "its objective consumes the density — the clip ratio's log_prob, the "
                "entropy bonus and the analytical KL — and under clamp the log_prob is "
                "the pre-clamp Gaussian's, which does not describe the clamped action "
                "drawn, while the truncated KL raises. Use sampling_mode='icdf'.")
        specs += list(head.dist_param_specs)
        specs += list(head.pg_action_specs)
        specs += action_chunk_tensor_specs(head.action_chunk_size)
        if self.critic is not None:
            specs.append(TensorSpec(CRITIC_OBS_KEY,
                                    self.critic.obs_specs["critic_obs"].shape))
        if self.exploration is not None:
            # Curiosity keys the buffer already stores (policy obs; critic_obs
            # on asymmetric-critic runs) are not re-declared, but their shapes must
            # agree — a mismatch would silently score the wrong tensor.
            stored_shapes = {s.name: tuple(s.shape) for s in specs}
            stored_shapes.update(
                {k: tuple(v) for k, v in self._obs_shapes.items()})
            for k, spec in self.exploration.obs_specs.items():
                if k in stored_shapes:
                    if tuple(spec.shape) != stored_shapes[k]:
                        raise ValueError(
                            f"exploration.obs_specs[{k!r}] shape {tuple(spec.shape)} "
                            f"does not match the stored buffer field's "
                            f"{stored_shapes[k]}.")
                else:
                    specs.append(TensorSpec(k, spec.shape, dtype=spec.dtype))
            specs += self.exploration.extra_tensor_specs()
        if self.policy.is_recurrent:
            specs += self._recurrent_tensor_specs()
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
        return specs

    def _attach_obs_normalizer(self) -> None:
        """Attach obs normalizer to the policy as a sub-module.

        The normalizer becomes part of policy.state_dict() — serialized with
        model weights and broadcast in distributed training automatically.
        """
        if self.normalize_obs:
            # Build per-key shapes from config or from buffer tensors
            shapes = self._obs_shapes
            obs_norm = RunningNormDict(
                shapes,
                ignore_keys=self._ignore_keys_normalize,
                clip=self.obs_clip, initial_count=1.0,
            ).to(self.device)
            self.policy.set_obs_normalizer(obs_norm)

        # Start in eval mode — stats only update during training (epoch 0)
        if self.policy.obs_normalizer is not None:
            self.policy.obs_normalizer.eval()

    @property
    def critic_obs_normalizer(self):
        """The asymmetric critic's input normalizer, or ``None`` without a critic."""
        return self.critic.obs_normalizer if self.critic is not None else None

    @property
    def value_normalizer(self):
        """The policy's value-target normalizer (``None`` unless ``normalization.value`` is on)."""
        return self.policy.value_normalizer

    # ------------------------------------------------------------------
    # Training obs preprocessing
    # ------------------------------------------------------------------

    def _prepare_batch(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """A copy of the minibatch with ``old_value`` / ``return`` for the value loss: the
        value-normalized columns when the update carries them, the raw value otherwise. The
        policy's forward normalizes the observations itself; their statistics advance in
        :meth:`_obs_stats_step`, once per epoch-0 minibatch, never here."""
        out = dict(batch)
        if "_norm_value" in batch:
            out["old_value"] = batch["_norm_value"]
            out["return"] = batch["_norm_return"]
        else:
            out["old_value"] = batch["value"]
        return out


    # ------------------------------------------------------------------
    # Tensor helpers
    # ------------------------------------------------------------------

    def _flat(self, batch: Dict[str, Tensor], key: str) -> Tensor:
        """``batch[key]`` with its ``(B, T, *)`` sequence windows folded to ``(B*T, *)`` rows when
        ``decision_seq_length > 1`` (``flatten_seq``), unchanged otherwise — the row layout the losses
        read; for subclass ``build_loss_context`` extensions.
        """
        return flatten_seq(batch[key], self.decision_seq_length)


    # ------------------------------------------------------------------
    # Update helpers
    # ------------------------------------------------------------------

    def _prepare_training_data(self, data: dict) -> None:
        """Compute value targets and rollout-scope advantage normalization."""
        if self.normalize_advantage and self.advantage_scope == "rollout":
            self._advantages = normalize_advantages(
                self._advantages, eps=self.advantage_eps,
                cross_rank=self.advantage_cross_rank, dist_ctx=self.dist)

        self._norm_values = None
        self._norm_returns = None
        if self.value_normalizer is not None:
            self._norm_values, self._norm_returns = normalize_value_targets(
                data["value"], self._returns, self.value_normalizer,
                update_from=self._value_update_from, fresh=self._fresh_rows(data),
            )

    def _normalize_minibatch_advantages(self, advantage: Tensor) -> Tensor:
        """A whole minibatch's ``advantage`` standardized by its own moments
        (``normalization.advantage.scope: minibatch``)."""
        return normalize_advantages(
            advantage,
            eps=self.advantage_eps,
            cross_rank=self.advantage_cross_rank,
            dist_ctx=self.dist,
        )

    def build_loss_context(
        self, batch: Dict[str, Tensor], bus: Dict[str, Tensor],
    ) -> Dict[str, Any]:
        """Assemble the per-minibatch context for the loss registry.

        **Override point.**  Runs the shared forward pass and merges its
        outputs with the frozen rollout-time fields and learner extras
        (advantage, returns).  The returned dict is forwarded to
        ``losses.compute_all`` as kwargs.

        Subclasses override this whole method to swap the forward path
        and/or add named tensors that their custom :class:`Loss` classes
        declare in ``consumes``.

        A subclass may replace the forward path. Required forward outputs:
        ``log_prob_new``, ``entropy``, ``value_new``, ``emb`` (``emb``
        may be ``None`` if no downstream loss reads it).
        """
        # PG action key — defaults to ``"action"`` for standard policies;
        # hierarchical heads point PPO at the latent slot they sampled
        # from (e.g. governor's ``"z_L"``) so the clip surrogate scores
        # against the correct distribution's action rather than silently
        # passing the env action where a latent is expected.
        head = self.policy.action_head
        pg_key = head.pg_action_key if head is not None else "action"

        # Training forward pass under the batch's per-window BPTT initial states.
        with self._bptt_window_state(batch):
            bus["action"] = batch[pg_key]  # (B,T,action_dim) or (N,action_dim) — kept as-is
            if self._reflection is None:
                out = self.policy(bus)  # __call__, not .forward — fires DDP grad-sync hooks
            else:
                # Reflect raw observations before policy normalization. One
                # forward preserves DDP's one-forward/one-backward contract.
                count = bus["action"].shape[0]
                paired_out = self.policy(self._reflection.paired_bus(bus))
                mirrored_mean = paired_out[self._mirror_mean_key][count:]
                # PPO, value loss, aux losses and KL still see original samples
                # only. The reflection supplies no invented behaviour log-probs.
                out = {key: value[:count] for key, value in paired_out.items()}
            self._mask_action_statistics(out, batch, batch[pg_key])

        # log_prob_behavior: stored at sampling time by the BEHAVIOR policy —
        # the PPO clip ratio's denominator (standard PPO).
        log_prob_behavior = batch["log_prob"]

        advantage = batch["advantage"]
        if self.normalize_advantage and self.advantage_scope == "minibatch":
            if MINIBATCH_ADVANTAGE_KEY in batch:
                # a micro-batch: its rows of the minibatch's advantages, which the schedule
                # normalized before the cut (_whole_minibatch_inputs)
                advantage = batch[MINIBATCH_ADVANTAGE_KEY]
            else:
                advantage = self._normalize_minibatch_advantages(advantage)


        ctx: Dict[str, Any] = {
            # Forward-pass outputs (current policy params)
            "log_prob_new": out["log_prob"],
            "entropy":      out["entropy"],
            "value_new":    out["value"],
            # Actor embedding for analytical KL / distillation — the bus key is
            # the head's declared routing, not a hardcoded "emb" (a renamed
            # embedding key must fail loud here, not silently None deep in KL).
            "emb":          out[emb_key] if (emb_key := self.policy.action_emb_key) is not None else None,
            "log_prob_behavior": log_prob_behavior,  # the stored sampling-time value
            "advantage":    advantage,
            "returns":      batch["return"],
            "old_value":    batch.get("old_value"),
        }
        # ``log_prob_target`` for the target-anchored surrogates: the schedule gathers it
        # from the per-sample snapshot (``_target_log_prob_step`` fills it -- the fp32 pre-pass
        # for the hard-snap target, epoch 0 for the lagged one) into the minibatch.
        if self._use_target:
            ctx["log_prob_target"] = batch["log_prob_target"]
        if self._wants_bounds_loss():
            ctx["loc"] = out["loc"]
        if self._reflection is not None:
            ctx["mirrored_mean"] = mirrored_mean
            ctx["mirror_target"] = self._reflection.actions(out[self._mirror_mean_key].detach())
        if self._aux_specs is not None:
            for c in self._aux_specs:
                ctx[c.prediction_key] = out[c.prediction_key]
                ctx[c.target_key]     = batch[c.target_key]
            ctx["aux_valid_mask"] = batch["aux_valid_mask"]
        self._add_head_context(ctx, out)
        return ctx

    def rollout_rewards(self, data: Dict[str, Tensor]) -> Tensor:
        """Return the reward signal that feeds GAE.

        **Override point.**  Read-only access to the rollout buffer.
        Subclasses override to apply shaping or inject intrinsic rewards
        (curiosity, RND, successor-feature error, ...)::

            class CuriousPPO(PPO):
                def rollout_rewards(self, data):
                    bonus = self._curiosity.score(data["obs"], data["action"])
                    return data["reward"] + self.bonus_scale * bonus

        The returned tensor is consumed locally by GAE; nothing is
        written back to the rollout-owned ``reward`` field — matching
        skrl's ``rewards_shaper`` shape and respecting the rollout/
        learner buffer ownership split (rollout writes, learner reads)
        that becomes a hard constraint in async/distributed setups.

        This hook covers the *extrinsic* stream only. The configured
        ``algo_cfg.exploration`` bonus is composed on top by ``update()``
        itself, so a subclass overriding this method (shaping, custom
        intrinsic signals) composes with — rather than silently replaces —
        the exploration module.
        """
        return self.reward_normalizer.normalize(data["reward"])

    # ------------------------------------------------------------------
    # The update: the steps (plain methods the runner runs, compiles or records) and the hooks
    # PPO adds to the shared schedule (``Algorithm._policy_epochs`` / ``_critic_epochs``):
    # the target actor's log-prob and the exploration module's step.
    # ------------------------------------------------------------------

    @optimizer_step("policy", apply_at="policy", optimizer="optimizer", scaler="_scaler", amp="amp",
                    diagnostics=("kl_snap", "log_prob_new"))
    def build_policy_context(self, batch: Dict[str, Tensor]) -> Dict[str, Any]:
        """The policy step's forward: the minibatch prepared, the loss context built
        (:meth:`build_loss_context`, the override point), and the pre-step distribution
        snapshotted under ``kl_snap`` for the KL that follows the optimizer step (``None`` for a
        head without stored parameters, where the KL falls back to the log-prob estimator).
        """
        batch = self._prepare_batch(batch)
        bus = self._build_bus(batch)
        ctx = self.build_loss_context(batch, bus)
        ctx.update(whole_minibatch_entries(batch))
        ctx["kl_snap"] = self._snapshot_kl(batch, ctx["emb"], ctx)
        return ctx

    def _whole_minibatch_inputs(
        self, idx: Tensor | slice, epoch: int, parts: int
    ) -> list[Dict[str, Tensor]]:
        """The loss terms' entries, and PPO's own two: under ``normalization.advantage.scope:
        minibatch`` each micro-batch's rows of the advantages normalized over the whole minibatch
        (:data:`MINIBATCH_ADVANTAGE_KEY`), and, when the predictor trains this epoch, what the
        exploration module defines over the minibatch's rows, held for
        :meth:`_extra_policy_steps`."""
        handed = super()._whole_minibatch_inputs(idx, epoch, parts)
        if self.normalize_advantage and self.advantage_scope == "minibatch":
            view = self._flat_view
            advantage = self._normalize_minibatch_advantages(view["advantage"][idx])
            for part, entries in enumerate(handed):
                entries[MINIBATCH_ADVANTAGE_KEY] = part_rows(advantage, part, parts)
        if self._predictor_trains(epoch):
            self._exploration_minibatch = self.exploration.whole_minibatch(
                self._predictor_rows(idx), parts
            )
        return handed

    def _predictor_rows(self, idx: Tensor | slice) -> Tensor | slice:
        """The rows of the exploration module's cached stream under the view's samples
        ``idx``: the samples themselves, or the rows their sequence windows cover."""
        return idx if self.decision_seq_length == 1 else self._seq_window_rows(idx)

    def _predictor_trains(self, epoch: int) -> bool:
        """Whether the exploration module's predictor steps on ``epoch``'s minibatches
        (``predictor_update``: epoch 0, or every epoch); False without a module."""
        return self.exploration is not None and (
            epoch == 0 or self.exploration.predictor_update == "every_epoch"
        )

    def _exploration_step(self, rows: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """The exploration module's predictor step on this minibatch's rows of its cached
        next-obs stream (rsl_rl's arrangement: the policy's partition, shuffling and epochs)."""
        return self.exploration.train_step(rows)

    def _target_prepass(self) -> None:
        """Fill the target snapshot with the hard-snap target's log-probs.

        For a ``target_tau=1``/``target_update_freq=1`` surrogate the target IS
        the update-start policy, so one no_grad sweep over one epoch's worth of
        minibatches BEFORE the first optimizer step captures it exactly — the
        live weights ARE the update-start policy at that moment, with no frozen
        copy (works on every DDP rank and under FSDP). Keyed by ``_batch_idx``,
        so shuffle order is irrelevant. Obs-normalizer stats are left untouched
        — epoch 0 owns those. Cost: ~1/(3·num_epochs) of the update (one
        grad-free forward). One epoch's plan, not a break at the epoch-1 boundary: a lazy
        planner has already drawn epoch 1's permutation by the time it yields the first
        minibatch that reveals the boundary. Under ``micro_batch_size`` each minibatch is
        forwarded a micro-batch at a time, as the policy step forwards it, so the sweep
        needs no more memory than a step's part.
        """
        micro_samples = self._micro_batch_samples()
        total = next(iter(self._flat_view.values())).shape[0]
        for epoch, minibatch_idx in self._iter_minibatch_plan(num_epochs=1):
            for part in split_minibatch(minibatch_idx, micro_samples, total):
                idx, _, inputs = self._step_inputs(self._gather_minibatch(epoch, part))
                with self.step_runner.run_gradient_step() as run:
                    out = run(self._target_log_prob_step, inputs)
                self._log_prob_target_snapshot[idx] = out["log_prob_target"].view_as(
                    self._log_prob_target_snapshot[idx]
                )

    def _begin_policy_epochs(self) -> None:
        """Before the epochs: the per-sample target log-prob snapshot, keyed by global ``_batch_idx``
        (minibatches reshuffle), NaN-seeded so the end-of-epoch-0 check catches an unfilled slot;
        filled here by the pre-pass for the hard-snap target, at epoch 0 for the lagged one."""
        if self._use_target:
            self._log_prob_target_snapshot = torch.full_like(
                self._flat_view["log_prob"], float("nan")
            )
            if self._target_via_prepass:
                self._target_prepass()

    def _before_policy_step(self, run, idx, epoch: int, inputs: Dict[str, Tensor]) -> None:
        """At epoch 0 a lagged target's log-prob is filled from its own step; every epoch the
        target's log-prob is gathered from the snapshot into the policy step's inputs."""
        if epoch == 0 and self.target_policy is not None:
            self._log_prob_target_snapshot[idx] = run(self._target_log_prob_step, inputs)[
                "log_prob_target"
            ].view_as(self._log_prob_target_snapshot[idx])
        if self._use_target:
            inputs["log_prob_target"] = self._log_prob_target_snapshot[idx]

    def _extra_policy_steps(self, run, idx, epoch: int, out: Dict[str, Metric]) -> None:
        """The exploration module's predictor step on this minibatch's rows, gated by
        ``predictor_update`` (epoch 0, or every epoch). A micro-batch's rows carry its part of
        what the module defined over the whole minibatch (:meth:`_whole_minibatch_inputs`)."""
        if self._predictor_trains(epoch):
            inputs = self.exploration.train_rows(self._predictor_rows(idx))
            part, parts = self.step_runner.part
            if parts > 1:
                for name, whole in self._exploration_minibatch.items():
                    inputs[name] = part_rows(whole, part, parts)
            out.update(run(self._exploration_step, inputs))

    def _end_epoch(self, epoch: int, kls: list[Tensor]) -> None:
        super()._end_epoch(epoch, kls)
        if epoch == 0 and self._use_target:
            # One host read per update: every slot filled by the pre-pass or the epoch-0 fill.
            assert torch.isfinite(self._log_prob_target_snapshot).all(), (
                "log_prob_target snapshot has non-finite entries — the pre-pass "
                "(hard-snap) or epoch-0 fill (lagged) missed a sample."
            )

    def update(self) -> Dict[str, float]:
        """One update: acquire the oldest complete rounds under the buffer's lease and train on
        them; the ``with`` block releases them through the retention rule on exit.
        """
        with self.buffer.acquire() as batch:
            return self.train_on(batch)

    def prepare_training_batch(self, batch: Batch, rewards: Tensor) -> Batch:
        """Adapt a batch and its learner targets after GAE, before normalization and updates."""
        return batch

    def exploration_validity(self, data: dict[str, Tensor]) -> Tensor | None:
        """Only completed, non-reset decision endpoints represent the executed chunk."""
        if self.action_chunk_size == 1:
            return None
        next_done = torch.cat((data["done"][1:], data["terminal_done"].unsqueeze(0)))
        return data["action_valid_mask"][..., -1] & ~next_done

    def train_on(self, batch: Batch) -> Dict[str, float]:
        """Train on one acquired whole-horizon batch and return the update's metrics.

        Order: EMA the target actor, merge reward statistics, re-wrap DDP on a phase
        transition, compose the extrinsic reward and the exploration bonus into GAE, build
        the flat/window views once (shared with the critic), run the critic's epochs, then —
        unless the critic warm-up (``policy_update_after``) still runs — the policy's
        (``Algorithm._policy_epochs`` with this class's target and exploration hooks). Fresh-row
        masks keep replayed rows out of every statistic.
        """
        from dex_rl.utils.returns import compute_gae

        # EMA the target actor toward the policy before the epoch loop, so it
        # stays frozen through the minibatch updates (no-op for vanilla PPO).
        self._update_target()

        data = batch.data
        # Merge reward stats before GAE so normalized rewards are rank-consistent.
        self.reward_normalizer.merge_across_ranks(self.dist)

        # Re-wrap any DDP-managed module whose phase schedule advanced
        # this iteration (DAgger vision distill, future BC→PPO phases).
        # Cheap on the common path; only does real work on transitions.
        self._maybe_rewrap_distributed(self._update_count)

        # GAE — bootstrap value + terminal-done semantics come from the
        # rollout-side collector (single source of truth). The GAE signature:
        # ``terminal_value`` (per-env value at obs[T]) + ``terminal_done``
        # (per-env done at obs[T-1] → T transition), letting the recurrence
        # handle the boundary correctly even when the terminal state itself
        # was a done.
        expl_metrics: Optional[Dict[str, float]] = None
        with torch.no_grad():
            rewards = self.rollout_rewards(data)
            if self.exploration is not None:
                valid = self.exploration_validity(data)
                if valid is None:
                    bonus, expl_metrics = self.exploration.score_rollout(data, fresh=self._fresh_rows(data))
                else:
                    bonus, expl_metrics = self.exploration.score_rollout(
                        data, fresh=self._fresh_rows(data), valid=valid)
                rewards = rewards + self.exploration.weight * bonus
            decision_gamma, decision_lam, timeout_discount = chunk_gae_discounts(
                self.gamma, self.lam, self.action_chunk_size, data.get("action_valid_mask")
            )
            self._advantages, self._returns = compute_gae(
                values=data["value"],
                rewards=rewards,
                dones=data["done"],
                # Rollout-computed (live LSTM state); never recompute here.
                terminal_value=data["terminal_value"],
                terminal_done=data["terminal_done"],
                gamma=decision_gamma,
                lam=decision_lam,
                truncated=data.get("truncated"),
                truncation_discount=timeout_discount,
                gae_impl=self.gae_impl,
            )

        batch = self.prepare_training_batch(batch, rewards)
        data = batch.data
        self._prepare_training_data(data)

        # Flatten/window ONCE — shared by PPO and critic. Buffer owns
        # pre-allocated caches and copy_()s rollout data into them in place,
        # so this is a write to existing memory (no per-update allocation).
        # Matches rl_games' "allocate once, reuse forever" pattern.
        extra = self.learner_record().to_dict()
        if self.decision_seq_length > 1:
            self._flat_view, self._rnn_initials = batch.windows(
                self.decision_seq_length, extra=extra)
        else:
            self._flat_view, self._rnn_initials = batch.flat(
                extra=extra)
        self._planner_metadata = None
        del data, extra  # caches still owned by the buffer

        # Per-key counts: the critic's and the policy's metrics land on their own minibatches.
        totals = MetricAccumulator()
        if self.critic is not None:
            self._critic_epochs(totals)

        # Critic warm-up phase: for the first ``policy_update_after`` updates
        # only the critic (above) trains on the fresh rollouts; the
        # policy, its optimizer, and its obs-normalizer stats stay untouched so
        # a warm-started behaviour (--init_policy_ckpt) survives until the critic can
        # supply usable advantages. The shared tail below still steps per-update
        # LR schedules (the policy's schedule stays aligned with the update
        # count) and the value / critic-input normalizers, which DO update
        # above, still get the cross-rank merge the skipped epoch-0 loop would
        # have done.
        train_policy = self._update_count >= self.policy_update_after
        # scheduler-input log (additive): the all-rank KL the adaptive scheduler saw + its moves
        self._sched_inputs = []
        self._sched_moves = (0, 0)
        if train_policy:
            self._policy_epochs(totals)
        else:
            self._merge_normalizers_across_ranks()

        self._update_count += 1
        if self._lr_per_update:
            self.lr_scheduler.step()

        # Release flattened copies so GC can reclaim memory.
        # Equivalent to rl_games' dataset.update_values_dict(None).
        self._flat_view = None
        self._planner_metadata = None
        self._rnn_initials = None
        self._advantages = None
        self._returns = None
        self._norm_values = None
        self._norm_returns = None
        self._log_prob_target_snapshot = None

        pooled_metrics = ()
        if "aux_loss" in self.losses:
            auxiliary = self.losses["aux_loss"]
            pooled_metrics = (auxiliary.name, *auxiliary.produces)
        result = totals.mean(
            dist_ctx=self.dist,
            distributed_keys=pooled_metrics,
        )
        result["Train/policy_frozen"] = 0.0 if train_policy else 1.0
        result["lr"] = current_lr(self.optimizer, self.lr_scheduler)
        if self._lr_adaptive and self._sched_inputs:
            # what the scheduler actually decided on (all-rank mean KL per step) and what it did
            result["lr_sched_kl_input_mean"] = sum(self._sched_inputs) / len(self._sched_inputs)
            result["lr_sched_kl_input_max"] = max(self._sched_inputs)
            result["lr_sched_cuts"] = float(self._sched_moves[0])
            result["lr_sched_raises"] = float(self._sched_moves[1])
        if expl_metrics is not None:
            result.update(expl_metrics)
        result["normalizer_skipped_batches"] = self.normalizer_skipped_batches()

        if self.nan_guard:
            nonfinite = {k: v for k, v in result.items()
                         if isinstance(v, float) and not math.isfinite(v)}
            if nonfinite:
                raise RuntimeError(
                    f"nan_guard: non-finite training metric(s) {nonfinite} — the "
                    f"update corrupted the policy. Disable nan_guard to let "
                    f"backward_step's grad-skip ride through transient spikes.")
        return result

    def _adaptive_lr_step(self, kl_in: float) -> None:
        """``lr_scheduler.step(kl_in)`` plus the additive log: appends the scheduler's input
        to ``self._sched_inputs`` and accumulates cut / raise counts in ``self._sched_moves``
        (both reset per update in ``train_on``). A cut clamped at lr_min or a raise clamped at
        lr_max counts as no move."""
        before = self.lr_scheduler.get_last_lr()
        self.lr_scheduler.step(kl_in)
        after = self.lr_scheduler.get_last_lr()
        self._sched_inputs.append(float(kl_in))
        cuts, raises = self._sched_moves
        self._sched_moves = (cuts + int(after < before), raises + int(after > before))

    def checkpoint_keys_without_reader(self) -> frozenset[str]:
        # ``lr`` is read only by a checkpoint without ``lr_scheduler`` state; with one, the
        # scheduler's own state carries the rate and ``lr`` stays unread
        return super().checkpoint_keys_without_reader() | {"lr"}

    def checkpoint_state(self) -> dict:
        """Return full training state for checkpointing.

        ``unwrap_ddp`` is applied so the saved state_dict's keys
        match between DDP-wrapped and non-distributed training: with
        DDP, ``self.policy.state_dict()`` would prefix every key with
        ``module.``; non-distributed it wouldn't. Always saving the
        underlying module's state keeps the on-disk format stable.
        """
        state = {
            'policy': unwrap_ddp(self.policy).state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'lr': current_lr(self.optimizer, self.lr_scheduler),
            'update_count': self._update_count,
            'applied_resume_perturb': self._applied_resume_perturb,
        }
        if self.lr_scheduler is not None:
            state['lr_scheduler'] = self.lr_scheduler.state_dict()
        if self._scaler.is_enabled():
            state['grad_scaler'] = self._scaler.state_dict()
        state['reward_normalizer'] = self.reward_normalizer.state_dict()
        if self.critic is not None:
            state.update(self.critic.checkpoint_state())
        # Save the EMA target so a resumed run keeps its lag (a fresh deepcopy
        # would reset it to the current policy).
        if self.target_policy is not None:
            state['target_policy'] = self.target_policy.state_dict()
        # Exploration module: the frozen target + normalizer stats define the
        # intrinsic reward function, so a resume must restore them.
        state.update(self._exploration_state())
        return state

    def restore_training_state(self, state: dict) -> None:
        """Restore training state from checkpoint.

        Load goes through the unwrapped module so we accept the
        unprefixed format that :meth:`checkpoint_state` produces,
        regardless of whether the current training run is DDP-wrapped
        or not. Refused once a step has been recorded: the recorded graphs keep reading
        the optimizer tensors they captured (restore precedes the recording, as dex-scale's
        learner does).
        """
        if self.step_runner.captured:
            raise RuntimeError(
                "PPO.restore_checkpoint after a recorded update: the recorded graphs keep "
                "reading the optimizer tensors they captured. Restore before the first update, "
                "or run with algo_cfg.cuda_graph: false."
            )
        if 'policy' in state:
            unwrap_ddp(self.policy).load_state_dict(state['policy'])
        if 'optimizer' in state:
            restore_optimizer_state(self.optimizer, state['optimizer'])
        if 'update_count' in state:
            self._update_count = state['update_count']
        if self.lr_scheduler is not None and 'lr_scheduler' in state:
            self.lr_scheduler.load_state_dict(state['lr_scheduler'])
        elif 'lr' in state:
            # Pre-refactor checkpoint: push saved LR onto the optimizer and seed
            # the scheduler's ramp position from the restored update count. In place
            # for a capturable optimizer: a float here would undo the tensorize_lr above.
            if isinstance(self.lr_scheduler, _BaseLRScheduler):
                self.lr_scheduler.set_current_lr(state['lr'])    # the scheduler's own seam
                if isinstance(self.lr_scheduler, LinearLRScheduler):
                    self.lr_scheduler._step_count = state.get('update_count', 0)
            else:
                set_lr(self.optimizer, state['lr'])
        if 'grad_scaler' in state:
            restore_grad_scaler_state(
                self._scaler, state['grad_scaler'], checkpoint_key='grad_scaler')
        if self.critic is not None:
            self.critic.restore_checkpoint(state)
        if 'reward_normalizer' in state:
            self.reward_normalizer.load_state_dict(state['reward_normalizer'])
        if 'target_policy' in state and self.target_policy is not None:
            self.target_policy.load_state_dict(state['target_policy'])
        self._restore_exploration_state(state)
        self._applied_resume_perturb = state.get("applied_resume_perturb")

    def apply_startup_modifications(self) -> None:
        if not self.resume_perturb:
            return
        from dex_rl.utils.checkpoint import canonical_policy_perturb, perturb_policy

        # Compared in canonical form: a respelled spec (defaults filled, modules reordered)
        # on a retry is the same intervention, not a second one.
        spec = canonical_policy_perturb(self.resume_perturb)
        applied = self._applied_resume_perturb
        if applied is not None and canonical_policy_perturb(applied) == spec:
            if self.dist.is_rank0:
                print(f"[perturb] init_policy_perturb {spec} already applied by this checkpoint; skipping.", flush=True)
            self.resume_perturb = None
            return
        # init_policy_perturb on a resume: perturb the restored policy (its Adam moments,
        # critic and schedules stay restored), then re-anchor the target actor to it.
        perturb_policy(unwrap_ddp(self.policy), spec, verbose=self.dist.is_rank0)
        if self.target_policy is not None:
            self.target_policy.load_state_dict(unwrap_ddp(self.policy).state_dict())
        self._applied_resume_perturb = spec
        self.resume_perturb = None  # persisted across subsequent resumes

    def reapply_configured_optimizer_lrs(
        self, roles: set[str] | None = None
    ) -> dict[str, float]:
        """Reapply selected configured LRs after a PBT donor restore.

        Optimizer and scheduler state dictionaries include their current
        learning rates. Loading a donor checkpoint therefore overwrites the
        recipient worker's LR mutations unless they are explicitly restored.
        Only roles whose LR was mutated need this; other roles retain the
        donor's current LR and schedule position. All requested roles,
        scheduler types and LR values are validated before changing any state.

        Args:
            roles: Any subset of ``policy``, ``critic``, and ``exploration``.
                ``None`` reapplies every optimizer owned by this PPO instance.

        Returns:
            A mapping of requested optimizer role to the LR that was applied.
        """
        available = {'policy'}
        if self.critic is not None:
            available.add('critic')
        if self.exploration is not None and self.exploration.optimizer is not None:
            available.add('exploration')
        if roles is None:
            roles = available
        unsupported = roles - {'policy', 'critic', 'exploration'}
        if unsupported:
            raise ValueError(f"unsupported optimizer LR roles: {sorted(unsupported)}")

        configured_lrs: dict[str, float] = {}
        if 'policy' in roles:
            configured_lrs['policy'] = validate_configured_optimizer_lr(
                self.lr_scheduler, self._opt_cfg['lr'])
        if 'critic' in roles:
            if self.critic is None:
                raise ValueError('cannot reapply critic LR without a critic')
            critic_lr = self.critic.validate_configured_optimizer_lr()
            if critic_lr is None:
                raise ValueError('critic has no trainable optimizer LR')
            configured_lrs['critic'] = critic_lr
        if 'exploration' in roles:
            if self.exploration is None:
                raise ValueError('cannot reapply exploration LR without an exploration module')
            exploration_lr = self.exploration.validate_configured_optimizer_lr()
            if exploration_lr is None:
                raise ValueError('exploration module has no trainable optimizer LR')
            configured_lrs['exploration'] = exploration_lr

        if 'policy' in roles:
            self.lr = reapply_configured_optimizer_lr(
                self.optimizer, self.lr_scheduler, configured_lrs['policy'])
        if 'critic' in roles:
            self.critic.reapply_configured_optimizer_lr()
        if 'exploration' in roles:
            self.exploration.reapply_configured_optimizer_lr()
        return configured_lrs

    def close(self) -> None:
        """Release all resources held by the algorithm (``Algorithm.close`` first: the runner's
        recordings and bound steps, once PPO declares any)."""
        super().close()
        if self.buffer is not None:
            self.buffer.close()
        self.policy = None
        self.optimizer = None
        self.critic = None
        self.exploration = None
        self.target_policy = None
        self.rollout_policy = None
