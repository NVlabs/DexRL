import math
from dataclasses import dataclass, field, fields
from typing import Literal, Optional, Tuple

from dex_rl.utils.weight_init import DEFAULT_WEIGHT_INIT

#: PPOConfig fields that are required-when-a-target-surrogate-is-selected and
#: must be provided explicitly (validated in ``PPO._parse_target_surrogate_cfg``).
#: They must NOT be default-filled during config resolution — the raw config's
#: key presence has to survive so "absent" (raise) is distinct from "explicit
#: null" (a valid value, e.g. disabling the decoupled hard mask).
TARGET_SURROGATE_KNOBS = frozenset({
    "target_tau", "target_update_freq", "surrogate_clip", "dual_clip_c",
    "target_ratio_clip", "behave_weight_threshold", "clip_eps_high", "imp_samp_max",
})

#: Update-block keys that used to name a live knob, mapped to their current name.
#: A config still using one would be dropped by the known-field filter and revert
#: that knob to its default — a wrong schedule that trains to completion without
#: a single error. Raise instead.
RENAMED_UPDATE_BLOCK_KEYS = {
    "batch_size":  "minibatch_size",
    "mini_epochs": "num_epochs",
}

#: The critic block's keys beyond :class:`CriticConfig`'s fields: the input specs and the graph,
#: read by the critic and its builder, and the nested ``rnn`` block ``zero_rnn_on_done`` may sit
#: under. Any other key is refused by :meth:`CriticConfig.from_dict`.
CRITIC_BLOCK_KEYS = frozenset({"obs_specs", "graph", "rnn"})


def reject_renamed_keys(cfg: dict, block: str, renamed: dict = RENAMED_UPDATE_BLOCK_KEYS) -> None:
    """Validate update keys and consume the legacy fixed observation-stat cadence.

    Args:
        cfg: Raw config block, as read from YAML.
        block: Config path of the block, for the error message.
        renamed: old key -> current key path, relative to ``block``.

    Raises:
        ValueError: If any key in ``renamed`` is present.
    """
    # Old snapshots recorded this single supported cadence as a configurable key.
    if "obs_stats_update" in cfg:
        if cfg["obs_stats_update"] != "first_epoch":
            raise ValueError(f"{block}.obs_stats_update was removed; only first_epoch is supported")
        cfg.pop("obs_stats_update")
    stale = [k for k in renamed if k in cfg]
    if stale:
        renames = ", ".join(f"{block}.{k} -> {block}.{renamed[k]}" for k in stale)
        raise ValueError(f"Renamed config key(s): {renames}. Update the config.")


@dataclass
class UpdateBlockConfig:
    """How one trainable network is updated: its own optimizer, LR schedule, and
    minibatch/epoch schedule.

    The single definition of an "update block" config shape, inherited by the
    policy (:class:`PPOConfig`) and the critic
    (:class:`CriticConfig`) so these fields aren't declared twice —
    the foundation for per-network update blocks. ``optimizer`` has no default
    (``None``): every trainable block must declare one (validated at
    construction), never a fabricated LR.
    """

    optimizer:      Optional[dict] = None
    lr_scheduler:   Optional[dict] = None
    num_epochs:     int = 4    # passes over the buffer per update
    minibatch_size: int | None = 512  # null: bound decision rows / num_epochs
    #: Samples per forward and backward within a gradient step, in ``minibatch_size``'s unit;
    #: None takes the minibatch in one. A minibatch is cut into equal micro-batches whose
    #: gradients are accumulated before the one optimizer step: the same step, holding the
    #: activations of ``micro_batch_size`` rows at a time (dex_rl.utils.microbatch).
    micro_batch_size: Optional[int] = None


@dataclass
class CriticConfig(UpdateBlockConfig):
    """Configuration for the critic network — an update block
    (optimizer / schedule) plus critic-specific normalization knobs."""

    clip_value:       bool  = False
    clip_eps: float | None = None
    """Optional value-clipping radius; None inherits the policy's radius."""
    fail_on_nonfinite_grad: bool = False
    """Abort on unscaled nonfinite gradients; enabled GradScaler overflow still skips."""
    normalize_input:  bool  = False
    zero_rnn_on_done: bool  = True
    shuffle_data:     bool  = False
    num_updates:      int   = 0
    amp: Optional[bool] = None
    planner: dict | str | None = None
    #: See dex_rl.utils.weight_init.
    weight_init:      str   = DEFAULT_WEIGHT_INIT
    # Recorded keys: per-task critics (a raw task-code tail, task-weighted errors, the
    # successor-feature terms and monitor) are not in this release. Run configs record these
    # at the values below, which load; any other value is refused by name in __post_init__.
    normalize_skip_last: int = 0
    task_weighted:    bool  = False
    losses: dict | None = None
    successor_monitor: dict | None = None
    def __post_init__(self) -> None:
        if self.clip_eps is not None and (
            isinstance(self.clip_eps, bool)
            or not isinstance(self.clip_eps, (int, float))
            or not math.isfinite(self.clip_eps)
            or self.clip_eps < 0
        ):
            raise ValueError("critic.clip_eps must be finite and nonnegative, or null to inherit")
        if type(self.fail_on_nonfinite_grad) is not bool:
            raise ValueError("critic.fail_on_nonfinite_grad must be boolean")
        defaults = {f.name: f.default for f in fields(self)}
        for key in ("normalize_skip_last", "task_weighted", "losses", "successor_monitor"):
            value, off = getattr(self, key), defaults[key]
            # The type test keeps False == 0 from admitting task_weighted: 0 or normalize_skip_last: false.
            if type(value) is not type(off) or value != off:
                raise ValueError(
                    f"critic.{key}={value!r}: per-task critics are not in this release; "
                    f"the key admits only {off!r}")

    @classmethod
    def from_dict(cls, d: dict) -> "CriticConfig":
        """Build from a raw config dict — dataclass defaults fill anything absent
        (no re-declared defaults); a key the block does not take is refused naming the
        admitted ones, since dropped it would leave the knob it meant to set at its default.
        ``zero_rnn_on_done`` may sit under a nested ``rnn`` block."""
        reject_renamed_keys(d, "critic")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known - CRITIC_BLOCK_KEYS)
        if unknown:
            raise ValueError(
                f"critic has unknown key(s) {unknown}; it takes {sorted(known | CRITIC_BLOCK_KEYS)}")
        kwargs = {k: v for k, v in d.items() if k in known}
        rnn = d.get("rnn") or {}
        if "zero_rnn_on_done" not in kwargs and "zero_rnn_on_done" in rnn:
            kwargs["zero_rnn_on_done"] = rnn["zero_rnn_on_done"]
        return cls(**kwargs)


@dataclass
class PPOConfig(UpdateBlockConfig):
    """Full configuration for the PPO algorithm.

    The policy's own update block (optimizer / LR schedule / num_epochs /
    minibatch_size) is inherited from :class:`UpdateBlockConfig`. Key names match
    the dict keys ``PPO.__init__`` reads, so ``dataclasses.asdict(cfg)`` can be
    passed directly to ``PPO``. Optimizer and LR schedule are nested blocks::

        optimizer: {type: torch.optim.Adam, lr: <float>, ...}
        lr_scheduler: {type: dex_rl.utils.lr_scheduler.AdaptiveLRScheduler, kl_threshold: <float>, ...}

    An absent or null scheduler selects a constant LR. ``kl_threshold`` belongs
    to the adaptive scheduler block, not to PPO's top-level config.
    """

    # ── required: set these before constructing PPO ─────────────────────
    obs_shape:        Tuple     = ()
    action_shape:     Tuple     = ()
    num_envs:         int       = 1
    device:           str       = "cpu"
    critic_obs_shape: Optional[Tuple] = None

    # ── returns & discount ───────────────────────────────────────────────
    gamma: float = 0.99
    lam:   float = 0.95
    # GAE implementation: "torch" (eager PyTorch loop) or a fused CUDA kernel
    # ("triton", "triton_scalar", "warp", "scan"). Kernels are CUDA-only.
    gae_impl: str = "torch"

    # optimizer / lr_scheduler inherited from UpdateBlockConfig (the policy's
    # own update block).
    num_updates:  int = 0   # horizon for linear/cosine schedules + logging

    # ── PPO clipping ─────────────────────────────────────────────────────
    clip_eps:      float = 0.2
    max_grad_norm: float = 0.5

    # ── loss coefficients ────────────────────────────────────────────────
    value_coef:       float = 0.5
    entropy_coef:     float = 0.01
    bounds_loss_coef: float = 0.0
    bounds_soft:      float = 1.1

    mirror_loss: dict[str, str | float] | None = None
    """Optional mean-action reflection loss: ``{type: <PolicyReflection class>,
    weight: <positive float>}``. Both fields are required when enabled. Supports
    feed-forward policies with unsquashed Gaussian actions and an internal value
    head. ``None`` leaves the original forward pass and losses unchanged."""


    # ── update loop ──────────────────────────────────────────────────────
    # num_epochs / minibatch_size inherited from UpdateBlockConfig.
    seq_length:   int = 1    # >1 → BPTT for recurrent policies
    shuffle_data: bool = False  # shuffle minibatch order each epoch
    #: Encoder warm-up: policy block name -> update at which it joins training
    #: ({} = every parameter trains from update 0). Same schema as DAgger's.
    warmup: dict = field(default_factory=dict)

    # ── vision actor (stereo / multiview image keys) ────────────────────
    #: policy obs keys that are camera images: the rollout policy augments them
    #: before the policy acts. [] = a state-only policy.
    vision_obs_keys: list = field(default_factory=list)

    policy_update_after: int = 0
    """Train only the critic for this many initial updates; the
    policy (weights, optimizer state, obs-normalizer stats) stays untouched.
    Guards a warm-started policy (``--init_policy_ckpt``) while the fresh critic
    learns to supply usable advantages. 0 (default) disables the phase; it
    must stay below ``num_updates``. Requires a critic and is mutually exclusive with
    ``exploration`` (its predictor trains only inside the policy epoch
    loop the warm-up skips, so the critic would fit a stale-novelty
    bonus)."""

    # ── normalisation (nested block: obs / reward / value / advantage) ───
    normalization:  dict = field(default_factory=dict)
    clip_value:     bool = False

    # ── recorded key: per-task training is not in this release ──────────
    task: Optional[dict] = None
    """Admits only ``None``; recorded run configs carry it at that value. A block is refused
    by name (``Algorithm._refuse_task_block``)."""

    # ── intrinsic-reward exploration (nested, type-dispatched) ───────────
    exploration: Optional[dict] = None
    """Optional intrinsic-reward module block (see
    :mod:`dex_rl.algos.exploration`). ``type`` is a dotted path to an
    :class:`~dex_rl.algos.exploration.base.IntrinsicRewardModule` subclass
    (e.g. ``dex_rl.algos.exploration.rnd.RND``); the remaining fields are the
    module's own, all required. ``None`` (default) — no intrinsic reward."""

    # ── hardware ─────────────────────────────────────────────────────────
    amp:            bool = False
    amp_dtype:      Literal["fp16", "float16", "bf16", "bfloat16"] = "fp16"
    """Which mixed precision ``amp`` selects. Ignored when ``amp`` is false.

    ``fp16``/``float16`` — the default, and what ``amp: true`` meant before this
    field existed — needs a ``GradScaler`` to keep small gradients from flushing
    to zero. ``bf16``/``bfloat16`` carries fp32's exponent range instead, so no
    scaler is built. That is a numerical choice on its own: without a scaler
    ``backward_step`` falls to its unscaled branch, whose non-finite guard reads
    ``total_norm`` on the host in place of the scaler's own read. Pair it with
    ``optimizer.fused: true`` to drop that read too — see
    :mod:`dex_rl.utils.amp`. ``fused`` also decides what a skipped step leaves
    behind: a fused optimizer's kernels read the verdict and skip the whole
    update, while an unfused one on an unclipped step takes a zero-gradient
    update -- Adam's moments decay and its step counter advances, the parameters
    stay -- so the optimizer state after a skip differs by ``fused`` on the same
    YAML (``dex_rl.core.optimizer_step``)."""
    shard_strategy: Literal["ddp", "fsdp", "fsdp_hsdp"] = "ddp"
    """Parameter-sharding strategy. 'ddp' replicates params per rank
    (default, current behavior). 'fsdp' / 'fsdp_hsdp' use FullyShardedDataParallel
    (placeholder — raises NotImplementedError until VLA-scale work lands)."""

    # ── execution: eager, compiled, recorded (dex_rl.core.step_runner) ──
    compile_mode: Optional[str] = None
    """``torch.compile`` mode for the forwards of the update's optimizer steps -- the
    policy's (loss context and losses), the asymmetric critic's, the exploration module's
    predictor's. ``null`` (the default) leaves them eager. Runs under DDP; the cudagraph-tree
    modes (``reduce-overhead``, ``max-autotune``) are refused there and alongside
    ``cuda_graph`` (``dex_rl.core.step_runner.StepRunner``). A compiled run is not
    seed-comparable to an eager one: Dynamo functionalizes the RNG."""
    cuda_graph: bool = False
    """Record every step of the update once and replay it per minibatch -- the policy step,
    the asymmetric critic's step, the epoch-0 observation-statistics advances, the target
    actor's log-probability (target surrogates), the exploration module's predictor step --
    with the schedule (epochs, the ``predictor_update`` gate, the KL-adaptive LR) on the host
    between the replays. Composes with ``compile_mode: default`` and runs under DDP.

    Requires ``capturable: true`` and ``fused: true`` on every optimizer the update steps
    (``optimizer``, ``critic.optimizer``, ``exploration.optimizer``), refused at construction
    naming the optimizer, and a replay rule that frees rows after one read (a retaining rule's
    fresh-row mask is a data-dependent gather), refused at bind. A recording replays one input
    shape: a batch that does not cut into whole minibatches (the policy's or the critic's) is
    refused at bind naming the sizes that divide it -- the shorter last minibatch would record
    every step a second time and raise the recording's memory peak. A checkpoint restore after
    the first recorded update is refused.
    The ``legacy`` KL-adaptive schedule decides per minibatch and so still reads the KL on the
    host once per minibatch; ``standard`` reads it once per epoch."""

    # ── action regularisation ────────────────────────────────────────────
    bound_loss_type: str = "bound"    # "bound" | "regularisation"; any other spelling is refused

    # ── target-anchored policy surrogate (IMPACT / RLinf decoupled) ──────
    # "ppo" (default) keeps the behaviour-anchored :class:`PPOClipLoss`. A
    # target surrogate builds an EMA copy of the policy (the proximal/target
    # π_t), forwards it per update to produce ``log_prob_target``, and clips
    # against it. All knobs below are ``None`` so a target surrogate selected
    # without them raises at construction (no hidden defaults); they are
    # ignored when ``policy_surrogate == "ppo"``.
    policy_surrogate: str = "ppo"   # "ppo" | "ppo_with_target" | "decoupled"
    target_tau:              Optional[float] = None   # new-policy EMA weight; 1.0 copies the current policy
    target_update_freq:      Optional[int]   = None   # updates between target refreshes
    surrogate_clip:          Optional[str]   = None   # "standard" | "dual_clip"
    dual_clip_c:             Optional[float] = None   # required iff surrogate_clip="dual_clip"
    target_ratio_clip:       Optional[float] = None   # ppo_with_target only: clamp(μ/π_t)
    behave_weight_threshold: Optional[float] = None   # decoupled: hard mask (null disables)
    clip_eps_high:           Optional[float] = None   # decoupled: asym clip hi (defaults to clip_eps)
    imp_samp_max:            Optional[float] = None    # decoupled: PPO-EWMA soft cap (null disables)

    # ── NaN guard ─────────────────────────────────────────────────────────
    nan_guard: bool = False
    """When True, ``update()`` raises if any returned training metric is
    non-finite — a hard fail-fast for the terminal case (NaN weights, a NaN loss).
    OFF by default. A non-finite *gradient* never reaches this guard: every
    optimizer step refuses it and reports ``<name>_grad_skipped`` 1.0 with a zero
    ``<name>_grad_norm`` (``DistributedContext.nonfinite_grad_skips`` counts them),
    and training continues -- so a transient spike rides through rather than
    killing the run. (Before the optimizer-step protocol the host-read path put
    the raw non-finite norm in the metrics, which this guard read as corruption.)
    Enable it when a run should stop the moment training corrupts."""

    # ── async staleness simulation (standalone prototyping) ──────────────
    rollout_staleness: int = 0
    """Standalone only: act with a policy lagged this many updates behind the
    learner, so the stored behavior log-prob (mu) is genuinely off-policy — the
    single-process way to exercise async / off-policy corrections (the decoupled
    surrogate) without dex_scale's data plane. 0 (default) = on-policy, today's
    exact behavior. Ignored under dex_scale, where the real data plane produces
    staleness."""


@dataclass
class DAggerConfig(PPOConfig):
    """Config for DAgger distillation.

    DAgger is "PPO + behavioral cloning" — it registers the PPO surrogate losses
    when ``actor_coef > 0`` — so it shares PPOConfig's surface (single source of
    truth for the shared defaults) and only overrides the few that differ, plus
    the BC-specific knobs.
    """

    # PPO defaults that differ for distillation.
    num_epochs:     int   = 1
    minibatch_size: int | None = 64
    max_grad_norm:  float = 1.0

    # BC-specific.
    bc_loss_type: str   = "smooth_l1"
    bc_weight:    float = 1.0
    actor_coef:   float = 0.0
    #: block name -> update-iter it unfreezes at ({} = all train from iter 0).
    warmup:       dict  = field(default_factory=dict)
    #: env teacher role -> the obs spec name the teacher's graph binds it to, for the roles of
    #: ``obs_groups.teacher`` whose env name differs from the teacher's spec name (a program-path
    #: env exposes the packed teacher input as ``teacher``; a unified teacher was trained on
    #: ``policy``). A role not listed keeps its own name. Validated against the teacher
    #: checkpoint's saved obs_specs when the teacher is built.
    teacher_roles: dict = field(default_factory=dict)
    #: whether teacher-to-student surgery (normalizer stats, sigma) seeds the student at setup.
    perform_surgery: bool = True
    #: whether the surgery copies the teacher's action-head sigma (``log_std``) into the student;
    #: obs stats copy either way.
    copy_sigma: bool = True
