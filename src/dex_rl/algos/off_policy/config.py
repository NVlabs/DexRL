"""Configuration dataclasses for the off-policy algorithm family."""
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple

from dex_rl.utils.weight_init import DEFAULT_WEIGHT_INIT, validate_weight_init


def _default_optimizer() -> dict:
    """Adam at 3e-4: the dataclass default for every off-policy optimizer block, also what
    ``from_dict`` substitutes when the block is absent.
    """
    return {"type": "torch.optim.Adam", "lr": 3e-4}


@dataclass
class SharedTrunkConfig:
    """Share one encoder between the actor and the Q critics.

    PPO's shared trunk is nothing but graph wiring — one encoder writes ``emb``
    and both the action head and the value head read it. A Q critic cannot be
    wired that way from a config alone, because it lives in its own
    :class:`~dex_rl.models.critics.q_critic.QCritic` graph with its own Polyak targets, so
    the embedding is passed across explicitly instead.

    TODO: this explicit hand-off is transitional — it exists only
    because ``BlockGraph`` cannot express the critic ensemble (see
    :class:`~dex_rl.models.critics.q_critic.QCritic`). Once it can, trunk sharing goes
    back to being ordinary graph wiring and this block disappears; do not copy
    the pattern (tracked in ``docs/TODO.md``).

    Declaring this block puts the named policy block's output on the critic bus
    in place of the critic's own observations, so the critic graph starts at the
    action fusion::

        q_critic:
          shared_trunk: {block: encoder, output: emb, detach: true}
          obs_specs: {}                       # the trunk owns the obs read
          graph:
            fuse:   concat(emb, action) -> q_fused
            post:   MLP                 -> q_head_in
            q_head: linear              -> value

    Attributes:
        block:  Name of the block in ``policy.graph`` to share.
        output: Bus key that block writes and the critic graph reads.
        detach: When true the actor loss does not reach the trunk at all — the
            action head reads a detached embedding and so does the critic path,
            leaving the critic loss as the trunk's only gradient. This is the
            SAC-AE / DrQ-v2 arrangement, and it is the default because Ni et al.
            (2110.05038) report the critic gradient overwhelming the actor's on a
            jointly-trained shared encoder. False trains it from both, which is
            what PPO does.
        optimizer: The trunk always gets its own optimizer. It cannot live in the
            actor's or the critic's, because each of those zeroes its gradients
            at the start of its own backward and would discard whichever
            contribution came first.
    """

    block:     str  = ""
    output:    str  = ""
    detach:    bool = True
    optimizer: dict = field(default_factory=_default_optimizer)

    @classmethod
    def from_dict(cls, d: dict) -> "SharedTrunkConfig":
        """Build from the ``q_critic.shared_trunk`` mapping. ``block``, ``output`` and ``detach``
        are required because none has a safe guess; only ``optimizer`` falls back to the
        default.
        """
        for key in ("block", "output"):
            if not d.get(key):
                raise ValueError(
                    f"q_critic.shared_trunk.{key} is required — name the policy "
                    f"block to share and the bus key it writes, e.g. "
                    f"{{block: encoder, output: emb}}.")
        if "detach" not in d:
            raise ValueError(
                "q_critic.shared_trunk.detach is required. true keeps the actor "
                "loss out of the trunk (SAC-AE / DrQ-v2); false trains it from "
                "both losses (PPO-style). There is no safe default to guess.")
        return cls(
            block     = str(d["block"]),
            output    = str(d["output"]),
            detach    = bool(d["detach"]),
            optimizer = dict(d["optimizer"]) if d.get("optimizer") else _default_optimizer(),
        )


@dataclass
class QCriticConfig:
    """Configuration for the state-action critic ensemble.

    Mirrors :class:`~dex_rl.algos.ppo.config.CriticConfig`: the graph
    and ``obs_specs`` live alongside these fields in the same ``q_critic:`` block
    and are read directly from the raw dict by :class:`QCritic`.
    """

    #: Ensemble size. 2 is the twin-Q of TD3/SAC; the target reduction over the
    #: ensemble is configured on the algorithm, not here.
    num_critics:     int   = 2
    normalize_input: bool  = False
    num_updates:     int   = 0
    optimizer:       dict  = field(default_factory=_default_optimizer)
    lr_scheduler:    Optional[dict] = None
    #: See dex_rl.utils.weight_init; applied per member before its target is copied.
    weight_init:     str   = DEFAULT_WEIGHT_INIT

    @classmethod
    def from_dict(cls, d: dict) -> "QCriticConfig":
        """Build from the ``q_critic`` block, filling the dataclass defaults for omitted fields and
        validating ``weight_init``; the graph and ``obs_specs`` stay in the raw dict for
        :class:`QCritic`.
        """
        return cls(
            num_critics     = int(d.get("num_critics",     2)),
            normalize_input = bool(d.get("normalize_input", False)),
            num_updates     = int(d.get("num_updates",     0)),
            optimizer       = dict(d["optimizer"]) if d.get("optimizer") else _default_optimizer(),
            lr_scheduler    = dict(d["lr_scheduler"]) if d.get("lr_scheduler") else None,
            weight_init     = validate_weight_init(d.get("weight_init", cls.weight_init),
                                                   where="q_critic.weight_init"),
        )


@dataclass(frozen=True)
class PreTanhPenaltyConfig:
    """Enabled actor penalty; ``soft_bound`` is only used by ``type: bound``."""

    type: str
    coef: float
    soft_bound: float | None


def parse_pre_tanh_penalty_cfg(
    block: Mapping[str, bool | str | float] | None,
) -> PreTanhPenaltyConfig | None:
    """Validate the optional penalty before building optimizers or recording steps.

    An enabled block requires ``type`` and ``coef``. ``bound`` also requires
    ``soft_bound``; ``l2`` refuses it. All numeric parameters must be finite and positive.
    """
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise ValueError("algo_cfg.pre_tanh_penalty must be a mapping or null")
    unknown = set(block) - {"enabled", "type", "coef", "soft_bound"}
    if unknown:
        raise ValueError(f"algo_cfg.pre_tanh_penalty: unknown keys {sorted(unknown)}")
    enabled = block.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError(
            "algo_cfg.pre_tanh_penalty.enabled must be a bool, "
            f"got {enabled!r} ({type(enabled).__name__})")
    if not enabled:
        return None
    kind = block.get("type")
    if kind not in ("bound", "l2"):
        raise ValueError(
            "algo_cfg.pre_tanh_penalty.type must be 'bound' or 'l2', "
            f"got {kind!r} ({type(kind).__name__})")
    if kind == "l2" and "soft_bound" in block:
        raise ValueError("algo_cfg.pre_tanh_penalty.soft_bound is only valid for type 'bound'")
    required = ("coef", "soft_bound") if kind == "bound" else ("coef",)
    for key in required:
        value = block.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"algo_cfg.pre_tanh_penalty.{key} must be finite and positive, "
                f"got {value!r} ({type(value).__name__})")
    return PreTanhPenaltyConfig(
        type=kind,
        coef=float(block["coef"]),
        soft_bound=float(block["soft_bound"]) if kind == "bound" else None,
    )


@dataclass
class OffPolicyConfig:
    """Full configuration for :class:`~dex_rl.algos.off_policy.algo.OffPolicy`.

    Key names match the dict keys ``OffPolicy.__init__`` reads, so
    ``dataclasses.asdict(cfg)`` can be passed straight to it.

    Nested blocks are required and fully explicit once enabled — the same
    contract ``normalization`` follows::

        target:  {tau, update_freq, reduction, policy_source, action_noise}
        entropy: {enabled, tune, init_alpha, target_entropy, optimizer}
    """

    # ── required: set these before constructing OffPolicy ────────────────
    obs_shape:    Tuple = ()
    action_shape: Tuple = ()
    num_envs:     int   = 1
    device:       str   = "cpu"

    # ── which actor objective ────────────────────────────────────────────
    policy_loss: Literal["sac", "td3"] = "sac"

    # ── returns & discount ───────────────────────────────────────────────
    gamma:  float = 0.99
    n_step: int   = 1
    """Length of the replay window folded into each target. Longer windows
    propagate reward faster at the cost of more off-policy bias."""

    # ── optimizer & LR schedule (actor; the critics carry their own) ──────
    optimizer:    dict = field(default_factory=_default_optimizer)
    lr_scheduler: Optional[dict] = None
    num_updates:  int = 0

    # ── update loop ──────────────────────────────────────────────────────
    batch_size:          int = 256
    gradient_steps:      int = 1
    """Gradient steps per collected rollout — the update-to-data ratio."""
    replay: dict = None  # type: ignore[assignment]
    """``algo_cfg.replay`` — the replay rules: ``sampling``, ``retention``,
    ``flow_control``, ``min_complete_slots`` (COMPLETE slots before the first
    gradient step)."""
    policy_delay:        int = 1
    """Critic steps per actor step (TD3's delayed policy update; 1 for SAC)."""
    max_grad_norm:       float = 1.0
    q_loss_type:         Literal["mse", "huber"] = "mse"
    actor_q_reduction:   Literal["min", "mean", "first"] = "min"
    """How the critic ensemble collapses for the actor objective."""
    actor_action:        Literal["mode", "sample"] = "mode"
    """TD3 only: score the actor at its mode (the paper), or at a fresh draw around the head's
    ``loc`` -- the mode under ``tanh_loc``, the raw mean otherwise -- with the critic target's
    smoothing noise (``target.action_noise`` std and clip) taken through the head's own sampler
    (``sampling_mode``); under the clamp sampler this is URL Benchmark's actor update. Requires
    ``target.action_noise`` with ``std > 0`` and ``squash: truncated``."""
    pre_tanh_penalty: dict[str, bool | str | float] | None = None
    """Optional TD3 penalty: ``{enabled, type: bound|l2, coef, soft_bound}``.
    ``None`` (default) or ``enabled: false`` leaves the actor objective unchanged.
    Enabled blocks require finite positive ``coef``; ``bound`` also requires finite
    positive ``soft_bound``, which ``l2`` refuses. Requires a Gaussian head with
    ``squash: truncated`` and ``tanh_loc: true``. Uses the unbounded mean, retaining
    a gradient when tanh saturates; the bound is in raw mean units, not action units.
    Choose ``soft_bound`` below tanh saturation in the actor step's dtype: measured
    zero-gradient onsets are roughly 9.1 (fp32), 4.6 (fp16) and 3.5 (bf16), depending
    on the kernel. A larger bound leaves a band where neither term can move the mean."""
    warmup_actions:      Literal["policy", "uniform"] = "policy"
    """Actions until the first gradient step (``OffPolicy.warming_up``: ``_grad_steps == 0``, a
    predicate every rank agrees on because the step itself sits behind the readiness consensus
    of ``update()``): the untrained actor with its exploration noise, or uniform draws over the
    action bounds. The uniform phase ends for good at that step: the ring is not checkpointed, so
    a resumed run refills it with the trained actor's draws (``_grad_steps`` restores). ``uniform``
    is rejected together with ``init_policy_ckpt`` (a warm-started actor replaced by uniform draws
    for the fill would defeat the warm start), with ``entropy.n_step_correction: stored`` and with
    ``recurrent.critic_state_init: stored`` — the two fields that would store a description of the
    actor's draw rather than the executed action."""


    truncation_bootstrap: Literal["pre_timeout", "terminal_obs"] = "pre_timeout"
    """Where a time-limit truncation bootstraps: the observation the truncated transition started
    from, its reward re-counted (the env auto-resets before emitting s_{t+1}), or the terminal
    observation the env reported in ``info["final_obs"]``, stored per step as ``final_<key>`` on
    every finished env's row and read by the truncated rows' targets (discount 1 through the time
    limit, target from the true last observation). ``terminal_obs``
    adds a full-size per-step replay field per policy obs key (same shape and dtype), roughly
    doubling the buffer's policy-observation storage — size the ``buffer`` block with that in mind.
    The env reports ``final_obs`` in its raw observation layout; ``TrainingEnv(final_keys=...)``
    puts it through the same policy split and ``clip_obs`` as every stored observation and emits
    ``info["final_<key>"]`` for the collector to forward, so ``final_<key>`` matches ``<key>`` in
    key space, dtype and range."""
    q_divergence_limit:  Optional[float] = None
    """Abort when |q_mean| crosses this; null disables the guard."""

    # ── target construction ──────────────────────────────────────────────
    target:  dict = field(default_factory=dict)
    # ── entropy temperature (SAC) ────────────────────────────────────────
    entropy: dict = field(default_factory=dict)
    # ── sequence replay (required iff the policy is recurrent) ───────────
    recurrent: dict = field(default_factory=dict)
    """``{seq_length, burn_in, state_init}``. ``seq_length`` rows carry
    gradients; ``burn_in`` rows before them re-derive the recurrent state without
    gradients; ``state_init`` picks whether the actor starts that prefix from the
    snapshot the collector stored or from zeros; ``critic_state_init: stored``
    opts the critics into the collector's snapshot path too (default ``zero`` —
    with it, no critic state is ever collected); ``stride`` spaces window
    starts (equal to ``seq_length`` the windows tile, smaller they overlap)."""

    # ── replay ───────────────────────────────────────────────────────────

    # ── normalization (obs / reward only — value and advantage are
    #    on-policy concepts and are rejected here) ──────────────────────
    normalization: dict = field(default_factory=dict)

    # ── intrinsic-reward exploration (nested, type-dispatched) ───────────
    exploration: Optional[dict] = None
    """Optional intrinsic-reward module block (see
    :mod:`dex_rl.algos.exploration`), the same schema PPO takes. ``type`` is a
    dotted path to an :class:`~dex_rl.algos.exploration.base.IntrinsicRewardModule`
    subclass; the remaining fields are the module's own. Scored per gradient
    step on the sampled transitions' own observations and added to the TD
    target's reward as ``weight * bonus``. A reward-free run zeroes the
    extrinsic stream with ``normalization.reward: {enabled: true, mode: scalar,
    scale: 0.0}``. ``None`` (default) — no intrinsic reward."""

    # ── hardware ─────────────────────────────────────────────────────────
    compile_mode:   Optional[str] = None
    """``torch.compile`` mode for every update's forward (context and losses: the
    critic's, the actor's, the temperature's, the exploration module's). ``null`` (the
    default) leaves them eager, the way ``lr_scheduler`` expresses "off". Runs under DDP;
    the cudagraph-tree modes (``reduce-overhead``, ``max-autotune``) are refused there and
    alongside ``cuda_graph`` (``dex_rl.core.step_runner.StepRunner``).

    Worth setting only when the gradient step is host-bound, which is a property
    of the operating point rather than of the algorithm. Measured on the
    shadow-hand C51 SAC config (RTX 6000 Ada, single rank, best of 3):

    * ``batch_size`` 256 — 7.4 ms of host work against 2.1 ms of device work.
      ``reduce-overhead`` takes the step 6.60 ms -> 3.84 ms, **1.72x**.
    * ``batch_size`` 16384 (what that config ships) — device-bound at ~17 ms of
      device work, and the same setting is worth 19.96 ms -> 19.25 ms, 1.04x.
      That is inside the run-to-run spread and does not pay for the warm-up.

    So check which side the run is on before enabling it. The host cost removed
    is roughly fixed per gradient step, so it is the device work — batch size,
    network width, ensemble size — that decides whether there is anything to win.

    A compiled run is **not seed-comparable to an eager one**: dynamo
    functionalizes the RNG, so a reparameterized sample under a given seed
    differs between the two. Both are correct, but do not pair seeds across the
    setting when comparing runs."""
    cuda_graph:     bool = False
    """Record each step of the gradient step as its own CUDA graph and replay it, instead of
    launching every kernel from the host (``dex_rl.core.step_runner``): the critic step (the
    exploration module's predictor update and bonus, the critic update: forward, backward, clip,
    optimizer step) every gradient step, the actor step (the actor and temperature updates)
    every ``policy_delay`` gradient steps, the trunk step, the target step (the Polyak moves)
    every ``target.update_freq`` gradient steps; the cadence decisions stay on the host between
    the replays, and every graph of the run records into one memory pool.

    Goes further than ``compile_mode``, which compiles the updates' forwards and stops
    before the backward; the two combine, the compiled forwards being what the graphs
    record, and that is the fastest arm: shadow-hand SAC at ``batch_size`` 16384,
    11.8 ms -> 4.9 ms per gradient step, the step then bounded by the replay draw. Measure
    at the operating point: the launch cost it removes is fixed per gradient step. Runs
    under DDP (the reducer's collectives are recorded; DDP is built on a side stream and
    warmed up 12 iterations), with a recurrent update (shadow-hand LSTM SAC 20.8 -> 15.3 ms
    a step with ``compile_mode: default``) and with a shared trunk, joint or detached, under
    DDP, and with torch's or dex-rl's own LR schedulers (both write the tensor lr in place);
    refused with an fp16 GradScaler and a cudagraph-tree ``compile_mode``.

    A recorded run is **not seed-comparable to an eager one**: the recording registers
    the generator and a replay advances the philox offset on its own schedule,
    so the two draw different batches from the replay ring after the first
    update. Each is correct — given the same batch and state a replay computes
    the eager step bit for bit — but do not pair seeds across the setting.
    ``compile_mode`` carries the same caveat.

    Requires ``capturable: true`` and ``fused: true`` on every optimizer the step takes --
    ``optimizer``, ``q_critic.optimizer``, ``entropy.optimizer``, ``q_critic.shared_trunk.optimizer``
    and ``exploration.optimizer`` when present -- and construction enforces it naming the
    optimizer. ``capturable`` because torch cannot record Adam's step while its counter
    lives on the host; ``fused`` so the non-finite gradient skip resolves from a device
    tensor inside the graph — the host read it replaces cannot happen during a recording
    at all, and only the fused step consumes the ``found_inf`` tensor the recorded body
    writes. ``fused`` also decides what a skipped step leaves behind, recording or not: a
    fused optimizer's kernels read the verdict and skip the whole update, while an unfused
    one on an unclipped step (the temperature, RND's predictor) takes a zero-gradient
    update -- Adam's moments decay and its step counter advances, the parameters stay -- so
    the optimizer state after a skip differs by ``fused`` on the same YAML
    (``dex_rl.core.optimizer_step``)."""
    amp:            bool = False
    amp_dtype:      Literal["fp16", "bf16"] = "fp16"
    """Which mixed precision ``amp`` selects. Ignored when ``amp`` is false.

    ``bf16`` is what every fast off-policy reference runs (FastTD3, FastSAC,
    UniLab FlashSAC), and the reason is not precision: fp16 needs a
    ``GradScaler``, whose ``unscale_`` reads ``found_inf`` on the host, and that
    synchronization splits a compiled region and blocks CUDA-graph capture
    outright. ``fp16`` stays the default so ``amp: true`` keeps meaning what it
    did."""
    shard_strategy: Literal["ddp", "fsdp", "fsdp_hsdp"] = "ddp"
    nan_guard:      bool = False
    """When true, ``update()`` raises on a non-finite training metric -- the terminal case (NaN
    weights, a NaN loss). Off by default. A non-finite *gradient* never reaches this guard: every
    optimizer step refuses it and reports ``<name>_grad_skipped`` 1.0 with a zero
    ``<name>_grad_norm`` (``DistributedContext.nonfinite_grad_skips`` counts them), and training
    continues. (Before the optimizer-step protocol the host-read path put the raw non-finite norm
    in the metrics, which this guard read as corruption.)"""
