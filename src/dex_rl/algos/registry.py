"""Algorithm registry — name → class + assembler functions.

Single source for everything name-based about an algorithm:

- ``register_algorithm(name, *, cls=..., assemble_algorithm=..., assemble_rollout_policy=...)``
  — declare an algorithm. May be called as a decorator (registers only
  the class) or as a function (registers class + assembler pair).
- ``get_algorithm_class(name)`` — look up the class.
- ``setup_algorithm(name, **ctx)`` — call ``cls.setup(**ctx)`` to wire
  pre-built components.
- ``assemble_algorithm(name, *, exp, dist_ctx, buffer)`` — call the
  registered assembler to build all components from ``exp`` and wire them.
- ``assemble_rollout_policy(name, *, exp, env=None, dist_ctx=None)`` —
  build the inference-side wrapper.
- ``assemble_buffer(name, *, exp, device)`` — build the buffer the
  algorithm learns from (the local SlotBuffer unless an assembler is
  registered explicitly).

Four verbs, each with a fixed meaning:

- **build** — fresh construction from a config spec (models/factory.py).
- **load** — restore from a checkpoint (models/factory.py,
  :meth:`Algorithm.load_policy`).
- **setup** — wire already-built components together
  (:meth:`Algorithm.setup`).
- **assemble** — build components from ``exp`` and setup them
  (:func:`assemble_algorithm` / :func:`assemble_rollout_policy`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, FrozenSet, Optional


@dataclass
class _Entry:
    """Registry record for one algorithm name.

    Fields beyond ``cls`` and the assemblers are *plug-in declarations*
    — extra information hosts (dex_scale, eval scripts, ...) need to
    dispatch on an algorithm without hardcoding its name. New algos
    can register these without any edit to their consumer.
    """
    cls: Optional[type] = None
    assemble_algorithm: Optional[Callable[..., Any]] = None
    assemble_rollout_policy: Optional[Callable[..., Any]] = None
    # Optional local Buffer assembler. The default SlotBuffer supports both
    # whole-horizon reads and replay windows through the same core contract.
    assemble_buffer: Optional[Callable[..., Any]] = None
    # Run-config class used by the algorithm.
    # Looked up by hosts via :func:`get_config_class`; defaults are
    # filled lazily at access time to avoid forcing every algo to
    # import :class:`TrainingRunConfig`.
    config_class: Optional[type] = None
    # Top-level task_args keys that select *variants* of this algorithm
    # (e.g. DAgger's ``teacher_ckpt`` / ``distill_modality``) rather
    # than tweak its hyperparameters. dex_scale agents union these
    # across all registered algos and lift them out of
    # ``config_overrides`` onto ``self.config`` at init time.
    variant_keys: FrozenSet[str] = field(default_factory=frozenset)
    # External variants can share stock config-entry resolution without
    # masquerading as the stock algorithm class.
    config_family: Optional[str] = None
    requires_teacher: bool = False


ALGORITHMS: dict[str, _Entry] = {}


def _require_entry(name: str) -> _Entry:
    """Registry record for ``name``, or ``ValueError`` listing the registered names. Unlike
    :func:`get_algorithm_class` the record need not carry a class yet.
    """
    entry = ALGORITHMS.get(name)
    if entry is None:
        raise ValueError(
            f"Unknown algorithm '{name}'. Registered: {sorted(ALGORITHMS)}"
        )
    return entry


def register_algorithm(
    name: str,
    *,
    cls: Optional[type] = None,
    assemble_algorithm: Optional[Callable[..., Any]] = None,
    assemble_rollout_policy: Optional[Callable[..., Any]] = None,
    assemble_buffer: Optional[Callable[..., Any]] = None,
    config_class: Optional[type] = None,
    variant_keys: Optional[FrozenSet[str]] = None,
    config_family: Optional[str] = None,
    requires_teacher: Optional[bool] = None,
) -> Any:
    """Register an algorithm. Two usage modes:

    **Decorator form** (registers the class only)::

        @register_algorithm("ppo")
        class PPO(Algorithm):
            ...

    **Function form** (registers class + assemblers in one call — the
    recommended form for the algorithm's ``__init__.py``)::

        register_algorithm(
            "ppo",
            cls=PPO,
            assemble_algorithm=assemble_ppo_algorithm,
            assemble_rollout_policy=assemble_ppo_rollout_policy,
        )

    Re-registering with a different class for the same name raises;
    additional fields (assemblers, config_class, variant_keys) can be
    added in later calls (e.g. one decorator for the class plus a
    function call to attach the rest).

    Args:
        config_class: The :class:`TrainingRunConfig` subclass this algo
            consumes. dex_scale uses this to lift the wire env_info dict
            into the right typed run-config (PPO/DAgger use
            ``TrainingRunConfig`` by default). External plugins register their own
            class without editing dex_scale.
        variant_keys: ``frozenset[str]`` of task_args keys that pick
            a variant of this algorithm. Unioned across all algos by
            consumers (dex_scale's ``BaseLearnerAgent``) so adding a
            new algo + dispatch knob doesn't require touching the
            consumer.
    """
    if (cls is None
            and assemble_algorithm is None
            and assemble_rollout_policy is None
            and assemble_buffer is None
            and config_class is None
            and variant_keys is None
            and config_family is None
            and requires_teacher is None):
        # Decorator form.
        def deco(klass: type) -> type:
            """Decorator form: register ``klass`` under ``name`` and return it unchanged."""
            _do_register(name, cls=klass)
            return klass
        return deco

    # Function form.
    _do_register(
        name,
        cls=cls,
        assemble_algorithm=assemble_algorithm,
        assemble_rollout_policy=assemble_rollout_policy,
        assemble_buffer=assemble_buffer,
        config_class=config_class,
        variant_keys=variant_keys,
        config_family=config_family,
        requires_teacher=requires_teacher,
    )
    return None


def _do_register(
    name: str,
    *,
    cls: Optional[type] = None,
    assemble_algorithm: Optional[Callable[..., Any]] = None,
    assemble_rollout_policy: Optional[Callable[..., Any]] = None,
    assemble_buffer: Optional[Callable[..., Any]] = None,
    config_class: Optional[type] = None,
    variant_keys: Optional[FrozenSet[str]] = None,
    config_family: Optional[str] = None,
    requires_teacher: Optional[bool] = None,
) -> None:
    """Merge one registration into ``ALGORITHMS[name]``, creating the record on first use.

    Only the fields passed are written, so a decorator registration and a later
    function-form call compose. Re-registering ``name`` with a different class raises,
    and ``config_family`` must name one of the two stock config-entry families.
    """
    entry = ALGORITHMS.setdefault(name, _Entry())
    if cls is not None:
        if entry.cls is not None and entry.cls is not cls:
            raise ValueError(
                f"Algorithm '{name}' already registered with class "
                f"{entry.cls.__module__}.{entry.cls.__qualname__}; cannot "
                f"re-register with {cls.__module__}.{cls.__qualname__}."
            )
        entry.cls = cls
    if assemble_algorithm is not None:
        entry.assemble_algorithm = assemble_algorithm
    if assemble_rollout_policy is not None:
        entry.assemble_rollout_policy = assemble_rollout_policy
    if assemble_buffer is not None:
        entry.assemble_buffer = assemble_buffer
    if config_class is not None:
        entry.config_class = config_class
    if variant_keys is not None:
        entry.variant_keys = frozenset(variant_keys)
    if config_family is not None:
        if config_family not in {"ppo", "dagger"}:
            raise ValueError(
                "config_family must be 'ppo' or 'dagger', got "
                f"{config_family!r}."
            )
        entry.config_family = config_family
    if requires_teacher is not None:
        entry.requires_teacher = bool(requires_teacher)


def get_algorithm_class(name: str) -> type:
    """Look up a registered algorithm class by name."""
    entry = ALGORITHMS.get(name)
    if entry is None or entry.cls is None:
        raise ValueError(
            f"Unknown algorithm '{name}'. Registered: {sorted(ALGORITHMS)}"
        )
    return entry.cls


def setup_algorithm(name: str, **ctx: Any) -> Any:
    """Wire pre-built components into an algorithm instance.

    Equivalent to ``get_algorithm_class(name).setup(**ctx)``. Use when
    you already have the policy / buffer / critic / aux_heads /
    teacher / obs_transform built. For the common case where you have
    only ``exp`` and a buffer, use :func:`assemble_algorithm` instead.
    """
    return get_algorithm_class(name).setup(**ctx)


def assemble_algorithm(name: str, *, resume: bool = False, **kwargs: Any) -> Any:
    """Build all components from ``exp`` and wire them into an algorithm.

    Standard kwargs: ``exp``, ``dist_ctx``, ``buffer``.
    The registered assembler reads ``exp`` for its algo-specific component recipes
    (policy / critic / aux_heads / teacher / obs_transform), calls
    :func:`dex_rl.models.factory.build_policy` & friends, and finally
    calls ``cls.setup(...)`` to wire everything.
    """
    entry = ALGORITHMS.get(name)
    if entry is None or entry.assemble_algorithm is None:
        raise ValueError(
            f"No algorithm assembler registered for {name!r}. Did you "
            f"import the algorithm package? Registered: "
            f"{[k for k, v in ALGORITHMS.items() if v.assemble_algorithm]}"
        )
    if "policy" in kwargs:
        raise TypeError(
            "assemble_algorithm builds the policy from exp.policy; policy= has been removed"
        )
    exp = kwargs["exp"]
    if exp.critic and "init_from_policy" in exp.critic:
        raise ValueError("Use init_components; critic.init_from_policy has been removed")
    if exp.init_components is not None:
        from dex_rl.utils.checkpoint import validate_warm_start_components
        if not exp.init_policy_ckpt:
            raise ValueError("init_components requires init_policy_ckpt")
        validate_warm_start_components(exp.init_components)
    init_policy_ckpt = kwargs["exp"].init_policy_ckpt
    init_policy_perturb = getattr(kwargs["exp"], "init_policy_perturb", None)
    if init_policy_perturb is not None:
        from dex_rl.utils.checkpoint import canonical_policy_perturb

        init_policy_perturb = canonical_policy_perturb(init_policy_perturb)
        if not init_policy_ckpt and (not resume or name != "ppo"):
            raise ValueError("init_policy_perturb requires init_policy_ckpt or an explicit PPO checkpoint resume")
    algo = entry.assemble_algorithm(**kwargs)
    if init_policy_perturb and not init_policy_ckpt:
        # Without a warm start the perturbation applies to the policy a full checkpoint RESUME
        # restores (optimizer moments, critic, schedules kept): shrink-and-perturb / unpin on a
        # continuation. The algorithm applies it at the end of restore_checkpoint.
        algo.resume_perturb = init_policy_perturb
    # A weights-only warm-start is a property of the run, not of one
    # algorithm or one host loop, so it is applied here: the sync script and
    # dex_scale's learner both assemble through this call.
    if init_policy_ckpt:
        from dex_rl.utils.checkpoint import warm_start_from_checkpoint

        components = exp.init_components if exp.init_components is not None else ("policy",)
        warm_start_from_checkpoint(
            algo, init_policy_ckpt, algo.dist, components=components, perturb=init_policy_perturb,
        )
    return algo


def assemble_rollout_policy(name: str, **kwargs: Any) -> Any:
    """Build the inference-side :class:`RolloutPolicy` from ``exp``.

    Standard kwargs: ``exp``, ``env`` (optional, when the host has a
    live env), ``dist_ctx`` (optional). No optimizer, no buffer, no
    loss registry — just the inference path.

    Registered PPO subclasses may supply legacy inference wrappers without
    geometry declarations. Only that compatibility boundary derives all three
    fields from the policy and PPO's resolved control configuration; a partial
    declaration is an error. Other algorithm families own their declarations.
    """
    entry = ALGORITHMS.get(name)
    if entry is None or entry.assemble_rollout_policy is None:
        raise ValueError(
            f"No rollout-policy assembler registered for {name!r}. "
            f"Registered: "
            f"{[k for k, v in ALGORITHMS.items() if v.assemble_rollout_policy]}"
        )
    rollout_policy = entry.assemble_rollout_policy(**kwargs)
    from dex_rl.algos.ppo import PPO

    if entry.cls is not None and issubclass(entry.cls, PPO):
        geometry = (
            rollout_policy.decision_horizon,
            rollout_policy.decision_seq_length,
            rollout_policy.decision_snapshot_stride,
        )
        if all(value is None for value in geometry):
            from dex_rl.algos.ppo.config import PPOConfig
            from dex_rl.utils.action_chunks import resolve_collection_geometry

            # PPO subclasses may construct dedicated inference wrappers. Their
            # resolved control units still use the shared PPO collection contract.
            exp = kwargs["exp"]
            _, rollout_policy.decision_horizon, rollout_policy.decision_seq_length = (
                resolve_collection_geometry(
                    rollout_policy.policy,
                    exp.rollout_horizon,
                    exp.algo_cfg.get("seq_length", PPOConfig().seq_length),
                )
            )
            rollout_policy.decision_snapshot_stride = rollout_policy.decision_seq_length
        elif any(value is None for value in geometry):
            raise ValueError(f"{name!r} rollout assembler declared incomplete collection geometry")
    return rollout_policy


def assemble_buffer(
    name: str, *, exp: Any, device: str, decision_horizon: int | None = None, **kwargs: Any
) -> Any:
    """Build the buffer ``name`` learns from.

    Algorithms that read a rollout at a time need nothing here — the default is
    a one-round :class:`~dex_rl.buffers.slot_buffer.SlotBuffer` (``capacity_slots`` =
    ``num_envs``) sized to ``decision_horizon`` when supplied (the algorithm's
    resolved decision horizon), otherwise ``exp.rollout_horizon``, with the replay rules from
    ``algo_cfg.replay`` resolved over the algorithm's ``REPLAY_DEFAULTS``. Off-policy algorithms register
    an assembler that sizes the same buffer for replay, so the host stays one
    call either way.
    """
    entry = ALGORITHMS.get(name)
    if entry is not None and entry.assemble_buffer is not None:
        if decision_horizon is not None:
            kwargs["decision_horizon"] = decision_horizon
        return entry.assemble_buffer(exp=exp, device=device, **kwargs)
    from dex_rl.buffers import ReplayRules, SlotBuffer
    from dex_rl.buffers.slot_buffer import split_buffer_block
    block = dict(getattr(exp, "buffer", None) or {})
    algo_cls = get_algorithm_class(name)
    replay = algo_cls.resolve_replay_config((getattr(exp, "algo_cfg", None) or {}).get("replay"))
    # The host block is mechanism (capacity, per-update batch, read mode); the
    # replay rules — retention, flow control, intake threshold — is the
    # algorithm's, in algo_cfg.replay, read the same way by every host.
    capacity_slots, batch_slots, learner_read, window_mode = split_buffer_block(block)
    if window_mode != "default":
        raise ValueError("buffer.window_mode requires an off-policy window consumer")
    if batch_slots is not None and batch_slots > exp.num_envs:
        raise ValueError(
            f"buffer.batch_slots={batch_slots} exceeds num_envs={exp.num_envs}: default_train_loop "
            f"runs one update per collected round, so a batch of several rounds can never be "
            f"acquired on this host.")
    horizon = exp.rollout_horizon if decision_horizon is None else decision_horizon
    return SlotBuffer(horizon=horizon, slots_per_round=exp.num_envs, device=device,
                      capacity_slots=capacity_slots, batch_slots=batch_slots,
                      min_complete_slots=replay.get("min_complete_slots"),
                      replay_rules=ReplayRules.from_config(replay), learner_read=learner_read)


def get_config_class(name: str) -> type:
    """Return the :class:`TrainingRunConfig` subclass for ``name``.

    Defaults to :class:`TrainingRunConfig` when the algo didn't
    register its own (PPO / DAgger / vanilla cases). Hosts call this
    instead of hardcoding algorithm-name branches — any external algo registers its own config class and
    plugs in transparently.
    """
    entry = ALGORITHMS.get(name)
    if entry is not None and entry.config_class is not None:
        return entry.config_class
    # Default: vanilla TrainingRunConfig. Imported lazily so the
    # registry module itself doesn't depend on dex_rl.config.
    from dex_rl.config import TrainingRunConfig
    return TrainingRunConfig


#: Run-level task_args keys every algorithm accepts, lifted by consumers
#: alongside the per-algorithm ``variant_keys``. ``init_policy_ckpt`` is the
#: warm-start source (``TrainingRunConfig.init_policy_ckpt``).
RUN_VARIANT_KEYS: FrozenSet[str] = frozenset({"init_policy_ckpt"})


def all_variant_keys() -> FrozenSet[str]:
    """Union of ``variant_keys`` across every registered algorithm, plus
    :data:`RUN_VARIANT_KEYS`.

    Consumers (e.g. dex_scale's :class:`BaseLearnerAgent`) use this to
    lift algo-specific task_args (``teacher_ckpt`` for dagger,
    ``play_horizon`` for hypothetical-algo-X) and the run-level keys out of
    ``config_overrides`` onto ``self.config`` at init time. Algos register
    their own keys — no consumer-side edits needed for new plugins.
    """
    keys: set[str] = set(RUN_VARIANT_KEYS)
    for entry in ALGORITHMS.values():
        keys.update(entry.variant_keys)
    return frozenset(keys)


def get_algorithm_config_family(name: str) -> str:
    """Return the stock config-entry family used by an algorithm variant."""
    entry = _require_entry(name)
    if entry.config_family is not None:
        return entry.config_family
    return name


def algorithm_requires_teacher(name: str) -> bool:
    """Whether the registered algorithm requires a teacher checkpoint."""
    return _require_entry(name).requires_teacher
