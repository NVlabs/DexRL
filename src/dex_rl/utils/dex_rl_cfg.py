"""Loader for dex-rl native task configs + shared override helpers.

Tasks register a dex-rl YAML via ``kwargs["dex_rl_entry_point_cfg"]``
(``dex_rl_dagger_entry_point_cfg`` / ``dex_rl_dagger_state_entry_point_cfg``
for vision- and state-based distillation) on ``gym.register``.  At train
time, :func:`load_dex_rl_cfg` resolves the path, parses the YAML,
applies Hydra-style CLI overrides, and returns a dict that maps directly
onto :class:`TrainingRunConfig`'s fields — no further translation
required.

The dex-rl YAML schema is documented in ``configs/README.md``.

Also hosts the generic override helpers (:func:`apply_overrides`,
:func:`_resolve_entry_point_path`) that aren't dex-rl-specific — they
serve any callsite that needs Hydra-style ``prefix.key.path=value``
overrides or gym-spec ``"module:filename"`` resolution (e.g. env-cfg
overrides in :mod:`dex_rl.utils.env`).
"""

from __future__ import annotations

import os
from dataclasses import asdict
from importlib import import_module
from typing import Any, Dict, List, Optional, Sequence

import yaml

# ---------------------------------------------------------------------------
# Hydra-style override helpers (not dex-rl-specific)
# ---------------------------------------------------------------------------


#: Sections whose owner refuses a key it does not read when the run config is
#: built (``Algorithm.validate_config_keys`` for ``algo_cfg``). A created path
#: under one of these needs no notice: a typo dies at config load. Every other
#: section (``policy``, ``critic``, ``q_critic``, ``aux``, …) still has no owner
#: check, so a created path there keeps the printed notice until it gets one.
# ``env`` leaves are judged by the env cfg object when the env is built, so the
# created-key note below would only repeat what the build says.
OWNER_CHECKED_SECTIONS = frozenset({"algo_cfg", "env"})


def _set_nested(obj: Any, path: str, val: Any, _full_path: Optional[str] = None,
                _created: bool = False) -> None:
    """Set a value at a dotted path on a dict or Python object.

    Below a known section the YAML alone cannot tell a typo from a legally
    omitted block: ``algo_cfg.optimizr.lr`` and ``algo_cfg.replay.sampling``
    on a YAML with no ``replay:`` block look the same, and the second is how
    every absent-block-means-default knob is overridden. So a missing dict on
    the walk is created and a missing leaf is set. Under a section whose owner
    validates its surface at config load (:data:`OWNER_CHECKED_SECTIONS`) that
    is silent: a typo dies there. Under any other section one notice names the
    created path, until that section gets an owner check. Top-level strictness
    lives in :func:`unknown_overrides`.
    On a non-dict object a missing leaf attribute raises, naming the object and
    the nearest declared names: a typed config object declares its surface and
    never reads what it did not declare. A missing intermediate attribute raises
    through the caller as before.
    A leaf keeps a tuple's container type where it held one (:func:`_tuple_like_existing`).
    """
    if _full_path is None:
        _full_path = path
    head, _, tail = path.partition(".")
    if not tail:
        if isinstance(obj, dict):
            if (_created or head not in obj) and _full_path.partition(".")[0] not in OWNER_CHECKED_SECTIONS:
                print(f"[override] note: '{_full_path}' creates a key the config did not spell; "
                      f"nothing validates this section yet, so check the spelling.")
            obj[head] = _tuple_like_existing(obj.get(head), val)
        else:
            if not hasattr(obj, head):
                # A typed config object declares its surface; an attribute it lacks is
                # never read, so setting it would ship the run without the knob.
                import difflib
                close = difflib.get_close_matches(head, [a for a in dir(obj) if not a.startswith("_")], n=3)
                hint = f"; did you mean {', '.join(repr(c) for c in close)}?" if close else ""
                raise AttributeError(
                    f"'{type(obj).__name__}' has no attribute '{head}' (override {_full_path!r}){hint}")
            setattr(obj, head, _tuple_like_existing(getattr(obj, head), val))
    else:
        if isinstance(obj, dict):
            if head in obj and obj[head] is None:
                raise ValueError(f"Override {_full_path!r} descends into null {head!r}; set the whole block.")
            if head not in obj:
                obj[head] = {}
                _created = True
            child = obj[head]
        else:
            child = getattr(obj, head)
            if child is None:
                # A null block declared as a mapping (or with no annotation at all, e.g.
                # dextrah's ``adr_custom_cfg_dict = None``) has no typed surface to lose:
                # recorded mapping overrides arrive as dotted leaves, so materialize it.
                # An optional *typed* sub-config (``events: EventCfg | None``) keeps
                # raising: a plain dict in that slot is a knob that never takes effect.
                if not _declared_mapping_or_untyped(obj, head):
                    raise ValueError(
                        f"'{type(obj).__name__}.{head}' is None and declared as "
                        f"{_declared_annotation(obj, head)!r}, not a mapping (override "
                        f"{_full_path!r}); set the whole block, or spell a leaf of an "
                        f"existing one.")
                print(f"[override] note: '{_full_path}' materializes '{head}' (null) as a mapping.")
                child = {}
                setattr(obj, head, child)
                _created = True
        _set_nested(child, tail, val, _full_path, _created)


def _tuple_like_existing(existing: Any, val: Any) -> Any:
    """``val`` with a list made a tuple where ``existing`` holds a tuple at that place.

    YAML sequences load as lists; a cfg field declared and defaulted as a tuple
    (an ADR range, a per-level range table) keeps its container type, on a typed
    object and in a dict leaf alike, since a typed cfg that checks its field types
    refuses a list where it declares a tuple. Nested
    lists convert only where the existing element is a tuple too; an element
    past the existing tuple's length converts when every existing element is a
    tuple (a table of ranges that grew a row). Only the container changes:
    values, lengths, dicts and every non-list type are stored as given.
    """
    if not (isinstance(existing, tuple) and isinstance(val, list)):
        return val
    every_tuple = bool(existing) and all(isinstance(e, tuple) for e in existing)
    items = []
    for i, item in enumerate(val):
        if i < len(existing):
            # An element the existing tuple holds: follow its container, recursively.
            items.append(_tuple_like_existing(existing[i], item))
        elif every_tuple and isinstance(item, list):
            # An extra row of an all-tuple table. Kept on purpose: a dict leaf has no
            # annotation to read, and dextrah declares tables such as
            # ``tuple[tuple[float, float], ...]`` that a recipe may extend by a row.
            items.append(tuple(item))
        else:
            # An extra element with no template: stored as given.
            items.append(item)
    return tuple(items)


def _declared_annotation(obj: Any, name: str) -> Any:
    """The class annotation for ``name`` across the MRO, or ``None`` if undeclared."""
    for klass in type(obj).__mro__:
        annotations = getattr(klass, "__annotations__", {})
        if name in annotations:
            return annotations[name]
    return None


def _declared_mapping_or_untyped(obj: Any, name: str) -> bool:
    """Whether a null attribute may become a plain dict: declared as a mapping, or not annotated."""
    import types
    import typing

    annotation = _declared_annotation(obj, name)
    if annotation is None:
        return True
    if isinstance(annotation, str):          # a postponed annotation: judge its spelling
        import ast

        def mapping(node: ast.expr) -> bool:
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
                return mapping(node.left) or mapping(node.right)
            if isinstance(node, ast.Subscript):
                if ast.unparse(node.value) in {"Optional", "typing.Optional", "Union", "typing.Union"}:
                    return any(mapping(item) for item in node.slice.elts) if isinstance(node.slice, ast.Tuple) else mapping(node.slice)
                node = node.value
            return ast.unparse(node) in {"dict", "Dict", "typing.Dict", "Mapping", "typing.Mapping", "collections.abc.Mapping"}

        return mapping(ast.parse(annotation, mode="eval").body)
    candidates = [annotation]
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        candidates = [a for a in typing.get_args(annotation) if a is not type(None)]
    for candidate in candidates:
        origin = typing.get_origin(candidate) or candidate
        if isinstance(origin, type) and issubclass(origin, (dict, typing.Mapping)):   # type: ignore[arg-type]
            return True
    return False


def flatten_env_block(block: Dict[str, Any]) -> Dict[str, Any]:
    """A YAML or recorded ``env:`` block as dotted leaf paths for :func:`_set_nested`.

    A recorded CLI token nests (``env.scene.robot.joint_ordering`` is stored as
    ``{"scene": {"robot": {"joint_ordering": ...}}}``); setting ``scene`` or ``robot``
    to that dict would replace an ``ArticulationCfg``, so nested dicts are walked and
    only leaves are set.
    """
    flat: Dict[str, Any] = {}

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            if not value and prefix:
                raise ValueError(
                    f"env block: '{prefix}' is an empty mapping; setting it would replace the "
                    "attribute with {} -- spell a leaf below it or omit it.")
            for k, v in value.items():
                walk(f"{prefix}.{k}" if prefix else str(k), v)
        else:
            flat[prefix] = value

    walk("", block or {})          # an empty or absent root is no leaf
    return flat


def _parse_override_value(val_str: str) -> Any:
    """Parse a CLI override value string to a Python type.

    YAML 1.2 (PyYAML's default) doesn't recognise scientific notation
    without a decimal point — ``yaml.safe_load("1e-4")`` returns the
    string ``"1e-4"``.  Try ``int`` / ``float`` coercion first, fall
    back to YAML for everything else (booleans, lists, null, plain
    strings).
    """
    try:
        return int(val_str)
    except ValueError:
        pass
    try:
        return float(val_str)
    except ValueError:
        pass
    try:
        return yaml.safe_load(val_str)
    except Exception:
        return val_str


def apply_overrides(target: Any, extra_args: List[str], prefix: str) -> None:
    """Apply Hydra-style ``prefix.key.path=value`` CLI overrides to *target*.

    *target* can be a nested dict or a Python object.  Values are parsed
    with int → float → YAML in that order so scientific notation
    (``lr=1e-4``) reaches floats correctly.

    Example::

        apply_overrides(env_cfg, extra_args, "env")
        # env.use_camera=False  → setattr(env_cfg, 'use_camera', False)

        apply_overrides(cfg_dict, extra_args, "algo_cfg")
        # algo_cfg.minibatch_size=16384  → cfg_dict['minibatch_size'] = 16384
    """
    prefix_dot = prefix + "."
    for arg in extra_args:
        if not arg.startswith(prefix_dot):
            continue
        key_path, sep, val_str = arg[len(prefix_dot) :].partition("=")
        if not sep:
            continue
        val = _parse_override_value(val_str)
        try:
            _set_nested(target, key_path, val, f"{prefix}.{key_path}")
        except (AttributeError, KeyError, TypeError) as e:
            # The walk hit something it cannot descend — a scalar where a
            # mapping was named (``algo_cfg.seq_length.x``), or a missing
            # attribute on a typed env-cfg object. The override cannot take
            # effect, and a printed warning scrolling past is how a typo'd
            # knob ships.
            raise ValueError(
                f"override {arg!r} could not be applied: {e!r}. The path below "
                f"{prefix!r} cannot be walked in this config — check the spelling.") from e


def _resolve_entry_point_path(task_id: str, *entry_point_keys: str) -> Optional[str]:
    """Resolve a YAML config file path from a task's gym spec entry points.

    Tries each ``entry_point_key`` in order; returns the first key that
    resolves to an existing file.  Each entry-point string is of the form
    ``"module.path:filename.yaml"`` — the module is imported to locate
    the file relative to its package directory.
    """
    import gymnasium as gym

    try:
        spec = gym.spec(task_id)
    except (gym.error.NameNotFound, gym.error.DeprecatedEnv, KeyError):
        # An unknown task and a task whose ``-vN`` suffix no longer exists are
        # the same answer here — no entry point — but gymnasium reports the
        # second as DeprecatedEnv, a sibling of NameNotFound rather than a
        # subclass. Callers turn ``None`` into an actionable "no dex-rl entry
        # point for <task>" message; letting it raise instead surfaces a
        # gymnasium stack trace that names neither the config nor the fix.
        return None
    kwargs = spec.kwargs or {}
    for key in entry_point_keys:
        entry_point = kwargs.get(key)
        if not entry_point:
            continue
        module_name, filename = entry_point.rsplit(":", 1)
        try:
            mod = import_module(module_name)
        except ModuleNotFoundError:
            continue
        path = os.path.join(os.path.dirname(mod.__file__), filename)
        if os.path.isfile(path):
            return path
    return None


# ---------------------------------------------------------------------------
# Entry-point resolution (dex-rl specific)
# ---------------------------------------------------------------------------


def resolve_dex_rl_entry_point(
    task_id: str,
    algorithm: str,
    modality: str = "vision",
) -> Optional[str]:
    """Look up the task's dex-rl YAML path in the gym registry.

    For ``algorithm="dagger"``: ``modality="state"`` tries
    ``dex_rl_dagger_state_entry_point_cfg`` first and falls back to the
    vision DAgger and PPO entry points; ``modality="vision"`` (default)
    tries ``dex_rl_dagger_entry_point_cfg`` and falls back to PPO so a
    single PPO YAML can serve both when no separate distillation cfg
    is registered.  For ``algorithm="ppo"`` only the PPO key is checked.

    Any other algorithm resolves ``dex_rl_<algorithm>_entry_point_cfg``
    and nothing else: falling back to the PPO YAML would hand, say, a SAC
    run an on-policy config that happens to parse.

    Returns ``None`` if no matching entry point is registered for the
    task — the caller raises a clear error in that case.
    """
    if algorithm == "dagger":
        if modality == "state":
            keys = (
                "dex_rl_dagger_state_entry_point_cfg",
                "dex_rl_dagger_entry_point_cfg",
                "dex_rl_entry_point_cfg",
            )
        else:
            keys = ("dex_rl_dagger_entry_point_cfg", "dex_rl_entry_point_cfg")
    elif algorithm == "ppo":
        keys = ("dex_rl_entry_point_cfg",)
    else:
        keys = (f"dex_rl_{algorithm}_entry_point_cfg",)
    return _resolve_entry_point_path(task_id, *keys)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

# Top-level YAML keys we accept overrides on.  Anything else (e.g. a
# subclass-specific section like ``play_extras``) is overridable as long
# as it shows up at the top level of the YAML.
# Sections that were renamed: an override still spelling the old prefix raises
# naming the new one (the top-level block itself is guarded by
# ``dex_rl.config.RENAMED_TOP_LEVEL_KEYS``).
RENAMED_OVERRIDE_PREFIXES = {"privileged_critic": "critic", "asymmetric_critic": "critic"}

# Top-level run-config scalars ``TrainingRunConfig.from_dex_rl_cfg`` reads and
# a shipped YAML may legitimately leave absent, because absence means
# something (no early stop, default save cadence). A bare override for one of
# these takes effect whether or not the YAML spells it, so it is *known*.
# ``tests/test_override_strictness.py`` pins this set against what
# ``from_dex_rl_cfg`` actually reads, so the two cannot drift apart.
RUN_CONFIG_TOP_LEVEL_KEYS = frozenset({
    "init_policy_perturb",
    "save_interval_transitions",   # opt-in global-transition checkpoint cadence (read by from_dex_rl_cfg)
    "algorithm",
    "init_components",
    "rollout_horizon",
    "save_interval",
    "save_best_after",
    "save_best",
    "save_keep_last",
    "best_selector",
    "clip_actions",
    "clip_observations",
    "pack_policy_obs",
    "score_to_win",
})

# Prefixes that are known whether or not the YAML spells the section:
# ``env.*`` is consumed by the separate env-cfg pass in ``make_isaac_env`` /
# ``create_isaac_env`` (no shipped dex-rl YAML has an ``env:`` block), and
# ``evaluation.*`` materializes the default block on first use.
ALWAYS_KNOWN_PREFIXES = frozenset({"env", "evaluation"})

# A bare ``key=value`` that is neither a run-config key nor a scalar the YAML spells
# belongs to the task's own config parser (Isaac Lab's Hydra selectors such as
# ``physics=newton_mjwarp`` / ``renderer=isaacsim_rtx``). dex-rl records those tokens
# under this key and forwards them verbatim; the task parser validates them.
TASK_OVERRIDES_KEY = "task_overrides"


def task_override_tokens(cfg: Dict[str, Any], tokens: List[str]) -> List[str]:
    """The bare ``key=value`` tokens that belong to the task's own parser, in order.

    The one place that decides which bare keys are dex-rl's: a run-config key
    (:data:`RUN_CONFIG_TOP_LEVEL_KEYS`) or a non-mapping key *cfg* spells stays a dex-rl
    scalar; a bare token naming a mapping section is refused elsewhere
    (:func:`unknown_overrides`); everything else is the task parser's (Isaac Lab's
    ``physics=NAME`` / ``renderer=NAME``, or a misspelled dex-rl key, which the task
    parser then refuses). Hosts route their tokens through this before forwarding.
    """
    out: List[str] = []
    for tok in tokens or []:
        if tok.startswith("-") or "=" not in tok:
            continue
        key = tok.partition("=")[0]
        if "." in key or key in RUN_CONFIG_TOP_LEVEL_KEYS or key in cfg:
            continue
        out.append(tok)
    return out


def check_task_overrides(value: Any, where: str = TASK_OVERRIDES_KEY) -> List[str]:
    """``value`` as the list of ``key=value`` strings a task-overrides field must hold.

    A YAML scalar (``task_overrides: physics=physx``) would otherwise be iterated by
    character, and an entry without ``=`` would die in the task parser after Kit starts.
    """
    if value is None:
        return []
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{where} must be a list of 'key=value' strings, got {value!r}")
    tokens: List[str] = []
    for tok in value:
        if (not isinstance(tok, str) or "=" not in tok or tok.startswith("-")
                or not tok.partition("=")[0].strip()):
            raise ValueError(f"{where}: {tok!r} is not a 'key=value' token")
        tokens.append(tok)
    return tokens


def merge_task_overrides(*groups: Optional[Sequence[str]]) -> List[str]:
    """Concatenate token groups; a later group wins per selector key (``physics=``)."""
    merged: Dict[str, str] = {}
    for group in groups:
        for tok in group or []:
            merged[tok.partition("=")[0]] = tok
    return list(merged.values())


def unknown_overrides(cfg: Dict[str, Any], tokens: List[str]) -> List[str]:
    """The override tokens dex-rl cannot apply to *cfg*, a loaded YAML dict.

    Pure and import-light on purpose: dex_scale calls this same function
    to check the tokens it forwards, so the two hosts share one membership
    test instead of two implementations. Only top-level membership is
    judged — a prefixed token is known when its head is a mapping the YAML
    spells or one of :data:`ALWAYS_KNOWN_PREFIXES`; a bare token is dex-rl's
    when its key is a non-mapping the YAML spells or one of
    :data:`RUN_CONFIG_TOP_LEVEL_KEYS`, and otherwise a task override for the
    task's own parser (:data:`TASK_OVERRIDES_KEY`), so it is refused only when
    it names a mapping section. Leaves below a known head are not
    inspected here (see the note ``_set_nested`` prints). Tokens that are
    not overrides (``--flags``, no ``=``) are not judged either;
    ``validate_train_args`` rejects dangling flags on its own.
    """
    bad: List[str] = []
    for tok in tokens:
        if tok.startswith("-") or "=" not in tok:
            continue
        key = tok.partition("=")[0]
        head, dot, _ = key.partition(".")
        if dot:
            known = head in ALWAYS_KNOWN_PREFIXES or isinstance(cfg.get(head), dict)
        else:
            # A run-config key or spelled scalar is dex-rl's; any other bare key goes to the
            # task parser as a task override. Only a bare token naming a section is refused.
            known = not isinstance(cfg.get(head), dict)
        if not known:
            bad.append(tok)
    return bad


def _known_overrides_summary(cfg: Dict[str, Any]) -> str:
    """Spell out the override heads ``cfg`` accepts, for the unknown-override error message.

    Lists the YAML's mapping sections plus :data:`ALWAYS_KNOWN_PREFIXES`, and its
    scalar keys plus :data:`RUN_CONFIG_TOP_LEVEL_KEYS`, mirroring :func:`unknown_overrides`.
    """
    sections = sorted(k for k, v in cfg.items() if isinstance(v, dict))
    scalars = sorted(k for k, v in cfg.items() if not isinstance(v, dict))
    return (f"known sections (prefix.key=value): {sections + sorted(ALWAYS_KNOWN_PREFIXES)}; "
            f"known bare keys (key=value): {scalars} plus the run-config keys "
            f"{sorted(RUN_CONFIG_TOP_LEVEL_KEYS)}; any other bare key=value is a task "
            f"override forwarded to the task's own parser")


_DEFAULT_OVERRIDE_PREFIXES: List[str] = [
    "algo_cfg",
    "policy",
    "critic",
    "embedding",
    "obs_groups",
    "env",
]


def load_dex_rl_cfg(
    task_id: Optional[str] = None,
    *,
    algorithm: str = "ppo",
    extra_args: Optional[List[str]] = None,
    config_path: Optional[str] = None,
    modality: str = "vision",
) -> Optional[Dict[str, Any]]:
    """Load a dex-rl native YAML for *task_id* and apply CLI overrides.

    Args:
        task_id:    Gym task ID.  Resolved via gym registry to find the
                    task's ``dex_rl_entry_point_cfg``.  Ignored when
                    ``config_path`` is given.
        algorithm:  Algorithm name (e.g. ``"ppo"``, ``"dagger"``, ``"sac"``).
                    Picks which entry-point key to look up.
        extra_args: CLI tokens like ``algo_cfg.minibatch_size=16384`` or
                    ``policy.graph.encoder.lstm_units=1024``.  Each top-level
                    YAML key is treated as an override prefix.
        config_path: Direct YAML path; bypasses gym-registry lookup.
        modality:   For ``algorithm="dagger"``: ``"state"`` or
                    ``"vision"`` (default).  Picks which DAgger entry
                    point to resolve.

    Returns:
        The parsed (and overridden) YAML dict, or ``None`` when no
        config can be resolved — caller raises a clear error.
    """
    if config_path is None and task_id is not None:
        config_path = resolve_dex_rl_entry_point(task_id, algorithm, modality)
    if not config_path:
        return None

    from neural_blocks.utils.yaml_load import load_yaml

    cfg = load_yaml(config_path)

    if extra_args:
        apply_dex_rl_overrides(cfg, extra_args)
    else:
        apply_dex_rl_config_transform(cfg)

    return cfg


def apply_dex_rl_config_transform(cfg: Dict[str, Any]) -> None:
    """Apply an optional trusted project config transform in place.

    A YAML may declare ``_config_transform: package.module:function`` when one
    project-level choice must atomically derive multiple ordinary dex-rl
    sections (for example an environment/BlockGraph/replay placement split).
    The callable receives the complete mutable config after CLI overrides. It
    may mutate it and return ``None`` or return the same mapping. Transforms
    must be idempotent because dex-scale can apply another override pass after
    loading.
    """
    target = cfg.get("_config_transform")
    if target is None:
        return
    if not isinstance(target, str) or ":" not in target:
        raise ValueError(
            f"_config_transform must be a 'package.module:function' string, got {target!r}."
        )
    module_name, function_name = target.rsplit(":", 1)
    if not module_name or not function_name:
        raise ValueError(f"Invalid _config_transform target {target!r}.")
    transform = getattr(import_module(module_name), function_name)
    result = transform(cfg)
    if result is not None and result is not cfg:
        raise TypeError(
            f"Config transform {target!r} must mutate and return the input "
            "mapping (or None); replacing it would break shared references."
        )


def apply_dex_rl_overrides(cfg: Dict[str, Any], extra_args: List[str]) -> None:
    """Apply CLI-style overrides to an already-loaded dex-rl YAML dict.

    Two-pass — section-prefixed (``algo_cfg.minibatch_size=...``) walks into the
    matching top-level dict; bare ``key=value`` (no dot) updates a scalar at
    the top level — one the YAML spells, or one of
    :data:`RUN_CONFIG_TOP_LEVEL_KEYS`. A token dex-rl cannot apply raises
    :class:`ValueError` naming it (:func:`unknown_overrides` is the test):
    a bare key the YAML does not spell, or a prefix that is neither a
    section of this YAML nor ``env`` / ``evaluation``. Below a known section
    the pass creates what it is told to (see :func:`_set_nested`); the
    algorithm refuses a key it does not read when the run config is built,
    so a typo'd block dies at config load. The pass used to let
    such tokens no-op silently; that is how a typo'd knob, or a whole block
    of stale ``agent.params.*`` tokens, shipped without anyone noticing.
    Hosts that share one token stream with dex-rl (dex_scale) call
    :func:`unknown_overrides` on the same dict before forwarding.

    Extracted as a standalone helper so callers that load the YAML
    elsewhere (e.g. dex_scale's ``BaseLearnerAgent`` split between
    ``load_agent_config`` and ``_apply_config_overrides``) can apply
    overrides in the same way :func:`load_dex_rl_cfg` does, without
    re-reading the file.
    """
    # A renamed section's prefix must not no-op: ``privileged_critic.minibatch_size=``
    # on a config whose block is now ``critic`` would silently leave the YAML's
    # value in force — the critic trains at the wrong minibatch and nothing says so.
    for arg in extra_args:
        head = arg.partition("=")[0].partition(".")[0]
        if "." in arg.partition("=")[0] and head in RENAMED_OVERRIDE_PREFIXES:
            raise ValueError(
                f"override {arg!r}: section {head!r} was renamed to "
                f"{RENAMED_OVERRIDE_PREFIXES[head]!r} — write "
                f"{RENAMED_OVERRIDE_PREFIXES[head]}.{arg.partition('=')[0].partition('.')[2]}=... "
                f"(a stale prefix would otherwise be dropped silently).")

    bad = unknown_overrides(cfg, extra_args)
    if bad:
        raise ValueError(
            f"override(s) cannot take effect on this config and would have been dropped "
            f"silently: {bad}. {_known_overrides_summary(cfg)}. A section the YAML does not "
            f"spell (e.g. q_critic on a PPO config) cannot be overridden into existence; "
            f"a bare key must be one the YAML spells or a run-config key.")
    evaluation_override = any(arg.startswith("evaluation.") for arg in extra_args)
    if evaluation_override and not isinstance(cfg.get("evaluation"), dict):
        raw_evaluation = cfg.get("evaluation")
        if raw_evaluation is not None:
            raise TypeError(
                "evaluation must be a mapping before applying nested overrides, "
                f"got {type(raw_evaluation).__name__}"
            )
        from dex_rl.config import default_evaluation_config

        default = default_evaluation_config()
        cfg["evaluation"] = asdict(default)

    # ``env.*`` tokens are recorded like every other override: a YAML without an
    # ``env:`` block gets one, so the snapshot carries them (the env builders flatten
    # the nested keys back to dotted paths, see ``flatten_env_block``).
    if "env" not in cfg and any(a.startswith("env.") and "=" in a for a in extra_args):
        cfg["env"] = {}

    # Section overrides (``algo_cfg.X``, ``policy.X``, ``env.X``, ...).
    # Each top-level dict YAML key is an override namespace.
    prefixes = set(_DEFAULT_OVERRIDE_PREFIXES) | set(cfg.keys())
    for prefix in prefixes:
        if prefix in cfg and isinstance(cfg[prefix], dict):
            apply_overrides(cfg[prefix], extra_args, prefix)

    # Bare ``key=value``: a run-config key (``rollout_horizon``, ``clip_actions``,
    # ``algorithm``, ...) or a scalar the YAML spells is dex-rl's and set here; any
    # other bare key is the task parser's (Isaac Lab's ``physics=NAME`` /
    # ``renderer=NAME``) and is recorded verbatim under ``task_overrides``, later
    # tokens replacing an earlier one with the same key. A YAML may spell the list.
    task_tokens = task_override_tokens(cfg, extra_args)
    for arg in extra_args:
        if arg.startswith("-") or "=" not in arg or arg in task_tokens:
            continue
        key, _, val_str = arg.partition("=")
        if "." in key:
            continue
        cfg[key] = _parse_override_value(val_str)
    if task_tokens or TASK_OVERRIDES_KEY in cfg:
        cfg[TASK_OVERRIDES_KEY] = merge_task_overrides(check_task_overrides(cfg.get(TASK_OVERRIDES_KEY)), task_tokens)
    apply_dex_rl_config_transform(cfg)
