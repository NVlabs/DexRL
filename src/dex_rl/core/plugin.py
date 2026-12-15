"""Building a plugin from its config block, and holding it to its declarations.

Replay samplers, retention rules, flow controls and minibatch planners
are selected the same way: ``type`` names a class, every other key is a
constructor argument, and an absent block means the family's documented
default. Two spellings of ``type``:

* a **bare class name** (``FreeAfterUse``, ``KeepKUses``, ``UniformWindows``,
  ``EpochPermutation``) for dex-rl's shipped built-ins, which every family base
  registers at class definition — shipped configs read as intent, not as
  import paths (the rule is recorded in docs/design_record.md);
* a **dotted path** (``mypkg.replay.MyRetention``) for a third-party class,
  resolved through :func:`~dex_rl.utils.imports.import_class` with the family
  base as ``expected_base`` — the subclass check runs before anything is
  instantiated, so naming an unexpected class never executes its constructor.

A bare string where a block is expected is ``{type: <string>}``, and a bare
string written as a call — ``KeepKUses(k=2)`` — is parsed with :mod:`ast`
(never evaluated) into the same mapping, so a built-in with parameters is one
short line. Bare names never fall back to an import; an unknown one raises
listing the registered names. Optimizers and LR schedulers wrap torch classes and stay dotted.

Each family's ABC annotates the attributes the composition check reads and
enforces, at class-definition time, that every instantiable subclass assigns
them (:func:`require_declarations`). There is deliberately no inherited
default: a plugin that forgot a declaration would otherwise pass the
construction-time check and misbehave at runtime.
"""
from __future__ import annotations

import inspect
from typing import Any, Dict, Optional, Type, TypeVar

T = TypeVar("T")

#: family base -> {bare class name: class}. Filled by :func:`register_builtin`
#: from each base's ``__init_subclass__`` for instantiable classes defined
#: inside the ``dex_rl`` package; third-party plugins are never registered
#: and are always named by dotted path.
_REGISTRY: Dict[type, Dict[str, type]] = {}


def register_builtin(cls: type, base: type) -> None:
    """Register ``cls`` under its bare name for ``base`` if it is a shipped,
    instantiable dex-rl class. Two shipped classes sharing a bare name is a
    definition-time error: a config could not tell them apart."""
    if not cls.__module__.startswith("dex_rl.") or _is_abstract(cls):
        return
    family = _REGISTRY.setdefault(base, {})
    other = family.get(cls.__name__)
    if other is not None and other is not cls:
        raise TypeError(
            f"two {base.__name__} built-ins share the bare name {cls.__name__!r}: "
            f"{other.__module__} and {cls.__module__}. Rename one; a config could not "
            f"tell them apart.")
    family[cls.__name__] = cls


def registered_builtins(base: type) -> Dict[str, type]:
    """The bare-name registry of one family (read-only view)."""
    return dict(_REGISTRY.get(base, {}))


def normalize_block(cfg: Any, block: str) -> Optional[Dict[str, Any]]:
    """``None``/``{}`` -> None; a bare name -> ``{"type": name}``; a call written as a
    string, ``Name(k=v, ...)`` -> ``{"type": "Name", "k": v, ...}``; a mapping with
    ``type`` -> itself. Anything else is a config error naming all three forms.

    The call form is parsed with :mod:`ast`, never evaluated: only a call of a bare
    name with keyword arguments whose values are literals (int, float, str, bool,
    None) is accepted. A dotted name in call form, a positional argument, a nested
    call or a non-literal value is refused — third-party classes take the
    mapping form with their dotted path."""
    if cfg is None or cfg == {}:
        return None
    if isinstance(cfg, str):
        if "(" in cfg or "=" in cfg:
            return _parse_call_form(cfg, block)
        return {"type": cfg}
    if isinstance(cfg, dict) and "type" in cfg:
        return dict(cfg)
    raise ValueError(
        f"{block} must be a built-in name (KeepKUses), a call with literal keywords "
        f"(KeepKUses(k=2)), or a mapping {{type: <name or dotted path>, <param>: <value>}}; "
        f"got {cfg!r}.")


def _parse_call_form(text: str, block: str) -> Dict[str, Any]:
    """Parse the call spelling ``Name(k=v, ...)`` into ``{"type": "Name", "k": v, ...}``.

    Uses :mod:`ast` and evaluates nothing: the callee must be a bare name and every
    argument a keyword whose value is a literal (int, float, str, bool, None). Anything
    else raises ``ValueError`` naming ``block`` and the accepted spellings, so a dotted
    path or an expression written in call form can never be executed.
    """
    import ast

    def refuse(why: str) -> ValueError:
        """The ``ValueError`` for a call form that cannot be accepted, naming the block and
        the accepted spellings."""
        return ValueError(
            f"{block}: {text!r} — {why}. Write a built-in as Name(k=v, ...) with literal "
            f"values, or a third-party class as a mapping {{type: pkg.mod.Cls, k: v}}.")

    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as e:
        raise refuse(f"not a call I can parse ({e.msg})") from None
    if not isinstance(node, ast.Call):
        raise refuse("not a call")
    if not isinstance(node.func, ast.Name):
        raise refuse("the callee must be a bare built-in name, not a dotted path or expression")
    if node.args:
        raise refuse("positional arguments are not allowed; name every parameter")
    out: Dict[str, Any] = {"type": node.func.id}
    for kw in node.keywords:
        if kw.arg is None:
            raise refuse("**kwargs is not allowed")
        if not isinstance(kw.value, ast.Constant) or not isinstance(kw.value.value, (int, float, str, bool, type(None))):
            raise refuse(f"parameter {kw.arg!r} must be a literal int, float, str, bool or None")
        out[kw.arg] = kw.value.value
    return out


def resolve_plugin_class(type_: str, *, base: Type[T], block: str) -> Type[T]:
    """Bare name -> the family's registered built-in; dotted path ->
    :func:`import_class` with ``base`` as the required ancestor."""
    if "." in type_:
        from dex_rl.utils.imports import import_class
        return import_class(type_, expected_base=base)
    family = _REGISTRY.get(base, {})
    cls = family.get(type_)
    if cls is None:
        raise ValueError(
            f"{block}: {type_!r} is not a registered {base.__name__}. Built-ins: "
            f"{sorted(family)}; a third-party class is named by its dotted path.")
    return cls


def build_plugin(cfg: Any, *, base: Type[T], default: Type[T], block: str) -> T:
    """Instantiate the ``base`` subclass ``cfg["type"]`` names with the rest of
    ``cfg`` as keyword arguments; ``None`` / ``{}`` -> ``default()``; a bare
    string is ``{"type": string}``.

    Args:
        cfg: The config block (``"Cls"``, ``{"type": "Cls", ...params}``) or None.
        base: The plugin family's ABC; the named class must subclass it.
        default: The class used when the block is absent.
        block: The block's config name, for error messages.
    """
    cfg = normalize_block(cfg, block)
    if cfg is None:
        return default()
    kwargs = dict(cfg)
    type_ = str(kwargs.pop("type"))
    cls = resolve_plugin_class(type_, base=base, block=block)
    # Check the kwargs against the signature BEFORE calling the constructor:
    # a missing or unknown key is a config mistake and says so, while a
    # TypeError raised inside the constructor body stays what it is.
    try:
        inspect.signature(cls).bind(**kwargs)
    except TypeError as e:
        accepted = [k for k in inspect.signature(cls).parameters if k != "self"]
        raise ValueError(f"{block}: {type_} takes {accepted}; {e}") from e
    return cls(**kwargs)


def _is_abstract(cls: type) -> bool:
    """True when ``cls`` still carries an abstract method. Read from the resolved attributes
    because ``__init_subclass__`` runs before ABCMeta fills ``__abstractmethods__``.
    """
    # ABCMeta fills ``__abstractmethods__`` only after ``__init_subclass__``
    # runs, so abstractness is detected on the resolved attributes.
    return any(getattr(getattr(cls, n, None), "__isabstractmethod__", False) for n in dir(cls))


def require_declarations(cls: type, base: type, names: tuple[str, ...], what: str) -> None:
    """``__init_subclass__`` helper: every instantiable subclass of ``base``
    must assign each of ``names`` in its own body (or an ancestor's, but not
    ``base``, which only annotates). Abstract intermediates may defer —
    ABCMeta fills ``__abstractmethods__`` after the hook runs, so abstractness
    is detected on the resolved attributes."""
    if _is_abstract(cls):
        return
    missing = [name for name in names
               if not any(name in klass.__dict__ for klass in cls.__mro__ if klass is not base)]
    if missing:
        raise TypeError(
            f"{cls.__name__} must declare {missing} ({what}). There is no default: "
            f"the construction-time composition check keys on these.")
