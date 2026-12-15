"""Dotted-path class import with a pre-instantiation type guard.

Shared by the optimizer (:mod:`dex_rl.utils.optim`) and LR-scheduler
(:mod:`dex_rl.utils.lr_scheduler`) factories so a config can name a torch
class directly (``type: torch.optim.SGD``) instead of being limited to a
hardcoded registry.

Safety: ``expected_base`` is validated against the *class object* before the
class is ever instantiated, so importing an unexpected ``type`` can never run
that class's constructor. Always pass ``expected_base`` (e.g.
``torch.optim.Optimizer``) so the import is scoped to the intended hierarchy.
"""
import importlib


def import_class(dotted_path: str, *, expected_base=None) -> type:
    """Import and return the class named by ``dotted_path`` (``'pkg.mod.Cls'``).

    Raises ``ValueError`` (never silently falls back) if the path is malformed,
    the module/attribute is missing, the target is not a class, or — when
    ``expected_base`` is given — the class is not a subclass of it. The
    subclass check runs on the class object, before any instantiation.
    ``expected_base`` may be a single class or a tuple of classes (any-of).
    """
    if not isinstance(dotted_path, str) or "." not in dotted_path:
        raise ValueError(
            f"invalid class path {dotted_path!r}; expected a dotted path like "
            "'torch.optim.Adam'")
    module_path, _, class_name = dotted_path.rpartition(".")
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as e:
        raise ValueError(f"cannot import module {module_path!r} for {dotted_path!r}: {e}") from e
    try:
        cls = getattr(module, class_name)
    except AttributeError as e:
        raise ValueError(f"{class_name!r} not found in module {module_path!r}") from e
    if not isinstance(cls, type):
        raise ValueError(
            f"{dotted_path!r} is not a class (got {type(cls).__name__})")
    if expected_base is not None and not issubclass(cls, expected_base):
        bases = expected_base if isinstance(expected_base, tuple) else (expected_base,)
        names = " or ".join(f"{b.__module__}.{b.__qualname__}" for b in bases)
        raise ValueError(
            f"{dotted_path!r} must be a subclass of {names}, "
            f"got {cls.__module__}.{cls.__qualname__}")
    return cls
