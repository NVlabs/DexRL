"""Config-named imports: resolve a dotted path, and check a class before anything constructs it.

dex_rl.utils.imports.import_class does the same for dex_rl's own config; this is a separate copy
because neural_blocks must not import dex_rl.
"""

from __future__ import annotations

import importlib
from typing import Any

import torch.nn as nn


def import_object(dotted_path: str) -> Any:
    """The object a dotted ``module.Name`` path names."""
    module_path, _, name = dotted_path.rpartition(".")
    if not module_path:
        raise ValueError(f"Invalid module_cls: '{dotted_path}'. Expected 'module.ClassName'.")
    module = importlib.import_module(module_path)
    if not hasattr(module, name):
        raise ValueError(f"module_cls '{dotted_path}': module {module_path!r} has no {name!r}")
    return getattr(module, name)


def check_module_class(dotted_path: str, obj: Any) -> type[nn.Module]:
    """``obj`` if it is an nn.Module subclass, else raise: called before construction, so a
    config naming any other class never runs its constructor. ``dotted_path`` is the
    ``module_cls`` value ``obj`` was resolved from, used only in the error message; it takes the
    object rather than re-resolving it because the loss resolves once and branches on the kind."""
    if not (isinstance(obj, type) and issubclass(obj, nn.Module)):
        raise TypeError(f"module_cls '{dotted_path}' must name an nn.Module subclass, got {obj!r}")
    return obj
