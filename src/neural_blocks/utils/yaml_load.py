"""YAML loader with `_include` cross-file inclusion + sibling-override merge.

Lets you compose graph YAMLs from a library of block presets:

    # configs/graphs/example.yaml
    graph:
      - _include: ../blocks/attn.yaml
        inputs: {x: stream}        # sibling keys override included defaults
        outputs: {embedding: stream}

A dict containing `_include: <path>` is replaced by the loaded file's
contents, with sibling keys at the same level winning over included ones.
Includes resolve relative to the file they appear in. Recursive — included
files can themselves contain `_include`.

Custom schemes can be registered via :func:`register_include_scheme` so that
``_include: myscheme:some/path.yaml`` resolves to an absolute path without
fragile ``../`` chains:

    register_include_scheme("myscheme", lambda p: BASE_DIR / p)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict

import yaml

# ---------------------------------------------------------------------------
# Custom scheme registry
# ---------------------------------------------------------------------------

_SCHEME_RESOLVERS: Dict[str, Callable[[str], Path]] = {}


def register_include_scheme(scheme: str, resolver: Callable[[str], Path]) -> None:
    """Register a custom scheme for ``_include`` paths.

    Once registered, ``_include: <scheme>:<path>`` resolves by calling
    ``resolver(path)`` rather than treating the string as a relative path.

    Example::

        register_include_scheme(
            "mylib",
            lambda p: Path(__file__).parent.parent / "configs" / p,
        )
        # _include: mylib:blocks/lstm.yaml  → <package_root>/configs/blocks/lstm.yaml

    Registration is global and immediate. Call once at package import time.
    """
    _SCHEME_RESOLVERS[scheme] = resolver


def _resolve_include_path(inc: str, base_dir: Path) -> Path:
    """Resolve an ``_include`` value to an absolute path.

    Checks registered schemes first; falls back to relative-path resolution.
    """
    scheme, _, rest = inc.partition(":")
    if rest and scheme in _SCHEME_RESOLVERS:
        return _SCHEME_RESOLVERS[scheme](rest).resolve()
    return (base_dir / inc).resolve()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def resolve_path(path: str) -> Path:
    """Resolve a path string, handling registered scheme prefixes (such as dexrl:).

    Use this to resolve scheme-based paths before passing them to load_yaml
    or other file-loading utilities.
    """
    return _resolve_include_path(path, Path("."))


def load_yaml(path: str | Path) -> Any:
    """Load a YAML file, resolving `_include` directives recursively."""
    p = Path(path).resolve()
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return _resolve(data, p.parent)


def resolve_includes(data: Any, base_dir: str | Path) -> Any:
    """Apply `_include` resolution to an already-loaded data structure.

    Used when YAML is loaded by another mechanism (e.g. Hydra) and we want
    to expand `_include` directives afterwards. `base_dir` anchors the
    relative include paths.
    """
    return _resolve(data, Path(base_dir).resolve())


def _resolve(node: Any, base_dir: Path) -> Any:
    if isinstance(node, dict):
        # Resolve children first, then handle _include at this level.
        resolved = {k: _resolve(v, base_dir) for k, v in node.items() if k != "_include"}
        if "_include" in node:
            inc_path = _resolve_include_path(node["_include"], base_dir)
            with open(inc_path) as f:
                included = yaml.safe_load(f)
            included = _resolve(included, inc_path.parent)
            if not isinstance(included, dict):
                raise ValueError(
                    f"_include target '{inc_path}' must be a mapping, got {type(included).__name__}"
                )
            # Sibling keys override included keys.
            return {**included, **resolved}
        return resolved
    if isinstance(node, list):
        return [_resolve(item, base_dir) for item in node]
    return node
