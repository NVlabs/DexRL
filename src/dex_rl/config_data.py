"""Location of dex-rl's config tree: ``configs/`` at the root of its source checkout."""

from __future__ import annotations

from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent
# dex-rl is installed from its checkout, where dex_rl sits at <checkout>/src/dex_rl beside the
# repo-root configs/. Only a package under src/ looks there, so an install elsewhere cannot pick
# up an unrelated configs/ two levels up.
_CHECKOUT_CONFIGS = _PACKAGE_DIR.parents[1] / "configs"


def config_root() -> Path:
    """The checkout's ``configs/``; raise when dex_rl is not running from its source checkout."""
    if _PACKAGE_DIR.parent.name != "src":
        raise FileNotFoundError(
            f"dex-rl reads its configs from its source checkout, but dex_rl at {_PACKAGE_DIR} "
            "is not under a checkout's src/; install dex-rl from a checkout "
            "(pip install -e <dex-rl>)"
        )
    if not _CHECKOUT_CONFIGS.is_dir():
        raise FileNotFoundError(
            f"dex-rl reads its configs from {_CHECKOUT_CONFIGS}, which this checkout does not have"
        )
    return _CHECKOUT_CONFIGS
