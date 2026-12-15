# dex_rl — modular RL for robotics foundation models
#
# Quick start:
#
#   from dex_rl import PPO, RolloutPolicy
#   from dex_rl import ComposedPolicy
#   from dex_rl import SlotBuffer, LocalCollector, TensorSpec
#
# ── Config schemes: dexrl: (repo configs), pkg: (installed package) ──
from importlib.util import find_spec as _find_spec
from pathlib import Path as _Path
from pathlib import PurePosixPath as _PurePosixPath

from dex_rl.config_data import config_root as _config_root
from neural_blocks.utils.yaml_load import register_include_scheme as _reg

_reg("dexrl", lambda p: _config_root() / p)


def _resolve_pkg_path(rest: str) -> _Path:
    """``pkg:<package>/<relpath>`` → ``<package dir>/<relpath>``.

    Lets a config point into another installed package's tree (dextrah's
    distillation assets) without importing that package here or hard-coding
    where it is checked out, so one path serves a laptop and a dex-scale
    rollout worker alike.

    Raises:
        ValueError: ``<relpath>`` has a leading ``/`` or a ``..`` segment, so it
            would leave the package directory; ``<package>`` is not an
            importable package (unknown name, or a plain module with no
            directory of its own); or it is a dotted name whose parent package
            fails to import — the import error is chained as the cause.
    """
    package, _, relpath = rest.partition("/")
    # ``base / relpath`` does not confine ``relpath``: an absolute segment
    # replaces the base and ``..`` climbs out of it.
    rel = _PurePosixPath(relpath)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(
            f"pkg:{rest}: <relpath> must stay inside the {package!r} package directory "
            "(no leading '/' and no '..' segment)"
        )
    try:
        spec = _find_spec(package) if package else None
    except ImportError as exc:
        # find_spec imports the parent of a dotted name; a broken parent (e.g.
        # a missing dependency) must not read as "unknown package".
        raise ValueError(f"pkg:{rest}: importing the parent package of {package!r} failed") from exc
    if spec is None or spec.submodule_search_locations is None:
        raise ValueError(
            f"pkg:{rest}: {package!r} is not an importable package "
            "(expected pkg:<package>/<relpath>)"
        )
    return _Path(next(iter(spec.submodule_search_locations))) / relpath


_reg("pkg", _resolve_pkg_path)
del _reg

# ── OmegaConf resolvers ───────────────────────────────────────────────
from omegaconf import OmegaConf as _OmegaConf


def _chunk_shape(chunk_size: int, width: int) -> list[int]:
    """Declare a prediction event, preserving the single-control vector interface."""
    if type(chunk_size) is not int or chunk_size < 1 or type(width) is not int or width < 1:
        raise ValueError("chunk_shape requires positive integer chunk_size and width")
    return [width] if chunk_size == 1 else [chunk_size, width]


if not _OmegaConf.has_resolver("chunk_shape"):
    _OmegaConf.register_new_resolver("chunk_shape", _chunk_shape)
if not _OmegaConf.has_resolver("eval"):
    _OmegaConf.register_new_resolver("eval", eval)
del _OmegaConf

# ── Core ─────────────────────────────────────────────────────────────
# ── Algorithms ───────────────────────────────────────────────────────
from dex_rl.algos.ppo import PPO, CriticConfig, PPOConfig

# ── Buffers ──────────────────────────────────────────────────────────
from dex_rl.buffers import SlotBuffer

# ── Collectors ───────────────────────────────────────────────────────
from dex_rl.collectors import LocalCollector

# ── Config ──────────────────────────────────────────────────────────
from dex_rl.config import TrainingRunConfig
from dex_rl.core.algorithm import Algorithm
from dex_rl.core.buffer import Buffer

# ── Utilities ────────────────────────────────────────────────────────
from dex_rl.core.losses import LossRegistry
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.types import RolloutRecord, TensorSpec, is_rnn_state_key, rnn_state_key
from dex_rl.models.critics.critic import Critic

# ── Models ───────────────────────────────────────────────────────────
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.checkpoint import CheckpointManager, make_log_dir
from dex_rl.utils.env import TrainingEnv
from dex_rl.utils.logger import (
    CompositeLogger,
    Logger,
    PrintLogger,
    TensorboardLogger,
    WandbLogger,
)
from dex_rl.utils.returns import compute_gae, normalize_advantages
from dex_rl.utils.reward_norm import RewardNormalizer
from dex_rl.utils.running_norm import RunningNorm, RunningNormDict

__all__ = [
    # Core
    "Algorithm", "Buffer",
    "TensorSpec", "RolloutRecord", "rnn_state_key", "is_rnn_state_key",
    # Buffers & collectors
    "SlotBuffer", "LocalCollector", "TrainingEnv",
    # Algorithms
    "PPO", "PPOConfig", "CriticConfig", "Critic",
    "RolloutPolicy",
    # Graph-backed policy
    "ComposedPolicy",
    # Config
    "TrainingRunConfig",
    # Utilities
    "LossRegistry",
    "Logger", "PrintLogger", "TensorboardLogger", "WandbLogger", "CompositeLogger",
    "CheckpointManager", "make_log_dir",
    "RunningNorm", "RunningNormDict", "RewardNormalizer",
    "compute_gae", "normalize_advantages",
]
