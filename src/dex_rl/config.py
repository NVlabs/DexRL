"""Top-level experiment configuration.

``TrainingRunConfig`` is the canonical schema for a training experiment.
Every config source — the dex-rl YAML loader or plain Python — produces a
dict matching this shape.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from dex_rl.core.types import CRITIC_OBS_KEY, is_int_at_least
from dex_rl.utils.normalization import resolve_raw_observation_clip

if TYPE_CHECKING:
    from dex_rl.utils.env import EnvInfo


def _dataclass_field_names(cls: type) -> set[str]:
    """Return the declared configuration keys for a dataclass type."""
    return {item.name for item in fields(cls)}


def _coerce_optional_vector3(
    value: tuple[float, float, float] | list[float] | None,
    *,
    name: str,
) -> tuple[float, float, float] | None:
    """Validate an optional XYZ triple from YAML and return it as a float tuple.

    ``None`` passes through; anything but three finite non-bool reals raises with
    ``name`` (the config path) in the message.
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise TypeError(f"{name} must be null or a three-element list, got {value!r}")
    result: list[float] = []
    for component in value:
        if isinstance(component, bool) or not isinstance(component, Real):
            raise TypeError(f"{name} entries must be real numbers, got {component!r}")
        component = float(component)
        if not math.isfinite(component):
            raise ValueError(f"{name} entries must be finite, got {component!r}")
        result.append(component)
    return (result[0], result[1], result[2])


@dataclass(frozen=True)
class EvaluationObservationVideoConfig:
    """Observation-tensor video settings owned by the host recorder."""

    recorder_type: str | None = None
    render_every_step: bool = False
    num_envs_to_record: int = 3
    modality_priority: list[str] = field(default_factory=lambda: ["rgb", "depth", "albedo", "mask"])
    image_keys: list[str] | None = None
    reward_component_keys: list[str] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.render_every_step, bool):
            raise TypeError("evaluation.video.observations.render_every_step must be a boolean")
        if self.recorder_type is not None and (
            not isinstance(self.recorder_type, str) or "." not in self.recorder_type
        ):
            raise ValueError(
                "evaluation.video.observations.recorder_type must be null or a dotted class path, "
                f"got {self.recorder_type!r}"
            )
        if isinstance(self.num_envs_to_record, bool) or not isinstance(
            self.num_envs_to_record, int
        ):
            raise TypeError(
                "evaluation.video.observations.num_envs_to_record must be an integer, "
                f"got {self.num_envs_to_record!r}"
            )
        if self.num_envs_to_record <= 0:
            raise ValueError(
                "evaluation.video.observations.num_envs_to_record must be positive, "
                f"got {self.num_envs_to_record}"
            )
        for name in ("modality_priority", "image_keys", "reward_component_keys"):
            value = getattr(self, name)
            if value is None and name != "modality_priority":
                continue
            if not isinstance(value, list) or any(
                not isinstance(item, str) or not item for item in value
            ):
                raise TypeError(
                    f"evaluation.video.observations.{name} must be a list of non-empty strings"
                )
        if not self.modality_priority and self.image_keys is None:
            raise ValueError(
                "evaluation.video.observations.modality_priority must not be empty "
                "when image_keys is not set"
            )

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any] | EvaluationObservationVideoConfig,
    ) -> EvaluationObservationVideoConfig:
        """Build and validate observation-video settings."""
        if isinstance(cfg, cls):
            return cfg
        if not isinstance(cfg, dict):
            raise TypeError(
                f"evaluation.video.observations must be a mapping, got {type(cfg).__name__}"
            )
        unexpected = sorted(set(cfg) - _dataclass_field_names(cls))
        if unexpected:
            raise TypeError(f"evaluation.video.observations has unexpected field(s): {unexpected}")
        return cls(**cfg)


@dataclass(frozen=True)
class EvaluationViewportVideoConfig:
    """Optional overrides for the host environment's viewport configuration."""

    resolution: tuple[int, int] | None = None
    origin_type: Literal["world", "env"] | None = None
    env_index: int | None = None
    eye: tuple[float, float, float] | None = None
    lookat: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.resolution is not None:
            if not isinstance(self.resolution, (list, tuple)) or len(self.resolution) != 2:
                raise TypeError(
                    "evaluation.video.viewport.resolution must be null or [width, height], "
                    f"got {self.resolution!r}"
                )
            width, height = self.resolution
            if any(
                isinstance(value, bool) or not isinstance(value, int) for value in (width, height)
            ):
                raise TypeError(
                    "evaluation.video.viewport.resolution entries must be integers, "
                    f"got {self.resolution!r}"
                )
            if width <= 0 or height <= 0:
                raise ValueError(
                    "evaluation.video.viewport.resolution entries must be positive, "
                    f"got {self.resolution!r}"
                )
            object.__setattr__(self, "resolution", (width, height))
        if self.origin_type not in (None, "world", "env"):
            raise ValueError(
                "evaluation.video.viewport.origin_type must be null, 'world', or 'env', "
                f"got {self.origin_type!r}"
            )
        if self.env_index is not None:
            if isinstance(self.env_index, bool) or not isinstance(self.env_index, int):
                raise TypeError(
                    "evaluation.video.viewport.env_index must be null or an integer, "
                    f"got {self.env_index!r}"
                )
            if self.env_index < 0:
                raise ValueError(
                    "evaluation.video.viewport.env_index must be non-negative, "
                    f"got {self.env_index}"
                )
        if self.origin_type == "world" and self.env_index is not None:
            raise ValueError(
                "evaluation.video.viewport.env_index is only valid with origin_type='env'"
            )
        object.__setattr__(
            self,
            "eye",
            _coerce_optional_vector3(self.eye, name="evaluation.video.viewport.eye"),
        )
        object.__setattr__(
            self,
            "lookat",
            _coerce_optional_vector3(self.lookat, name="evaluation.video.viewport.lookat"),
        )

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any] | EvaluationViewportVideoConfig,
    ) -> EvaluationViewportVideoConfig:
        """Build and validate viewport-video settings."""
        if isinstance(cfg, cls):
            return cfg
        if not isinstance(cfg, dict):
            raise TypeError(
                f"evaluation.video.viewport must be a mapping, got {type(cfg).__name__}"
            )
        unexpected = sorted(set(cfg) - _dataclass_field_names(cls))
        if unexpected:
            raise TypeError(f"evaluation.video.viewport has unexpected field(s): {unexpected}")
        return cls(**cfg)


@dataclass(frozen=True)
class EvaluationVideoConfig:
    """Video captured from each scheduled evaluation segment."""

    enabled: bool = False
    type: Literal["observations", "viewport"] = "observations"
    num_timesteps_to_record: int = -1
    upload_to_wandb: bool = True
    observations: EvaluationObservationVideoConfig = field(
        default_factory=EvaluationObservationVideoConfig
    )
    viewport: EvaluationViewportVideoConfig = field(default_factory=EvaluationViewportVideoConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError(f"evaluation.video.enabled must be a boolean, got {self.enabled!r}")
        if self.type not in ("observations", "viewport"):
            raise ValueError(
                f"evaluation.video.type must be 'observations' or 'viewport', got {self.type!r}"
            )
        if isinstance(self.num_timesteps_to_record, bool) or not isinstance(
            self.num_timesteps_to_record, int
        ):
            raise TypeError(
                "evaluation.video.num_timesteps_to_record must be an integer, "
                f"got {self.num_timesteps_to_record!r}"
            )
        if self.num_timesteps_to_record == 0 or self.num_timesteps_to_record < -1:
            raise ValueError(
                "evaluation.video.num_timesteps_to_record must be -1 or a positive "
                f"integer, got {self.num_timesteps_to_record!r}"
            )
        if not isinstance(self.upload_to_wandb, bool):
            raise TypeError(
                f"evaluation.video.upload_to_wandb must be a boolean, got {self.upload_to_wandb!r}"
            )
        if not isinstance(self.observations, EvaluationObservationVideoConfig):
            object.__setattr__(
                self,
                "observations",
                EvaluationObservationVideoConfig.from_dict(self.observations),
            )
        if not isinstance(self.viewport, EvaluationViewportVideoConfig):
            object.__setattr__(
                self,
                "viewport",
                EvaluationViewportVideoConfig.from_dict(self.viewport),
            )

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any] | EvaluationVideoConfig,
    ) -> EvaluationVideoConfig:
        """Build and validate evaluation-video configuration."""
        if isinstance(cfg, cls):
            return cfg
        if not isinstance(cfg, dict):
            raise TypeError(f"evaluation.video must be a mapping, got {type(cfg).__name__}")
        unexpected = sorted(set(cfg) - _dataclass_field_names(cls))
        if unexpected:
            raise TypeError(f"evaluation.video has unexpected field(s): {unexpected}")
        values = dict(cfg)
        if "observations" in values:
            values["observations"] = EvaluationObservationVideoConfig.from_dict(
                values["observations"]
            )
        if "viewport" in values:
            values["viewport"] = EvaluationViewportVideoConfig.from_dict(values["viewport"])
        return cls(**values)


@dataclass(frozen=True)
class EarlyStopGateConfig:
    """A training-log metric that must reach ``min`` before evaluations count."""

    metric: str
    min: float

    def __post_init__(self) -> None:
        if not isinstance(self.metric, str) or not self.metric:
            raise TypeError(
                f"evaluation.early_stop.gate.metric must be a non-empty string, got {self.metric!r}"
            )
        if isinstance(self.min, bool) or not isinstance(self.min, Real) or not math.isfinite(self.min):
            raise TypeError(
                f"evaluation.early_stop.gate.min must be a finite real number, got {self.min!r}"
            )
        object.__setattr__(self, "min", float(self.min))

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | EarlyStopGateConfig) -> EarlyStopGateConfig:
        """Build from the YAML ``gate`` mapping; unknown fields raise and instances pass through."""
        if isinstance(cfg, cls):
            return cfg
        if not isinstance(cfg, dict):
            raise TypeError(
                f"evaluation.early_stop.gate must be a mapping, got {type(cfg).__name__}"
            )
        unexpected = sorted(set(cfg) - _dataclass_field_names(cls))
        if unexpected:
            raise TypeError(f"evaluation.early_stop.gate has unexpected field(s): {unexpected}")
        return cls(**cfg)


@dataclass(frozen=True)
class EarlyStopConfig:
    """Stop a run once its deterministic evaluation metric has plateaued.

    After each evaluation past ``min_updates`` (and past the ``gate``, when one
    is set) the metric's value joins a history. The run stops once
    ``patience_evals`` evaluations have passed since the history first came
    within ``min_gain`` of its best — no evaluation in that stretch improved on
    the best by more than ``min_gain``. Window gain, not per-evaluation
    improvement, so a slow steady climb keeps training. Evaluations before
    the gate opens are not recorded: success against a moving curriculum is
    not a plateau.
    """

    metric: str
    patience_evals: int
    min_gain: float
    min_updates: int = 0
    gate: EarlyStopGateConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.metric, str) or not self.metric:
            raise TypeError(
                f"evaluation.early_stop.metric must be a non-empty string, got {self.metric!r}"
            )
        for name, minimum in (("patience_evals", 2), ("min_updates", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"evaluation.early_stop.{name} must be an integer, got {value!r}")
            if value < minimum:
                raise ValueError(f"evaluation.early_stop.{name} must be >= {minimum}, got {value}")
        if isinstance(self.min_gain, bool) or not isinstance(self.min_gain, Real):
            raise TypeError(
                f"evaluation.early_stop.min_gain must be a real number, got {self.min_gain!r}"
            )
        if not math.isfinite(self.min_gain) or self.min_gain <= 0.0:
            raise ValueError(
                f"evaluation.early_stop.min_gain must be finite and positive, got {self.min_gain}"
            )
        object.__setattr__(self, "min_gain", float(self.min_gain))
        if self.gate is not None and not isinstance(self.gate, EarlyStopGateConfig):
            object.__setattr__(self, "gate", EarlyStopGateConfig.from_dict(self.gate))

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | EarlyStopConfig) -> EarlyStopConfig:
        """Build from the ``evaluation.early_stop`` mapping; unknown fields raise.

        Instances pass through; a nested ``gate`` mapping is parsed first so its errors
        name the gate path. Leave the block out entirely to disable early stopping.
        """
        if isinstance(cfg, cls):
            return cfg
        if not isinstance(cfg, dict):
            raise TypeError(
                "evaluation.early_stop must be a mapping; leave it out to disable it, "
                f"got {type(cfg).__name__}"
            )
        unexpected = sorted(set(cfg) - _dataclass_field_names(cls))
        if unexpected:
            raise TypeError(f"evaluation.early_stop has unexpected field(s): {unexpected}")
        values = dict(cfg)
        if values.get("gate") is not None:
            values["gate"] = EarlyStopGateConfig.from_dict(values["gate"])
        return cls(**values)


@dataclass(frozen=True)
class EvaluationConfig:
    """Periodic in-distribution evaluation expressed in episode lengths."""

    enabled: bool = False
    frequency_episodes: float = 2.0
    duration_episodes: float = 1.0
    early_episodes: list[float] = field(default_factory=list)
    video: EvaluationVideoConfig = field(default_factory=EvaluationVideoConfig)
    #: Plateau-based stop on the evaluation metric; absent = train to the budget.
    early_stop: EarlyStopConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError(f"evaluation.enabled must be a boolean, got {self.enabled!r}")
        for name in ("frequency_episodes", "duration_episodes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"evaluation.{name} must be a real number, got {value!r}")
            value = float(value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"evaluation.{name} must be finite and positive, got {value}")
            object.__setattr__(self, name, value)
        if not isinstance(self.early_episodes, list):
            raise TypeError("evaluation.early_episodes must be a list of positive real numbers")
        normalized_early_episodes: list[float] = []
        for episodes in self.early_episodes:
            if isinstance(episodes, bool) or not isinstance(episodes, Real):
                raise TypeError(
                    "evaluation.early_episodes must be a list of positive real numbers, "
                    f"got entry {episodes!r}"
                )
            episodes = float(episodes)
            if not math.isfinite(episodes) or episodes <= 0.0:
                raise ValueError(
                    f"evaluation.early_episodes entries must be finite and positive, got {episodes}"
                )
            normalized_early_episodes.append(episodes)
        object.__setattr__(self, "early_episodes", sorted(set(normalized_early_episodes)))
        if not isinstance(self.video, EvaluationVideoConfig):
            object.__setattr__(
                self,
                "video",
                EvaluationVideoConfig.from_dict(self.video),
            )
        if self.video.enabled and not self.enabled:
            raise ValueError("evaluation.video.enabled=true requires evaluation.enabled=true")
        if self.early_stop is not None and not isinstance(self.early_stop, EarlyStopConfig):
            object.__setattr__(self, "early_stop", EarlyStopConfig.from_dict(self.early_stop))
        if self.early_stop is not None and not self.enabled:
            raise ValueError("evaluation.early_stop requires evaluation.enabled=true")

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any] | EvaluationConfig,
    ) -> EvaluationConfig:
        """Build and validate an evaluation schedule from config data."""
        if isinstance(cfg, cls):
            return cfg
        if not isinstance(cfg, dict):
            raise TypeError(
                "evaluation must be a mapping; use evaluation.enabled=false to disable it, "
                f"got {type(cfg).__name__}"
            )
        unexpected = sorted(set(cfg) - _dataclass_field_names(cls))
        if unexpected:
            raise TypeError(f"evaluation has unexpected field(s): {unexpected}")
        values = dict(cfg)
        if "video" in values:
            values["video"] = EvaluationVideoConfig.from_dict(values["video"])
        if values.get("early_stop") is not None:
            values["early_stop"] = EarlyStopConfig.from_dict(values["early_stop"])
        return cls(**values)


@dataclass(frozen=True)
class ResolvedEvaluationSchedule:
    """Environment-step schedule derived from episode-length configuration."""

    frequency_steps: int
    duration_steps: int
    early_steps: tuple[int, ...]
    rollout_horizon: int
    episode_length_steps: int

    @classmethod
    def from_config(
        cls,
        config: EvaluationConfig,
        *,
        episode_length_steps: int,
        rollout_horizon: int,
    ) -> ResolvedEvaluationSchedule:
        """Resolve episode-length multiples into exact per-environment step counts."""
        if not config.enabled:
            raise ValueError("Cannot resolve a disabled evaluation configuration")
        for name, value in (
            ("episode_length_steps", episode_length_steps),
            ("rollout_horizon", rollout_horizon),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer, got {value!r}")
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")

        frequency_steps = cls._episodes_to_steps(
            config.frequency_episodes,
            episode_length_steps,
            name="evaluation.frequency_episodes",
        )
        duration_steps = cls._episodes_to_steps(
            config.duration_episodes,
            episode_length_steps,
            name="evaluation.duration_episodes",
        )
        if frequency_steps < rollout_horizon:
            raise ValueError(
                "evaluation.frequency_episodes must span at least one rollout horizon: "
                f"resolved {frequency_steps} steps < rollout_horizon={rollout_horizon}"
            )
        early_steps = tuple(
            cls._episodes_to_steps(
                episodes,
                episode_length_steps,
                name="evaluation.early_episodes",
            )
            for episodes in config.early_episodes
        )
        return cls(
            frequency_steps=frequency_steps,
            duration_steps=duration_steps,
            early_steps=early_steps,
            rollout_horizon=rollout_horizon,
            episode_length_steps=episode_length_steps,
        )

    @staticmethod
    def _episodes_to_steps(episodes: float, episode_length_steps: int, *, name: str) -> int:
        """Convert an episode count to per-env steps, requiring an exact positive integer.

        A fractional result would misalign evaluations with episode boundaries, so it
        raises naming ``name`` instead of rounding.
        """
        exact_steps = episodes * episode_length_steps
        steps = round(exact_steps)
        if not math.isclose(exact_steps, steps, rel_tol=0.0, abs_tol=1.0e-6):
            raise ValueError(
                f"{name}={episodes:g} does not map to an integer number of environment "
                f"steps for episode_length_steps={episode_length_steps}; got {exact_steps:g} steps"
            )
        if steps <= 0:
            raise ValueError(f"{name} must resolve to at least one environment step")
        return steps

    @property
    def frequency_episodes(self) -> float:
        """Resolved periodic cadence in episode lengths."""
        return self.frequency_steps / self.episode_length_steps

    @property
    def duration_episodes(self) -> float:
        """Resolved evaluation duration in episode lengths."""
        return self.duration_steps / self.episode_length_steps

    def is_scheduled(self, completed_epoch: int) -> bool:
        """Return whether an evaluation follows the completed training epoch."""
        if completed_epoch <= 0:
            return False
        previous_steps = (completed_epoch - 1) * self.rollout_horizon
        completed_steps = completed_epoch * self.rollout_horizon
        periodic = completed_steps // self.frequency_steps > previous_steps // self.frequency_steps
        early = any(previous_steps < step <= completed_steps for step in self.early_steps)
        return periodic or early

    def count_through(self, completed_epoch: int) -> int:
        """Count unique evaluations scheduled through a training epoch."""
        if completed_epoch <= 0:
            return 0
        completed_steps = completed_epoch * self.rollout_horizon
        periodic_count = completed_steps // self.frequency_steps
        early_epochs = {
            (step + self.rollout_horizon - 1) // self.rollout_horizon
            for step in self.early_steps
            if step <= completed_steps
        }
        nonperiodic_early_count = sum(not self._periodic_at_epoch(epoch) for epoch in early_epochs)
        return periodic_count + nonperiodic_early_count

    def _periodic_at_epoch(self, epoch: int) -> bool:
        """Whether ``epoch``'s step span crosses a ``frequency_steps`` multiple (periodic fire)."""
        previous_steps = (epoch - 1) * self.rollout_horizon
        completed_steps = epoch * self.rollout_horizon
        return completed_steps // self.frequency_steps > previous_steps // self.frequency_steps


def default_evaluation_config() -> EvaluationConfig:
    """Return the opt-in, episode-aligned evaluation defaults."""
    return EvaluationConfig()



def _optional_positive_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    if not is_int_at_least(value, 1):
        raise ValueError(f"{name} must be a positive non-bool int or null, got {value!r}")
    return value


def _algo_num_updates(cfg: dict[str, Any]) -> int:
    """Training-loop length, read from the algorithm that spends it.

    The budget is algorithm-specific — the same task trains PPO and DAgger for
    different numbers of updates — so ``num_updates`` lives in ``algo_cfg`` and
    the loop length derives from it rather than being declared twice.
    """
    algo_cfg = cfg.get("algo_cfg") or {}
    if "num_updates" in cfg:
        raise ValueError(
            "top-level 'num_updates' is no longer read. The training budget is "
            "algorithm-specific, so declare it as algo_cfg.num_updates (it is "
            "also the default LR-schedule horizon); set an explicit ramp under "
            "algo_cfg.lr_scheduler.num_updates only when it should differ."
        )
    return int(algo_cfg.get("num_updates", 10_000))

# Top-level blocks that were renamed. A stale key must fail loud here — the
# top-level parse — not vanish: ``privileged_critic`` was the block's name for
# the role the critic plays; the class stayed ``Critic``.
RENAMED_TOP_LEVEL_KEYS = {"privileged_critic": "critic", "asymmetric_critic": "critic"}


def _reject_renamed_top_level(cfg: dict) -> None:
    """Raise naming each stale key in :data:`RENAMED_TOP_LEVEL_KEYS` and its replacement."""
    stale = [k for k in RENAMED_TOP_LEVEL_KEYS if k in cfg]
    if stale:
        raise ValueError(
            "; ".join(f"top-level config key {k!r} was renamed to {RENAMED_TOP_LEVEL_KEYS[k]!r}"
                      for k in stale) + " — update the config.")


def _check_state_obs_keys(value: Any) -> list[str]:
    """``value`` as the distinct key names a ``state_obs_keys`` declaration must hold.

    Env membership and shapes are checked in ``resolve_env_info``; here a scalar, an
    empty list, a nested list or a repeated key dies at construction (the graph's
    concat consumes each key once; a repeat would be summed twice).
    """
    if not isinstance(value, list) or not value or not all(isinstance(k, str) for k in value):
        raise ValueError(
            f"state_obs_keys must be a non-empty list of policy obs key names (str), got {value!r}")
    repeated = sorted(k for k, count in Counter(value).items() if count > 1)
    if repeated:
        raise ValueError(
            f"state_obs_keys lists {repeated} more than once; each key contributes its "
            f"width once, got {value!r}")
    return list(value)


@dataclass
class TrainingRunConfig:
    """Canonical configuration for a training experiment.

    Supports both PPO and DAgger. After creating the env, call
    ``set_env_info(EnvInfo.from_env(env))`` then ``resolve_env_info()``
    to inject runtime dimensions.

    Build from a dex-rl YAML::

        cfg = load_dex_rl_cfg(task_id=task_id, algorithm="ppo")
        exp = TrainingRunConfig.from_dex_rl_cfg(cfg, task_id=task_id, ...)

    Or directly from a dict::

        exp = TrainingRunConfig(**data)
    """

    #: Fields whose value is a property of the launch — how many environments a
    #: process runs, on which device — rather than of the experiment. A snapshot
    #: keeps their authored form (``${num_envs}`` stays an expression, a literal
    #: appears once) and records the concrete value under ``runtime.resolved``;
    #: no loader reads that record: a resumed or replayed run resolves them again
    #: from its own launch. Network shapes are experiment facts and stay concrete.
    LAUNCH_SCOPED_FIELDS = ("num_envs", "device", "buffer.capacity_slots", "buffer.batch_slots")

    # Identity / lifecycle.  Defaults are placeholders so this class is
    # subclassable (Python dataclasses don't allow defaults-before-required
    # inheritance) — :meth:`from_dex_rl_cfg` always sets them explicitly
    # at runtime, and subclasses override via their
    # own from_args.
    experiment_name: str = "dex_rl"
    task: str = ""
    num_envs: int = 4096
    device: str = "cuda"
    rollout_horizon: int = 32
    num_updates: int = 10_000
    save_interval: int = 50
    # Opt-in transition-threshold checkpoint cadence; None keeps the update-period cadence.
    save_interval_transitions: int | None = None
    seed: int = 42
    save_best_after: int = 100
    # Newest periodic ``last_*.pth`` to keep (older pruned; ``best_*`` always
    # kept). 0 = keep all. Default 1 to bound run-dir ephemeral storage.
    save_keep_last: int = 1
    # Default is "save latest only" — periodic upload of ``latest_*.pth``
    # to wandb on the ``save_interval`` cadence. ``save_best=True`` opts
    # into ALSO tracking the peak-reward checkpoint as ``best_*.pth``,
    # uploaded whenever the rolling reward improves past
    # ``save_best_after``. Off by default because ``best_*.pth`` on
    # ADR-curriculum runs anchors to the trivial-difficulty opening
    # (peak reward sits there before randomization ramps up), which is
    # the wrong policy to deploy or distill from. Opt in for non-
    # curriculum runs where peak reward = peak competence.
    save_best: bool = False
    # Best-checkpoint selector. dict → declarative spec consumed by
    # ``BestCheckpointPolicy.from_dict`` (preferred — no import side
    # effects). str → registered name via ``register_best_selector``
    # (escape hatch for selectors that need real Python). None →
    # highest-mean-reward global best. Only used when ``save_best=True``.
    best_selector: "str | dict | None" = None
    clip_actions: float | None = None
    clip_observations: float | None = None
    pack_policy_obs: bool = False
    algorithm: str = "ppo"
    # Optional early-stopping threshold on mean episode reward.  Training
    # halts once ``collector.mean_episode_reward >= score_to_win``.
    # ``None`` (default) = run for full ``num_updates``.  Mirrors the
    # rl_games ``score_to_win`` knob — pass a finite target to enable.
    score_to_win: float | None = None
    # Opt-in in-distribution evaluation schedule.
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    # Optional host-owned population-based-training settings. Dex-rl keeps
    # this section opaque: the training host constructs a TrainingController
    # from it, while the canonical config preserves it for metadata and
    # checkpoint-restart reproducibility.
    pbt: dict[str, Any] | None = None

    # Nested config sections
    policy: dict[str, Any] = field(default_factory=dict)
    algo_cfg: dict[str, Any] = field(default_factory=dict)
    buffer: dict[str, Any] = field(default_factory=dict)
    """The host's buffer MECHANISM — ``capacity_slots`` (a multiple of ``num_envs``;
    one round = one horizon from every env = ``num_envs`` slots, and
    ``capacity_slots == num_envs`` is lockstep; on-policy configs write
    ``${num_envs}``), ``batch_slots`` (slots consumed per ``acquire()``,
    whole-horizon algorithms only) and ``learner_read`` (``zero_copy`` locally).
    ``window_mode`` selects the replay layout under either host; dex_scale
    reads it after applying YAML overrides but sizes its pool through ``PerNode``.
    Replay rules — ``sampling``, ``retention``, ``flow_control``,
    ``min_complete_slots`` — belong to the algorithm and live in
    ``algo_cfg.replay``, read identically under every host."""
    critic: dict[str, Any] | None = None
    # State-action critic ensemble for off-policy algorithms (SAC / TD3).
    # Resolved through OmegaConf alongside ``policy`` so its graph can
    # interpolate runtime dims and declare ``???`` obs shapes.
    q_critic: dict[str, Any] | None = None

    obs_groups: dict[str, Any] | None = None

    # YAML ``env:`` block.  Each key is forwarded to the Isaac Lab env_cfg
    # dataclass via ``apply_overrides`` (same mechanism as the CLI's
    # ``env.foo=bar`` overrides).
    env: dict[str, Any] | None = None

    # Bare ``key=value`` tokens for the task's own config parser (Isaac Lab's preset
    # selectors, e.g. ``physics=newton_mjwarp`` / ``renderer=isaacsim_rtx``), handed to
    # ``parse_env_cfg(overrides=)`` unchanged by ``parse_isaac_env_cfg`` and recorded
    # here; dex-rl interprets none of them (``utils/dex_rl_cfg.TASK_OVERRIDES_KEY``).
    task_overrides: list[str] = field(default_factory=list)

    # Flat state keys whose widths form ``${state_obs_dim}``, for a multi-modal
    # student whose non-state keys are not all vision keys. None (also what a
    # recorded run config writes for an undeclared list) selects the complement
    # rule: every policy key outside ``algo_cfg.vision_obs_keys``.
    state_obs_keys: list[str] | None = None

    # DAgger-specific
    teacher_ckpt: str | None = None
    embedding: dict[str, Any] | None = None

    # Warm-start source from another run: policy-only by default.
    # init_components selects other model state; applied by assemble_algorithm.
    # A host's full-state resume of the run's own checkpoint runs after
    # assembly and overwrites the warm start.
    init_policy_ckpt: str | None = None
    init_components: list[str] | None = None

    # Plasticity lever for a warm start or explicit PPO checkpoint resume:
    # ``{"shrink": 1.0, "noise_std": 0.0, "unpin_log_std": false, "seed": 0,
    # "modules": null}``. Shrink-and-perturb (Ash & Adams 2020) on every
    # policy parameter outside the normalizers and the free log-sigma vector:
    # ``theta <- shrink * theta + noise_std * eps`` with ``eps`` drawn from one
    # seeded generator so every DDP rank applies the same perturbation.
    # ``unpin_log_std`` pulls a free log-sigma vector that sits on or beyond
    # its head's ``log_std_bounds`` just inside them to restore a useful
    # gradient. ``modules`` restricts
    # shrink/noise to parameters whose name contains one of the substrings.
    # Perturbs policy parameters including its internal value head; a separate critic
    # and sigma-producing parameters stay unchanged. Applied only at startup.
    init_policy_perturb: dict[str, Any] | None = None

    # Env-derived metadata.  Populated by :meth:`set_env_info`; consumed
    # by :meth:`resolve_env_info` to inject runtime dims into nested
    # configs.  Never persisted to YAML — stripped by ``to_dict``.
    env_info: EnvInfo | None = field(default=None, repr=False)

    # Runtime schedule derived from evaluation seconds and live env timing.
    _evaluation_schedule: ResolvedEvaluationSchedule | None = field(default=None, repr=False)

    # Raw YAML retained for downstream re-reads (e.g. a ``logging:``
    # block consumed by the script after the dataclass is built).
    # Populated by :meth:`from_yaml_file`; empty on the dex-rl
    # gym-spec / ``--config_path`` paths.  Stripped by ``to_dict``.
    _yaml: dict[str, Any] = field(default_factory=dict, repr=False)

    #: Authored form of every launch-scoped ``buffer`` key that was written as an
    #: interpolation (``capacity_slots: ${num_envs}``), captured by
    #: :meth:`resolve_env_info` before it resolves them. ``to_dict`` prints the
    #: expression at the field and the concrete value under ``runtime.resolved``.
    _authored_launch_scoped: dict[str, Any] = field(default_factory=dict, repr=False)


    def _resolve_algorithm_defaults(self) -> None:
        """Fill ``algo_cfg.replay`` (and ``planner`` for whole-horizon algorithms)
        from the algorithm's ``REPLAY_DEFAULTS`` at construction, so every snapshot
        of this config — ``to_dict()`` for ``dex_rl_exp.yaml``, dextrah's
        ``agent_cfg.yaml``, W&B — carries the rules in force whatever the host's
        construction order. An algorithm that is not registered yet resolves the
        same block in its constructor instead."""
        from dex_rl.algos.registry import ALGORITHMS

        entry = ALGORITHMS.get(self.algorithm)
        if entry is None or entry.cls is None:
            return
        algo_cfg = self.algo_cfg
        from dex_rl.algos.ppo.config import UpdateBlockConfig, reject_renamed_keys

        if entry.cls.CONFIG_CLASS is not None and issubclass(entry.cls.CONFIG_CLASS, UpdateBlockConfig):
            # Consume saved update-block keys before validating or snapshotting.
            reject_renamed_keys(algo_cfg, "algo_cfg")
            if self.critic is not None:
                reject_renamed_keys(self.critic, "critic")
        algo_cfg["replay"] = entry.cls.resolve_replay_config(algo_cfg.get("replay"))
        if entry.cls.consumer_granularity == "slot":
            algo_cfg["planner"] = algo_cfg.get("planner") or entry.cls.PLANNER_DEFAULT
        # A key nothing reads is a typo (a YAML's or an override's created block):
        # the algorithm owns its surface, so it is the one that refuses it.
        entry.cls.validate_config_keys(algo_cfg, variant_keys=entry.variant_keys)

    def __post_init__(self) -> None:
        if not isinstance(self.evaluation, EvaluationConfig):
            self.evaluation = EvaluationConfig.from_dict(self.evaluation)
        if self.state_obs_keys is not None:
            self.state_obs_keys = _check_state_obs_keys(self.state_obs_keys)
        self._resolve_algorithm_defaults()   # every snapshot of this config carries the rules in force

    @classmethod
    def from_args(
        cls,
        args: argparse.Namespace,
        extra_args: list[str],
    ) -> TrainingRunConfig:
        """Build a TrainingRunConfig from parsed CLI args.

        Two ways to point at the dex-rl YAML:

        1. ``--config_path /path/to/dex_rl_*_cfg.yaml`` — direct path,
           bypasses gym-spec lookup.  Useful for ad-hoc experiments.
        2. ``--task <id>`` (default) — resolves the YAML via the
           ``dex_rl_entry_point_cfg`` / ``dex_rl_dagger_entry_point_cfg``
           / ``dex_rl_dagger_state_entry_point_cfg`` kwarg on the gym
           spec, populated by the matching ``configs/<task>/`` package
           (see ``configs/README.md``).
        """
        from dex_rl.algos.registry import get_algorithm_config_family
        from dex_rl.utils.dex_rl_cfg import (
            load_dex_rl_cfg,
            resolve_dex_rl_entry_point,
        )

        task_id = args.task
        algorithm = args.algorithm
        config_family = get_algorithm_config_family(algorithm)
        modality = getattr(args, "distill_modality", "vision")
        cli_path = getattr(args, "config_path", None)

        if cli_path is not None:
            dex_rl_path = cli_path
        else:
            dex_rl_path = resolve_dex_rl_entry_point(
                task_id,
                config_family,
                modality,
            )
            if dex_rl_path is None:
                raise SystemExit(
                    f"No dex-rl entry point registered for task {task_id!r} "
                    f"(algorithm={algorithm!r}"
                    + (f", modality={modality!r}" if config_family == "dagger" else "")
                    + ").  Either add a configs/<task>/ package with "
                    f"dex_rl_{'dagger' if config_family == 'dagger' else 'ppo'}_cfg.yaml "
                    f"and a __init__.py declaring TASK_IDS "
                    f"(see configs/README.md), or pass --config_path "
                    f"explicitly."
                )
        dex_rl_yaml_cfg = load_dex_rl_cfg(
            config_path=dex_rl_path,
            algorithm=algorithm,
            extra_args=extra_args,
        )
        print(f"[config] Using dex-rl native YAML: {dex_rl_path}")
        return cls.from_dex_rl_cfg(
            dex_rl_yaml_cfg,
            task_id=task_id,
            algorithm=algorithm,
            num_envs=args.num_envs,
            device=getattr(args, "device", "cuda"),
            seed=args.seed,
            experiment_name=args.experiment_name,
            amp=args.amp,
            teacher_ckpt=args.teacher_ckpt,
            init_policy_ckpt=args.init_policy_ckpt,
            init_policy_perturb=getattr(args, "init_policy_perturb", None),
        )

    @classmethod
    def from_yaml_dict(
        cls,
        yaml_dict: dict[str, Any],
        *,
        scalar_overrides: dict[str, Any] | None = None,
    ) -> TrainingRunConfig:
        """Generic YAML-dict → run-config constructor.

        Reads every declared dataclass field (excluding ``env_info``
        and ``_yaml``) from *yaml_dict* when present; applies
        *scalar_overrides* on top.  Unknown YAML keys are dropped at
        this layer — they survive on the ``_yaml`` carrier only when
        the caller goes through :meth:`from_yaml_file`.

        Used by subclasses with single-file YAML schemas.  The
        dex-rl gym-spec path uses :meth:`from_dex_rl_cfg` because it
        needs extra CLI plumbing (algorithm sanity-check, ``amp``
        injection, teacher_ckpt routing).
        """
        from dataclasses import fields as _fields

        merged = dict(yaml_dict)
        _reject_renamed_top_level(merged)
        for k, v in (scalar_overrides or {}).items():
            if v is not None:
                merged[k] = v
        declared = {f.name for f in _fields(cls)} - {
            "env_info",
            "_evaluation_schedule",
            "_yaml",
            "_authored_launch_scoped",
        }
        kwargs = {k: merged[k] for k in declared if k in merged}
        kwargs["clip_observations"] = resolve_raw_observation_clip(merged)
        if "evaluation" in kwargs:
            kwargs["evaluation"] = EvaluationConfig.from_dict(kwargs["evaluation"])
        if "save_interval_transitions" in kwargs:
            kwargs["save_interval_transitions"] = _optional_positive_int(kwargs["save_interval_transitions"], "save_interval_transitions")
        return cls(**kwargs)

    @classmethod
    def from_yaml(
        cls,
        source: str | dict[str, Any],
        *,
        scalar_overrides: dict[str, Any] | None = None,
    ) -> TrainingRunConfig:
        """Build from a YAML source — either a file path or a pre-parsed dict.

        Equivalent to :meth:`from_yaml_dict` plus stashing the raw
        YAML on ``self._yaml`` for downstream re-reads (e.g. blocks
        the dataclass doesn't declare like ``logging:``).  Subclasses
        with a single ``--config <yaml>`` CLI shape call this from
        their ``from_args``.
        """
        if isinstance(source, str):
            import yaml as _yaml_mod

            with open(source) as f:
                yaml_dict = _yaml_mod.safe_load(f) or {}
        else:
            yaml_dict = source
        instance = cls.from_yaml_dict(yaml_dict, scalar_overrides=scalar_overrides)
        instance._yaml = dict(yaml_dict)
        return instance

    @classmethod
    def from_dex_rl_cfg(
        cls,
        cfg: dict[str, Any],
        *,
        task_id: str,
        algorithm: str,
        num_envs: int,
        device: str,
        seed: int = 42,
        experiment_name: str | None = None,
        amp: bool = False,
        teacher_ckpt: str | None = None,
        init_policy_ckpt: str | None = None,
        init_policy_perturb: dict | None = None,
    ) -> TrainingRunConfig:
        """Build TrainingRunConfig from a parsed dex-rl native YAML.

        ``cfg`` is the dict returned by :func:`load_dex_rl_cfg` — already
        in dex-rl shape (``policy``, ``algo_cfg``, ``critic``,
        ``aux``, ``embedding``, ``obs_groups`` keys).  Runtime fields
        (``experiment_name``, ``task``, ``num_envs``, ``device``, ``seed``,
        runtime dims) are NOT in the YAML — they come from this method's
        kwargs and from :meth:`resolve_env_info` after the env is built.
        """
        # Strip metadata / sanity-checks the YAML carries for self-description.
        cfg = dict(cfg)
        _reject_renamed_top_level(cfg)
        cfg_algo = cfg.pop("algorithm", None)
        if cfg_algo is not None and cfg_algo != algorithm:
            import warnings

            warnings.warn(
                f"Task {task_id!r} dex-rl YAML declares algorithm "
                f"{cfg_algo!r} but CLI requested {algorithm!r}.  Using "
                f"the CLI value.",
                stacklevel=2,
            )

        algo_cfg = cfg.get("algo_cfg") or {}
        # CLI ``--amp`` wins over the YAML setting when set true; otherwise
        # the YAML's amp value (or False) stands.
        algo_cfg["amp"] = bool(algo_cfg.get("amp", False)) or amp

        exp_name = (
            experiment_name
            or f"{algorithm}_{task_id.lower().replace('isaac-', '').replace('-', '_')}"
        )

        if "evaluation" not in cfg:
            evaluation = default_evaluation_config()
        else:
            try:
                evaluation = EvaluationConfig.from_dict(cfg["evaluation"])
            except TypeError as exc:
                if cfg["evaluation"] is None:
                    raise TypeError(
                        "evaluation=null is not supported; use evaluation.enabled=false"
                    ) from exc
                raise

        from dex_rl.utils.dex_rl_cfg import check_task_overrides

        instance = cls(
            experiment_name=exp_name,
            task=task_id,
            num_envs=num_envs,
            device=device,
            seed=seed,
            algorithm=algorithm,
            rollout_horizon=cfg.get("rollout_horizon", 32),
            num_updates=_algo_num_updates(cfg),
            save_interval=cfg.get("save_interval", 50),
            save_interval_transitions=_optional_positive_int(cfg.get("save_interval_transitions"), "save_interval_transitions"),
            save_best_after=cfg.get("save_best_after", 100),
            save_best=cfg.get("save_best", False),
            save_keep_last=cfg.get("save_keep_last", 1),
            best_selector=cfg.get("best_selector"),
            clip_actions=cfg.get("clip_actions"),
            clip_observations=resolve_raw_observation_clip(cfg),
            pack_policy_obs=cfg.get("pack_policy_obs", False),
            score_to_win=cfg.get("score_to_win"),
            evaluation=evaluation,
            pbt=cfg.get("pbt"),
            policy=cfg.get("policy", {}) or {},
            algo_cfg=algo_cfg,
            buffer=dict(cfg.get("buffer") or {}),
            critic=cfg.get("critic"),
            q_critic=cfg.get("q_critic"),
            obs_groups=cfg.get("obs_groups"),
            env=cfg.get("env"),
            task_overrides=check_task_overrides(cfg.get("task_overrides")),
            state_obs_keys=cfg.get("state_obs_keys"),
            teacher_ckpt=teacher_ckpt,
            embedding=cfg.get("embedding"),
            init_policy_ckpt=init_policy_ckpt,
            init_components=cfg.get("init_components"),
            init_policy_perturb=cfg.get("init_policy_perturb") if init_policy_perturb is None else init_policy_perturb,
        )
        # Stash full yaml so unknown top-level scalars (yaml-level
        # constants like ``cnn_out_dim: 32``) survive into
        # ``resolve_env_info``'s OmegaConf root for ``${name}`` use.
        instance._yaml = dict(cfg)
        return instance

    def set_env_info(self, info: EnvInfo) -> TrainingRunConfig:
        """Attach env-derived metadata.

        ``info`` is an :class:`~dex_rl.utils.env.EnvInfo`.  Stored on
        ``self.env_info``; consumed by :meth:`resolve_env_info`.
        Idempotent — callable multiple times to refresh after the env
        changes.  Returns self for chaining.
        """
        self.env_info = info
        return self

    def _require_env_info(self) -> EnvInfo:
        """Return ``self.env_info`` or raise if not set.

        Subclasses use this at the top of :meth:`resolve_env_info` so
        the guard isn't duplicated.
        """
        if self.env_info is None:
            raise RuntimeError("set_env_info() must be called before resolve_env_info()")
        return self.env_info

    @staticmethod
    def fill_algo_cfg_runtime_fields(
        algo_cfg: dict[str, Any],
        info: EnvInfo,
        num_envs: int,
        device: str,
    ) -> None:
        """Common runtime fields every algo_cfg dict needs.

        Shared by dex-rl's :meth:`resolve_env_info` and any subclass
        with a custom resolve flow.
        Writes:

        - ``obs_shape``        — ``(info.obs_dim,)`` (or ``()`` for
                                 custom envs that key off
                                 ``obs_keys_shapes`` instead).
        - ``action_shape``     — ``(info.action_dim,)``.
        - ``critic_obs_shape`` — ``(info.critic_obs_dim,)`` when
                                 a critic is present; ``None`` otherwise.
        - ``num_envs``, ``device``.

        Does NOT write ``obs_keys_shapes`` — dex-rl filters it against
        ``obs_groups["obs"]`` while other callers may use the full map.  Caller
        sets that after this returns.
        """
        algo_cfg["obs_shape"] = (info.obs_dim,) if info.obs_dim else ()
        algo_cfg["action_shape"] = (info.action_dim,)
        algo_cfg["critic_obs_shape"] = (info.critic_obs_dim,) if info.critic_obs_dim > 0 else None
        algo_cfg["num_envs"] = num_envs
        algo_cfg["device"] = device

    @staticmethod
    def _state_obs_dim(state_obs_keys: list[str], info: EnvInfo) -> int:
        """Flat width of the declared ``state_obs_keys``.

        Raises:
            ValueError: if a listed key is not a policy obs key the env exposes —
                a typo would size the trunk wrong. The list's own shape (distinct
                key names) is checked at construction.
        """
        policy_keys = (info.obs_groups or {}).get("obs", [])
        shapes = info.obs_space_shapes or {}
        for k in state_obs_keys:
            if k not in policy_keys:
                raise ValueError(
                    f"state_obs_keys entry {k!r} is not in obs_groups.obs {list(policy_keys)}")
            if k not in shapes:
                raise ValueError(
                    f"state_obs_keys entry {k!r} has no env shape; available: {sorted(shapes)}")
        return sum(int(np.prod(shapes[k])) for k in state_obs_keys)

    def resolve_env_info(self) -> TrainingRunConfig:
        """Inject runtime dimensions from ``self.env_info`` into nested configs.

        Must be called after :meth:`set_env_info` but before constructing
        models or PPO.  Mutates ``self`` in-place and returns ``self``.

        Uses OmegaConf to resolve ``${obs_dim}`` / ``${action_dim}`` /
        ``${critic_obs_dim}`` / ``${num_envs}`` / ``${state_obs_dim}``
        interpolations and the yaml's own top-level scalars in ``policy``,
        ``critic``, ``q_critic``, ``buffer`` and ``algo_cfg``, and to fill ``???``
        obs_specs placeholders from ``EnvInfo.obs_space_shapes``. An
        ``algo_cfg.exploration`` block's specs fill the same way and their flat
        width is ``${exploration_obs_dim}``.

        Subclasses with different policy shapes
        override this method entirely.
        """
        from omegaconf import OmegaConf, open_dict

        if not OmegaConf.has_resolver("eval"):
            OmegaConf.register_new_resolver("eval", eval)

        info = self._require_env_info()

        if self.evaluation.enabled:
            if info.episode_length_steps is None:
                raise ValueError(
                    "evaluation.enabled=true requires env.max_episode_length to be available "
                    "through EnvInfo"
                )
            self._evaluation_schedule = ResolvedEvaluationSchedule.from_config(
                self.evaluation,
                episode_length_steps=info.episode_length_steps,
                rollout_horizon=self.rollout_horizon,
            )
        else:
            self._evaluation_schedule = None

        if "graph" not in self.policy:
            raise ValueError(
                "Policy config must have a 'graph' key. Legacy "
                "'backbone:'+'head:' shape is no longer supported — "
                "migrate the YAML to the graph-backed shape."
            )

        # Launch-scoped buffer keys written as interpolations keep their authored
        # form for the snapshot; the resolved ints below serve this run only.
        self._authored_launch_scoped = {
            key: value for key, value in (self.buffer or {}).items()
            if f"buffer.{key}" in self.LAUNCH_SCOPED_FIELDS and isinstance(value, str) and "${" in value}

        # Build OmegaConf config with runtime dims at the root so that
        # ${obs_dim} / ${action_dim} etc. inside policy.graph resolve correctly.
        raw: dict = {
            "obs_dim": info.obs_dim,
            "action_dim": info.action_dim,
            "critic_obs_dim": info.critic_obs_dim,
            "num_envs": self.num_envs,
            "policy": self.policy,
            "critic": self.critic or {},
            "q_critic":       self.q_critic or {},
            "buffer":         self.buffer or {},
            "algo_cfg":       self.algo_cfg,
        }
        # The yaml's own constants (``num_tasks: 32``, ``cnn_out_dim: 32``) join the root so
        # nested specs can ``${name}``-reference them.
        raw.update(self.yaml_constants())

        # state_obs_dim: the width of the flat state keys a multi-modal policy
        # concatenates beside its encoder embeddings. Declared explicitly as
        # ``state_obs_keys`` when the policy has non-state keys that are not
        # vision keys (a tactile map with its own encoder); otherwise every
        # non-vision key counts (vision DAgger).
        if self.state_obs_keys is not None:
            # Structural fields skip the passthrough above; the graph may still
            # reference the list (``concat_state.inputs: ${state_obs_keys}``).
            raw["state_obs_keys"] = list(self.state_obs_keys)
            raw["state_obs_dim"] = self._state_obs_dim(self.state_obs_keys, info)
        else:
            vision_keys = set(self.algo_cfg.get("vision_obs_keys", []))
            if vision_keys and info.obs_space_shapes and info.obs_groups:
                raw["state_obs_dim"] = sum(
                    int(np.prod(info.obs_space_shapes[k]))
                    for k in info.obs_groups.get("obs", [])
                    if k in info.obs_space_shapes and k not in vision_keys
                )
            elif raw.get("state_obs_dim") == "???":
                raise ValueError(
                    "state_obs_dim: ??? needs state_obs_keys or algo_cfg.vision_obs_keys")

        cfg = OmegaConf.create(raw)

        # Fill ??? obs_specs values from obs_space_shapes.
        if info.obs_space_shapes:
            with open_dict(cfg):
                # Policy obs_specs
                if "obs_specs" in cfg.policy:
                    for k in list(cfg.policy.obs_specs.keys()):
                        if OmegaConf.is_missing(cfg.policy.obs_specs, k):
                            if k not in info.obs_space_shapes:
                                raise ValueError(
                                    f"obs_specs declares '{k}' but env does not expose it. "
                                    f"Available: {sorted(info.obs_space_shapes.keys())}"
                                )
                            cfg.policy.obs_specs[k] = {
                                "shape": list(info.obs_space_shapes[k]),
                                "dtype": "float32",
                            }
                elif info.obs_groups:
                    # Legacy: no obs_specs declared — derive from obs_groups.
                    obs_keys = info.obs_groups.get("obs", [])
                    if obs_keys and all(k in info.obs_space_shapes for k in obs_keys):
                        cfg.policy.obs_specs = {
                            k: {"shape": list(info.obs_space_shapes[k]), "dtype": "float32"}
                            for k in obs_keys
                        }

                # Asymmetric critic obs_specs
                if self.critic and "obs_specs" in cfg.critic:
                    if OmegaConf.is_missing(cfg.critic.obs_specs, CRITIC_OBS_KEY):
                        states = info.obs_groups.get("states", []) if info.obs_groups else []
                        dim = sum(
                            int(np.prod(info.obs_space_shapes[k]))
                            for k in states
                            if k in info.obs_space_shapes
                        )
                        cfg.critic.obs_specs.critic_obs = {
                            "shape": [dim],
                            "dtype": "float32",
                        }
                elif self.critic and info.obs_groups:
                    # Legacy: no obs_specs — derive critic_obs from obs_groups.states
                    states = info.obs_groups.get("states", [])
                    if states and all(k in info.obs_space_shapes for k in states):
                        dim = sum(int(np.prod(info.obs_space_shapes[k])) for k in states)
                        cfg.critic.obs_specs = {
                            CRITIC_OBS_KEY: {"shape": [dim], "dtype": "float32"}
                        }

                # Q-critic obs_specs: ``critic_obs`` is the privileged-state
                # concatenation; any other key names a policy observation the
                # critic reads directly off the same buffer rows.
                if self.q_critic and "obs_specs" in cfg.q_critic:
                    states = info.obs_groups.get("states", []) if info.obs_groups else []
                    for k in list(cfg.q_critic.obs_specs.keys()):
                        if not OmegaConf.is_missing(cfg.q_critic.obs_specs, k):
                            continue
                        if k == "critic_obs":
                            shape = [sum(int(np.prod(info.obs_space_shapes[s]))
                                         for s in states if s in info.obs_space_shapes)]
                        elif k in info.obs_space_shapes:
                            shape = list(info.obs_space_shapes[k])
                        else:
                            raise ValueError(
                                f"q_critic.obs_specs declares '{k}' but the env does "
                                f"not expose it. Available: "
                                f"{sorted(info.obs_space_shapes.keys())}")
                        cfg.q_critic.obs_specs[k] = {"shape": shape, "dtype": "float32"}

        # Exploration obs_specs: the intrinsic-reward module's own obs group. ``???``
        # fills from the keys the collector can store (the env-exposed keys, the
        # policy's obs keys, ``critic_obs``), and ``${exploration_obs_dim}`` is the
        # specs' flat width — the concat dim a multi-key curiosity graph needs, which
        # no global runtime dim provides.
        exploration = cfg.algo_cfg.get("exploration")
        if exploration is not None and "obs_specs" in exploration:
            missing = [k for k in exploration.obs_specs if OmegaConf.is_missing(exploration.obs_specs, k)]
            if missing:
                known_shapes = {k: tuple(v) for k, v in (info.obs_space_shapes or {}).items()}
                if "obs_specs" in cfg.policy:
                    policy_specs = OmegaConf.to_container(cfg.policy.obs_specs, resolve=True, throw_on_missing=True)
                    for k, spec in policy_specs.items():
                        known_shapes[k] = tuple(spec["shape"])
                if info.critic_obs_dim > 0:
                    known_shapes[CRITIC_OBS_KEY] = (info.critic_obs_dim,)
                with open_dict(cfg):
                    for k in missing:
                        if k not in known_shapes:
                            raise ValueError(
                                f"algo_cfg.exploration.obs_specs declares '{k}' with ??? but no shape "
                                f"is known for it. Known keys: {sorted(known_shapes)}")
                        exploration.obs_specs[k] = {"shape": list(known_shapes[k]), "dtype": "float32"}
            specs = OmegaConf.to_container(exploration.obs_specs, resolve=True, throw_on_missing=True)
            with open_dict(cfg):
                cfg["exploration_obs_dim"] = sum(int(np.prod(spec["shape"])) for spec in specs.values())

        self._resolve_action_bounds(cfg)

        # Resolve interpolations and write back to plain dicts.
        self.policy = OmegaConf.to_container(cfg.policy, resolve=True, throw_on_missing=True)
        # ``capacity_slots: ${num_envs}`` is how an on-policy config states "one
        # round" without knowing the env count the CLI will pass.
        self.buffer = OmegaConf.to_container(cfg.buffer, resolve=True, throw_on_missing=True)
        if self.critic:
            self.critic = OmegaConf.to_container(
                cfg.critic, resolve=True, throw_on_missing=True
            )
        if self.q_critic:
            self.q_critic = OmegaConf.to_container(
                cfg.q_critic, resolve=True, throw_on_missing=True
            )
        # The algorithm block reads the same root: the yaml's scalars (a task count the
        # policy and critic also derive from) and the exploration specs' width. An
        # interpolation nothing in the root answers is refused here, by key.
        self.algo_cfg = OmegaConf.to_container(cfg.algo_cfg, resolve=True, throw_on_missing=True)

        # Runtime fields for algo_cfg, filled from the resolved env / device.
        self.algo_cfg["num_envs"]          = self.num_envs
        self.algo_cfg["device"]            = self.device
        self.algo_cfg["obs_shape"]         = (info.obs_dim,) if info.obs_dim else ()
        self.algo_cfg["action_shape"]      = (info.action_dim,)
        self.algo_cfg["critic_obs_shape"]  = (
            (info.critic_obs_dim,) if info.critic_obs_dim > 0 else None
        )
        # Full env obs-key shape map — lets algo-owned modules resolve and
        # validate obs keys beyond the policy's (e.g. algo_cfg.exploration's
        # dedicated curiosity obs group).
        if info.obs_space_shapes:
            self.algo_cfg["env_obs_shapes"] = {
                k: tuple(v) for k, v in info.obs_space_shapes.items()}
        # obs_specs is the authoritative schema — derive both obs_keys_shapes
        # (for RunningNormDict construction) and obs_keys (force-overwrite, so
        # a stale YAML placeholder like ``obs_keys=["obs"]`` doesn't shadow
        # the real multi-key env schema). Backbone obs_keys gets the same
        # treatment when present so the policy and its backbone agree.
        if "obs_specs" in self.policy:
            keys = list(self.policy["obs_specs"].keys())
            self.algo_cfg["obs_keys_shapes"] = {
                k: tuple(v["shape"]) for k, v in self.policy["obs_specs"].items()
            }
            self.policy["obs_keys"] = keys
            backbone = self.policy.get("backbone")
            if isinstance(backbone, dict) and "obs_keys" in backbone:
                backbone["obs_keys"] = keys
        elif info.obs_groups:
            self.policy.setdefault("obs_keys", info.obs_groups.get("obs", ["obs"]))

        return self

    @property
    def evaluation_schedule(self) -> ResolvedEvaluationSchedule | None:
        """Return the resolved schedule, raising if enabled before env resolution."""
        if self.evaluation.enabled and self._evaluation_schedule is None:
            raise RuntimeError(
                "Evaluation timing is unresolved; call set_env_info() and resolve_env_info() first"
            )
        return self._evaluation_schedule

    def _resolve_action_bounds(self, cfg) -> None:
        """Fill ``action_bounds: ???`` from ``clip_actions`` and police the rest.

        ``clip_actions`` is the only action bound the stack actually enforces:
        the env wrapper clamps to ±clip_actions on the way into the simulator,
        while Isaac Lab declares an unbounded action Box. A bounded (squashed)
        actor whose box is wider than that clip would store actions the
        environment never executed, leaving its critic to learn Q for actions
        that never happened — so an explicitly declared box wins, but only
        inside the clip.
        """
        from omegaconf import OmegaConf, open_dict

        for name, block in (cfg.policy.get("graph") or {}).items():
            # ``is_missing`` first: a DictConfig reports ``key in block`` as False
            # while the value is still ``???``, so the membership test alone would
            # skip exactly the blocks that need filling.
            if OmegaConf.is_missing(block, "action_bounds"):
                if self.clip_actions is None:
                    raise ValueError(
                        f"policy.graph.{name}.action_bounds is '???' but the config "
                        f"declares no clip_actions to fill it from. Set clip_actions "
                        f"(the env-side action clamp) or state action_bounds "
                        f"explicitly.")
                with open_dict(cfg):
                    block.action_bounds = [-float(self.clip_actions),
                                           float(self.clip_actions)]
                continue
            if "action_bounds" not in block:
                continue
            if self.clip_actions is None or str(block.get("squash", "none")) == "none":
                continue
            bounds = OmegaConf.to_container(block.action_bounds, resolve=True)
            values = []
            for entry in bounds:
                values.extend(entry if isinstance(entry, list) else [entry])
            widest = max(abs(float(v)) for v in values)
            if widest > float(self.clip_actions) + 1e-9:
                raise ValueError(
                    f"policy.graph.{name}.action_bounds reaches ±{widest} but the env "
                    f"clamps actions to ±{self.clip_actions}. The buffer would store "
                    f"actions the environment never executed; widen clip_actions or "
                    f"narrow action_bounds.")

    def adopt_recorded(self, recorded: dict[str, Any] | None) -> None:
        """Reuse a recorded run's ``task_overrides`` and ``env`` block (a ``--resume``
        checkpoint's ``dex_rl_exp.yaml``); this launch's own tokens and keys win per key.
        The env block is kept flat (dotted leaf paths), which is what the builders apply."""
        from dex_rl.utils.dex_rl_cfg import (
            check_task_overrides,
            flatten_env_block,
            merge_task_overrides,
        )

        recorded = recorded or {}
        self.task_overrides = merge_task_overrides(
            check_task_overrides(recorded.get("task_overrides"), "recorded task_overrides"), self.task_overrides)
        env = {**flatten_env_block(recorded.get("env")), **flatten_env_block(self.env)}
        self.env = env or None

    #: Root keys :meth:`resolve_env_info` fills from the env; a yaml that spells one (``???`` or a
    #: literal) is shadowed by the env's value and never recorded as a constant of the recipe.
    RUNTIME_DIM_KEYS = ("obs_dim", "action_dim", "critic_obs_dim")

    def yaml_constants(self) -> dict[str, Any]:
        """The loaded yaml's top-level scalars that are neither run-config fields nor runtime
        dims: the recipe's own constants (``num_tasks: 32``, ``cnn_out_dim: 32``) that the
        resolved sections' ``${name}`` interpolations derive from. :meth:`resolve_env_info`
        places them at the OmegaConf root and :meth:`to_dict` records them, so a snapshot
        states what its resolved sizes were derived from. Empty for a config built without a
        yaml carrier."""
        from dataclasses import fields as _dc_fields

        skipped = {f.name for f in _dc_fields(self)} | set(self.RUNTIME_DIM_KEYS)
        return {k: v for k, v in (self._yaml or {}).items()
                if k not in skipped and isinstance(v, (str, int, float, bool, list, type(None)))}

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict suitable for YAML serialisation.

        Drops ``env_info`` (runtime-derived) and ``_yaml`` (raw-YAML
        carrier for downstream re-reads), keeping the yaml's constants
        (:meth:`yaml_constants`) at the top level. Launch-scoped ``buffer`` keys that
        were authored as interpolations are printed in that form, with the
        concrete values this run used under ``runtime.resolved.buffer``; a
        reload drops ``runtime`` and resolves them again (see
        :attr:`LAUNCH_SCOPED_FIELDS`). Subclasses that add their own
        runtime-only fields should override and pop them after calling
        ``super().to_dict()``.
        """
        d = asdict(self)
        d.pop("env_info", None)
        d.pop("_evaluation_schedule", None)
        d.pop("_yaml", None)
        # A ``???`` is a placeholder the resolution filled, not a constant of the recipe.
        d.update({k: v for k, v in self.yaml_constants().items() if v != "???"})
        authored = d.pop("_authored_launch_scoped", None) or {}
        if authored:
            resolved = {key: d["buffer"][key] for key in authored if key in (d.get("buffer") or {})}
            d["buffer"] = {**d["buffer"], **authored}
            d["runtime"] = {**(d.get("runtime") or {}), "resolved": {"buffer": resolved}}
        return d
