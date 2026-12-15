"""Gaussian action head as a neural_blocks Block.

Two clean roles, one per method:

* ``forward`` (training-time scoring): given ``(emb, action)``, returns
  ``log_prob`` and ``entropy`` for that action under the current
  policy, plus the distribution params so the algo can read them off
  the bus (PPO KL snapshot, BCLoss).
* ``predict`` (rollout / inference): given ``emb``, samples an action
  via ``rsample()`` and returns it with ``log_prob``, ``entropy``, the
  distribution params, and ``mode``. Deterministic deployment reads
  ``bus["mode"]`` (the greedy action; equals ``loc`` for an unsquashed head).

``sigma_mode`` selects how the standard deviation is produced:

* ``free``               — learnable, state-independent ``log_std`` vector.
* ``fixed``              — constant ``fixed_sigma`` (scalar or per-dim), not learnable.
* ``predicted_diagonal`` — ``sigma_layer`` predicts a per-dim ``log_std`` from ``emb``.
* ``predicted_full``     — ``sigma_layer`` predicts a Cholesky factor ``L``;
                           full covariance ``Σ = L Lᵀ`` (``MultivariateNormal``).
* ``external_diagonal``  — another block supplies ``log_std`` (``loc``'s shape) on the bus;
                           the producer owns its initialization and bounds.

``free``/``fixed``/``predicted_diagonal``/``external_diagonal`` emit a ``scale`` (diagonal
``Normal``); ``predicted_full`` emits a ``scale_tril`` matrix. Wire the matching bus key in
the block's ``outputs`` (``{scale: ...}`` vs ``{scale_tril: ...}``).

``squash`` bounds the action into ``action_bounds = [low, high]`` for off-policy
actors (orthogonal to ``sigma_mode``; diagonal modes only):

* ``none``      — plain unbounded ``Normal`` (default; unchanged behaviour).
* ``tanh``      — ``TanhGaussian``: tanh-squashed, log-prob via the exact
                  change-of-variables (SAC / MPO).
* ``truncated`` — ``TruncatedGaussian``: the Gaussian renormalized onto the box.
                  ``sampling_mode: clamp`` swaps its sampler for a clamped draw
                  (mean + noise, hard-clamped onto the box, straight-through
                  gradient), whose log-prob is then sampling-only.

The stored ``loc`` / ``scale`` stay the *base* Gaussian params (so the analytical
KL — exact under the shared tanh transform, registered for truncated — and the
DAgger round-trips are unchanged). ``mode`` carries the deterministic action.

Actions and diagonal parameters use public shape ``(..., A)`` for one control
and ``(..., K, A)`` for chunks, where ``A`` is the per-control action dimension.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.core.types import TensorSpec
from dex_rl.nn.blocks.action_heads.base import ActionHeadBlock
from dex_rl.utils.distributions import (
    CLAMP_MARGIN,
    SAMPLING_MODES,
    TanhGaussian,
    TruncatedGaussian,
    clamp_inset,
)
from neural_blocks import BlockConfig, register_block

SIGMA_MODES = ("free", "fixed", "predicted_diagonal", "predicted_full", "external_diagonal")
MEAN_INITS = ("default", "zero")
# Output squashing family — orthogonal to sigma_mode; only for diagonal modes.
#   none       plain (unbounded) Gaussian — the default, current behaviour.
#   tanh       tanh-squashed Gaussian into action_bounds (SAC/MPO); TanhGaussian.
#   truncated  Gaussian renormalized onto action_bounds; TruncatedGaussian.
SQUASH_MODES = ("none", "tanh", "truncated")
# How predicted log-σ is held inside log_std_bounds (see the config field).
LOG_STD_MODES = ("clamp", "tanh")
# A clamp-era free log-sigma sitting ON a bound is placed this fraction of the range inside
# it when converted to the tanh space (the bound itself is unreachable through tanh).
LEGACY_LOG_STD_MARGIN = 0.01


@dataclass
class GaussianActionHeadConfig(BlockConfig):
    """Config for :class:`GaussianActionHeadBlock`.

    ``sigma_mode``, ``log_std_bounds`` and ``sampling_mode`` are required (their
    canonical values live in the block preset, the single source of truth;
    ``_migrate_snapshot_blocks`` fills pre-preset snapshots). Mode-specific fields
    are validated in ``__init__``. ``fixed_sigma`` is only consulted by
    ``sigma_mode="fixed"`` and defaults to ``None`` (its absence for other modes
    is not a misconfiguration).
    """

    input_dim: int
    action_dim: int
    log_std_init: float
    # "none" | "tanh". Subsumed by ``squash="tanh"`` (which also squashes the
    # sampled action + its log-prob, not just the mean) and a removal candidate;
    # kept for now as an unused compatibility field (every live config passes
    # "none"). Must be "none" when ``squash != "none"`` (no double-squash).
    mean_activation: str
    action_chunk_size: int = field(default=1, kw_only=True)
    sigma_mode: str = field(kw_only=True)
    # [min, max] bound on log-σ for the predicted modes and, when finite, the free
    # vector; fixed ignores it. Set [-inf, inf] to disable; a finite range (e.g.
    # [-5, 2]) guards against σ diverging to NaN late in training. A finite-bounded
    # free vector is always held by the smooth tanh rescale (see log_std_mode).
    # One-sided bounds are rejected for free sigma.
    log_std_bounds: Sequence[float] = field(kw_only=True)
    # "default" retains PyTorch's Linear weight initialization; "zero" starts
    # every action mean at zero for every input.
    mean_init: str = field(default="default", kw_only=True)
    # Required for sigma_mode="fixed": positive scalar or length-action_dim list.
    fixed_sigma: Optional[Union[float, Sequence[float]]] = field(default=None, kw_only=True)
    # Output squashing (see SQUASH_MODES). Additive and opt-in, so it defaults to
    # "none" (current behaviour) rather than being required like sigma_mode.
    squash: str = field(default="none", kw_only=True)
    # [low, high] action bounds for squash != "none" (ignored by "none"). Each of
    # low/high is a scalar or a length-action_dim list (per-dim bounds).
    action_bounds: Sequence[Union[float, Sequence[float]]] = field(
        default=(-1.0, 1.0), kw_only=True
    )
    # DrQ-v2-style tanh-of-mean for squash="truncated" only: map the mean through
    # tanh into action_bounds before truncating (so the deterministic action is
    # tanh(loc), like TD3, rather than clamp(loc)). Rejected for other squash modes.
    tanh_loc: bool = field(default=False, kw_only=True)
    # DrQ-v2's stddev_clip, for squash="truncated" only: bound how far a draw may
    # sit from the mean, on top of the truncation that keeps it in the box.
    # Sampling only — log_prob stays the unclipped truncated density, as in
    # DrQ-v2 — so it is rejected for squash modes whose log_prob is consumed by a
    # loss. Optional, like fixed_sigma: only read when squash="truncated".
    noise_clip: Optional[float] = field(default=None, kw_only=True)
    # How a squash="truncated" draw is kept inside action_bounds — icdf: the renormalized
    # inverse-CDF draw (the preset's value); clamp: mean + noise hard-clamped onto the box
    # with a straight-through gradient, whose log_prob / entropy are the pre-clamp
    # Gaussian's (sampling-only, rejected where the density feeds a loss). See
    # TruncatedGaussian. Rejected for other squash modes and for a box not wider than
    # 2 * CLAMP_MARGIN. Required, preset-sourced like sigma_mode: no Python default to
    # drift from configs/blocks/action_heads/gaussian.yaml.
    sampling_mode: str = field(kw_only=True)
    # How predicted log-σ is held inside log_std_bounds:
    #   clamp  hard clip (default; the existing behaviour, as in SB3)
    #   tanh   smooth rescale onto the range, as in CleanRL / the original SAC
    # A clamp has exactly zero gradient once saturated, so a σ pinned to a bound
    # cannot come back; the rescale saturates smoothly instead. Predicted modes
    # only, and requires finite bounds. A free vector is state-independent, so a
    # clamp would pin it at the cap for the rest of the run: finite bounds hold it
    # with the tanh rescale regardless of this field, and log_std_init is inverted
    # through it. fixed ignores both.
    log_std_mode: str = field(default="clamp", kw_only=True)
    # Admits only null (the preset's value): per-block sigma tables are not in this release.
    num_sigma_blocks: Optional[int] = field(default=None, kw_only=True)


@register_block
class GaussianActionHeadBlock(ActionHeadBlock):
    """Gaussian head with configurable ``sigma_mode`` and ``squash`` (see module docstring).

    Bus contract (diagonal modes):
        forward:  inputs ``{emb, action}`` → ``{loc, scale, log_prob, entropy}``
        predict:  inputs ``{emb}``         → ``{loc, scale, action, mode, log_prob, entropy}``
    ``predicted_full`` emits ``scale_tril`` in place of ``scale``. ``loc`` / ``scale``
    are always the *base* Gaussian params (squashing does not change them, so KL
    and DAgger round-trips are unchanged). ``mode`` is the deterministic (greedy)
    action — the squashed mean for a squashed head, ``loc`` otherwise — and squashed
    heads must wire it in ``predict_outputs`` for deterministic deployment.
    """

    config_cls = GaussianActionHeadConfig

    def __init__(self, cfg: GaussianActionHeadConfig) -> None:
        super().__init__(cfg)
        if cfg.sigma_mode not in SIGMA_MODES:
            raise ValueError(
                f"Unsupported sigma_mode {cfg.sigma_mode!r}; choose from {SIGMA_MODES}"
            )
        if cfg.num_sigma_blocks is not None:
            raise ValueError(
                f"num_sigma_blocks={cfg.num_sigma_blocks!r}: per-block sigma tables are not in this "
                "release; the key admits only null")
        if cfg.mean_init not in MEAN_INITS:
            raise ValueError(f"Unsupported mean_init {cfg.mean_init!r}; choose from {MEAN_INITS}")
        if type(cfg.action_chunk_size) is not int or cfg.action_chunk_size < 1:
            raise ValueError(f"action_chunk_size must be >= 1, got {cfg.action_chunk_size}")
        self._action_dim = cfg.action_dim
        self._action_chunk_size = cfg.action_chunk_size
        self._flat_action_dim = cfg.action_dim * cfg.action_chunk_size
        self._action_shape = (
            (cfg.action_dim,) if cfg.action_chunk_size == 1
            else (cfg.action_chunk_size, cfg.action_dim)
        )
        self._event_dims = tuple(range(-len(self._action_shape), 0))
        self._sigma_mode = cfg.sigma_mode
        self._full_covariance = cfg.sigma_mode == "predicted_full"
        if self._action_chunk_size > 1 and not self._full_covariance:
            if not isinstance(self.predict_outputs, dict) or "log_prob" not in self.predict_outputs:
                raise ValueError("Chunked Gaussian predictions must declare a log_prob output.")
            prediction_outputs = dict(self.predict_outputs)
            sampled_key = prediction_outputs.setdefault(
                "per_control_log_prob", f"per_control_{prediction_outputs['log_prob']}"
            )
            if any(
                key == sampled_key
                for name, key in prediction_outputs.items()
                if name != "per_control_log_prob"
            ):
                raise ValueError(
                    f"per_control_log_prob output collides with bus key {sampled_key!r}"
                )
            # The architecture requires these exact sampled terms only for
            # diagonal chunks; retain the resolved wiring in the block config.
            self.predict_outputs = cfg.predict_outputs = prediction_outputs
        self._log_std_init = float(cfg.log_std_init)
        self._log_std_min, self._log_std_max = self._parse_log_std_bounds(cfg.log_std_bounds)
        if self._sigma_mode == "free" and (
            math.isfinite(self._log_std_min) != math.isfinite(self._log_std_max)
        ):
            raise ValueError(
                "sigma_mode='free' requires log_std_bounds with both endpoints finite "
                "or both unbounded; got "
                f"[{self._log_std_min}, {self._log_std_max}]."
            )
        self._log_std_mode = self._validate_log_std_mode(cfg.log_std_mode)
        self._mean_activation = self._resolve_mean_activation(cfg.mean_activation)
        self._squash = self._validate_squash(cfg)
        self._tanh_loc = cfg.tanh_loc
        self._noise_clip = cfg.noise_clip
        self._sampling_mode = cfg.sampling_mode
        if self._squash != "none":
            low, high = self._parse_action_bounds(cfg.action_bounds, cfg.action_dim, self._squash)
            self._register_bound("_action_low", low)
            self._register_bound("_action_high", high)
            self._require_mode_output()

        self.mean_layer = nn.Linear(cfg.input_dim, self._flat_action_dim)
        if cfg.mean_init == "zero":
            nn.init.zeros_(self.mean_layer.weight)
            nn.init.zeros_(self.mean_layer.bias)
            # A deliberate zero mean survives a network-level ``weight_init``.
            self.mean_layer.preserve_weight = True

        self._log_std_key: str | None = None
        if cfg.sigma_mode == "external_diagonal":
            if (
                cfg.log_std_init != 0.0
                or self._log_std_min != -math.inf
                or self._log_std_max != math.inf
                or self._log_std_mode != "clamp"
            ):
                raise ValueError(
                    "External scale initialization and bounds belong to its producer; keep head scale controls neutral"
                )
            if not isinstance(cfg.inputs, dict) or "log_std" not in cfg.inputs:
                raise ValueError("external_diagonal requires an explicit inputs.log_std connection")
            if cfg.predict_inputs is not None and (
                not isinstance(cfg.predict_inputs, dict) or "log_std" not in cfg.predict_inputs
            ):
                raise ValueError("external_diagonal requires predict_inputs.log_std")
            self._log_std_key = cfg.inputs["log_std"]
        elif cfg.sigma_mode == "free":
            self.log_std = nn.Parameter(torch.full(
                (self._flat_action_dim,), self._pre_bound_log_std(self._log_std_init, self._free_log_std_mode())))

            # Persistent marker of the space ``log_std`` is stored in (1 = pre-tanh raw under
            # finite bounds, 0 = plain log-sigma). A checkpoint without it predates the tanh
            # bound and stored clamped log-sigma; _load_from_state_dict converts it.
            self.register_buffer("_free_log_std_space", torch.tensor(
                1 if self._free_log_std_mode() == "tanh" else 0, dtype=torch.long))
            self.register_buffer("_free_log_std_bounds", torch.tensor(
                [self._log_std_min, self._log_std_max] if self._free_log_std_mode() == "tanh"
                else [0.0, 0.0], dtype=torch.float64))
        elif cfg.sigma_mode == "fixed":
            # Non-persistent: always rebuilt from config, never restored from a
            # checkpoint (config is the single source of truth for a fixed σ).
            self.register_buffer(
                "_fixed_sigma",
                self._build_fixed_sigma(
                    cfg.fixed_sigma,
                    cfg.action_dim,
                    cfg.action_chunk_size,
                ),
                persistent=False,
            )
        elif cfg.sigma_mode == "predicted_diagonal":
            self.sigma_layer = nn.Linear(cfg.input_dim, self._flat_action_dim)
            self._init_predicted_sigma_layer(diag_dim=self._flat_action_dim)
        elif cfg.sigma_mode == "predicted_full":
            n_tril = self._flat_action_dim * (self._flat_action_dim + 1) // 2
            self.sigma_layer = nn.Linear(cfg.input_dim, n_tril)
            self._init_predicted_sigma_layer(diag_dim=self._flat_action_dim)
            rows, cols = torch.tril_indices(
                self._flat_action_dim,
                self._flat_action_dim,
                offset=-1,
            )
            self.register_buffer("_tril_rows", rows, persistent=False)
            self.register_buffer("_tril_cols", cols, persistent=False)
            self.register_buffer(
                "_diag_idx",
                torch.arange(self._flat_action_dim),
                persistent=False,
            )

    # ------------------------------------------------------------------
    # Construction helpers (all fail loud on misconfiguration)
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_mean_activation(name: str):
        act = (name or "none").lower()
        if act in ("none", "identity", ""):
            return None
        if act == "tanh":
            return torch.tanh
        raise ValueError(f"Unsupported mean_activation: {name!r}")

    def _validate_squash(self, cfg: GaussianActionHeadConfig) -> str:
        """Validate the squash mode against the other config (fail loud)."""
        if cfg.squash not in SQUASH_MODES:
            raise ValueError(f"Unsupported squash {cfg.squash!r}; choose from {SQUASH_MODES}")
        if cfg.squash != "none":
            if self._full_covariance:
                raise ValueError(
                    "squash != 'none' is only supported for diagonal sigma modes "
                    "(free/fixed/predicted_diagonal), not predicted_full."
                )
            if self._mean_activation is not None:
                raise ValueError(
                    "squash != 'none' bounds the distribution itself, so it already "
                    "maps the mean; set mean_activation='none' to avoid a double-squash."
                )
        if cfg.tanh_loc and cfg.squash != "truncated":
            raise ValueError(
                "tanh_loc is only valid for squash='truncated' (DrQ-v2 style): "
                "squash='tanh' already maps the mean through tanh, and 'none' is unbounded."
            )
        if cfg.noise_clip is not None and cfg.squash != "truncated":
            raise ValueError(
                "noise_clip is only valid for squash='truncated' (DrQ-v2 style). It "
                "bounds a draw's distance from the mean without changing log_prob, "
                "which a tanh-squashed head's own objective consumes."
            )
        if cfg.sampling_mode not in SAMPLING_MODES:
            raise ValueError(
                f"Unsupported sampling_mode {cfg.sampling_mode!r}; choose from {SAMPLING_MODES}")
        if cfg.sampling_mode != "icdf" and cfg.squash != "truncated":
            raise ValueError(
                "sampling_mode is only valid for squash='truncated': it selects how a "
                "truncated draw is kept inside action_bounds (icdf: the renormalized "
                "inverse-CDF draw; clamp: mean + noise hard-clamped onto the box)."
            )
        if cfg.sampling_mode == "clamp":
            # The clamp sampler insets its draw on each side (clamp_inset: CLAMP_MARGIN,
            # or a few ulps of a large bound), so a box no wider than the two insets
            # would cross them and return draws outside it. Checked here, once: the
            # distribution is rebuilt every forward, and a check there would read the
            # bounds back from the device on the hot path.
            low, high = self._parse_action_bounds(cfg.action_bounds, cfg.action_dim, cfg.squash)
            lo_t = torch.as_tensor(low, dtype=torch.float32)
            hi_t = torch.as_tensor(high, dtype=torch.float32)
            inset = clamp_inset(lo_t, hi_t)
            if (hi_t - lo_t <= 2.0 * inset).any():
                raise ValueError(
                    f"sampling_mode='clamp' needs every action_bounds dim wider than twice "
                    f"the sampler's inset, max(CLAMP_MARGIN = {CLAMP_MARGIN:g}, a few ulps of "
                    f"the bound) = {inset.max().item():g} here (the sampler insets its draw by "
                    f"that on each side); got low={cfg.action_bounds[0]!r}, "
                    f"high={cfg.action_bounds[1]!r}."
                )
        return cfg.squash

    @staticmethod
    def _parse_action_bounds(
        bounds: Sequence[Union[float, Sequence[float]]],
        action_dim: int,
        squash: str,
    ) -> Tuple[Union[float, Tensor], Union[float, Tensor]]:
        """Parse ``[low, high]`` into a scalar float or a length-``action_dim``
        tensor per bound. Every squashed mode requires finite bounds."""
        if bounds is None or len(bounds) != 2:
            raise ValueError(f"action_bounds must be a [low, high] pair, got {bounds!r}")

        def one(value, name):
            if isinstance(value, (int, float)):
                return float(value)
            vals = [float(x) for x in value]
            if len(vals) != action_dim:
                raise ValueError(
                    f"action_bounds {name} list must have length action_dim="
                    f"{action_dim}, got {len(vals)}"
                )
            return torch.tensor(vals)

        low, high = one(bounds[0], "low"), one(bounds[1], "high")
        lo_t = torch.as_tensor(low, dtype=torch.float32)
        hi_t = torch.as_tensor(high, dtype=torch.float32)
        if (hi_t <= lo_t).any():
            raise ValueError(
                f"action_bounds require low < high, got low={bounds[0]!r}, high={bounds[1]!r}"
            )
        # Any squashed mode needs finite bounds: truncated for the mass integral,
        # tanh for the affine onto [low, high] (an infinite bound → NaN actions).
        if not (torch.isfinite(lo_t).all() and torch.isfinite(hi_t).all()):
            raise ValueError(f"squash={squash!r} requires finite action_bounds.")
        return low, high

    def _register_bound(self, name: str, value: Union[float, Tensor]) -> None:
        """Store an action bound: per-dim tensor as a non-persistent buffer (config
        is the single source, and it moves with ``.to()``); scalar as a float."""
        if isinstance(value, Tensor):
            self.register_buffer(name, value, persistent=False)
        else:
            setattr(self, name, value)

    def _require_mode_output(self) -> None:
        """A squashed head must expose its bounded deterministic action so
        deterministic deployment never silently ships the raw pre-squash mean."""
        if not isinstance(self.predict_outputs, dict) or "mode" not in self.predict_outputs:
            raise ValueError(
                "A squashed action head must expose its bounded deterministic "
                "action: wire `mode: <bus_key>` in the block's predict_outputs "
                "(or outputs). Deterministic deployment reads `mode`; without it a "
                "squashed policy would silently deploy the raw pre-squash mean."
            )

    def _validate_log_std_mode(self, mode: str) -> str:
        if mode not in LOG_STD_MODES:
            raise ValueError(
                f"Unsupported log_std_mode {mode!r}; choose from {LOG_STD_MODES}")
        if mode == "tanh" and not (math.isfinite(self._log_std_min)
                                   and math.isfinite(self._log_std_max)):
            raise ValueError(
                "log_std_mode='tanh' rescales onto log_std_bounds, so both "
                "bounds must be finite; got "
                f"[{self._log_std_min}, {self._log_std_max}].")
        return mode

    def _free_log_std_mode(self) -> str:
        """How a ``free`` vector is bounded: ``tanh`` under finite bounds, else unbounded.

        A clamp on a state-independent parameter is one-way -- its gradient is exactly
        zero once the raw value crosses the cap, so nothing can bring σ back -- which is
        why ``log_std_mode`` does not apply here.
        """
        finite = math.isfinite(self._log_std_min) and math.isfinite(self._log_std_max)
        return "tanh" if finite else "none"

    def _bound_log_std(self, raw: Tensor, mode: str | None = None) -> Tensor:
        """Hold log-σ inside ``log_std_bounds`` (``mode`` defaults to ``log_std_mode``)."""
        if (mode or self._log_std_mode) == "tanh":
            mid = 0.5 * (self._log_std_max + self._log_std_min)
            half = 0.5 * (self._log_std_max - self._log_std_min)
            return mid + half * torch.tanh(raw)
        return raw.clamp(self._log_std_min, self._log_std_max)

    def _pre_bound_log_std(self, log_std: float, mode: str | None = None) -> float:
        """Invert :meth:`_bound_log_std` so a bias or parameter init still means
        "start at ``exp(log_std_init)``" whichever mode is in use."""
        if (mode or self._log_std_mode) != "tanh":
            return log_std
        mid = 0.5 * (self._log_std_max + self._log_std_min)
        half = 0.5 * (self._log_std_max - self._log_std_min)
        normalized = (log_std - mid) / half
        if not -1.0 < normalized < 1.0:
            raise ValueError(
                f"log_std_init={log_std} is not strictly inside log_std_bounds "
                f"[{self._log_std_min}, {self._log_std_max}], so the tanh "
                f"rescale cannot reach it.")
        return math.atanh(normalized)

    def _unbound_log_std(self, bounded: Tensor, mode: str | None = None, *, margin: float | None = None) -> Tensor:
        """Tensor inverse of :meth:`_bound_log_std`: the raw value that maps onto ``bounded``.

        Under ``tanh`` the bounds themselves are unreachable, so ``bounded`` is first pulled
        ``LEGACY_LOG_STD_MARGIN`` (a fraction of the range) inside them."""
        if (mode or self._log_std_mode) != "tanh":
            return bounded
        mid = 0.5 * (self._log_std_max + self._log_std_min)
        half = 0.5 * (self._log_std_max - self._log_std_min)
        if margin is None:
            margin = LEGACY_LOG_STD_MARGIN * (self._log_std_max - self._log_std_min)
        inside = bounded.clamp(self._log_std_min + margin, self._log_std_max - margin)
        return torch.atanh((inside - mid) / half)

    @torch.no_grad()
    def unpin_log_std(self, margin: float) -> int:
        """Move saturated free sigma entries inside finite bounds, preserving healthy entries."""
        if self._sigma_mode != "free" or not (math.isfinite(self._log_std_min) and math.isfinite(self._log_std_max)):
            return 0
        margin = min(margin, 0.25 * (self._log_std_max - self._log_std_min))
        mode = self._free_log_std_mode()
        bounded = self._bound_log_std(self.log_std, mode)
        pinned = (bounded <= self._log_std_min + margin) | (bounded >= self._log_std_max - margin)
        inside = bounded.clamp(self._log_std_min + margin, self._log_std_max - margin)
        raw = self._unbound_log_std(inside, mode, margin=0.0)
        self.log_std.copy_(torch.where(pinned, raw, self.log_std))
        return int(pinned.sum())

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """Preserve effective sigma when checkpoint and destination bounds differ.

        Older marker-only tanh checkpoints lack source bounds: same-bound restoration
        remains supported, but a cross-bound migration needs a newly saved checkpoint.
        """
        key, marker = prefix + "log_std", prefix + "_free_log_std_space"
        bounds_key = prefix + "_free_log_std_bounds"
        if self._sigma_mode == "free" and key in state_dict:
            stored = int(state_dict[marker].item()) if marker in state_dict else 0
            mine = int(self._free_log_std_space.item())
            source_bounds = state_dict.get(bounds_key)
            if stored not in (0, 1):
                raise ValueError(f"{marker}: unknown free log-sigma space {stored}")
            converted = False
            if stored == 1 and source_bounds is None:
                if mine == 0:
                    raise RuntimeError(f"{key}: pre-tanh checkpoint lacks source bounds; load with its original bounds")
                import warnings

                warnings.warn(f"{key}: legacy pre-tanh checkpoint has no source bounds; "
                              "assuming the original log_std_bounds. Cross-bound transfer requires "
                              "re-saving with this version under the original bounds.", stacklevel=2)
            elif stored != mine or (stored == 1 and not torch.equal(
                source_bounds.cpu(), self._free_log_std_bounds.cpu()
            )):
                converted = True
                raw = state_dict[key].to(self.log_std.dtype)
                if stored == 1:
                    lo, hi = source_bounds.tolist()
                    raw = (lo + hi) / 2 + (hi - lo) / 2 * raw.tanh()
                state_dict[key] = self._unbound_log_std(raw, self._free_log_std_mode())
                if mine == 1:
                    margin = LEGACY_LOG_STD_MARGIN * (self._log_std_max - self._log_std_min)
                    moved = (raw < self._log_std_min + margin) | (raw > self._log_std_max - margin)
                    if bool(moved.any()):
                        import warnings

                        warnings.warn(f"{key}: adjusted {int(moved.sum())} log-sigma entries "
                                      "to the interior of destination log_std_bounds", stacklevel=2)
            # assign=True must retain matching IPC tensors, including metadata.
            # Only checkpoint migration may replace the incoming storage.
            if converted or marker not in state_dict:
                state_dict[marker] = self._free_log_std_space.clone()
            if converted or bounds_key not in state_dict:
                state_dict[bounds_key] = self._free_log_std_bounds.clone()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    @staticmethod
    def _parse_log_std_bounds(bounds: Sequence[float]) -> Tuple[float, float]:
        if bounds is None or len(bounds) != 2:
            raise ValueError(f"log_std_bounds must be a [min, max] pair, got {bounds!r}")
        lo, hi = float(bounds[0]), float(bounds[1])
        if lo > hi:
            raise ValueError(f"log_std_bounds min={lo} exceeds max={hi}")
        return lo, hi

    @staticmethod
    def _build_fixed_sigma(
        fixed_sigma: Optional[Union[float, Sequence[float]]],
        action_dim: int,
        action_chunk_size: int,
    ) -> Tensor:
        if fixed_sigma is None:
            raise ValueError(
                "sigma_mode='fixed' requires fixed_sigma (a positive scalar "
                "or a length-action_dim list of positive values)"
            )
        if isinstance(fixed_sigma, (int, float)):
            sigma = torch.full((action_chunk_size * action_dim,), float(fixed_sigma))
        else:
            sigma = torch.tensor([float(x) for x in fixed_sigma], dtype=torch.float32)
            if sigma.shape != (action_dim,):
                raise ValueError(
                    f"fixed_sigma list must have length action_dim={action_dim}, "
                    f"got {len(fixed_sigma)}"
                )
            sigma = sigma.repeat(action_chunk_size)
        if (sigma <= 0).any() or not torch.isfinite(sigma).all():
            raise ValueError(f"fixed_sigma must be finite and positive, got {fixed_sigma!r}")
        return sigma

    def _init_predicted_sigma_layer(self, diag_dim: int) -> None:
        """Zero the weights and set the (diagonal) bias to ``log_std_init`` so the
        predicted σ starts at ``exp(log_std_init)``, matching ``free``.
        ``preserve_bias`` keeps ``Policy._zero_biases`` from clobbering it and
        ``preserve_weight`` keeps a network-level ``weight_init`` off the zeroed weights.
        """
        nn.init.zeros_(self.sigma_layer.weight)
        nn.init.zeros_(self.sigma_layer.bias)
        with torch.no_grad():
            # For full covariance only the first ``diag_dim`` outputs are the
            # Cholesky diagonal (log-σ); off-diagonal entries stay 0.
            self.sigma_layer.bias[:diag_dim].fill_(
                self._pre_bound_log_std(self._log_std_init))
        self.sigma_layer.preserve_bias = True
        self.sigma_layer.preserve_weight = True

    # ------------------------------------------------------------------
    # Head interface
    # ------------------------------------------------------------------

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def action_chunk_size(self) -> int:
        return self._action_chunk_size

    @property
    def dist_param_specs(self) -> List[TensorSpec]:
        """Bus-slot specs for the distribution params written by this head.

        Consumed by the buffer-spec machinery and ``BCLoss``. Full covariance
        stores the ``(K*A, K*A)`` Cholesky factor so analytical KL can rebuild
        the distribution; diagonal modes store ``scale`` in the native action
        shape: ``(A,)`` for one action, ``(K, A)`` for multiple actions.
        """
        action_shape = self._action_shape
        if self._full_covariance:
            return [
                TensorSpec("loc", action_shape),
                TensorSpec("scale_tril", (self._flat_action_dim, self._flat_action_dim)),
            ]
        return [TensorSpec("loc", action_shape), TensorSpec("scale", action_shape)]

    @property
    def distribution_context_keys(self) -> tuple[str, ...]:
        """Explicitly wired external scale input, if this head requires one."""
        return (self._log_std_key,) if self._log_std_key is not None else ()

    def distribution_from_context(
        self, emb: Tensor, context: dict[str, Tensor]
    ) -> torch.distributions.Distribution:
        """Build a distribution using the head's declared conditioning input."""
        log_std = context[self._log_std_key] if self._log_std_key is not None else None
        return self.distribution(emb, log_std=log_std)

    def distribution(
        self, emb: Tensor, *, log_std: Tensor | None = None
    ) -> torch.distributions.Distribution:
        """Build from features and, for external diagonal mode, supplied log standard deviations."""
        _, _, dist = self._distribution(emb, log_std=log_std)
        return dist

    def distribution_from_params(
        self,
        params: Dict[str, Tensor],
    ) -> torch.distributions.Distribution:
        """Rebuild the distribution from stored (base) param tensors.

        Diagonal params are the *base* Normal ``loc`` / ``scale`` even for squashed
        modes, so the analytical KL round-trips (KL is invariant under the shared
        tanh transform; the truncated KL is registered)."""
        if self._full_covariance:
            loc = params["loc"]
            if self._action_chunk_size > 1:
                loc = loc.view(*loc.shape[:-2], self._flat_action_dim)
            return torch.distributions.MultivariateNormal(
                loc,
                scale_tril=params["scale_tril"],
                validate_args=False,
            )
        return self._diagonal_distribution(params["loc"], params["scale"])

    def params_from_distribution(
        self,
        dist: torch.distributions.Distribution,
    ) -> Dict[str, Tensor]:
        """Extract param tensors matching :meth:`dist_param_specs`."""
        if self._full_covariance:
            loc = dist.mean
            if self._action_chunk_size > 1:
                loc = loc.unflatten(-1, self._action_shape)
            return {"loc": loc, "scale_tril": dist.scale_tril}
        loc, scale = self._base_loc_scale(dist)
        return {"loc": loc, "scale": scale}

    def _validate_action_valid_mask(
        self,
        action_valid_mask: Tensor,
        loc: Tensor,
    ) -> None:
        if action_valid_mask.dtype != torch.bool:
            raise ValueError(
                f"action_valid_mask must have bool dtype, got {action_valid_mask.dtype}."
            )
        expected_shape = loc.shape[:-1]
        if action_valid_mask.shape != expected_shape:
            raise ValueError(
                "action_valid_mask must match the Gaussian batch and chunk axes; "
                f"got {tuple(action_valid_mask.shape)} versus {tuple(expected_shape)}."
            )
        # The collector constructs contiguous prefixes. Checking tensor values
        # here would synchronize the writer and every learner minibatch.

    def _full_prefix_statistics(
        self,
        params: Dict[str, Tensor],
        action: Tensor,
        action_valid_mask: Tensor,
        *,
        include_entropy: bool = True,
    ) -> Dict[str, Tensor]:
        loc = params["loc"].view(*params["loc"].shape[:-2], self._flat_action_dim)
        flat_action = action.view(*action.shape[:-2], self._flat_action_dim)
        scale_tril = params["scale_tril"]
        # Requires the collector's contiguous-prefix mask. A triangular solve's
        # leading coordinates equal the prefix solve; log determinant and the
        # whitened quadratic form split by coordinate, giving its marginal density.
        whitened = torch.linalg.solve_triangular(
            scale_tril, (flat_action - loc).unsqueeze(-1), upper=False
        ).squeeze(-1)
        log_scale = scale_tril.diagonal(dim1=-2, dim2=-1).log()
        log_prob_terms = -0.5 * (whitened.square() + math.log(2 * math.pi)) - log_scale
        valid = action_valid_mask.unsqueeze(-1)
        result = {"log_prob": torch.where(
            valid, log_prob_terms.unflatten(-1, self._action_shape), 0.0
        ).sum(dim=(-2, -1))}
        if include_entropy:
            entropy_terms = log_scale + 0.5 * (1 + math.log(2 * math.pi))
            result["entropy"] = torch.where(
                valid, entropy_terms.unflatten(-1, self._action_shape), 0.0
            ).sum(dim=(-2, -1))
        return result

    def action_log_prob_from_params(
        self,
        params: Dict[str, Tensor],
        action: Tensor,
        action_valid_mask: Tensor,
    ) -> Tensor:
        """Collection likelihood without unused entropy computations."""
        self._validate_action_valid_mask(action_valid_mask, params["loc"])
        if self._full_covariance and self._action_chunk_size > 1:
            return self._full_prefix_statistics(
                params, action, action_valid_mask, include_entropy=False
            )["log_prob"]
        dist = self.distribution_from_params(params)
        if self._full_covariance:
            return torch.where(action_valid_mask, dist.log_prob(action), 0.0)
        return self._reduce_event(
            torch.where(action_valid_mask.unsqueeze(-1), dist.log_prob(action), 0.0)
        )

    def action_statistics_from_params(
        self,
        params: Dict[str, Tensor],
        action: Tensor,
        action_valid_mask: Tensor,
    ) -> Dict[str, Tensor]:
        """Score the contiguous action prefix valid before an environment reset."""
        self._validate_action_valid_mask(action_valid_mask, params["loc"])
        if self._full_covariance:
            if self._action_chunk_size == 1:
                dist = self.distribution_from_params(params)
                return {
                    "log_prob": torch.where(action_valid_mask, dist.log_prob(action), 0.0),
                    "entropy": torch.where(action_valid_mask, dist.entropy(), 0.0),
                }
            return self._full_prefix_statistics(params, action, action_valid_mask)
        dist = self.distribution_from_params(params)
        valid = action_valid_mask.unsqueeze(-1)
        return {
            "log_prob": self._reduce_event(torch.where(valid, dist.log_prob(action), 0.0)),
            "entropy": self._reduce_event(torch.where(valid, dist.entropy(), 0.0)),
        }

    def kl_from_params(
        self,
        reference_params: Dict[str, Tensor],
        current_params: Dict[str, Tensor],
        action_valid_mask: Tensor,
    ) -> Tensor:
        """Compute KL over each sample's executed contiguous chunk prefix."""
        self._validate_action_valid_mask(
            action_valid_mask,
            reference_params["loc"],
        )
        if not self._full_covariance:
            reference = self.distribution_from_params(reference_params)
            current = self.distribution_from_params(current_params)
            kl = torch.distributions.kl_divergence(reference, current)
            return self._reduce_event(torch.where(action_valid_mask.unsqueeze(-1), kl, 0.0))

        if self._action_chunk_size == 1:
            reference = self.distribution_from_params(reference_params)
            current = self.distribution_from_params(current_params)
            return torch.where(action_valid_mask, torch.distributions.kl_divergence(reference, current), 0.0)

        reference_loc = reference_params["loc"].view(
            *reference_params["loc"].shape[:-2], self._flat_action_dim
        )
        current_loc = current_params["loc"].view(
            *current_params["loc"].shape[:-2], self._flat_action_dim
        )
        reference_scale = reference_params["scale_tril"]
        current_scale = current_params["scale_tril"]
        relative_scale = torch.linalg.solve_triangular(current_scale, reference_scale, upper=False)
        mean_difference = torch.linalg.solve_triangular(
            current_scale, (current_loc - reference_loc).unsqueeze(-1), upper=False
        ).squeeze(-1)
        # With a contiguous-prefix mask, the relative factor's leading rows have
        # zero suffix columns. Their squared norms give the prefix KL trace term;
        # log diagonals and whitened mean differences give its remaining terms.
        kl_terms = (
            current_scale.diagonal(dim1=-2, dim2=-1).log()
            - reference_scale.diagonal(dim1=-2, dim2=-1).log()
            + 0.5 * (relative_scale.square().sum(-1) + mean_difference.square() - 1)
        )
        return torch.where(
            action_valid_mask.unsqueeze(-1), kl_terms.unflatten(-1, self._action_shape), 0.0
        ).sum(dim=(-2, -1))

    # ------------------------------------------------------------------
    # Distribution construction
    # ------------------------------------------------------------------

    def _distribution(
        self, emb: Tensor, *, log_std: Tensor | None = None
    ) -> tuple[Tensor, dict[str, Tensor], torch.distributions.Distribution]:
        """Return ``(loc, extra_param_dict, distribution)`` for the declared head inputs."""
        if self._sigma_mode == "external_diagonal" and log_std is None:
            raise ValueError("external_diagonal requires log_std")
        if self._sigma_mode != "external_diagonal" and log_std is not None:
            raise ValueError("A supplied log_std requires sigma_mode='external_diagonal'")
        loc = self.mean_layer(emb)
        if self._action_chunk_size > 1:
            loc = loc.unflatten(-1, self._action_shape)
        if self._mean_activation is not None:
            loc = self._mean_activation(loc)

        if self._full_covariance:
            scale_tril = self._scale_tril(emb)
            # Under AMP autocast the Cholesky diagonal is promoted to fp32 (via
            # exp) while loc stays fp16; keep loc and scale_tril the same dtype
            # so MultivariateNormal's triangular solve is consistent.
            loc = loc.to(scale_tril.dtype)
            dist = torch.distributions.MultivariateNormal(
                loc.view(*loc.shape[:-2], self._flat_action_dim)
                if self._action_chunk_size > 1 else loc,
                scale_tril=scale_tril,
                validate_args=False,
            )
            return loc, {"scale_tril": scale_tril}, dist

        if log_std is not None:
            if (
                self._action_chunk_size > 1
                and log_std.shape == loc.shape[:-2] + (self._flat_action_dim,)
            ):
                log_std = log_std.unflatten(-1, self._action_shape)
            if log_std.shape != loc.shape:
                raise ValueError(
                    f"log_std shape {tuple(log_std.shape)} must match loc shape {tuple(loc.shape)}"
                )
            scale = log_std.exp()
        else:
            scale = self._diagonal_scale(emb, loc)
        dist = self._diagonal_distribution(loc, scale)
        return loc, {"scale": scale}, dist

    def _diagonal_distribution(
        self,
        loc: Tensor,
        scale: Tensor,
    ) -> torch.distributions.Distribution:
        """Wrap a diagonal ``(loc, scale)`` in the configured squash family."""
        if self._squash == "tanh":
            return TanhGaussian(
                loc, scale, self._action_low, self._action_high, validate_args=False
            )
        if self._squash == "truncated":
            return TruncatedGaussian(
                loc,
                scale,
                self._action_low,
                self._action_high,
                tanh_loc=self._tanh_loc,
                noise_clip=self._noise_clip,
                sampling_mode=self._sampling_mode,
                validate_args=False,
            )
        return torch.distributions.Normal(loc, scale, validate_args=False)

    def _base_loc_scale(self, dist: torch.distributions.Distribution) -> Tuple[Tensor, Tensor]:
        """Base Normal ``(loc, scale)`` behind a diagonal distribution — the
        params stored for the round-trip, unchanged by squashing. For truncated
        this is the *raw* (pre-tanh_loc) mean, so it rebuilds identically."""
        if self._squash == "tanh":
            return dist.base_dist.mean, dist.base_dist.stddev
        if self._squash == "truncated":
            return dist.raw_loc, dist.scale
        return dist.mean, dist.stddev

    def _diagonal_scale(self, emb: Tensor, loc: Tensor) -> Tensor:
        if self._sigma_mode == "free":
            # Finite log_std_bounds also hold the free vector: with no bound a free log-σ drifted to
            # 3.4 (σ 29 on a ±1 action box) under a positive entropy bonus, so sampled actions were
            # pure saturation. The default [-inf, inf] keeps the old behaviour.
            if self._free_log_std_mode() == "none":
                # Infinite bounds: the raw vector, as before. A clamp onto [-inf, inf] would be
                # an identity that still costs a kernel per forward and another in the backward.
                scale = self.log_std.exp()
            else:
                scale = self._bound_log_std(self.log_std, "tanh").exp()
            if self._action_chunk_size > 1:
                scale = scale.view(self._action_shape)
            return scale.expand_as(loc)
        if self._sigma_mode == "fixed":
            scale = self._fixed_sigma.to(loc.dtype)
            if self._action_chunk_size > 1:
                scale = scale.unflatten(-1, self._action_shape)
            return scale.expand_as(loc)
        # predicted_diagonal: sigma_layer emits log-σ (bias-initialised so it
        # starts at log_std_init), clamped then exponentiated.
        if self._sigma_mode == "predicted_diagonal":
            scale = self._bound_log_std(self.sigma_layer(emb)).exp()
            return scale.unflatten(-1, self._action_shape) if self._action_chunk_size > 1 else scale
        raise ValueError(
            f"sigma_mode {self._sigma_mode!r} does not produce an internal diagonal scale"
        )

    def _scale_tril(self, emb: Tensor) -> Tensor:
        """Build the lower-triangular Cholesky factor ``L`` (positive diagonal).

        ``sigma_layer`` emits ``D*(D+1)/2`` values for ``D=K*A``: the first
        ``D`` are the diagonal log-σ, the rest fill the strict lower triangle.
        """
        a = self._flat_action_dim
        raw = self.sigma_layer(emb)  # (..., A*(A+1)/2)
        diag = self._bound_log_std(raw[..., :a]).exp()
        lower = raw[..., a:]
        L = diag.new_zeros(diag.shape[:-1] + (a, a))
        L[..., self._diag_idx, self._diag_idx] = diag
        if lower.shape[-1] > 0:
            # Under AMP, exp() promotes diag (and L) to fp32 while the raw
            # linear output stays fp16; index_put requires matching dtypes.
            L[..., self._tril_rows, self._tril_cols] = lower.to(L.dtype)
        return L

    def _reduce_event(self, x: Tensor) -> Tensor:
        """Sum the event dim for diagonal distributions; ``MultivariateNormal``
        already reduces it (returns per-sample scalars)."""
        return x if self._full_covariance else x.sum(dim=self._event_dims)

    def _mode(self, loc: Tensor, dist: torch.distributions.Distribution) -> Tensor:
        """Deterministic (greedy) action: the bounded mode of a squashed head,
        else ``loc`` (a Gaussian's mean is its mode)."""
        return dist.mode if self._squash != "none" else loc

    def _forward_impl(
        self, emb: Tensor, action: Tensor, log_std: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Score the supplied ``action`` under the current policy."""
        loc, params, dist = self._distribution(emb, log_std=log_std)
        if action.shape != loc.shape:
            raise ValueError(
                f"Gaussian action shape {tuple(action.shape)} must match "
                f"policy shape {tuple(loc.shape)}."
            )
        scored_action = (
            action.view(*action.shape[:-2], self._flat_action_dim)
            if self._full_covariance and self._action_chunk_size > 1
            else action
        )
        return {
            "loc": loc,
            **params,
            "log_prob": self._reduce_event(dist.log_prob(scored_action)),
            "entropy": self._reduce_event(dist.entropy()),
        }

    def _predict_impl(self, emb: Tensor, log_std: Tensor | None = None) -> dict[str, Tensor]:
        """Sample an action via rsample, return it with diagnostics."""
        loc, params, dist = self._distribution(emb, log_std=log_std)
        distribution_action = dist.rsample()
        # log_prob before mode: ``dist.mode`` walks the transforms and evicts
        # the cache_size=1 entry rsample populated, and an uncached log_prob
        # falls back to the lossy atanh reconstruction for saturated draws.
        element_log_prob = dist.log_prob(distribution_action)
        log_prob = self._reduce_event(element_log_prob)
        action = distribution_action
        if self._full_covariance and self._action_chunk_size > 1:
            action = action.unflatten(-1, self._action_shape)
        output = {
            "loc": loc,
            **params,
            "action": action,
            "mode": self._mode(loc, dist),
            "log_prob": log_prob,
            "entropy": self._reduce_event(dist.entropy()),
        }
        if self._action_chunk_size > 1 and not self._full_covariance:
            output["per_control_log_prob"] = element_log_prob.sum(dim=-1)
        return output
