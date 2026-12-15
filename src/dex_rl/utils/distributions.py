"""Bounded action distributions for off-policy actors (SAC / TD3 / MPO).

Two squashing families that turn a diagonal Gaussian into a bounded policy while
keeping ``log_prob`` computable — all built on base ``torch.distributions`` (no
extra deps):

* :class:`TanhGaussian`       — tanh-squashed Gaussian (SAC/MPO). ``log_prob`` via
                              the exact tanh change-of-variables; ``mode`` is the
                              squashed mean (the deterministic action).
* :class:`TruncatedGaussian`— diagonal Gaussian renormalized onto ``[low, high]``
                              (full statistical truncation): correct ``log_prob``,
                              ``cdf`` / ``icdf``, reparameterized ``rsample`` and
                              closed-form ``mean`` / ``variance`` / ``entropy``.
                              ``sampling_mode="clamp"`` swaps the sampler for a
                              clamped draw (mean + noise, hard-clamped onto the
                              box, straight-through gradient); see the class docstring.

The mathematical helpers are module-level so future consumers reuse them rather
than re-derive: the standard-normal Φ / φ (:func:`_std_normal_cdf` etc.), the
boundary-safe :class:`SafeTanhTransform`, and the closed-form
:func:`truncated_gaussian_kl` (registered so ``torch...kl_divergence`` dispatches
to it). KL between two :class:`TanhGaussian`\\ s needs no registration — torch
resolves transformed–transformed KL to the base-Normal KL (exact, since KL is
invariant under the shared tanh+affine diffeomorphism).
"""

from __future__ import annotations

import math
from typing import NamedTuple, Union

import torch
from torch import Tensor
from torch.distributions import (
    AffineTransform,
    Distribution,
    Normal,
    TransformedDistribution,
    constraints,
)
from torch.distributions.kl import register_kl
from torch.distributions.transforms import TanhTransform
from torch.distributions.utils import _standard_normal, broadcast_all

__all__ = [
    "CLAMP_MARGIN",
    "SAMPLING_MODES",
    "clamp_inset",
    "SafeTanhTransform",
    "TanhGaussian",
    "TruncatedGaussian",
    "truncated_gaussian_kl",
]

Bound = Union[float, Tensor]  # scalar or per-dim action bound


# Standard-normal constants.
_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_SQRT_2PI_E = 0.5 * math.log(2.0 * math.pi * math.e)  # log √(2πe), for entropy
# Mass floor for the truncated normalizer, and the (eps, 1-eps) clamp keeping the
# inverse-CDF sampler off the ±∞ tails.
_MASS_EPS = 1.0e-6
_ICDF_EPS = 1.0e-6
# How a TruncatedGaussian keeps a draw inside the box (see the class docstring).
SAMPLING_MODES = ("icdf", "clamp")
# The floor of the inset the clamp sampler keeps off each bound, so a clamped draw
# never lands on the bound itself. Public because a clamp-mode box must be wider than
# twice the inset (:func:`clamp_inset`) or the two insets cross; the action head
# validates that once at construction.
CLAMP_MARGIN = 1.0e-6
# A fixed 1e-6 stops being representable next to a large bound (float32 spacing passes
# it at |bound| = 64), so the inset is also at least this many ulps of the bound.
_INSET_ULPS = 4.0


def clamp_inset(low: Tensor, high: Tensor) -> Tensor:
    """The per-dim inset the clamp sampler keeps off each bound: ``CLAMP_MARGIN``, or
    ``_INSET_ULPS`` ulps of the larger bound magnitude when that is more, so
    ``high − inset < high`` and ``low + inset > low`` hold after rounding in the bounds'
    dtype at any magnitude. Elementwise device ops only — it runs inside every clamp
    draw."""
    eps = torch.finfo(low.dtype).eps
    return (_INSET_ULPS * eps * torch.maximum(low.abs(), high.abs())).clamp_min(CLAMP_MARGIN)


def _std_normal_cdf(x: Tensor) -> Tensor:
    """Standard-normal CDF Φ(x) = ½·(1 + erf(x/√2))."""
    return 0.5 * (1.0 + torch.erf(x / _SQRT2))


def _std_normal_pdf(x: Tensor) -> Tensor:
    """Standard-normal PDF φ(x)."""
    return _INV_SQRT_2PI * torch.exp(-0.5 * x * x)


def _std_normal_log_pdf(x: Tensor) -> Tensor:
    """Standard-normal log-density log φ(x) = −½x² − log√(2π)."""
    return -0.5 * x * x - _LOG_SQRT_2PI


class SafeTanhTransform(TanhTransform):
    """``TanhTransform`` whose inverse stays finite at the ±1 boundary.

    ``atanh(±1) = ±inf``, so re-scoring an action that sits exactly on the
    saturating boundary — common after env-side action clipping, or when a replay
    buffer stores post-tanh actions — otherwise yields non-finite pre-tanh values
    and NaN log-probs. Clamping the input to ``±(1 − eps)`` before ``atanh`` keeps
    it finite. The forward map and the numerically-stable log-det Jacobian
    (``2·(log 2 − x − softplus(−2x))``) are inherited unchanged. ``TanhTransform``
    compares equal by type, so KL between two :class:`TanhGaussian`\\ s still
    dispatches to the base-Normal KL through this subclass.
    """

    def _inverse(self, y: Tensor) -> Tensor:
        eps = torch.finfo(y.dtype).eps
        return super()._inverse(y.clamp(-1.0 + eps, 1.0 - eps))


def _is_unit_box(low: Bound, high: Bound) -> bool:
    """True for the canonical scalar ``[-1, 1]`` box (lets TanhGaussian skip the
    identity affine so the common case composes a single transform)."""
    return (
        isinstance(low, (int, float))
        and isinstance(high, (int, float))
        and float(low) == -1.0
        and float(high) == 1.0
    )


class TanhGaussian(TransformedDistribution):
    """Diagonal Gaussian squashed through tanh into ``[low, high]`` (SAC / MPO).

    Draw ``x ~ Normal(loc, scale)``; the action is ``tanh(x)`` affinely mapped to
    ``[low, high]``. ``log_prob`` applies the exact tanh change-of-variables (per
    action dim — the caller sums over the action dimension), ``rsample`` is
    reparameterized, and :attr:`mode` is the squashed mean — the deterministic
    (greedy) action. Entropy has no closed form, so :meth:`entropy` returns a
    reparameterized single-sample MC estimate. ``low`` / ``high`` are scalars or
    per-dim tensors.
    """

    def __init__(
        self,
        loc: Tensor,
        scale: Tensor,
        low: Bound = -1.0,
        high: Bound = 1.0,
        validate_args: bool | None = None,
    ) -> None:
        base = Normal(loc, scale, validate_args=validate_args)
        transforms: list = [SafeTanhTransform(cache_size=1)]
        # Map the tanh output from [-1, 1] onto [low, high]; skipped for the
        # canonical [-1, 1] box so it stays a single transform.
        if not _is_unit_box(low, high):
            low = torch.as_tensor(low, dtype=base.mean.dtype, device=base.mean.device)
            high = torch.as_tensor(high, dtype=base.mean.dtype, device=base.mean.device)
            # cache_size=1, or the affine's _inv_call hands the tanh transform
            # a fresh tensor, its cache identity check never hits, and
            # log_prob(rsample()) silently takes the lossy atanh path.
            transforms.append(AffineTransform((high + low) / 2, (high - low) / 2,
                                              cache_size=1))
        self.low, self.high = low, high
        super().__init__(base, transforms, validate_args=validate_args)

    def log_prob(self, value: Tensor) -> Tensor:
        """:meth:`TransformedDistribution.log_prob` with ``_inv_call`` for ``inv``.

        ``Transform.inv`` is a property that builds the inverse and stores it as
        a **weakref**, and creating a weakref is untraceable on the torch the
        Isaac Lab image ships (2.5.1): it broke the compiled graph on every call,
        shattering the region into 66 graphs against 3 on torch 2.7.0. Cudagraph
        trees cannot span a break, so it cost the shipped ``compile_mode`` too.

        ``inv(y)`` is ``_inv_call(y)`` behind that property, so this is the same
        operation one indirection earlier — **cache included**, which is the part
        that matters. ``cache_size=1`` makes a fresh sample return the latent
        ``rsample`` produced rather than inverting it, and inverting is lossy
        here: :class:`SafeTanhTransform` clamps to ±(1−eps) before ``atanh`` to
        keep a boundary action finite, so a saturated action recovers a latent
        capped near 8.3 whatever the true one was. Reaching for ``_inverse``
        instead of ``_inv_call`` discards the cache and collapses an off-policy
        run — measured at −40 reward against a control near 10,000, because SAC's
        entropy term and its target ``next_log_prob`` both score fresh samples.

        Every transform composed in :meth:`__init__` is elementwise
        (``event_dim == 0``), so the base class's ``_sum_rightmost`` bookkeeping
        is the identity here and the per-dim terms simply add.
        """
        if self._validate_args:
            self._validate_sample(value)
        log_prob = torch.zeros_like(value)
        y = value
        for transform in reversed(self.transforms):
            x = transform._inv_call(y)
            log_prob = log_prob - transform.log_abs_det_jacobian(x, y)
            y = x
        return log_prob + self.base_dist.log_prob(y)

    @property
    def mode(self) -> Tensor:
        """Deterministic (greedy) action: the base mean mapped through the tanh
        (and affine) transforms — tanh is monotone, so the mode maps through."""
        x = self.base_dist.mean
        for transform in self.transforms:
            x = transform(x)
        return x

    def entropy(self) -> Tensor:
        """Single-sample Monte-Carlo entropy estimate ``−log p(a)``, ``a ~ self``.

        The tanh transform has no closed-form entropy (its Jacobian term
        ``E[log(1 − tanh²x)]`` has no analytical form), so this estimates
        ``H = −E[log p]`` from one reparameterized draw. The sample is kept
        attached, so ``∂H/∂scale = 1/σ`` — the correct entropy-bonus gradient,
        matching the analytical Gaussian entropy (a *detached* sample would give a
        zero-mean, non-differentiable bonus). Returns a per-dim tensor (like
        ``Normal.entropy()``); the caller sums over the action dimension.
        Stochastic by construction — average over a batch for a low-variance value.
        """
        action = self.rsample()
        return -self.log_prob(action)


def _bound_tensor(value: Bound, like: Tensor) -> Tensor:
    """Materialize an action bound onto ``like``'s device and dtype.

    A scalar is filled device-side rather than converted: ``as_tensor(0.5,
    device="cuda")`` is a host-to-device copy, which allocates on every forward
    and is illegal inside a CUDA graph capture.
    """
    if isinstance(value, Tensor):
        return value.to(dtype=like.dtype, device=like.device)
    return torch.full_like(like, float(value))


def _validate_bounds(low: Bound, high: Bound) -> None:
    """Check scalar bounds in Python; tensor bounds are the caller's to check.

    ``torch.isfinite(t).all()`` in a boolean context reads a device tensor — a host
    synchronization on every construction, and this class is constructed once per
    forward (inside a captured actor graph, a capture failure). The configured path
    validates tensor bounds once, when the head is built
    (:meth:`GaussianActionHeadBlock._parse_action_bounds`: finite and ``low < high``),
    the same convention ``noise_clip`` follows: a tensor is validated by whoever
    materialized it.
    """
    scalars = [b for b in (low, high) if not isinstance(b, Tensor)]
    # Each scalar is checked on its own (a scalar paired with a tensor too); the order
    # needs both.
    finite = all(math.isfinite(float(b)) for b in scalars)
    ordered = len(scalars) < 2 or float(low) < float(high)
    if not finite:
        raise ValueError(
            "TruncatedGaussian requires finite low/high; an infinite-bound "
            "truncated normal is a Normal — use squash=none instead."
        )
    if not ordered:
        raise ValueError(
            f"TruncatedGaussian requires low < high, got low={low!r}, high={high!r}"
        )


class _BoundStats(NamedTuple):
    """A :class:`TruncatedGaussian`'s standardized bounds and in-box mass (``_stats``)."""

    alpha: Tensor
    beta: Tensor
    phi_alpha: Tensor
    phi_beta: Tensor
    big_phi_alpha: Tensor
    big_phi_beta: Tensor
    mass: Tensor
    Z: Tensor
    log_Z: Tensor


class TruncatedGaussian(Distribution):
    """Diagonal Gaussian renormalized onto ``[low, high]`` (full truncation).

    A proper truncated normal: ``log_prob`` renormalizes by the in-support mass
    (``−inf`` outside), ``rsample`` is the reparameterized inverse-CDF sample, and
    ``mean`` / ``variance`` / ``entropy`` / ``cdf`` / ``icdf`` are closed-form.
    :attr:`mode` is ``loc`` clamped to ``[low, high]`` — the deterministic action.

    ``tanh_loc=True`` (DrQ-v2 style) first maps the mean through a scaled tanh into
    ``(low, high)`` so it is always in-bounds; then :attr:`mode` is that squashed
    mean (``tanh(loc)`` → bounds). ``raw_loc`` keeps the pre-tanh input so a stored
    ``loc`` param round-trips exactly.

    ``noise_clip`` bounds how far a draw may sit from ``loc``, on top of the
    support truncation — DrQ-v2's ``stddev_clip``. The two limits do different
    jobs: truncation keeps the action inside the box, the clip keeps a single
    exploration step small, which matters when σ is large relative to the box.
    It applies to sampling only, in both sampling modes: ``log_prob``,
    ``entropy``, ``mean``, ``variance``, ``cdf`` and ``icdf`` describe the law
    without the clip — under ``icdf`` the unclipped truncated normal, as it is
    in DrQ-v2; under ``clamp`` the clamped draw of the unclipped noise — so a
    consumer that needs the density or the statistics of the clipped draw must
    not set it. A scalar or a broadcastable tensor; only a scalar is validated
    here (see ``__init__``).

    ``sampling_mode`` selects how a draw is kept inside the box:

    * ``"icdf"`` (default) — the inverse-CDF draw of the renormalized truncated
      normal described above: the mass that would fall outside the box is spread
      back over the interior, so no draw lands on a bound.
    * ``"clamp"`` — ``loc + σ·ε`` (``noise_clip`` clips ``σ·ε`` first) hard-clamped
      onto ``[low + inset, high − inset]`` with a straight-through gradient, so the
      mass that would fall outside piles up just inside the bounds. The inset is
      :func:`clamp_inset`: ``CLAMP_MARGIN`` (1e-6), or a few ulps of the bound when
      1e-6 is below the dtype's spacing there, so no draw lands on a bound. That
      law has point masses, so :meth:`log_prob` and :meth:`entropy` are the
      pre-clamp Gaussian's. Sampling-only: a loss that consumes the density (SAC,
      PPO, DAgger) must not use it, and the closed-form KL raises. ``mean`` /
      ``variance`` / ``cdf`` / ``icdf`` are those of the clamped draw, with the
      inset ignored. Precondition: ``high − low > 2·inset`` on every dim,
      or the two insets cross and a draw can leave the box. The action head checks
      it once at construction; this constructor does not — it runs every forward,
      and reading the bounds here would be a host sync in the hot path — so a
      direct caller is responsible for it.

    Bounds must be finite (a truncated normal with infinite bounds is just
    :class:`~torch.distributions.Normal` — use ``squash=none``). ``loc`` / ``scale``
    are broadcast together; ``low`` / ``high`` are scalars or per-dim tensors. Scalar
    bounds are validated here; tensor bounds are the caller's (the head validates them
    once when it is built), as with ``noise_clip``.
    """

    arg_constraints = {"loc": constraints.real, "scale": constraints.positive}
    has_rsample = True

    def __init__(
        self,
        loc: Tensor,
        scale: Tensor,
        low: Bound,
        high: Bound,
        tanh_loc: bool = False,
        noise_clip: Bound | None = None,
        sampling_mode: str = "icdf",
        validate_args: bool | None = None,
    ) -> None:
        # A scalar clip is validated here; a tensor one (per-dim, or a scalar the
        # caller materialized on the device once) is the caller's to check — a
        # device read per construction would be a host synchronization every forward.
        if (noise_clip is not None and not isinstance(noise_clip, Tensor)
                and noise_clip <= 0.0):
            raise ValueError(
                f"TruncatedGaussian noise_clip must be > 0 or None, got {noise_clip!r}")
        if sampling_mode not in SAMPLING_MODES:
            raise ValueError(
                f"TruncatedGaussian sampling_mode must be one of {SAMPLING_MODES}, "
                f"got {sampling_mode!r}")
        self.noise_clip = noise_clip
        self.sampling_mode = sampling_mode
        raw_loc, self.scale = broadcast_all(loc, scale)
        _validate_bounds(low, high)
        self.low = _bound_tensor(low, raw_loc)
        self.high = _bound_tensor(high, raw_loc)
        # DrQ-v2-style optional tanh_loc: map the mean through a scaled tanh into
        # (low, high) so the truncated policy stays centred in-bounds. raw_loc (the
        # pre-tanh input) is kept so a stored `loc` param round-trips exactly —
        # rebuilt with the same tanh_loc — matching how tanh mode stores its base mean.
        self.tanh_loc = tanh_loc
        self.raw_loc = raw_loc
        if tanh_loc:
            self.loc = (self.high + self.low) / 2 + (self.high - self.low) / 2 * raw_loc.tanh()
        else:
            self.loc = raw_loc
        self._stats_cache: _BoundStats | None = None
        super().__init__(self.loc.shape, validate_args=validate_args)

    @property
    def _stats(self) -> _BoundStats:
        """The standardized bounds and the in-box mass ``Z = Φ(β) − Φ(α)``, on first use.

        The ``icdf`` sampler, density and entropy read them at the first call — the same
        values an eager constructor produced. Under ``clamp`` nothing the policy path
        calls (``rsample``, ``log_prob``, ``entropy``, ``mode``) reads them, only the
        moments and the CDFs do, and the head rebuilds the distribution every forward, so
        computing them eagerly was ~20 dead aten ops per step.

        A plain lazily-filled attribute rather than ``functools.cached_property``: on
        Python < 3.12 that decorator takes an ``RLock`` on first access, which Dynamo
        cannot trace, so every ``icdf`` draw and ``log_prob`` broke the compiled region
        (12 graph breaks in the TD3 critic loss, 8 in the actor loss).
        """
        if self._stats_cache is None:
            self._stats_cache = self._compute_stats()
        return self._stats_cache

    def _compute_stats(self) -> _BoundStats:
        alpha = (self.low - self.loc) / self.scale
        beta = (self.high - self.loc) / self.scale
        big_phi_alpha = _std_normal_cdf(alpha)
        big_phi_beta = _std_normal_cdf(beta)
        # In-box mass Φ(β) − Φ(α), floored for the renormalizer so a mean far outside
        # the box cannot divide by zero; the clamp sampler's moments use the raw mass.
        mass = big_phi_beta - big_phi_alpha
        Z = mass.clamp_min(_MASS_EPS)
        return _BoundStats(alpha=alpha, beta=beta, phi_alpha=_std_normal_pdf(alpha),
                           phi_beta=_std_normal_pdf(beta), big_phi_alpha=big_phi_alpha,
                           big_phi_beta=big_phi_beta, mass=mass, Z=Z, log_Z=Z.log())

    @property
    def support(self) -> constraints.Constraint:
        return constraints.interval(self.low, self.high)

    def log_prob(self, value: Tensor) -> Tensor:
        z = (value - self.loc) / self.scale
        gaussian = _std_normal_log_pdf(z) - self.scale.log()
        if self.sampling_mode == "clamp":
            # The pre-clamp Gaussian's density: the clamped draw has point masses on
            # the bounds, so it has no density there. Sampling-only (class docstring).
            return gaussian
        # Out-of-support values are a legitimate query (density 0 → −inf), not an
        # error, so the support is handled by ``torch.where`` rather than
        # ``_validate_sample`` (which would raise under validate_args).
        log_p = gaussian - self._stats.log_Z
        in_support = (value >= self.low) & (value <= self.high)
        return torch.where(in_support, log_p, torch.full_like(log_p, float("-inf")))

    def cdf(self, value: Tensor) -> Tensor:
        z = (value - self.loc) / self.scale
        if self.sampling_mode == "clamp":
            # The clamped draw: the Gaussian CDF inside the box, the outside mass as
            # jumps on the bounds.
            p = _std_normal_cdf(z)
            return torch.where(value < self.low, torch.zeros_like(p),
                               torch.where(value >= self.high, torch.ones_like(p), p))
        s = self._stats
        return ((_std_normal_cdf(z) - s.big_phi_alpha) / s.Z).clamp(0.0, 1.0)

    def icdf(self, value: Tensor) -> Tensor:
        if self.sampling_mode == "clamp":
            p = value.clamp(_ICDF_EPS, 1.0 - _ICDF_EPS)
            gaussian = self.loc + self.scale * (_SQRT2 * torch.erfinv(2.0 * p - 1.0))
            return gaussian.clamp(self.low, self.high)
        # Invert the truncated CDF: Φ(z) = Φ(α) + value·Z, then unstandardize.
        s = self._stats
        p = (s.big_phi_alpha + value * s.Z).clamp(_ICDF_EPS, 1.0 - _ICDF_EPS)
        return self.loc + self.scale * (_SQRT2 * torch.erfinv(2.0 * p - 1.0))

    def _clamp_sample(self, shape: torch.Size) -> Tensor:
        """The clamp sampler: ``loc + σ·ε``, the noise clipped to ``±noise_clip`` when
        set, hard-clamped onto ``[low + inset, high − inset]`` (:func:`clamp_inset`).
        Straight-through: the value is the clamped draw, the gradient the unclamped
        one's, so a draw pinned on the box still moves the mean."""
        noise = _standard_normal(shape, dtype=self.loc.dtype, device=self.loc.device)
        noise = noise * self.scale
        if self.noise_clip is not None:
            noise = noise.clamp(-self.noise_clip, self.noise_clip)
        x = self.loc + noise
        inset = clamp_inset(self.low, self.high)
        clamped = x.clamp(self.low + inset, self.high - inset)
        return x - x.detach() + clamped.detach()

    def with_noise(self, scale: Tensor, noise_clip: Tensor | None) -> TruncatedGaussian:
        """This distribution's family — bounds and ``sampling_mode`` — recentred on
        ``loc`` (the mode under ``tanh_loc``; the raw mean otherwise) with another noise
        scale and clip.

        The off-policy actor objective draws its action from it with the critic
        target's smoothing noise, so the draw follows the head's own sampler: a
        renormalized truncated draw under ``icdf``, the straight-through clamped
        draw under ``clamp``. Both are reparameterized — the gradient reaches
        ``loc`` through the standardized bounds under ``icdf`` and straight through
        the clamp under ``clamp``. Pass device tensors for ``scale`` and
        ``noise_clip`` on a hot path: a Python number is copied host-to-device.
        """
        # The bounds are this distribution's device tensors: validated by whoever built
        # the family, so the rebuild reads nothing on the host.
        return TruncatedGaussian(
            self.loc, scale, self.low, self.high, tanh_loc=False, noise_clip=noise_clip,
            sampling_mode=self.sampling_mode, validate_args=False)

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        shape = self._extended_shape(sample_shape)
        if self.sampling_mode == "clamp":
            return self._clamp_sample(shape)
        u = torch.rand(shape, dtype=self.loc.dtype, device=self.loc.device)
        # icdf is reparameterized (differentiable in loc/scale); clamp guards the
        # rare numerical drift a hair outside the bounds so log_prob stays finite.
        sample = self.icdf(u)
        if self.noise_clip is not None:
            # Bound the step away from the mean, not the action itself. Written
            # as loc + clamp(sample − loc) rather than clamping the action so a
            # saturated draw still carries gradient to loc, which is how DrQ-v2's
            # loc + clipped-noise behaves.
            sample = self.loc + (sample - self.loc).clamp(
                -self.noise_clip, self.noise_clip)
        return sample.clamp(self.low, self.high)

    @property
    def mean(self) -> Tensor:
        s = self._stats
        if self.sampling_mode == "clamp":
            # E[clamp(X)]: the outside mass sits on the bounds; inside the box the
            # Gaussian's partial first moment μ·M + σ(φ(α) − φ(β)).
            inside = self.loc * s.mass + self.scale * (s.phi_alpha - s.phi_beta)
            return self.low * s.big_phi_alpha + self.high * (1.0 - s.big_phi_beta) + inside
        return self.loc + self.scale * (s.phi_alpha - s.phi_beta) / s.Z

    @property
    def variance(self) -> Tensor:
        s = self._stats
        if self.sampling_mode == "clamp":
            # E[(clamp(X) − m)²] about the clamped mean m: the outside mass sits on the
            # bounds, inside the box the Gaussian's partial second moment about m,
            # (μ−m)²·M + 2(μ−m)σ(φ(α) − φ(β)) + σ²(M + αφ(α) − βφ(β)). Written about m
            # rather than as E[clamp(X)²] − m², whose two terms grow with the bound
            # magnitude and cancel to a negative float32 result (a NaN stddev) once the
            # draw saturates; the clamp only absorbs the cross term's rounding noise.
            m = self.mean
            mu = self.loc - m
            first = s.phi_alpha - s.phi_beta
            second = s.mass + s.alpha * s.phi_alpha - s.beta * s.phi_beta
            inside = mu.pow(2) * s.mass + 2.0 * mu * self.scale * first + self.scale.pow(2) * second
            outside = ((self.low - m).pow(2) * s.big_phi_alpha
                       + (self.high - m).pow(2) * (1.0 - s.big_phi_beta))
            return (outside + inside).clamp_min(0.0)
        skew = (s.alpha * s.phi_alpha - s.beta * s.phi_beta) / s.Z
        ratio = (s.phi_alpha - s.phi_beta) / s.Z
        return self.scale.pow(2) * (1.0 + skew - ratio.pow(2))

    @property
    def mode(self) -> Tensor:
        """Deterministic (greedy) action: ``loc`` clamped to ``[low, high]``."""
        return self.loc.clamp(self.low, self.high)

    def entropy(self) -> Tensor:
        if self.sampling_mode == "clamp":
            # The pre-clamp Gaussian's: a law with point masses has no differential
            # entropy. Sampling-only (class docstring).
            return self.scale.log() + _LOG_SQRT_2PI_E
        s = self._stats
        tail = (s.beta * s.phi_beta - s.alpha * s.phi_alpha) / s.Z
        return self.scale.log() + _LOG_SQRT_2PI_E + s.log_Z - 0.5 * tail


def truncated_gaussian_kl(p: TruncatedGaussian, q: TruncatedGaussian) -> Tensor:
    """Closed-form ``KL(p‖q)`` for two truncated Gaussians on the same support.

    Reuses ``p``'s truncated mean ``m`` / variance ``v`` and the two log-masses::

        KL = log(σ_q/σ_p) + log(Z_q/Z_p)
             + [v + (m−μ_q)²]/(2σ_q²) − [v + (m−μ_p)²]/(2σ_p²)

    (derive by taking ``E_p[log p − log q]``; the shared ``−½log(2π)`` cancels and
    ``E_p[(x−c)²] = v + (m−c)²``). It reduces to the Gaussian KL as the bounds
    widen. Returns a per-dim tensor — the caller sums over the action dimension.

    Raises:
        ValueError: if ``p`` and ``q`` do not share ``[low, high]`` (KL is
            otherwise ill-defined where the supports differ), or if either uses
            ``sampling_mode="clamp"`` (a law with point masses on the bounds, to
            which this closed form does not apply).
    """
    if not (torch.equal(p.low, q.low) and torch.equal(p.high, q.high)):
        raise ValueError("truncated_gaussian_kl requires identical support [low, high].")
    if p.sampling_mode != "icdf" or q.sampling_mode != "icdf":
        raise ValueError(
            "truncated_gaussian_kl is the closed form for the renormalized truncated "
            "normal (sampling_mode='icdf'); under sampling_mode='clamp' the law has "
            "point masses on the bounds and this KL does not apply.")
    m, v = p.mean, p.variance
    term_p = (v + (m - p.loc).pow(2)) / (2.0 * p.scale.pow(2))
    term_q = (v + (m - q.loc).pow(2)) / (2.0 * q.scale.pow(2))
    return (q.scale.log() - p.scale.log() + q._stats.log_Z - p._stats.log_Z
            + term_q - term_p)


@register_kl(TruncatedGaussian, TruncatedGaussian)
def _kl_truncated_gaussian(p: TruncatedGaussian, q: TruncatedGaussian) -> Tensor:
    return truncated_gaussian_kl(p, q)
