"""Tests for the bounded action distributions in ``dex_rl.utils.distributions``.

``TanhGaussian`` (SAC/MPO tanh squashing) and ``TruncatedGaussian`` (full
statistical truncation): log-prob correctness (tanh change-of-variables /
truncated renormalization), reparameterized sampling within bounds, closed-form
moments vs Monte-Carlo, KL (transform-invariant for tanh; closed-form for
truncated), boundary numerical safety, and the TD3 clipped-noise primitive.
"""

import pytest
import math

import torch
from torch.distributions import Normal, kl_divergence

from dex_rl.utils.distributions import (
    CLAMP_MARGIN,
    TanhGaussian,
    TruncatedGaussian,
    clamp_inset,
    truncated_gaussian_kl,
)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


# ---------------------------------------------------------------------------
# TanhGaussian
# ---------------------------------------------------------------------------


def test_tanh_samples_within_bounds():
    d = TanhGaussian(torch.randn(1000, 3), torch.rand(1000, 3) + 0.1)
    assert (d.rsample().abs() < 1.0).all()


def test_tanh_custom_bounds():
    lo, hi = -2.0, 3.0
    d = TanhGaussian(torch.randn(1000, 3), torch.ones(1000, 3), low=lo, high=hi)
    a = d.rsample()
    assert (a >= lo).all() and (a <= hi).all()


def test_tanh_log_prob_matches_change_of_variables():
    """log q(a) = log p(x) − log|d tanh/dx|, elementwise (caller sums the dim)."""
    loc, scale = torch.randn(5, 4), torch.rand(5, 4) + 0.2
    x = torch.randn(5, 4) * 0.5
    a = torch.tanh(x)
    ref = Normal(loc, scale).log_prob(x) - torch.log(1.0 - a.pow(2) + 1e-12)
    assert torch.allclose(TanhGaussian(loc, scale).log_prob(a), ref, atol=1e-4)


def test_tanh_mode_is_squashed_mean():
    loc = torch.randn(6, 3)
    assert torch.allclose(TanhGaussian(loc, torch.ones(6, 3)).mode, torch.tanh(loc), atol=1e-6)


def test_tanh_mode_custom_bounds():
    lo, hi = 0.0, 4.0
    loc = torch.randn(6, 3)
    expected = (hi + lo) / 2 + (hi - lo) / 2 * torch.tanh(loc)
    got = TanhGaussian(loc, torch.ones(6, 3), low=lo, high=hi).mode
    assert torch.allclose(got, expected, atol=1e-5)


def test_tanh_rsample_is_reparameterized():
    loc = torch.zeros(4, 3, requires_grad=True)
    TanhGaussian(loc, torch.ones(4, 3)).rsample().sum().backward()
    assert loc.grad is not None and loc.grad.abs().sum() > 0


def test_tanh_kl_equals_base_normal_kl():
    l1, s1 = torch.randn(5, 3), torch.rand(5, 3) + 0.2
    l2, s2 = torch.randn(5, 3), torch.rand(5, 3) + 0.2
    kl_tanh = kl_divergence(TanhGaussian(l1, s1), TanhGaussian(l2, s2))
    assert torch.allclose(kl_tanh, kl_divergence(Normal(l1, s1), Normal(l2, s2)), atol=1e-5)


def test_tanh_kl_equals_base_with_custom_bounds():
    l1, s1 = torch.randn(5, 3), torch.rand(5, 3) + 0.2
    l2, s2 = torch.randn(5, 3), torch.rand(5, 3) + 0.2
    kl_tanh = kl_divergence(
        TanhGaussian(l1, s1, low=-2, high=2), TanhGaussian(l2, s2, low=-2, high=2)
    )
    assert torch.allclose(kl_tanh, kl_divergence(Normal(l1, s1), Normal(l2, s2)), atol=1e-5)


def test_tanh_kl_mismatched_bounds_raises():
    loc, scale = torch.randn(3), torch.ones(3)
    with pytest.raises(NotImplementedError):
        kl_divergence(
            TanhGaussian(loc, scale, low=-1, high=1),
            TanhGaussian(loc, scale, low=-2, high=2),
        )


def test_tanh_boundary_log_prob_is_finite():
    """Scoring an action exactly on the ±1 boundary must not produce NaN/inf
    (SafeTanhTransform clamps before atanh)."""
    lp = TanhGaussian(torch.zeros(3), torch.ones(3)).log_prob(torch.tensor([1.0, -1.0, 0.999999]))
    assert torch.isfinite(lp).all()


def test_tanh_entropy_shape_and_attached_gradient():
    """entropy() is a per-dim reparameterized MC estimate whose gradient reaches
    scale (attached) — the correct entropy-bonus gradient (a detached sample
    would give a zero-mean, non-differentiable bonus)."""
    loc = torch.zeros(4, 3, requires_grad=True)
    scale = torch.full((4, 3), 0.5, requires_grad=True)
    ent = TanhGaussian(loc, scale).entropy()
    assert ent.shape == (4, 3)  # per-dim, like Normal.entropy(); caller reduces
    ent.sum().backward()
    assert scale.grad is not None and scale.grad.abs().sum() > 0


def test_tanh_entropy_is_stochastic():
    d = TanhGaussian(torch.zeros(8, 3), torch.ones(8, 3))
    assert not torch.allclose(d.entropy(), d.entropy())  # a fresh sample each call


def test_tanh_entropy_below_base_gaussian():
    """Squashing into a bounded box lowers entropy:
    H(tanh) = H(base) + E[log(1 - tanh^2)] <= H(base)."""
    loc, scale = torch.zeros(20000, 3), torch.ones(20000, 3)
    tanh_h = TanhGaussian(loc, scale).entropy().sum(-1).mean()
    base_h = Normal(loc, scale).entropy().sum(-1).mean()
    assert tanh_h < base_h


# ---------------------------------------------------------------------------
# TruncatedGaussian
# ---------------------------------------------------------------------------


def test_trunc_samples_within_bounds():
    d = TruncatedGaussian(torch.randn(2000, 3), torch.rand(2000, 3) + 0.1, -1.0, 1.0)
    a = d.rsample()
    assert (a >= -1.0).all() and (a <= 1.0).all()


def test_trunc_log_prob_outside_support_is_neg_inf():
    lp = TruncatedGaussian(torch.zeros(3), torch.ones(3), -1.0, 1.0).log_prob(
        torch.tensor([0.0, 1.5, -2.0])
    )
    assert torch.isfinite(lp[0]) and lp[1] == float("-inf") and lp[2] == float("-inf")


def test_trunc_density_integrates_to_one():
    lo, hi = -1.0, 1.0
    d = TruncatedGaussian(torch.tensor([0.3]), torch.tensor([0.7]), lo, hi)
    xs = torch.linspace(lo, hi, 20001).unsqueeze(-1)
    integral = torch.trapz(d.log_prob(xs).exp().squeeze(-1), xs.squeeze(-1))
    assert abs(integral.item() - 1.0) < 1e-3


def test_trunc_mean_var_entropy_match_mc():
    d = TruncatedGaussian(torch.tensor([0.4]), torch.tensor([0.8]), -1.0, 1.0)
    s = d.sample((400000,))
    assert abs(d.mean.item() - s.mean().item()) < 5e-3
    assert abs(d.variance.item() - s.var().item()) < 5e-3
    assert abs(d.entropy().item() - (-d.log_prob(s).mean().item())) < 5e-3


def test_trunc_cdf_icdf_round_trip():
    d = TruncatedGaussian(torch.randn(50), torch.rand(50) + 0.2, -1.0, 1.0)
    p = torch.rand(50) * 0.98 + 0.01
    assert torch.allclose(d.cdf(d.icdf(p)), p, atol=1e-4)


def test_trunc_mode_is_clamped_loc():
    d = TruncatedGaussian(torch.tensor([-3.0, 0.2, 5.0]), torch.ones(3), -1.0, 1.0)
    assert torch.allclose(d.mode, torch.tensor([-1.0, 0.2, 1.0]))


def test_trunc_rsample_is_reparameterized():
    loc = torch.zeros(4, 3, requires_grad=True)
    TruncatedGaussian(loc, torch.ones(4, 3), -1.0, 1.0).rsample().sum().backward()
    assert loc.grad is not None and loc.grad.abs().sum() > 0


def test_trunc_kl_self_is_zero():
    d = TruncatedGaussian(torch.randn(5, 3), torch.rand(5, 3) + 0.2, -1.0, 1.0)
    assert kl_divergence(d, d).abs().max() < 1e-5


def test_trunc_kl_matches_mc():
    p = TruncatedGaussian(torch.tensor([0.2]), torch.tensor([0.7]), -1.0, 1.0)
    q = TruncatedGaussian(torch.tensor([-0.3]), torch.tensor([0.9]), -1.0, 1.0)
    s = p.sample((500000,))
    mc = (p.log_prob(s) - q.log_prob(s)).mean().item()
    assert abs(kl_divergence(p, q).item() - mc) < 1e-2


def test_trunc_kl_wide_bounds_reduces_to_gaussian():
    l1, s1 = torch.tensor([0.3]), torch.tensor([0.8])
    l2, s2 = torch.tensor([-0.2]), torch.tensor([1.1])
    kl_t = truncated_gaussian_kl(
        TruncatedGaussian(l1, s1, -40.0, 40.0), TruncatedGaussian(l2, s2, -40.0, 40.0)
    )
    assert torch.allclose(kl_t, kl_divergence(Normal(l1, s1), Normal(l2, s2)), atol=1e-4)


def test_trunc_kl_mismatched_support_raises():
    with pytest.raises(ValueError, match="identical support"):
        truncated_gaussian_kl(
            TruncatedGaussian(torch.zeros(3), torch.ones(3), -1.0, 1.0),
            TruncatedGaussian(torch.zeros(3), torch.ones(3), -2.0, 2.0),
        )


def test_trunc_requires_finite_bounds():
    with pytest.raises(ValueError, match="finite"):
        TruncatedGaussian(torch.zeros(3), torch.ones(3), float("-inf"), 1.0)


def test_trunc_requires_low_below_high():
    with pytest.raises(ValueError, match="low < high"):
        TruncatedGaussian(torch.zeros(3), torch.ones(3), 1.0, -1.0)


def test_trunc_per_dim_bounds():
    lo, hi = torch.tensor([-1.0, -2.0, 0.0]), torch.tensor([1.0, 2.0, 3.0])
    a = TruncatedGaussian(torch.randn(500, 3), torch.ones(500, 3), lo, hi).rsample()
    assert (a >= lo).all() and (a <= hi).all()


# --- truncated tanh_loc (DrQ-v2: tanh the mean, then truncate) ---


def test_trunc_tanh_loc_mode_is_tanh_mean():
    raw = torch.tensor([-4.0, 0.3, 4.0])
    d = TruncatedGaussian(raw, torch.ones(3), -1.0, 1.0, tanh_loc=True)
    assert torch.allclose(d.mode, torch.tanh(raw), atol=1e-6)  # deterministic action = tanh(loc)
    assert (d.mode.abs() <= 1.0).all()


def test_trunc_tanh_loc_preserves_raw_loc():
    raw = torch.randn(6)
    d = TruncatedGaussian(raw, torch.ones(6), -1.0, 1.0, tanh_loc=True)
    assert torch.allclose(d.raw_loc, raw)  # round-trip param
    assert torch.allclose(d.loc, torch.tanh(raw), atol=1e-6)  # effective (in-bounds) loc


def test_trunc_tanh_loc_mean_and_samples_in_bounds():
    d = TruncatedGaussian(torch.tensor([[8.0, -8.0]]), torch.ones(1, 2), -1.0, 1.0, tanh_loc=True)
    assert (d.mean.abs() <= 1.0).all()  # tanh'd mean keeps E[X] in-bounds even for extreme loc
    big = TruncatedGaussian(torch.randn(2000, 2) * 3, torch.ones(2000, 2), -1.0, 1.0, tanh_loc=True)
    assert (big.rsample().abs() <= 1.0).all()


def test_trunc_tanh_loc_custom_bounds_mode():
    lo, hi, raw = 0.0, 4.0, torch.randn(5)
    d = TruncatedGaussian(raw, torch.ones(5), lo, hi, tanh_loc=True)
    assert torch.allclose(d.mode, (hi + lo) / 2 + (hi - lo) / 2 * torch.tanh(raw), atol=1e-5)


def test_trunc_tanh_loc_kl_self_zero():
    p = TruncatedGaussian(torch.tensor([2.0]), torch.tensor([0.7]), -1.0, 1.0, tanh_loc=True)
    q = TruncatedGaussian(torch.tensor([-2.0]), torch.tensor([0.9]), -1.0, 1.0, tanh_loc=True)
    assert kl_divergence(p, p).abs().max() < 1e-5 and kl_divergence(p, q).item() >= 0


@pytest.mark.parametrize("loc_magnitude", [1.0, 6.0, 12.0])
def test_tanh_log_prob_of_its_own_sample_must_not_re_invert(loc_magnitude):
    """Scoring a fresh sample must reuse the latent, never invert the action.

    `SafeTanhTransform` clamps to ±(1−eps) before `atanh` so that re-scoring a
    boundary action stays finite — which works by *discarding* information. For
    a saturated action the recovered latent is capped near 8.3 whatever the true
    one was, so `log_prob` is evaluated at the wrong point. `cache_size=1` is
    what avoids it: `TransformedDistribution.log_prob` reuses the latent
    `rsample` produced and never inverts at all.

    That makes the cache load-bearing for correctness, not precision. Bypassing
    it looks harmless on an untrained actor — 1e-5 at |loc|=1 — and is
    catastrophic on a trained one, which saturates: at |loc|=12 the re-inverting
    form returns −59.8 where the true value is +22.4. Both SAC's entropy term
    and its target `next_log_prob` score fresh samples, so an off-policy run
    collapses to negative reward rather than failing loudly.

    Asserted against a Normal scored analytically, so this pins the value itself
    rather than agreement with whatever `TransformedDistribution` happens to do.
    """
    torch.manual_seed(0)
    loc = torch.full((512, 8), loc_magnitude)
    scale = torch.full((512, 8), 0.3)
    dist = TanhGaussian(loc, scale)

    sample = dist.rsample()
    got = dist.log_prob(sample)

    # log p(y) = log p(x) − log|dy/dx| for the x that actually produced y, which
    # only the cache still knows. Recovered here from the transform's own cache
    # so the reference does not re-invert either.
    latent, _ = dist.transforms[0]._cached_x_y
    want = (Normal(loc, scale).log_prob(latent)
            - dist.transforms[0].log_abs_det_jacobian(latent, sample))

    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("loc_magnitude", [1.0, 12.0])
@pytest.mark.parametrize("replayed", [False, True], ids=["fresh", "replayed"])
def test_tanh_log_prob_is_bitwise_the_generic_transform_path(loc_magnitude, replayed):
    """The override exists to skip `Transform.inv`, nothing else.

    `inv` builds the inverse lazily behind a weakref that torch 2.5.1 cannot
    trace; `_inv_call` is the same operation one indirection earlier, cache
    included. So this must be a pure refactor — bitwise, in both regimes and at
    both ends of saturation, not merely close on an untrained actor. An earlier
    attempt reached for `_inverse` instead, which drops the cache: it agreed to
    1e-5 at |loc|=1 and returned −59.8 against +22.4 at |loc|=12, and collapsed
    an off-policy run to −40 reward.
    """
    from torch.distributions import TransformedDistribution

    torch.manual_seed(0)
    loc = torch.full((512, 8), loc_magnitude)
    dist = TanhGaussian(loc, torch.full((512, 8), 0.3))
    action = dist.rsample()
    if replayed:
        # Not the cached tensor, so the cache misses and both sides invert.
        action = action.detach().clone()

    got = dist.log_prob(action)
    want = TransformedDistribution.log_prob(dist, action)

    torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("loc_magnitude", [1.0, 12.0])
def test_tanh_log_prob_gradients_are_bitwise_the_generic_path(loc_magnitude):
    """Values agreeing is not enough for something a loss differentiates.

    The reverted attempt was checked on values alone, on an unsaturated actor,
    and shipped. `entropy()` is `−log_prob` of a reparameterized draw, so this
    scores the gradient SAC actually follows.
    """
    from torch.distributions import TransformedDistribution

    def entropy_grads(use_override):
        loc = torch.full((512, 8), loc_magnitude, requires_grad=True)
        scale = torch.full((512, 8), 0.3, requires_grad=True)
        torch.manual_seed(7)
        dist = TanhGaussian(loc, scale)
        action = dist.rsample()
        log_prob = (dist.log_prob(action) if use_override
                    else TransformedDistribution.log_prob(dist, action))
        (-log_prob).sum().backward()
        return loc.grad, scale.grad

    ours_loc, ours_scale = entropy_grads(True)
    base_loc, base_scale = entropy_grads(False)

    torch.testing.assert_close(ours_loc, base_loc, rtol=0, atol=0)
    torch.testing.assert_close(ours_scale, base_scale, rtol=0, atol=0)


def test_tanh_log_prob_materializes_no_inverse_transform():
    """The property this override exists to avoid, asserted rather than assumed.

    `Transform.inv` caches into `_inv`; if `log_prob` still reached it the
    attribute would be populated afterwards, and the graph break would be back
    on the torch that cannot trace it — which no CPU test would otherwise catch.
    """
    torch.manual_seed(0)
    dist = TanhGaussian(torch.randn(8, 3), torch.rand(8, 3) + 0.1)

    dist.log_prob(dist.rsample())

    for transform in dist.transforms:
        assert transform._inv is None, (
            f"{type(transform).__name__}.inv was materialized, so log_prob "
            f"still goes through the weakref this override exists to avoid")


def test_tanh_log_prob_of_a_fresh_sample_is_cache_exact_for_any_box():
    """A non-unit box appends an AffineTransform; without cache_size=1 its
    _inv_call allocates a fresh tensor, the tanh cache's identity check never
    hits, and log_prob(rsample()) silently takes the lossy atanh path. The
    unit-box distribution over the SAME base draw is ground truth: the
    affine's log-det is the only difference."""
    loc = torch.full((4096, 3), 3.0)
    scale = torch.full((4096, 3), 4.0)
    torch.manual_seed(1)
    unit = TanhGaussian(loc, scale)
    sample_unit = unit.rsample()
    lp_unit = unit.log_prob(sample_unit)

    torch.manual_seed(1)
    wide = TanhGaussian(loc, scale, low=-2.0, high=2.0)
    sample_wide = wide.rsample()
    lp_wide = wide.log_prob(sample_wide)

    assert torch.allclose(sample_wide, 2.0 * sample_unit, atol=1e-6)
    assert torch.allclose(lp_wide, lp_unit - math.log(2.0), atol=1e-4)


# ---------------------------------------------------------------------------
# TruncatedGaussian sampling_mode="clamp"
# ---------------------------------------------------------------------------


class _ReferenceTruncatedNormal(torch.distributions.Normal):
    """A ``Normal`` whose draw is hard-clamped onto the box with a straight-through
    gradient, written independently of :class:`TruncatedGaussian`: the oracle the
    clamp sampler must match bitwise."""

    def __init__(self, loc, scale, low=-1.0, high=1.0, eps=1e-6):
        super().__init__(loc, scale, validate_args=False)
        self.low, self.high, self.eps = low, high, eps

    def _clamp(self, x):
        clamped_x = torch.clamp(x, self.low + self.eps, self.high - self.eps)
        return x - x.detach() + clamped_x.detach()

    def sample(self, clip=None, sample_shape=torch.Size()):
        from torch.distributions.utils import _standard_normal
        shape = self._extended_shape(sample_shape)
        eps = _standard_normal(shape, dtype=self.loc.dtype, device=self.loc.device)
        eps *= self.scale
        if clip is not None:
            eps = torch.clamp(eps, -clip, clip)
        return self._clamp(self.loc + eps)


def test_tensor_bounds_are_the_callers_to_validate_like_noise_clip():
    """Scalar bounds are checked in Python; tensor bounds are validated by whoever built them
    (the head's ``_parse_action_bounds``, once), so neither the head's per-forward construction
    nor the actor objective's ``with_noise`` rebuild reads a tensor on the host -- inside the
    captured actor graph that read would be a capture failure. Counted through
    ``Tensor.__bool__``, the read the old tensor check performed."""
    low, high = torch.tensor([-1.0, -0.5]), torch.tensor([1.0, 2.0])
    count = {"n": 0}
    original = torch.Tensor.__bool__

    def counting(self):
        count["n"] += 1
        return original(self)

    torch.Tensor.__bool__ = counting
    try:
        # ``validate_args=False`` as the head passes it: torch's own argument validation
        # (loc real, scale positive) is a host read of its own, and not the one under test.
        dist = TruncatedGaussian(torch.zeros(3, 2), torch.ones(3, 2) * 0.3, low, high,
                                 sampling_mode="clamp", validate_args=False)
        noisy = dist.with_noise(torch.tensor(0.2), torch.tensor(0.3))
    finally:
        torch.Tensor.__bool__ = original
    assert count["n"] == 0, "constructing on tensor bounds read a tensor on the host"
    assert torch.equal(noisy.low, dist.low) and torch.equal(noisy.high, dist.high)
    assert noisy.sampling_mode == "clamp"
    # The caller's responsibility, so an infinite tensor bound is not refused here ...
    TruncatedGaussian(torch.zeros(2), torch.ones(2), torch.tensor([-1.0, float("inf")]),
                      torch.tensor([1.0, 1.0]))
    # ... while a scalar one still is (test_trunc_requires_finite_bounds pins the message),
    # also when paired with a tensor bound: each scalar is checked on its own.
    with pytest.raises(ValueError, match="finite"):
        TruncatedGaussian(torch.zeros(2), torch.ones(2), float("-inf"), 1.0)
    with pytest.raises(ValueError, match="finite"):
        TruncatedGaussian(torch.zeros(2), torch.ones(2), float("-inf"), torch.tensor([1.0, 1.0]))


@pytest.mark.parametrize("clip", [None, 0.3])
def test_trunc_clamp_is_bitwise_the_reference_sampler(clip):
    """Same seed, same draw; the reference takes the squashed mean directly, ours
    squashes it via tanh_loc."""
    raw = torch.randn(4096, 3) * 2.0
    scale = torch.full((4096, 3), 0.2)
    torch.manual_seed(7)
    reference = _ReferenceTruncatedNormal(torch.tanh(raw), scale).sample(clip=clip)
    torch.manual_seed(7)
    ours = TruncatedGaussian(raw, scale, -1.0, 1.0, tanh_loc=True, noise_clip=clip,
                             sampling_mode="clamp").rsample()
    assert torch.equal(ours, reference)


def test_trunc_clamp_piles_mass_on_the_bounds_where_icdf_does_not():
    """A saturated mean (0.99, σ 0.2): the clamp sampler puts ≈ 1 − Φ(0.05) ≈ 48% of
    its draws exactly on the upper bound (less the 1e-6 margin); the renormalized
    inverse-CDF sampler puts none there."""
    loc = torch.full((200000,), 0.99)
    scale = torch.full((200000,), 0.2)
    clamp = TruncatedGaussian(loc, scale, -1.0, 1.0, sampling_mode="clamp").rsample()
    icdf = TruncatedGaussian(loc, scale, -1.0, 1.0, sampling_mode="icdf").rsample()
    upper = torch.tensor(1.0) - 1e-6
    assert (clamp <= upper).all() and (clamp >= -upper).all()
    on_bound = (clamp == upper).float().mean().item()
    expected = 1.0 - 0.5 * (1.0 + math.erf(0.05 / math.sqrt(2.0)))
    assert abs(on_bound - expected) < 5e-3, (on_bound, expected)
    assert (icdf == upper).sum() == 0 and (icdf <= 1.0).all()


def test_trunc_clamp_gradient_is_straight_through():
    """The value is the clamped draw, the gradient the unclamped one's, so
    d(sample)/d(loc) is exactly 1 on every element, pinned or not."""
    loc = torch.full((512, 2), 0.95, requires_grad=True)
    scale = torch.full((512, 2), 0.5)
    sample = TruncatedGaussian(loc, scale, -1.0, 1.0, sampling_mode="clamp").rsample()
    assert (sample == 1.0 - 1e-6).any(), "test needs draws pinned on the bound"
    sample.sum().backward()
    assert torch.equal(loc.grad, torch.ones_like(loc))


def test_trunc_clamp_noise_clip_bounds_the_step_and_keeps_the_gradient():
    loc = torch.zeros(4096, 2, requires_grad=True)
    scale = torch.full((4096, 2), 0.5)
    sample = TruncatedGaussian(loc, scale, -1.0, 1.0, noise_clip=0.1,
                               sampling_mode="clamp").rsample()
    assert (sample - loc).abs().max() <= 0.1 + 1e-6
    assert ((sample - loc).abs() >= 0.1 - 1e-6).any(), "test needs clipped draws"
    sample.sum().backward()
    assert torch.equal(loc.grad, torch.ones_like(loc))


def test_trunc_clamp_mean_and_variance_match_mc():
    d = TruncatedGaussian(torch.tensor([0.7, -0.2]), torch.tensor([0.5, 0.9]), -1.0, 1.0,
                          sampling_mode="clamp")
    s = d.sample((400000,))
    assert torch.allclose(d.mean, s.mean(0), atol=5e-3)
    assert torch.allclose(d.variance, s.var(0), atol=5e-3)


@pytest.mark.parametrize("loc, scale", [(1000.0, 0.3), (1000.5, 0.3), (-1001.0, 0.3), (-1000.1, 0.1)])
def test_trunc_clamp_variance_stays_finite_when_the_draw_saturates_a_large_box(loc, scale):
    """A mean on or past a bound of magnitude 1000 pins every draw on that bound, so
    the variance is ~0. Written as E[clamp(X)²] − E[clamp(X)]² the two float32 terms
    are ~1e6 and cancelled to −0.125, a NaN stddev; the second moment about the clamped
    mean stays finite and non-negative."""
    d = TruncatedGaussian(torch.tensor([loc]), torch.tensor([scale]), -1000.0, 1000.0,
                          sampling_mode="clamp")
    assert torch.isfinite(d.stddev).all()
    assert (d.variance >= 0.0).all()
    assert torch.allclose(d.variance, d.sample((200000,)).var(0), atol=1e-2)


def test_trunc_clamp_variance_about_the_mean_matches_mc_on_a_large_box():
    d = TruncatedGaussian(torch.tensor([900.0, 60.0]), torch.tensor([100.0, 5.0]),
                          torch.tensor([-1000.0, -64.0]), torch.tensor([1000.0, 64.0]),
                          sampling_mode="clamp")
    s = d.sample((400000,))
    assert torch.allclose(d.mean, s.mean(0), rtol=2e-3)
    assert torch.allclose(d.variance, s.var(0), rtol=1e-2)


@pytest.mark.parametrize("bound", [64.0, 1000.0])
def test_trunc_clamp_inset_survives_rounding_next_to_a_large_bound(bound):
    """1e-6 is below float32 spacing once |bound| >= 64, so ``high − 1e-6 == high``
    and a fixed inset would let every saturated draw land exactly on the bound. The
    inset grows to a few ulps of the bound there, so no draw does; a unit box keeps
    the 1e-6 inset unchanged."""
    high = torch.tensor(bound)
    assert high - CLAMP_MARGIN == high, "test needs a bound where 1e-6 rounds away"
    loc = torch.full((100000,), 2.0 * bound)
    d = TruncatedGaussian(loc, torch.ones_like(loc), -bound, bound, sampling_mode="clamp")
    x = d.rsample()
    assert (x < bound).all() and (x > -bound).all()
    assert (x == bound - clamp_inset(d.low, d.high)).all(), "every draw saturates onto the inset"
    unit = clamp_inset(torch.tensor([-1.0]), torch.tensor([1.0]))
    assert torch.equal(unit, torch.tensor([CLAMP_MARGIN]))


@pytest.mark.parametrize("clip", [None, 0.3])
def test_trunc_clamp_draws_stay_inside_the_insets_when_loc_is_far_outside_the_box(clip):
    """``loc`` = 5 with σ = 1 on a unit box: every draw is ``loc + noise`` (clipped to
    ±noise_clip when set) before the box clamp, so it must land exactly on the upper
    inset — a box clamp applied before the noise clip would let ``loc + clipped noise``
    leave the box."""
    loc = torch.full((50000, 2), 5.0)
    scale = torch.ones_like(loc)
    x = TruncatedGaussian(loc, scale, -1.0, 1.0, noise_clip=clip, sampling_mode="clamp").rsample()
    neg = TruncatedGaussian(-loc, scale, -1.0, 1.0, noise_clip=clip, sampling_mode="clamp").rsample()
    assert (x <= 1.0 - CLAMP_MARGIN).all() and (x >= -1.0 + CLAMP_MARGIN).all()
    assert (neg <= 1.0 - CLAMP_MARGIN).all() and (neg >= -1.0 + CLAMP_MARGIN).all()
    # Unclipped, only the ~Φ(−4) tail of the noise reaches back into the box; clipped
    # to ±0.3 no draw can, so every one sits on the inset.
    on_inset = (x == 1.0 - CLAMP_MARGIN).float().mean().item()
    on_neg_inset = (neg == -1.0 + CLAMP_MARGIN).float().mean().item()
    floor = 1.0 if clip is not None else 0.9999
    assert on_inset >= floor and on_neg_inset >= floor, (on_inset, on_neg_inset)


def test_trunc_clamp_cdf_has_jumps_on_the_bounds_and_icdf_inverts_it():
    d = TruncatedGaussian(torch.tensor([0.6]), torch.tensor([0.5]), -1.0, 1.0, sampling_mode="clamp")
    normal = Normal(torch.tensor([0.6]), torch.tensor([0.5]))
    x = torch.tensor([-1.5, -0.5, 0.5, 0.99, 1.0, 1.5])
    expected = normal.cdf(x)
    expected[0] = 0.0
    expected[-2:] = 1.0
    assert torch.allclose(d.cdf(x), expected, atol=1e-6)
    p = torch.linspace(0.05, 0.95, 19)
    q = d.icdf(p)
    assert (q >= -1.0).all() and (q <= 1.0).all()
    interior = (q > -1.0) & (q < 1.0)
    assert torch.allclose(d.cdf(q)[interior], p[interior], atol=1e-4)


def test_trunc_clamp_log_prob_and_entropy_are_the_pre_clamp_gaussians():
    """Finite on the bounds, no renormalization, and therefore not the density of
    the clamped action (the reference sampler above inherits them from ``Normal`` too)."""
    loc, scale = torch.tensor([0.8]), torch.tensor([0.4])
    clamp = TruncatedGaussian(loc, scale, -1.0, 1.0, sampling_mode="clamp")
    icdf = TruncatedGaussian(loc, scale, -1.0, 1.0)
    normal = Normal(loc, scale)
    x = torch.tensor([-1.0, 0.3, 1.0 - 1e-6])
    assert torch.allclose(clamp.log_prob(x), normal.log_prob(x))
    assert not torch.allclose(clamp.log_prob(x), icdf.log_prob(x))
    assert torch.allclose(clamp.entropy(), normal.entropy())


def test_trunc_clamp_kl_raises():
    p = TruncatedGaussian(torch.zeros(2), torch.ones(2), -1.0, 1.0, sampling_mode="clamp")
    q = TruncatedGaussian(torch.zeros(2), torch.ones(2), -1.0, 1.0)
    with pytest.raises(ValueError, match="sampling_mode='clamp'"):
        truncated_gaussian_kl(p, q)
    with pytest.raises(ValueError, match="sampling_mode='clamp'"):
        kl_divergence(q, p)


def test_trunc_sampling_is_validated():
    with pytest.raises(ValueError, match="sampling_mode must be one of"):
        TruncatedGaussian(torch.zeros(2), torch.ones(2), -1.0, 1.0, sampling_mode="reject")


def test_trunc_clamp_never_computes_the_renormalization_statistics():
    """The clamp sampler and its density / entropy / mode are the pre-clamp Gaussian's; the
    standardized-bound statistics (the erf chain) serve the renormalized law and the
    moments. They are computed on first use, so a TD3 forward under ``clamp`` never pays
    for them, while ``icdf`` computes them at its first draw."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class _CountErf(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func.overloadpacket in (torch.ops.aten.erf, torch.ops.aten.erf_):
                self.n += 1
            return func(*args, **(kwargs or {}))

    loc, scale = torch.randn(64, 3), torch.full((64, 3), 0.3)
    with _CountErf() as erf:
        clamp = TruncatedGaussian(loc, scale, -1.0, 1.0, sampling_mode="clamp")
        x = clamp.rsample()
        clamp.log_prob(x), clamp.entropy(), clamp.mode
    assert erf.n == 0 and clamp._stats_cache is None
    with _CountErf() as erf:
        clamp.mean
    assert erf.n > 0 and clamp._stats_cache is not None  # computed on demand, once
    with _CountErf() as erf:
        clamp.variance, clamp.cdf(x)
    assert erf.n == 1  # cdf's own Φ(z); the stats are cached
    with _CountErf() as erf:
        icdf = TruncatedGaussian(loc, scale, -1.0, 1.0, sampling_mode="icdf")
        assert erf.n == 0
        icdf.rsample()
    assert erf.n > 0 and icdf._stats_cache is not None


@pytest.mark.parametrize("mode", ["icdf", "clamp"])
def test_trunc_with_noise_recentres_the_same_family(mode):
    """``with_noise`` keeps the bounds and the sampler, recentres on the squashed
    mean, takes tensor scale / clip, bounds the step by the clip and stays
    differentiable in the original (pre-tanh) mean under both samplers."""
    raw = torch.randn(64, 3, requires_grad=True)
    d = TruncatedGaussian(raw, torch.full((64, 3), 0.1), -1.0, 1.0, tanh_loc=True,
                          sampling_mode=mode)
    n = d.with_noise(torch.tensor(0.2), torch.tensor(0.3))
    assert n.sampling_mode == mode
    assert torch.equal(n.loc, d.loc) and torch.equal(n.low, d.low) and torch.equal(n.high, d.high)
    assert torch.allclose(n.scale, torch.full((64, 3), 0.2))
    s = n.rsample()
    assert (s - d.loc).abs().max() <= 0.3 + 1e-6 and (s.abs() <= 1.0).all()
    s.sum().backward()
    assert raw.grad is not None and (raw.grad.abs() > 0).all()


def test_trunc_tensor_noise_clip_is_the_callers_to_validate():
    """A scalar clip is range-checked at construction; a tensor clip (materialized on the
    device once by the caller) is not read — a device read per forward would be a host sync."""
    with pytest.raises(ValueError, match="noise_clip must be > 0"):
        TruncatedGaussian(torch.zeros(2), torch.ones(2), -1.0, 1.0, noise_clip=0.0)
    d = TruncatedGaussian(torch.zeros(4, 2), torch.ones(4, 2), -1.0, 1.0,
                          noise_clip=torch.tensor(0.25), sampling_mode="clamp")
    assert d.rsample().abs().max() <= 0.25 + 1e-6
