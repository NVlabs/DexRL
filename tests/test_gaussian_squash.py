"""Tests for GaussianActionHeadBlock output squashing (squash = tanh / truncated).

The pure distributions live in test_squashed_distributions.py; here we cover the
head integration: distribution wiring, the bounded ``mode`` output, entropy
semantics, base-param round-trip (analytical KL), fail-loud validation, per-dim
bounds, and an end-to-end PPO update.
"""

import math

import pytest
import torch

from dex_rl.nn.blocks.action_heads.gaussian import (
    GaussianActionHeadBlock,
    GaussianActionHeadConfig,
)
from dex_rl.utils.distributions import TanhGaussian, TruncatedGaussian
from tests.fixtures import make_policy, make_ppo
from tests.helpers import end_rollout, rollout_step

IN, A = 8, 3


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _head(
    squash,
    sigma_mode="free",
    *,
    action_bounds=(-1.0, 1.0),
    mean_activation="none",
    with_mode=True,
    **kw,
):
    """Standalone squashable Gaussian head. A squashed head wires ``mode`` in
    predict_outputs (drop it with ``with_mode=False`` to test the fail-loud guard)."""
    scale_key = "scale_tril" if sigma_mode == "predicted_full" else "scale"
    outputs = {"loc": "loc", scale_key: scale_key, "log_prob": "log_prob", "entropy": "entropy"}
    predict_outputs = dict(outputs, action="action")
    if with_mode:
        predict_outputs["mode"] = "mode"
    cfg = dict(
        input_dim=IN,
        action_dim=A,
        log_std_init=-1.0,
        mean_activation=mean_activation,
        sigma_mode=sigma_mode,
        log_std_bounds=(float("-inf"), float("inf")),
        sampling_mode="icdf",
        squash=squash,
        action_bounds=action_bounds,
        inputs={"emb": "emb", "action": "action"},
        outputs=outputs,
        predict_inputs={"emb": "emb"},
        predict_outputs=predict_outputs,
    )
    cfg.update(kw)
    return GaussianActionHeadBlock(GaussianActionHeadConfig(**cfg))


# ---------------------------------------------------------------------------
# Distribution wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("squash,cls", [("tanh", TanhGaussian), ("truncated", TruncatedGaussian)])
def test_builds_squashed_distribution(squash, cls):
    _, _, dist = _head(squash)._distribution(torch.randn(5, IN))
    assert isinstance(dist, cls)


def test_none_builds_plain_normal():
    _, _, dist = _head("none", with_mode=False)._distribution(torch.randn(5, IN))
    assert isinstance(dist, torch.distributions.Normal)


@pytest.mark.parametrize("squash", ["tanh", "truncated"])
def test_predict_action_and_mode_within_bounds(squash):
    out = _head(squash)._predict_impl(torch.randn(64, IN))
    assert out["action"].shape == (64, A) and out["mode"].shape == (64, A)
    assert (out["action"].abs() <= 1.0).all() and (out["mode"].abs() <= 1.0).all()


def test_tanh_mode_is_squashed_mean():
    h = _head("tanh")
    emb = torch.randn(5, IN)
    # mean_activation="none" → loc is the raw mean_layer output; mode = tanh(loc).
    assert torch.allclose(h._predict_impl(emb)["mode"], torch.tanh(h.mean_layer(emb)), atol=1e-5)


def test_none_mode_equals_loc():
    out = _head("none", with_mode=False)._predict_impl(torch.randn(5, IN))
    assert torch.allclose(out["mode"], out["loc"])


# ---------------------------------------------------------------------------
# log_prob / entropy semantics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("squash", ["tanh", "truncated"])
def test_log_prob_entropy_shapes(squash):
    out = _head(squash)._forward_impl(torch.randn(4, 6, IN), torch.zeros(4, 6, A))
    assert out["log_prob"].shape == (4, 6) and out["entropy"].shape == (4, 6)


def test_tanh_forward_entropy_independent_of_scored_action():
    """Tanh entropy in _forward_impl is a fresh-sample H(pi) estimate (via
    TanhGaussian.entropy), so it must NOT depend on the off-policy scored action."""
    h = _head("tanh")
    emb = torch.randn(5, IN)
    a1, a2 = torch.tanh(torch.randn(5, A)), torch.zeros(5, A)  # RNG drawn before seeding
    torch.manual_seed(1)
    e1 = h._forward_impl(emb, a1)["entropy"]
    torch.manual_seed(1)
    e2 = h._forward_impl(emb, a2)["entropy"]
    # Same entropy-sample RNG → same entropy, despite different scored actions.
    assert torch.allclose(e1, e2)


def test_truncated_entropy_is_analytical():
    h = _head("truncated")
    emb = torch.randn(5, IN)
    _, _, dist = h._distribution(emb)
    out = h._forward_impl(emb, torch.zeros(5, A))
    assert torch.allclose(out["entropy"], dist.entropy().sum(-1), atol=1e-5)


# ---------------------------------------------------------------------------
# Base-param round-trip (analytical KL)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("squash", ["tanh", "truncated"])
def test_stored_params_are_base_and_round_trip(squash):
    h = _head(squash)
    dist = h.distribution(torch.randn(5, IN))
    params = h.params_from_distribution(dist)
    assert set(params) == {"loc", "scale"}
    kl = torch.distributions.kl_divergence(dist, h.distribution_from_params(params))
    assert (kl.sum(-1) if kl.dim() > 1 else kl).abs().max() < 1e-5


def test_dist_param_specs_are_base_loc_scale():
    assert [(s.name, s.shape) for s in _head("tanh").dist_param_specs] == [
        ("loc", (A,)),
        ("scale", (A,)),
    ]


# ---------------------------------------------------------------------------
# Fail-loud validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kw,match",
    [
        ({"squash": "bogus"}, "squash"),
        ({"squash": "tanh", "sigma_mode": "predicted_full"}, "diagonal"),
        ({"squash": "tanh", "mean_activation": "tanh"}, "double-squash"),
        ({"squash": "tanh", "with_mode": False}, "mode"),
        ({"squash": "truncated", "action_bounds": (float("-inf"), 1.0)}, "finite"),
        ({"squash": "tanh", "action_bounds": (float("-inf"), 1.0)}, "finite"),
        ({"squash": "tanh", "action_bounds": (1.0, -1.0)}, "low < high"),
        ({"squash": "tanh", "tanh_loc": True}, "tanh_loc"),
        ({"squash": "none", "tanh_loc": True}, "tanh_loc"),
        ({"squash": "tanh", "sampling_mode": "clamp"}, "sampling"),
        ({"squash": "truncated", "sampling_mode": "bogus"}, "sampling"),
    ],
)
def test_validation_fails_loud(kw, match):
    with pytest.raises(ValueError, match=match):
        _head(**kw)


# ---------------------------------------------------------------------------
# Per-dim bounds
# ---------------------------------------------------------------------------


def test_per_dim_action_bounds():
    lo, hi = [-1.0, -2.0, 0.0], [1.0, 2.0, 3.0]
    out = _head("tanh", action_bounds=[lo, hi])._predict_impl(torch.randn(200, IN))
    assert (out["action"] >= torch.tensor(lo)).all() and (out["action"] <= torch.tensor(hi)).all()


# ---------------------------------------------------------------------------
# Truncated tanh_loc (DrQ-v2: tanh the mean, then truncate)
# ---------------------------------------------------------------------------


def test_truncated_tanh_loc_mode_is_tanh_mean():
    """squash=truncated + tanh_loc → deterministic action = tanh(loc)→bounds (DrQ-v2 / TD3)."""
    h = _head("truncated", tanh_loc=True)
    emb = torch.randn(5, IN)
    assert torch.allclose(h._predict_impl(emb)["mode"], torch.tanh(h.mean_layer(emb)), atol=1e-5)


def test_truncated_tanh_loc_round_trip_stores_raw_mean():
    """Stored loc is the RAW pre-tanh mean; distribution_from_params re-applies tanh_loc."""
    h = _head("truncated", tanh_loc=True)
    emb = torch.randn(5, IN)
    dist = h.distribution(emb)
    params = h.params_from_distribution(dist)
    assert torch.allclose(params["loc"], h.mean_layer(emb), atol=1e-6)  # raw mean, not tanh'd
    kl = torch.distributions.kl_divergence(dist, h.distribution_from_params(params))
    assert (kl.sum(-1) if kl.dim() > 1 else kl).abs().max() < 1e-5


# ---------------------------------------------------------------------------
# End-to-end PPO + deterministic deploy
# ---------------------------------------------------------------------------


def _run_ppo(squash, **kw):
    torch.manual_seed(0)
    N, T, obs_dim = 4, 4, 6
    algo, _, buffer = make_ppo(
        obs_dim,
        A,
        num_envs=N,
        horizon=T,
        squash=squash,
        num_epochs=2,
        minibatch_size=8,
        kl_threshold=0.016,
        **kw,
    )
    for _ in range(T):
        rollout_step(
            algo,
            {"obs": torch.randn(N, obs_dim)},
            reward=torch.randn(N),
            done=torch.zeros(N, dtype=torch.bool),
        )
    end_rollout(algo, {"obs": torch.randn(N, obs_dim)})
    return algo, buffer


@pytest.mark.parametrize("squash", ["tanh", "truncated"])
def test_ppo_update_runs_with_squash(squash):
    algo, _ = _run_ppo(squash)
    logs = algo.update()
    for key in ("policy_loss", "value_loss", "entropy_loss", "kl"):
        assert key in logs and math.isfinite(logs[key]), (squash, key, logs.get(key))


@pytest.mark.parametrize("squash", ["tanh", "truncated"])
def test_deterministic_deploy_uses_bounded_mode(squash):
    policy = make_policy(6, A, squash=squash)
    bus = policy.predict({"obs": torch.randn(16, 6)})
    assert "mode" in bus and (bus["mode"].abs() <= 1.0).all()


def test_truncated_noise_clip_bounds_the_step_from_the_mean():
    """DrQ-v2's stddev_clip: bound the draw's distance from the mean.

    The truncation already keeps a sample inside the box; this bounds how far a
    single exploration step can move, which is a different limit and only bites
    when sigma is large relative to the box.
    """
    torch.manual_seed(0)
    loc = torch.zeros(4096, 2)
    scale = torch.full((4096, 2), 0.5)

    unclipped = TruncatedGaussian(loc, scale, -1.0, 1.0).rsample()
    clipped = TruncatedGaussian(loc, scale, -1.0, 1.0, noise_clip=0.1).rsample()

    assert (unclipped - loc).abs().max() > 0.1, "test needs draws beyond the clip"
    assert (clipped - loc).abs().max() <= 0.1 + 1e-6
    assert (clipped >= -1.0).all() and (clipped <= 1.0).all()


def test_truncated_noise_clip_keeps_gradient_to_loc_when_saturated():
    """A clipped draw must still move the mean.

    Written as loc + clamp(sample - loc) rather than clamp(sample), so a draw
    pinned at the clip still carries d/dloc = 1 — matching DrQ-v2's
    loc + clipped-noise, where the noise does not depend on loc.
    """
    torch.manual_seed(0)
    loc = torch.zeros(256, 2, requires_grad=True)
    scale = torch.full((256, 2), 1.0)

    sample = TruncatedGaussian(loc, scale, -1.0, 1.0, noise_clip=0.01).rsample()
    saturated = (sample - loc).abs() >= 0.01 - 1e-6
    assert saturated.any(), "test needs saturated draws"
    sample.sum().backward()
    assert loc.grad is not None and (loc.grad.abs() > 0).all()


def test_truncated_noise_clip_rejects_non_positive():
    with pytest.raises(ValueError, match="noise_clip must be > 0"):
        TruncatedGaussian(torch.zeros(2), torch.ones(2), -1.0, 1.0, noise_clip=0.0)


# ---------------------------------------------------------------------------
# Truncated sampling_mode=clamp (mean + noise, hard-clamped onto the box)
# ---------------------------------------------------------------------------


def test_truncated_clamp_sampling_builds_the_clamp_sampler():
    h = _head("truncated", "fixed", fixed_sigma=0.2, tanh_loc=True, sampling_mode="clamp")
    emb = torch.randn(4000, IN) * 3.0
    _, _, dist = h._distribution(emb)
    assert isinstance(dist, TruncatedGaussian) and dist.sampling_mode == "clamp"
    out = h._predict_impl(emb)
    assert (out["action"].abs() <= 1.0 - 1e-6).all()
    assert (out["action"].abs() == 1.0 - 1e-6).any(), "a saturated mean must pin draws on the box"
    assert torch.allclose(out["mode"], torch.tanh(h.mean_layer(emb)), atol=1e-5)
    params = h.params_from_distribution(dist)
    assert torch.allclose(params["loc"], h.mean_layer(emb), atol=1e-6)
    rebuilt = h.distribution_from_params(params)
    assert rebuilt.sampling_mode == "clamp" and torch.allclose(rebuilt.loc, dist.loc, atol=1e-6)


def test_truncated_clamp_sampling_needs_a_box_wider_than_its_margin():
    """The clamp sampler insets its draw by CLAMP_MARGIN on each side, so a box no
    wider than the two insets would return draws outside it. The head rejects such
    a box at construction — the distribution is rebuilt every forward, so it does
    not check — while icdf, which has no inset, accepts it."""
    _head("truncated", sampling_mode="clamp", action_bounds=(-1.0, 1.0))
    _head("truncated", action_bounds=(0.0, 1e-7))
    with pytest.raises(ValueError, match="CLAMP_MARGIN"):
        _head("truncated", sampling_mode="clamp", action_bounds=(0.0, 1e-7))
    with pytest.raises(ValueError, match="CLAMP_MARGIN"):
        _head("truncated", sampling_mode="clamp",
              action_bounds=([-1.0, -1.0, 0.0], [1.0, 1.0, 1e-7]))


def test_truncated_clamp_sampling_width_check_uses_the_rounding_aware_inset():
    """Next to a bound of magnitude 1000 the inset is a few float32 ulps (~5e-4), not
    1e-6, so a box that narrow there is rejected too, while a unit-wide box at the same
    magnitude is fine."""
    _head("truncated", sampling_mode="clamp", action_bounds=(999.0, 1000.0))
    with pytest.raises(ValueError, match="CLAMP_MARGIN"):
        _head("truncated", sampling_mode="clamp", action_bounds=(1000.0, 1000.0005))


def test_ppo_rejects_clamp_sampling_at_construction():
    """PPO's clip ratio, entropy bonus and per-update KL consume the density, which
    under clamp is the pre-clamp Gaussian's (and the truncated KL raises), so PPO
    refuses the head when it is built rather than at the first update."""
    with pytest.raises(ValueError, match=r"PPO cannot .*sampling_mode='clamp'"):
        make_ppo(6, A, squash="truncated", sampling_mode="clamp")


def test_truncated_icdf_sampling_is_the_default_and_unchanged():
    h = _head("truncated", tanh_loc=True)
    _, _, dist = h._distribution(torch.randn(5, IN))
    assert dist.sampling_mode == "icdf"
