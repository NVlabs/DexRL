import pytest
import torch

from dex_rl.algos.losses import (
    DecoupledPPOLoss,
    PPOClipLoss,
    PPOClipLossWithTarget,
    ValueLoss,
    approx_kl,
    explained_variance,
    gaussian_kl,
)
from dex_rl.algos.losses import (
    bounds_loss_fn as bounds_loss,
)


def test_bounds_loss_uses_soft_bound_1p1():
    mu = torch.tensor([[1.05, -1.05], [1.2, -1.2]])
    loss = bounds_loss(mu, soft_bound=1.1)
    # First row inside +/-1.1 -> zero loss
    assert torch.allclose(loss[0], torch.tensor(0.0))
    # Second row outside +/-1.1 -> positive
    assert loss[1] > 0.0


def test_gaussian_kl_zero_for_identical_distributions():
    mu0 = torch.zeros(4, 3)
    sig0 = torch.ones(4, 3)
    kl = gaussian_kl(mu0, sig0, mu0, sig0)
    assert torch.allclose(kl, torch.zeros_like(kl), atol=2e-5)


def test_gaussian_kl_positive_for_shifted_distributions():
    mu0 = torch.zeros(4, 3)
    sig0 = torch.ones(4, 3)
    mu1 = torch.full((4, 3), 0.5)
    sig1 = torch.ones(4, 3)
    kl = gaussian_kl(mu0, sig0, mu1, sig1)
    assert torch.all(kl > 0.0)


def test_explained_variance_perfect_predictions():
    targets = torch.randn(128)
    assert float(explained_variance(targets.clone(), targets)) == 1.0


def test_explained_variance_mean_predictor_is_zero():
    targets = torch.randn(128)
    preds = torch.full_like(targets, targets.mean().item())
    assert abs(float(explained_variance(preds, targets))) < 1e-6


def test_explained_variance_worse_than_mean_is_negative():
    targets = torch.randn(128)
    # Anti-correlated predictions (flip sign around the mean) → worse than the
    # mean predictor, so EV must be < 0.
    preds = 2 * targets.mean() - targets
    assert float(explained_variance(preds, targets)) < 0.0


def test_explained_variance_degenerate_targets_returns_zero():
    targets = torch.full((32,), 3.14)
    preds = torch.zeros(32)
    assert float(explained_variance(preds, targets)) == 0.0


def test_approx_kl_zero_for_identical_log_probs():
    lp = torch.randn(256)
    assert abs(float(approx_kl(lp, lp))) < 1e-7


def test_approx_kl_non_negative():
    # k3 is always non-negative regardless of which side the ratio falls on.
    torch.manual_seed(0)
    for _ in range(10):
        lp_new = torch.randn(512)
        lp_old = torch.randn(512)
        assert float(approx_kl(lp_new, lp_old)) >= 0.0


def test_approx_kl_matches_analytical_for_small_shift():
    # Sample log-probs from two unit-variance Gaussians shifted by `d`; the
    # k3 estimator should converge to the analytical KL = d**2 / 2.
    torch.manual_seed(0)
    d = 0.3
    x = torch.randn(200_000)
    lp_old = -0.5 * x ** 2
    lp_new = -0.5 * (x - d) ** 2
    assert abs(float(approx_kl(lp_new, lp_old)) - 0.5 * d ** 2) < 5e-3


# ---------------------------------------------------------------------------
# PPOClipLossWithTarget (IMPACT clipped-target surrogate)
# ---------------------------------------------------------------------------

def _rand_lp(n=64, seed=0):
    """Random (log_prob_new, log_prob_behavior/μ, log_prob_target, advantage)."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, generator=g),                       # log_prob_new
            torch.randn(n, generator=g),                       # log_prob_behavior (μ)
            torch.randn(n, generator=g),                       # log_prob_target
            torch.randn(n, generator=g))                       # advantage


def test_target_loss_reduces_to_ppo_when_target_equals_behavior():
    new, old, _, adv = _rand_lp(seed=1)
    ppo = PPOClipLoss(name="p", clip_eps=0.2)
    tgt = PPOClipLossWithTarget(name="t", clip_eps=0.2, target_ratio_clip=1.0)
    # log_prob_target == log_prob_behavior -> clipped_rho == 1 -> identical surrogate.
    l_ppo, _ = ppo.compute(log_prob_new=new, log_prob_behavior=old, advantage=adv)
    l_tgt, _ = tgt.compute(log_prob_new=new, log_prob_behavior=old,
                           log_prob_target=old, advantage=adv)
    assert torch.allclose(l_ppo, l_tgt, atol=1e-6)


def test_target_loss_matches_manual_formula():
    new, old, tlp, adv = _rand_lp(seed=2)
    trc, eps = 1.0, 0.2
    tgt = PPOClipLossWithTarget(name="t", clip_eps=eps, target_ratio_clip=trc)
    out, _ = tgt.compute(log_prob_new=new, log_prob_behavior=old,
                         log_prob_target=tlp, advantage=adv)
    clipped_rho = (old - tlp).exp().clamp(max=trc)
    ratio = clipped_rho * (new - old).exp()
    manual = -torch.min(ratio * adv,
                        ratio.clamp(1 - eps, 1 + eps) * adv).mean()
    assert torch.allclose(out, manual, atol=1e-6)


def test_target_loss_dual_clip_floors_negative_advantage():
    new, old, tlp, adv = _rand_lp(seed=4)
    c = 3.0
    std = PPOClipLossWithTarget(name="s", surrogate_clip="standard")
    dual = PPOClipLossWithTarget(name="d", surrogate_clip="dual_clip", dual_clip_c=c)
    l_std, _ = std.compute(log_prob_new=new, log_prob_behavior=old,
                           log_prob_target=tlp, advantage=adv)
    l_dual, _ = dual.compute(log_prob_new=new, log_prob_behavior=old,
                             log_prob_target=tlp, advantage=adv)
    # Dual-clip floors the (negated) objective -> never a larger loss than standard.
    assert l_dual <= l_std + 1e-6


def test_target_loss_rejects_bad_config():
    for bad in [dict(surrogate_clip="bogus"),
                dict(surrogate_clip="dual_clip", dual_clip_c=1.0)]:
        with pytest.raises(ValueError):
            PPOClipLossWithTarget(name="x", **bad)


# ---------------------------------------------------------------------------
# DecoupledPPOLoss (RLinf "decoupled PPO" surrogate)
# ---------------------------------------------------------------------------

def _decoupled_manual(new, old, tlp, adv, eps, eps_hi, thr, dual, c):
    """Reference re-implementation of the decoupled loss (RLinf order: dual-clip
    the UNWEIGHTED pg, THEN multiply by the behavior weight)."""
    r_prox = (new - tlp).exp()
    w_behav = (tlp - old).exp()
    pg = torch.max(-adv * r_prox, -adv * r_prox.clamp(1 - eps, 1 + eps_hi))
    if dual:
        pg = torch.min(pg, c * adv.abs())   # dual-clip before behavior weight
    loss = w_behav * pg                      # behavior weight AFTER dual-clip
    keep = (w_behav <= thr).float()
    return (loss * keep).sum() / keep.sum().clamp(min=1.0)


def test_decoupled_reduces_to_ppo_when_target_equals_behavior():
    # target==behavior -> w_behav==1, no masking; standard clip, no dual-clip
    # -> exactly PPOClipLoss with ratio pi_theta/mu.
    new, old, _, adv = _rand_lp(seed=7)
    ppo = PPOClipLoss(name="p", clip_eps=0.2)
    dec = DecoupledPPOLoss(name="d", clip_eps=0.2, surrogate_clip="standard",
                           behave_weight_threshold=1e9)
    l_ppo, _ = ppo.compute(log_prob_new=new, log_prob_behavior=old, advantage=adv)
    l_dec, _ = dec.compute(log_prob_new=new, log_prob_behavior=old,
                           log_prob_target=old, advantage=adv)
    assert torch.allclose(l_ppo, l_dec, atol=1e-6)


def test_decoupled_matches_manual_formula():
    new, old, tlp, adv = _rand_lp(seed=8)
    dec = DecoupledPPOLoss(name="d", clip_eps=0.2, clip_eps_high=0.3,
                           behave_weight_threshold=2.0,
                           surrogate_clip="dual_clip", dual_clip_c=3.0)
    out, _ = dec.compute(log_prob_new=new, log_prob_behavior=old,
                         log_prob_target=tlp, advantage=adv)
    manual = _decoupled_manual(new, old, tlp, adv, 0.2, 0.3, 2.0, True, 3.0)
    assert torch.allclose(out, manual, atol=1e-6)


def test_decoupled_equals_target_dualclip_at_target_equals_behavior():
    # With w_behav==1 the decoupled dual-clip loss min(pg, c|A|) coincides with
    # PPOClipLossWithTarget's negative-advantage floor (target==behavior).
    new, old, _, adv = _rand_lp(seed=9)
    dec = DecoupledPPOLoss(name="d", clip_eps=0.2, surrogate_clip="dual_clip",
                           dual_clip_c=3.0, behave_weight_threshold=1e9)
    tgt = PPOClipLossWithTarget(name="t", clip_eps=0.2, target_ratio_clip=1.0,
                                surrogate_clip="dual_clip", dual_clip_c=3.0)
    l_dec, _ = dec.compute(log_prob_new=new, log_prob_behavior=old,
                           log_prob_target=old, advantage=adv)
    l_tgt, _ = tgt.compute(log_prob_new=new, log_prob_behavior=old,
                           log_prob_target=old, advantage=adv)
    assert torch.allclose(l_dec, l_tgt, atol=1e-6)


def test_decoupled_hard_mask_drops_high_behavior_weight():
    # Two tokens kept (w_behav<=thr), one dropped. Put a huge advantage on the
    # dropped token: it must NOT influence the (masked-mean) loss.
    new = torch.tensor([0.0, 0.0, 0.0])
    old = torch.tensor([0.0, 0.0, 0.0])
    # w_behav = exp(tlp-old): [1, e^0.5≈1.65, e^2≈7.39]; thr=2 keeps first two.
    tlp = torch.tensor([0.0, 0.5, 2.0])
    adv = torch.tensor([1.0, 1.0, 1e6])
    dec = DecoupledPPOLoss(name="d", clip_eps=0.2, surrogate_clip="standard",
                           behave_weight_threshold=2.0)
    out, metrics = dec.compute(log_prob_new=new, log_prob_behavior=old,
                               log_prob_target=tlp, advantage=adv)
    assert float(metrics["kept_frac"]) == pytest.approx(2 / 3)
    assert torch.isfinite(out) and out.abs() < 10.0  # huge adv was masked out
    manual = _decoupled_manual(new, old, tlp, adv, 0.2, 0.2, 2.0, False, 3.0)
    assert torch.allclose(out, manual, atol=1e-6)


def test_decoupled_behavior_weight_applied_after_dual_clip():
    # Regression for the RLinf order: w_behav * min(pg, c|A|), NOT min(w_behav*pg, c|A|).
    # A<0 with a large proximal ratio (dual-clip binds) and w_behav != 1.
    new = torch.tensor([1.5])      # r_prox = exp(1.5-0) ~ 4.48, well outside clip
    tlp = torch.tensor([0.0])
    old = torch.tensor([-0.5])     # w_behav = exp(0-(-0.5)) ~ 1.65
    adv = torch.tensor([-1.0])     # negative -> dual-clip regime
    c = 3.0
    dec = DecoupledPPOLoss(name="d", clip_eps=0.2, surrogate_clip="dual_clip",
                           dual_clip_c=c, behave_weight_threshold=1e9)
    out, _ = dec.compute(log_prob_new=new, log_prob_behavior=old,
                         log_prob_target=tlp, advantage=adv)
    r_prox = (new - tlp).exp()
    w = (tlp - old).exp()
    pg = torch.max(-adv * r_prox, -adv * r_prox.clamp(0.8, 1.2))
    correct = (w * torch.min(pg, c * adv.abs())).mean()   # RLinf order
    wrong = torch.min(w * pg, c * adv.abs()).mean()        # the old (buggy) order
    assert torch.allclose(out, correct, atol=1e-6)
    assert not torch.allclose(correct, wrong, atol=1e-3)   # orders genuinely differ here


def test_decoupled_threshold_none_keeps_all():
    new, old, tlp, adv = _rand_lp(seed=13)
    dec = DecoupledPPOLoss(name="d", surrogate_clip="standard",
                           behave_weight_threshold=None)
    out, metrics = dec.compute(log_prob_new=new, log_prob_behavior=old,
                               log_prob_target=tlp, advantage=adv)
    assert float(metrics["kept_frac"]) == 1.0
    manual = _decoupled_manual(new, old, tlp, adv, 0.2, 0.2, float("inf"), False, 3.0)
    assert torch.allclose(out, manual, atol=1e-6)


def test_decoupled_dual_clip_never_increases_loss():
    new, old, tlp, adv = _rand_lp(seed=10)
    std = DecoupledPPOLoss(name="s", surrogate_clip="standard",
                           behave_weight_threshold=1e9)
    dual = DecoupledPPOLoss(name="d", surrogate_clip="dual_clip", dual_clip_c=3.0,
                            behave_weight_threshold=1e9)
    l_std, _ = std.compute(log_prob_new=new, log_prob_behavior=old,
                           log_prob_target=tlp, advantage=adv)
    l_dual, _ = dual.compute(log_prob_new=new, log_prob_behavior=old,
                             log_prob_target=tlp, advantage=adv)
    assert l_dual <= l_std + 1e-6


def test_decoupled_rejects_bad_config():
    for bad in [dict(surrogate_clip="bogus"),
                dict(surrogate_clip="dual_clip", dual_clip_c=1.0),
                dict(behave_weight_threshold=0.0),
                dict(imp_samp_max=0.0)]:
        with pytest.raises(ValueError):
            DecoupledPPOLoss(name="x", **bad)


# ---------------------------------------------------------------------------
# DecoupledPPOLoss soft IS cap == PPO-EWMA (openai/ppo-ewma) policy loss
# ---------------------------------------------------------------------------

def _ppo_ewma_loss(new, mu, prox, adv, eps, M):
    """Verbatim port of openai/ppo-ewma ``ppo.py`` policy loss (no dual-clip, no
    mask): pg1 = -A·π_θ/μ_adj, pg2 = -A·clip(π_θ/π_prox)·π_prox/μ_adj, max(·).
    ``new``=log π_θ, ``mu``=behavior logp, ``prox``=EWMA proximal (rec_logp)."""
    import math
    logp_adj = torch.maximum(mu, new.detach() - math.log(M))
    pg1 = -adv * torch.exp(new - logp_adj)
    logratio = new - prox
    clipped = torch.clamp(logratio, math.log(1 - eps), math.log(1 + eps))
    pg2 = -adv * torch.exp(clipped + prox - logp_adj)
    return torch.max(pg1, pg2).mean()


def test_decoupled_soft_cap_matches_ppo_ewma():
    # DecoupledPPOLoss(standard clip, no hard mask, imp_samp_max=M) is exactly
    # PPO-EWMA's policy loss with proximal π_p mapped to the EWMA net.
    new, mu, prox, adv = _rand_lp(seed=21)
    M = 5.0
    dec = DecoupledPPOLoss(name="d", clip_eps=0.2, surrogate_clip="standard",
                           behave_weight_threshold=None, imp_samp_max=M)
    out, _ = dec.compute(log_prob_new=new, log_prob_behavior=mu,
                         log_prob_target=prox, advantage=adv)
    ref = _ppo_ewma_loss(new, mu, prox, adv, 0.2, M)
    assert torch.allclose(out, ref, atol=1e-6)


def test_decoupled_soft_cap_large_is_noop():
    # imp_samp_max huge -> the cap never binds -> identical to no cap.
    new, mu, prox, adv = _rand_lp(seed=22)
    capped = DecoupledPPOLoss(name="c", surrogate_clip="standard",
                              behave_weight_threshold=None, imp_samp_max=1e12)
    plain = DecoupledPPOLoss(name="p", surrogate_clip="standard",
                             behave_weight_threshold=None)
    a, _ = capped.compute(log_prob_new=new, log_prob_behavior=mu,
                          log_prob_target=prox, advantage=adv)
    b, _ = plain.compute(log_prob_new=new, log_prob_behavior=mu,
                         log_prob_target=prox, advantage=adv)
    assert torch.allclose(a, b, atol=1e-6)


def test_decoupled_soft_cap_bounds_off_policy_weight():
    # Behavior under-sampled the action (mu << new) -> full off-policy weight
    # pi_theta/mu is huge. With A<0 the unclipped branch-1 is active; the soft
    # cap bounds it at M·|A| instead of exp(new-mu)·|A|.
    new = torch.tensor([2.0])
    mu = torch.tensor([-2.0])      # pi_theta/mu = exp(4) ~ 54.6
    prox = torch.tensor([0.0])
    adv = torch.tensor([-1.0])     # negative -> branch-1 dominates the max
    M = 3.0
    capped = DecoupledPPOLoss(name="c", clip_eps=0.2, surrogate_clip="standard",
                              behave_weight_threshold=None, imp_samp_max=M)
    plain = DecoupledPPOLoss(name="p", clip_eps=0.2, surrogate_clip="standard",
                             behave_weight_threshold=None)
    lc, _ = capped.compute(log_prob_new=new, log_prob_behavior=mu,
                           log_prob_target=prox, advantage=adv)
    lp, _ = plain.compute(log_prob_new=new, log_prob_behavior=mu,
                          log_prob_target=prox, advantage=adv)
    assert lc < lp                                            # cap reduced the weight
    assert torch.allclose(lc, torch.tensor(M), atol=1e-4)     # = M·|A|
    assert torch.allclose(lp, torch.tensor(54.598), atol=1e-2)  # = exp(4)·|A|


# ---------------------------------------------------------------------------
# Reported clip diagnostics
# ---------------------------------------------------------------------------

def _behavior_anchored_diagnostics(new, behavior, clip_eps):
    """What PPO.compute_training_diagnostics computed before the surrogates
    reported these themselves — the reference the new path must reproduce.
    Anchored on the behavior ratio for every surrogate, which is the part that
    was wrong for the decoupled one."""
    logratio = new - behavior
    ratio = logratio.exp()
    return {
        "clip_frac": ((ratio - 1.0).abs() > clip_eps).float().mean(),
        "old_approx_kl": (-logratio).mean(),
        "approx_kl": ((logratio.exp() - 1) - logratio).mean(),
    }


def test_ppo_clip_reports_what_the_algo_used_to_compute():
    new, behavior, _, adv = _rand_lp(seed=21)
    eps = 0.2
    _, metrics = PPOClipLoss(name="p", clip_eps=eps).compute(
        log_prob_new=new, log_prob_behavior=behavior, advantage=adv)
    reference = _behavior_anchored_diagnostics(new, behavior, eps)

    for key in ("clip_frac", "old_approx_kl", "approx_kl"):
        assert torch.allclose(metrics[key], reference[key], atol=1e-6), key
    # A deliberate alias, as it was when the algo computed it.
    assert torch.equal(metrics["kl_vs_behavior"], metrics["approx_kl"])


@pytest.mark.parametrize("surrogate_clip", ["standard", "dual_clip"])
@pytest.mark.parametrize("drift", [0.0, 0.1])
def test_target_ppo_kl_is_independent_of_the_target(
    surrogate_clip: str,
    drift: float,
) -> None:
    behavior = torch.tensor([-3.0, -2.0, -1.0, -0.5])
    new = behavior + drift
    advantage = torch.tensor([-1.0, 1.0, -1.0, 1.0])
    loss = PPOClipLossWithTarget(name="p", surrogate_clip=surrogate_clip)
    _, aligned = loss.compute(
        log_prob_new=new, log_prob_behavior=behavior, log_prob_target=behavior, advantage=advantage
    )
    _, shifted = loss.compute(
        log_prob_new=new,
        log_prob_behavior=behavior,
        log_prob_target=behavior + 2.0,
        advantage=advantage,
    )

    # The target moves the clipped ratio while behavior-policy drift stays fixed.
    assert float(aligned["clip_frac"]) == 0.0
    assert float(shifted["clip_frac"]) == 1.0
    for key in ("approx_kl", "old_approx_kl", "kl_vs_behavior"):
        assert torch.equal(aligned[key], shifted[key]), key
    assert torch.allclose(shifted["approx_kl"], approx_kl(new, behavior))
    assert float(shifted["approx_kl"]) < 0.05
    assert float(approx_kl(new, behavior + 2.0)) > 0.05


def test_value_loss_reports_what_the_algo_used_to_compute():
    torch.manual_seed(3)
    value_new, returns = torch.randn(64), torch.randn(64)
    _, metrics = ValueLoss(name="v", clip_value=False).compute(
        value_new=value_new, returns=returns)

    assert torch.allclose(metrics["value_mse"],
                          ((value_new - returns) ** 2).mean(), atol=1e-6)
    assert torch.allclose(metrics["explained_variance"],
                          explained_variance(value_new, returns), atol=1e-6)


def test_value_loss_reports_the_unclipped_error_even_when_clipping():
    """The loss is the clipped max; value_mse is not, so the metric means the
    same thing whichever way clip_value is set."""
    torch.manual_seed(5)
    value_new, returns = torch.randn(64), torch.randn(64)
    old_value = value_new + torch.randn(64)      # far enough that the clip binds
    loss, metrics = ValueLoss(name="v", clip_value=True, clip_eps=0.2).compute(
        value_new=value_new, returns=returns, old_value=old_value)

    plain = ((value_new - returns) ** 2).mean()
    assert torch.allclose(metrics["value_mse"], plain, atol=1e-6)
    assert loss > plain                          # the clipped max is larger


def test_decoupled_clip_frac_counts_its_own_ratio_not_the_behavior_ratio():
    """The decoupled surrogate clips r_prox = π_θ/π_p. The algo-side diagnostic
    always measured π_θ/μ, so under this surrogate it reported the clip rate of
    a ratio the objective never clamped."""
    # π_θ == π_p on every sample -> r_prox == 1 -> nothing is clipped, however
    # far μ is from either.
    new = torch.zeros(4)
    prox = torch.zeros(4)
    mu = torch.tensor([-3.0, -2.0, 2.0, 3.0])    # π_θ/μ wildly outside the band
    adv = torch.ones(4)
    dec = DecoupledPPOLoss(name="d", clip_eps=0.2, surrogate_clip="standard",
                           behave_weight_threshold=None)

    _, metrics = dec.compute(log_prob_new=new, log_prob_behavior=mu,
                             log_prob_target=prox, advantage=adv)

    assert float(metrics["clip_frac"]) == 0.0
    behavior_anchored = _behavior_anchored_diagnostics(new, mu, 0.2)
    assert float(behavior_anchored["clip_frac"]) == 1.0   # what it used to report


def test_decoupled_clip_frac_honours_the_asymmetric_band():
    """clip_eps_high bounds the upper side alone; ``|r-1| > clip_eps`` would
    count the samples between 1+clip_eps and 1+clip_eps_high as clipped."""
    prox = torch.zeros(3)
    # r_prox = [1.0, 1.25, 1.6]: only the last is outside a [0.8, 1.5] band.
    new = torch.tensor([0.0, 0.2231, 0.4700])
    adv = torch.ones(3)
    dec = DecoupledPPOLoss(name="d", clip_eps=0.2, clip_eps_high=0.5,
                           surrogate_clip="standard",
                           behave_weight_threshold=None)

    _, metrics = dec.compute(log_prob_new=new, log_prob_behavior=prox,
                             log_prob_target=prox, advantage=adv)

    assert float(metrics["clip_frac"]) == pytest.approx(1 / 3)


def test_decoupled_kl_is_measured_against_the_uncapped_behavior():
    """The soft IS cap raises the behavior reference to bound the weight. The KL
    estimates report drift from the policy that actually collected the data, so
    they must not move when the cap engages."""
    new, mu, prox, adv = _rand_lp(seed=23)
    shared = dict(name="d", clip_eps=0.2, surrogate_clip="standard",
                  behave_weight_threshold=None)
    _, capped = DecoupledPPOLoss(imp_samp_max=1.5, **shared).compute(
        log_prob_new=new, log_prob_behavior=mu, log_prob_target=prox, advantage=adv)
    _, plain = DecoupledPPOLoss(**shared).compute(
        log_prob_new=new, log_prob_behavior=mu, log_prob_target=prox, advantage=adv)

    for key in ("approx_kl", "old_approx_kl", "kl_vs_behavior"):
        assert torch.allclose(capped[key], plain[key], atol=1e-6), key
