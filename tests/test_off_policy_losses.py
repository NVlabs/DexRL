"""Off-policy targets and losses, checked against verbatim reference ports.

The oracles below are transcriptions of the update blocks in CleanRL's
``sac_continuous_action.py`` / ``td3_continuous_action.py``, operating on
pre-computed tensors so only the loss arithmetic is under test. Any divergence
from the references shows up here rather than as a slow-converging run.
"""
import pytest
import torch
import torch.nn.functional as F

from dex_rl.algos.losses import (
    QValueLoss,
    SACActorLoss,
    TD3ActorLoss,
    TemperatureLoss,
    compute_q_target,
    reduce_ensemble,
)
from dex_rl.algos.off_policy.algo import smooth_target_action

BATCH = 64
ACTION_DIM = 4
GAMMA = 0.99


def _regression_only(q_values, target):
    """QValueLoss inputs whose assembled target is exactly ``target``.

    The loss builds its own target, so a test about the regression alone hands
    it a window that bootstraps nothing: with the mask at zero, y = R_n.
    """
    zero = torch.zeros_like(target)
    return {"q_values": q_values, "next_q_values": zero.unsqueeze(0),
            "nstep_reward": target, "discount": zero, "bootstrap_mask": zero}


@pytest.fixture
def signals():
    torch.manual_seed(0)
    return {
        "q1_next": torch.randn(BATCH),
        "q2_next": torch.randn(BATCH),
        "q1": torch.randn(BATCH, requires_grad=True),
        "q2": torch.randn(BATCH, requires_grad=True),
        "q1_pi": torch.randn(BATCH),
        "q2_pi": torch.randn(BATCH),
        "log_pi": torch.randn(BATCH),
        "log_pi_next": torch.randn(BATCH),
        "rewards": torch.randn(BATCH),
        "dones": (torch.rand(BATCH) < 0.2).float(),
    }


# ---------------------------------------------------------------------------
# CleanRL SAC oracle
# ---------------------------------------------------------------------------

def _cleanrl_sac(signals, alpha, target_entropy):
    """Verbatim port of the SAC update block (CleanRL sac_continuous_action.py)."""
    min_qf_next_target = (torch.min(signals["q1_next"], signals["q2_next"])
                          - alpha * signals["log_pi_next"])
    next_q_value = (signals["rewards"].flatten()
                    + (1 - signals["dones"].flatten()) * GAMMA
                    * (min_qf_next_target).view(-1))

    qf1_loss = F.mse_loss(signals["q1"], next_q_value)
    qf2_loss = F.mse_loss(signals["q2"], next_q_value)
    qf_loss = qf1_loss + qf2_loss

    min_qf_pi = torch.min(signals["q1_pi"], signals["q2_pi"])
    actor_loss = ((alpha * signals["log_pi"]) - min_qf_pi).mean()

    log_alpha = torch.tensor(alpha).log()
    alpha_loss = (-log_alpha.exp() * (signals["log_pi"] + target_entropy)).mean()
    return next_q_value, qf_loss, actor_loss, alpha_loss


def test_sac_target_and_losses_match_cleanrl(signals):
    alpha, target_entropy = 0.2, -float(ACTION_DIM)
    want_target, want_qf, want_actor, want_alpha = _cleanrl_sac(
        signals, alpha, target_entropy)

    # One-step window with no truncation: discount is γ and the mask is 1 − done.
    got_target = compute_q_target(
        next_q_values=torch.stack([signals["q1_next"], signals["q2_next"]]),
        nstep_reward=signals["rewards"],
        discount=torch.full((BATCH,), GAMMA),
        bootstrap_mask=1.0 - signals["dones"],
        reduction="min",
        alpha=torch.tensor(alpha),
        next_log_prob=signals["log_pi_next"],
    )
    assert torch.allclose(got_target, want_target, atol=1e-6)

    q_loss = QValueLoss(name="q", loss_type="mse")
    got_qf, _ = q_loss.compute(
        q_values=torch.stack([signals["q1"], signals["q2"]]),
        next_q_values=torch.stack([signals["q1_next"], signals["q2_next"]]),
        nstep_reward=signals["rewards"],
        discount=torch.full((BATCH,), GAMMA),
        bootstrap_mask=1.0 - signals["dones"],
        alpha=torch.tensor(alpha),
        next_log_prob=signals["log_pi_next"])
    assert torch.allclose(got_qf, want_qf, atol=1e-6)

    actor = SACActorLoss(name="actor")
    got_actor, _ = actor.compute(
        q_values_pi=torch.stack([signals["q1_pi"], signals["q2_pi"]]),
        log_prob_pi=signals["log_pi"],
        alpha=torch.tensor(alpha))
    assert torch.allclose(got_actor, want_actor, atol=1e-6)

    log_alpha = torch.tensor(alpha).log().requires_grad_(True)
    temperature = TemperatureLoss(name="alpha", log_alpha=log_alpha,
                                  target_entropy=target_entropy)
    got_alpha, _ = temperature.compute(log_prob_pi=signals["log_pi"])
    assert torch.allclose(got_alpha, want_alpha, atol=1e-6)


# ---------------------------------------------------------------------------
# CleanRL TD3 oracle
# ---------------------------------------------------------------------------

def _cleanrl_td3(signals, target_action, noise, low, high):
    """Verbatim port of the TD3 update block (CleanRL td3_continuous_action.py)."""
    next_state_actions = (target_action + noise).clamp(low, high)
    min_qf_next_target = torch.min(signals["q1_next"], signals["q2_next"])
    next_q_value = (signals["rewards"].flatten()
                    + (1 - signals["dones"].flatten()) * GAMMA
                    * (min_qf_next_target).view(-1))
    qf_loss = (F.mse_loss(signals["q1"], next_q_value)
               + F.mse_loss(signals["q2"], next_q_value))
    actor_loss = -signals["q1_pi"].mean()
    return next_state_actions, next_q_value, qf_loss, actor_loss


def test_td3_target_and_losses_match_cleanrl(signals):
    policy_noise, noise_clip, low, high = 0.2, 0.5, -1.0, 1.0
    target_action = torch.rand(BATCH, ACTION_DIM) * 2 - 1

    # action_scale is 1 for the canonical [-1, 1] box, so CleanRL's noise term
    # reduces to the clipped Gaussian and both paths must draw the same sample.
    torch.manual_seed(3)
    clipped_noise = (torch.randn_like(target_action) * policy_noise).clamp(
        -noise_clip, noise_clip)
    want_action, want_target, want_qf, want_actor = _cleanrl_td3(
        signals, target_action, clipped_noise, low, high)

    torch.manual_seed(3)
    got_action = smooth_target_action(
        target_action, noise_std=policy_noise, noise_clip=noise_clip,
        low=low, high=high)
    assert torch.allclose(got_action, want_action, atol=1e-6)

    got_target = compute_q_target(
        next_q_values=torch.stack([signals["q1_next"], signals["q2_next"]]),
        nstep_reward=signals["rewards"],
        discount=torch.full((BATCH,), GAMMA),
        bootstrap_mask=1.0 - signals["dones"],
        reduction="min")
    assert torch.allclose(got_target, want_target, atol=1e-6)

    got_qf, _ = QValueLoss(name="q").compute(
        q_values=torch.stack([signals["q1"], signals["q2"]]),
        next_q_values=torch.stack([signals["q1_next"], signals["q2_next"]]),
        nstep_reward=signals["rewards"],
        discount=torch.full((BATCH,), GAMMA),
        bootstrap_mask=1.0 - signals["dones"])
    assert torch.allclose(got_qf, want_qf, atol=1e-6)

    got_actor, _ = TD3ActorLoss(name="actor").compute(
        q_values_pi=torch.stack([signals["q1_pi"], signals["q2_pi"]]))
    assert torch.allclose(got_actor, want_actor, atol=1e-6)


# ---------------------------------------------------------------------------
# Target construction
# ---------------------------------------------------------------------------

def test_nstep_discount_and_mask_enter_the_target():
    next_q = torch.tensor([[2.0, 2.0], [4.0, 4.0]])   # (K=2, B=2), min = 2
    target = compute_q_target(
        next_q_values=next_q,
        nstep_reward=torch.tensor([1.0, 1.0]),
        discount=torch.tensor([0.5, 0.5]),
        bootstrap_mask=torch.tensor([1.0, 0.0]),
        reduction="min")
    assert torch.allclose(target, torch.tensor([1.0 + 0.5 * 2.0, 1.0]))


def test_target_is_detached_from_the_critic_graph():
    next_q = torch.randn(2, BATCH, requires_grad=True)
    target = compute_q_target(
        next_q_values=next_q,
        nstep_reward=torch.zeros(BATCH),
        discount=torch.full((BATCH,), GAMMA),
        bootstrap_mask=torch.ones(BATCH),
        reduction="min")
    assert not target.requires_grad


def test_entropy_term_requires_both_alpha_and_log_prob():
    kwargs = dict(next_q_values=torch.randn(2, BATCH),
                  nstep_reward=torch.zeros(BATCH),
                  discount=torch.full((BATCH,), GAMMA),
                  bootstrap_mask=torch.ones(BATCH))
    with pytest.raises(ValueError, match="pass both"):
        compute_q_target(alpha=torch.tensor(0.2), **kwargs)
    with pytest.raises(ValueError, match="pass both"):
        compute_q_target(next_log_prob=torch.zeros(BATCH), **kwargs)


@pytest.mark.parametrize("reduction,expected", [("min", 1.0), ("mean", 2.0)])
def test_reduce_ensemble(reduction, expected):
    values = torch.tensor([[1.0], [3.0]])
    assert reduce_ensemble(values, reduction).item() == expected


def test_reduce_ensemble_rejects_unknown_reduction():
    with pytest.raises(ValueError, match="reduction must be one of"):
        reduce_ensemble(torch.randn(2, 3), "median")


def test_reduce_ensemble_rejects_unstacked_values():
    with pytest.raises(ValueError, match=r"expected \(K, B\[, T\]\)"):
        reduce_ensemble(torch.randn(3), "min")


def test_reduce_ensemble_keeps_the_time_axis_of_a_recurrent_update():
    values = torch.tensor([[[1.0, 5.0]], [[3.0, 2.0]]])   # (K=2, B=1, T=2)
    assert torch.equal(reduce_ensemble(values, "min"),
                       torch.tensor([[1.0, 2.0]]))


def test_q_loss_averages_time_with_batch_rather_than_summing_it():
    """A sequence must contribute one averaged term per member, not one per
    timestep — otherwise the critic learning rate scales with seq_length."""
    flat, _ = QValueLoss(name="q").compute(
        **_regression_only(torch.full((2, 8), 3.0), torch.zeros(8)))
    seq, _ = QValueLoss(name="q").compute(
        **_regression_only(torch.full((2, 2, 4), 3.0), torch.zeros(2, 4)))
    assert seq.item() == pytest.approx(flat.item())


# ---------------------------------------------------------------------------
# Target-policy smoothing
# ---------------------------------------------------------------------------

def test_smoothing_stays_inside_the_action_box():
    torch.manual_seed(1)
    action = torch.full((512, ACTION_DIM), 0.98)
    smoothed = smooth_target_action(
        action, noise_std=0.5, noise_clip=1.0, low=-1.0, high=1.0)
    assert smoothed.max() <= 1.0 and smoothed.min() >= -1.0


def test_smoothing_noise_scales_with_the_action_half_range():
    """σ is expressed relative to the half-range, so the same config perturbs a
    wide action box proportionally — matching how the references scale by
    max_action."""
    torch.manual_seed(5)
    action = torch.zeros(4096, ACTION_DIM)
    narrow = smooth_target_action(action, noise_std=0.2, noise_clip=10.0,
                                  low=-1.0, high=1.0)
    torch.manual_seed(5)
    wide = smooth_target_action(action, noise_std=0.2, noise_clip=10.0,
                                low=-5.0, high=5.0)
    assert torch.allclose(wide, narrow * 5.0, atol=1e-5)


def test_smoothing_clips_the_noise_before_scaling():
    torch.manual_seed(2)
    action = torch.zeros(4096, ACTION_DIM)
    smoothed = smooth_target_action(action, noise_std=5.0, noise_clip=0.1,
                                    low=-10.0, high=10.0)
    assert smoothed.abs().max() <= 0.1 * 10.0 + 1e-6


def test_smoothing_rejects_invalid_noise_parameters():
    action = torch.zeros(2, ACTION_DIM)
    with pytest.raises(ValueError, match="noise_std must be >= 0"):
        smooth_target_action(action, noise_std=-0.1, noise_clip=0.5,
                             low=-1.0, high=1.0)
    with pytest.raises(ValueError, match="noise_clip must be > 0"):
        smooth_target_action(action, noise_std=0.2, noise_clip=0.0,
                             low=-1.0, high=1.0)


# ---------------------------------------------------------------------------
# Loss details
# ---------------------------------------------------------------------------

def test_q_loss_sums_over_the_ensemble_so_members_are_not_down_weighted():
    q_values = torch.stack([torch.full((8,), 2.0), torch.full((8,), 4.0)])
    target = torch.zeros(8)
    loss, _ = QValueLoss(name="q").compute(**_regression_only(q_values, target))
    assert loss.item() == pytest.approx(4.0 + 16.0)


def test_q_loss_supports_huber():
    q_values = torch.stack([torch.full((4,), 10.0)])
    loss, _ = QValueLoss(name="q", loss_type="huber").compute(
        **_regression_only(q_values, torch.zeros(4)))
    assert loss.item() == pytest.approx(9.5)   # |x|>1 → |x| − 0.5


def test_q_loss_rejects_unknown_type():
    with pytest.raises(ValueError, match="Unknown Q loss type"):
        QValueLoss(name="q", loss_type="l1")


def test_q_loss_does_not_backpropagate_into_the_target():
    """The bootstrap values reach the loss live, so the target it builds must be
    detached — otherwise the critic would be trained to move its own target."""
    next_q_values = torch.randn(2, 8, requires_grad=True)
    q_values = torch.randn(2, 8, requires_grad=True)
    QValueLoss(name="q").compute(
        q_values=q_values,
        next_q_values=next_q_values,
        nstep_reward=torch.zeros(8),
        discount=torch.full((8,), GAMMA),
        bootstrap_mask=torch.ones(8))[0].backward()
    assert next_q_values.grad is None
    assert q_values.grad is not None


def test_temperature_loss_pushes_alpha_toward_the_target_entropy():
    """α grows while entropy sits below the target and shrinks once above it.

    Entropy is ``H = −E[log π]``, so ``H < H̄`` means ``log π > −H̄`` — with
    ``H̄ = −4`` the policy is too deterministic only above ``log π = 4``.
    Gradient *descent* on ``log_alpha`` moves α opposite to the gradient sign.
    """
    log_alpha = torch.zeros((), requires_grad=True)
    target_entropy = -float(ACTION_DIM)

    too_deterministic = TemperatureLoss(
        name="alpha", log_alpha=log_alpha, target_entropy=target_entropy)
    # log π = 6 ⇒ H = −6 < H̄ = −4 ⇒ raise α to buy exploration.
    too_deterministic.compute(log_prob_pi=torch.full((BATCH,), 6.0))[0].backward()
    assert log_alpha.grad.item() < 0

    log_alpha.grad = None
    # log π = −10 ⇒ H = 10 ≫ H̄ ⇒ α shrinks, weighting return over entropy.
    TemperatureLoss(name="alpha", log_alpha=log_alpha,
                    target_entropy=target_entropy).compute(
        log_prob_pi=torch.full((BATCH,), -10.0))[0].backward()
    assert log_alpha.grad.item() > 0


def test_temperature_loss_does_not_backpropagate_into_the_policy():
    log_prob = torch.randn(BATCH, requires_grad=True)
    log_alpha = torch.zeros((), requires_grad=True)
    TemperatureLoss(name="alpha", log_alpha=log_alpha,
                    target_entropy=-1.0).compute(log_prob_pi=log_prob)[0].backward()
    assert log_prob.grad is None


def test_sac_actor_loss_gradient_flows_through_both_terms():
    q_values_pi = torch.randn(2, BATCH, requires_grad=True)
    log_prob = torch.randn(BATCH, requires_grad=True)
    SACActorLoss(name="actor").compute(
        q_values_pi=q_values_pi, log_prob_pi=log_prob,
        alpha=torch.tensor(0.2))[0].backward()
    assert q_values_pi.grad is not None and log_prob.grad is not None


def test_td3_actor_loss_uses_only_the_first_critic():
    q_values_pi = torch.randn(2, BATCH, requires_grad=True)
    TD3ActorLoss(name="actor").compute(q_values_pi=q_values_pi)[0].backward()
    assert torch.equal(q_values_pi.grad[1], torch.zeros(BATCH))
    assert not torch.equal(q_values_pi.grad[0], torch.zeros(BATCH))


# ---------------------------------------------------------------------------
# Actor ensemble reduction
# ---------------------------------------------------------------------------

def test_reduce_ensemble_first_takes_member_zero():
    q_values = torch.stack([torch.full((4,), 1.0), torch.full((4,), -5.0)])
    assert torch.equal(reduce_ensemble(q_values, "first"), torch.full((4,), 1.0))
    assert torch.equal(reduce_ensemble(q_values, "min"), torch.full((4,), -5.0))


def test_actor_losses_default_to_their_published_reduction():
    """TD3 scores against critic 0, SAC against the ensemble min. The defaults
    must reproduce that exactly — the mode exists to deviate deliberately."""
    q_values_pi = torch.stack([torch.full((4,), 1.0), torch.full((4,), -5.0)])

    assert TD3ActorLoss(name="a").compute(q_values_pi=q_values_pi)[0].item() \
        == pytest.approx(-1.0)
    assert TD3ActorLoss(name="a", reduction="min").compute(
        q_values_pi=q_values_pi)[0].item() == pytest.approx(5.0)

    sac_kw = {"log_prob_pi": torch.zeros(4), "alpha": torch.tensor(0.0)}
    assert SACActorLoss(name="a").compute(
        q_values_pi=q_values_pi, **sac_kw)[0].item() == pytest.approx(5.0)
    assert SACActorLoss(name="a", reduction="first").compute(
        q_values_pi=q_values_pi, **sac_kw)[0].item() == pytest.approx(-1.0)


@pytest.mark.parametrize("loss_cls", [SACActorLoss, TD3ActorLoss])
def test_actor_losses_reject_an_unknown_reduction(loss_cls):
    with pytest.raises(ValueError, match="reduction must be one of"):
        loss_cls(name="a", reduction="median")


# ---------------------------------------------------------------------------
# Multi-step entropy correction
# ---------------------------------------------------------------------------

def test_nstep_entropy_lowers_the_target_by_the_discounted_interior_terms():
    """Unrolling the soft Bellman equation puts −α·log π at every interior step.

    Omitting them biases a multi-step target low by exactly that sum, which is
    what this pins: the corrected target differs from the uncorrected one by
    −α·nstep_log_prob and nothing else.
    """
    kwargs = dict(
        next_q_values=torch.full((1, 4), 2.0),
        nstep_reward=torch.full((4,), 1.0),
        discount=torch.full((4,), 0.9),
        bootstrap_mask=torch.ones(4),
        alpha=torch.tensor(0.1),
        next_log_prob=torch.full((4,), 0.5))

    plain = compute_q_target(**kwargs)
    corrected = compute_q_target(**kwargs, nstep_log_prob=torch.full((4,), 3.0))
    assert torch.allclose(corrected, plain - 0.1 * 3.0)


def test_nstep_entropy_without_a_temperature_is_rejected():
    with pytest.raises(ValueError, match="needs a temperature"):
        compute_q_target(
            next_q_values=torch.full((1, 4), 2.0),
            nstep_reward=torch.zeros(4),
            discount=torch.full((4,), 0.9),
            bootstrap_mask=torch.ones(4),
            nstep_log_prob=torch.ones(4))
