"""Finite target ratios and masked samples must keep finite loss gradients."""

import pytest
import torch

from dex_rl.algos.losses import DecoupledPPOLoss, PPOClipLossWithTarget


@pytest.mark.parametrize("advantage", [-1.0, 1.0])
@pytest.mark.parametrize("target_ratio_clip", [1.0, 1e9])
def test_target_ratio_cancels_in_log_space(
    advantage: float,
    target_ratio_clip: float,
) -> None:
    new = torch.tensor([0.0], requires_grad=True)
    loss, metrics = PPOClipLossWithTarget(
        name="policy",
        target_ratio_clip=target_ratio_clip,
    ).compute(new, torch.tensor([-100.0]), torch.tensor([0.0]), torch.tensor([advantage]))
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(-advantage))
    torch.testing.assert_close(new.grad, torch.tensor([-advantage]))
    assert metrics["clip_frac"] == 0.0
    # The behavior mismatch is real even though the target ratio is exactly one.
    assert torch.isinf(metrics["approx_kl"])


@pytest.mark.parametrize("surrogate_clip", ["standard", "dual_clip"])
@pytest.mark.parametrize("target_ratio_clip", [0.8, 1.0, 1e9])
def test_target_finite_loss_and_gradient_match_product_formula(
    surrogate_clip: str,
    target_ratio_clip: float,
) -> None:
    new = torch.tensor([-0.2, 0.1, 0.8, 1.5], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([0.0, 0.3, 0.0, 0.0], dtype=torch.float64)
    behavior = torch.tensor([0.1, -0.3, -0.9, -0.2], dtype=torch.float64)
    advantage = torch.tensor([1.0, -2.0, 1.5, -1.0], dtype=torch.float64)
    loss, _ = PPOClipLossWithTarget(
        name="policy",
        clip_eps=0.2,
        target_ratio_clip=target_ratio_clip,
        surrogate_clip=surrogate_clip,
        dual_clip_c=3.0,
    ).compute(new, behavior, target, advantage)
    ratio = (behavior - target).exp().clamp(max=target_ratio_clip) * (new - behavior).exp()
    objective = torch.minimum(advantage * ratio, advantage * ratio.clamp(0.8, 1.2))
    if surrogate_clip == "dual_clip":
        objective = torch.where(advantage < 0, torch.maximum(objective, 3.0 * advantage), objective)
    expected = -objective.mean()
    expected_grad = torch.autograd.grad(expected, new, retain_graph=True)[0]
    actual_grad = torch.autograd.grad(loss, new)[0]
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("target_ratio_clip", [0.0, -1.0, float("nan")])
def test_target_ratio_clip_must_be_positive(target_ratio_clip: float) -> None:
    with pytest.raises(ValueError, match="target_ratio_clip must be > 0"):
        PPOClipLossWithTarget(name="policy", target_ratio_clip=target_ratio_clip)


@pytest.mark.parametrize("new_log_prob", [0.0, 100.0])
@pytest.mark.parametrize("surrogate_clip", ["standard", "dual_clip"])
def test_decoupled_mask_removes_overflowing_rows_before_loss_arithmetic(
    new_log_prob: float,
    surrogate_clip: str,
) -> None:
    new = torch.tensor([0.0, new_log_prob], requires_grad=True)
    loss, metrics = DecoupledPPOLoss(
        name="policy",
        surrogate_clip=surrogate_clip,
        behave_weight_threshold=2.0,
    ).compute(
        new,
        torch.tensor([0.0, -100.0]),
        torch.tensor([0.0, 0.0]),
        torch.tensor([1.0, -1.0]),
    )
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(-1.0))
    torch.testing.assert_close(new.grad, torch.tensor([-1.0, 0.0]))
    assert metrics["kept_frac"] == 0.5
    assert metrics["clip_frac"] == (0.5 if new_log_prob == 100.0 else 0.0)
    assert torch.isinf(metrics["approx_kl"])


def test_decoupled_all_rejected_rows_have_zero_loss_and_gradient() -> None:
    new = torch.tensor([100.0, 0.0], requires_grad=True)
    loss, metrics = DecoupledPPOLoss(name="policy", behave_weight_threshold=2.0).compute(
        new,
        torch.tensor([-100.0, -100.0]),
        torch.zeros(2),
        torch.tensor([-1.0, 1.0]),
    )
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(0.0))
    torch.testing.assert_close(new.grad, torch.zeros(2))
    assert metrics["kept_frac"] == 0.0


@pytest.mark.parametrize("soft_cap", [None, 2.0])
@pytest.mark.parametrize("threshold", [None, 2.0])
def test_decoupled_finite_loss_and_gradient_match_unweighted_clip_then_weight(
    soft_cap: float | None,
    threshold: float | None,
) -> None:
    new = torch.tensor([-0.2, 0.1, 0.8, 1.5], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([0.0, 0.3, 0.0, 0.0], dtype=torch.float64)
    behavior = torch.tensor([0.1, -0.3, -0.9, -0.2], dtype=torch.float64)
    advantage = torch.tensor([1.0, -2.0, 1.5, -1.0], dtype=torch.float64)
    loss, _ = DecoupledPPOLoss(
        name="policy",
        clip_eps=0.2,
        clip_eps_high=0.3,
        surrogate_clip="dual_clip",
        dual_clip_c=3.0,
        imp_samp_max=soft_cap,
        behave_weight_threshold=threshold,
    ).compute(new, behavior, target, advantage)
    if soft_cap is not None:
        behavior = torch.maximum(behavior, new.detach() - torch.tensor(soft_cap).double().log())
    ratio = (new - target).exp()
    weight = (target - behavior).exp()
    unweighted = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(0.8, 1.3))
    unweighted = torch.minimum(unweighted, 3.0 * advantage.abs())
    keep = torch.ones_like(weight, dtype=torch.bool) if threshold is None else weight <= threshold
    expected = (unweighted[keep] * weight[keep]).mean()
    expected_grad = torch.autograd.grad(expected, new, retain_graph=True)[0]
    actual_grad = torch.autograd.grad(loss, new)[0]
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(actual_grad, expected_grad)


def test_decoupled_behavior_threshold_keeps_the_boundary() -> None:
    new = torch.tensor([0.0, 0.0], requires_grad=True)
    loss, metrics = DecoupledPPOLoss(
        name="policy",
        surrogate_clip="standard",
        behave_weight_threshold=2.0,
    ).compute(
        new, torch.tensor([0.0, -0.01]), torch.tensor([2.0, 2.0]).log(), torch.tensor([1.0, 1.0])
    )
    loss.backward()
    assert metrics["kept_frac"] == 0.5
    torch.testing.assert_close(loss, torch.tensor(-1.0))
    torch.testing.assert_close(new.grad, torch.tensor([-1.0, 0.0]))
