import math
from dataclasses import replace

import pytest
import torch
from torch import Tensor

from dex_rl.algos.losses import BCLoss
from dex_rl.nn.blocks.action_heads.gaussian import GaussianActionHeadBlock, GaussianActionHeadConfig


def make_head(*, external: bool = True) -> GaussianActionHeadBlock:
    inputs = {"emb": "hidden", "action": "action"}
    predict_inputs = {"emb": "hidden"}
    if external:
        inputs["log_std"] = "provided_log_std"
        predict_inputs["log_std"] = "provided_log_std"
    cfg = GaussianActionHeadConfig(
        input_dim=5,
        action_dim=2,
        log_std_init=0.0,
        mean_activation="none",
        sigma_mode="external_diagonal" if external else "free",
        log_std_bounds=(-float("inf"), float("inf")),
        sampling_mode="icdf",
        inputs=inputs,
        predict_inputs=predict_inputs,
        outputs={"loc": "loc", "scale": "scale", "log_prob": "log_prob", "entropy": "entropy"},
        predict_outputs={
            "loc": "loc",
            "scale": "scale",
            "action": "action",
            "mode": "mode",
            "log_prob": "log_prob",
            "entropy": "entropy",
        },
    )
    return GaussianActionHeadBlock(cfg)


@pytest.mark.parametrize("leading", [(3,), (3, 4)])
def test_external_log_std_preserves_gaussian_scoring_and_sampling(leading: tuple[int, ...]) -> None:
    torch.manual_seed(17)
    head = make_head()
    emb = torch.randn(*leading, 5)
    log_std = torch.randn(*leading, 2, requires_grad=True)
    action = torch.randn(*leading, 2)
    distribution = head.distribution(emb, log_std=log_std)
    expected = torch.distributions.Normal(head.mean_layer(emb), log_std.exp())
    torch.testing.assert_close(
        distribution.log_prob(action), expected.log_prob(action), rtol=0, atol=0
    )
    torch.testing.assert_close(distribution.entropy(), expected.entropy(), rtol=0, atol=0)
    torch.manual_seed(23)
    sampled = distribution.rsample()
    torch.manual_seed(23)
    torch.testing.assert_close(sampled, expected.rsample(), rtol=0, atol=0)
    distribution.log_prob(action).sum().backward()
    assert log_std.grad is not None and torch.isfinite(log_std.grad).all()
    assert all("log_std" not in name for name, _ in head.named_parameters())
    context = {"provided_log_std": log_std}
    reconstructed = head.distribution_from_context(emb, context)
    torch.testing.assert_close(reconstructed.stddev, distribution.stddev, rtol=0, atol=0)


def test_external_distribution_context_preserves_the_supplied_precision() -> None:
    head = make_head().double()
    emb = torch.zeros(3, 5, dtype=torch.float64)
    log_std = torch.full((3, 2), 0.1234567890123, dtype=torch.float64)
    distribution = head.distribution_from_context(emb, {"provided_log_std": log_std})
    torch.testing.assert_close(distribution.stddev, log_std.exp(), rtol=0, atol=0)


def test_external_scale_is_required_and_other_modes_reject_it() -> None:
    emb = torch.zeros(3, 5)
    head = make_head()
    with pytest.raises(ValueError, match="log_std"):
        head.distribution(emb)
    with pytest.raises(ValueError, match="shape"):
        head.distribution(emb, log_std=torch.zeros(3, 3))
    ordinary = make_head(external=False)
    with pytest.raises(ValueError, match="external_diagonal"):
        ordinary.distribution(emb, log_std=torch.zeros(3, 2))


@pytest.mark.parametrize(
    "overrides",
    [
        {"log_std_init": -2.0},
        {"log_std_bounds": (-5.0, 2.0)},
        {"log_std_bounds": (-5.0, 2.0), "log_std_mode": "tanh"},
    ],
)
def test_external_scale_controls_belong_to_the_producer(
    overrides: dict[str, float | str | tuple[float, float]],
) -> None:
    with pytest.raises(ValueError, match="producer"):
        GaussianActionHeadBlock(replace(make_head().cfg, **overrides))


def test_external_head_routes_separate_input_through_predict_and_forward() -> None:
    head = make_head()
    bus: dict[str, Tensor] = {
        "hidden": torch.randn(3, 5),
        "provided_log_std": torch.full((3, 2), -2.0),
    }
    predicted = head.predict(dict(bus))
    scored = head({**bus, "action": predicted["action"]})
    torch.testing.assert_close(predicted["scale"], torch.full((3, 2), math.exp(-2.0)))
    torch.testing.assert_close(predicted["log_prob"], scored["log_prob"], rtol=0, atol=0)


def test_bc_loss_routes_external_scale_and_preserves_its_gradient() -> None:
    head = make_head()
    loss_fn = BCLoss(student_action_head=head, loss_type="kl", name="bc", weight=1.0)
    assert "provided_log_std" in loss_fn.consumes
    emb = torch.randn(3, 5)
    log_std = torch.full((3, 2), -2.0, requires_grad=True)
    loss, _ = loss_fn.compute(
        emb, provided_log_std=log_std, teacher_loc=torch.zeros(3, 2), teacher_scale=torch.ones(3, 2)
    )
    teacher = torch.distributions.Normal(torch.zeros(3, 2), torch.ones(3, 2))
    student = torch.distributions.Normal(head.mean_layer(emb), log_std.exp())
    expected = torch.distributions.kl_divergence(teacher, student).sum(-1).mean()
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    loss.backward()
    assert log_std.grad is not None and torch.isfinite(log_std.grad).all()
