"""Tests for Loss / CompositeLoss / WrapModuleLoss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from neural_blocks import (
    CompositeLoss,
    CompositeLossConfig,
    Loss,
    LossConfig,
    build_loss_from_dict,
)
from neural_blocks.losses import WrapModuleLoss, WrapModuleLossConfig
from neural_blocks.registry import register_loss

# -- LossConfig schema -------------------------------------------------------


def test_loss_config_requires_inputs_and_outputs():
    """Both inputs and outputs are required (no defaults)."""
    with pytest.raises(TypeError):
        LossConfig()  # missing both
    with pytest.raises(TypeError):
        LossConfig(inputs={"x": "input"})  # missing outputs


def test_loss_config_from_dict():
    cfg = LossConfig.from_dict(
        dict(inputs={"x": "input"}, outputs={"value": "loss"}, weight=0.5)
    )
    assert cfg.inputs == {"x": "input"}
    assert cfg.outputs == {"value": "loss"}
    assert cfg.weight == 0.5


# -- Loss.__call__ -----------------------------------------------------------


@dataclass
class _SquaredMeanConfig(LossConfig):
    pass


class _SquaredMean(Loss):
    """Test loss: mean of squared inputs (scalar). Pure, no module state."""
    config_cls = _SquaredMeanConfig

    def _compute_impl(self, x: Tensor) -> Tensor:
        return (x ** 2).mean()


def test_loss_call_returns_named_components_and_does_not_write_bus():
    bus: Dict[str, Tensor] = {"x_key": torch.full((2, 3, 4), 2.0)}
    # Bare-Tensor return pairs with list outputs spec.
    loss = _SquaredMean(_SquaredMeanConfig(
        inputs={"x": "x_key"}, outputs=["sm"], weight=10.0,
    ))
    result = loss(bus)
    assert isinstance(result, dict)
    assert set(result.keys()) == {"sm"}
    assert torch.equal(result["sm"], torch.tensor(4.0))
    # No bus write — bus should still have only the input key.
    assert set(bus.keys()) == {"x_key"}


def test_loss_call_with_positional_inputs():
    """List-form `inputs` passes bus values positionally to _compute_impl."""
    bus: Dict[str, Tensor] = {"x_key": torch.full((2, 3, 4), 2.0)}
    loss = _SquaredMean(_SquaredMeanConfig(
        inputs=["x_key"], outputs=["sm"], weight=1.0,
    ))
    assert torch.equal(loss(bus)["sm"], torch.tensor(4.0))


# -- Multi-output Loss -------------------------------------------------------


@dataclass
class _MeanAndStdConfig(LossConfig):
    pass


class _MeanAndStd(Loss):
    """Returns a dict of two scalars from one forward pass — shared computation."""
    config_cls = _MeanAndStdConfig

    def _compute_impl(self, x: Tensor):
        return {"mean": x.mean(), "std": x.std(unbiased=False)}


def test_multi_output_loss_returns_named_components():
    x = torch.tensor([[[2.0, 4.0]]])  # mean=3, std=1
    bus = {"x_key": x}
    loss = _MeanAndStd(_MeanAndStdConfig(
        inputs={"x": "x_key"},
        outputs={"mean": "mu", "std": "sigma"},
        weight=1.0,
    ))
    result = loss(bus)
    assert set(result.keys()) == {"mu", "sigma"}
    assert torch.equal(result["mu"], torch.tensor(3.0))
    assert torch.equal(result["sigma"], torch.tensor(1.0))


def test_multi_output_loss_in_composite():
    """CompositeLoss: weight applied to sum of components for `total`,
    each component shows up separately in `components`."""
    x = torch.tensor([[[2.0, 4.0]]])
    bus = {"x_key": x}
    loss = _MeanAndStd(_MeanAndStdConfig(
        inputs={"x": "x_key"},
        outputs={"mean": "mu", "std": "sigma"},
        weight=2.0,
    ))
    total, components = CompositeLoss([loss])(bus)
    assert torch.equal(total, torch.tensor(8.0))           # 2.0 * (3 + 1)
    assert torch.equal(components["mu"], torch.tensor(3.0))
    assert torch.equal(components["sigma"], torch.tensor(1.0))


def test_loss_normalization_errors():
    bus = {"x": torch.zeros(1, 1, 1)}
    # Bare-Tensor return + dict outputs spec is an error (use list spec instead).
    bad = _SquaredMean(_SquaredMeanConfig(
        inputs={"x": "x"}, outputs={"value": "k"},
    ))
    with pytest.raises(TypeError, match="Dict outputs spec requires dict return"):
        bad(bus)
    # Dict return + list outputs spec is an error.
    list_bad = _MeanAndStd(_MeanAndStdConfig(
        inputs={"x": "x"}, outputs=["mu", "sigma"],
    ))
    with pytest.raises(TypeError, match="List outputs spec requires"):
        list_bad(bus)


@dataclass
class _NonScalarReturnConfig(LossConfig):
    pass


class _NonScalarReturn(Loss):
    """Bug — returns a (B, T) tensor instead of a scalar."""
    config_cls = _NonScalarReturnConfig

    def _compute_impl(self, x: Tensor) -> Tensor:
        return (x ** 2).sum(dim=-1)  # (B, T) — not a scalar


def test_loss_rejects_non_scalar_output():
    bus = {"x": torch.zeros(2, 3, 4)}
    loss = _NonScalarReturn(_NonScalarReturnConfig(
        inputs={"x": "x"}, outputs=["out"],
    ))
    with pytest.raises(ValueError, match="expected a scalar"):
        loss(bus)


# -- CompositeLoss -----------------------------------------------------------


def test_composite_loss_aggregates_total_and_components():
    bus: Dict[str, Tensor] = {
        "a": torch.full((1, 1, 1), 2.0),  # mean(x^2) = 4
        "b": torch.full((1, 1, 1), 3.0),  # mean(x^2) = 9
    }
    loss_a = _SquaredMean(_SquaredMeanConfig(
        inputs={"x": "a"}, outputs=["sm_a"], weight=1.0,
    ))
    loss_b = _SquaredMean(_SquaredMeanConfig(
        inputs={"x": "b"}, outputs=["sm_b"], weight=2.0,
    ))
    composite = CompositeLoss([loss_a, loss_b])
    total, components = composite(bus)

    # total = 1*4 + 2*9 = 22
    assert torch.equal(total, torch.tensor(22.0))
    assert set(components.keys()) == {"sm_a", "sm_b"}
    assert torch.equal(components["sm_a"], torch.tensor(4.0))
    assert torch.equal(components["sm_b"], torch.tensor(9.0))


def test_composite_loss_total_supports_backward():
    """Sanity: total is differentiable."""
    x = torch.randn(2, 3, 4, requires_grad=True)
    bus = {"x": x}
    loss = _SquaredMean(_SquaredMeanConfig(
        inputs={"x": "x"}, outputs=["sm"], weight=1.0,
    ))
    total, _ = CompositeLoss([loss])(bus)
    total.backward()
    assert x.grad is not None
    expected = 2 * x.detach() / x.numel()  # d/dx (x^2 / N) = 2x / N
    assert torch.allclose(x.grad, expected)


# -- WrapModuleLoss ----------------------------------------------------------


def test_wrap_module_loss_with_torch_nn_mse():
    pred = torch.randn(2, 3, 4)
    target = torch.randn(2, 3, 4)
    bus = {"p": pred, "t": target}
    loss = WrapModuleLoss(WrapModuleLossConfig(
        inputs={"input": "p", "target": "t"},
        outputs=["wrapped_mse"],
        module_cls="torch.nn.MSELoss",
        args={},
    ))
    assert torch.equal(loss(bus)["wrapped_mse"], F.mse_loss(pred, target))


def test_wrap_module_loss_with_function():
    pred = torch.randn(2, 3, 4)
    target = torch.randn(2, 3, 4)
    loss = WrapModuleLoss(WrapModuleLossConfig(
        inputs={"input": "p", "target": "t"},
        outputs=["f_mse"],
        module_cls="torch.nn.functional.mse_loss",
    ))
    assert torch.equal(loss({"p": pred, "t": target})["f_mse"], F.mse_loss(pred, target))


def test_wrap_module_loss_refuses_a_class_that_is_not_a_module():
    with pytest.raises(TypeError, match="must name an nn.Module subclass"):
        WrapModuleLoss(WrapModuleLossConfig(
            inputs={"input": "p"}, outputs=["x"], module_cls="collections.OrderedDict",
        ))


def test_wrap_module_loss_refuses_args_for_a_function():
    with pytest.raises(TypeError, match="takes no arguments"):
        WrapModuleLoss(WrapModuleLossConfig(
            inputs={"input": "p"}, outputs=["x"],
            module_cls="torch.nn.functional.mse_loss", args={"reduction": "sum"},
        ))


def test_wrap_module_loss_refuses_a_non_callable():
    with pytest.raises(TypeError, match="neither an nn.Module subclass nor callable"):
        WrapModuleLoss(WrapModuleLossConfig(
            inputs={"input": "p"}, outputs=["x"], module_cls="math.pi",
        ))


# -- Factory -----------------------------------------------------------------


def test_build_loss_with_registered_type():
    register_loss(_SquaredMean)
    loss = build_loss_from_dict(dict(type="_SquaredMean", inputs={"x": "p"}, outputs=["sq"]))
    assert isinstance(loss, _SquaredMean)


def test_build_loss_auto_wraps_dotted_path():
    loss = build_loss_from_dict(dict(
        type="torch.nn.MSELoss",
        inputs={"input": "p", "target": "t"},
        outputs=["mse"],
    ))
    assert isinstance(loss, WrapModuleLoss)


def test_build_loss_unknown_type():
    with pytest.raises(ValueError, match="Unknown loss type"):
        build_loss_from_dict(dict(type="DoesNotExist", inputs={}, outputs=[]))


def test_build_losses_returns_composite():
    composite = CompositeLoss.from_config(CompositeLossConfig.from_dict([
        dict(
            type="torch.nn.CrossEntropyLoss",
            inputs={"input": "output", "target": "targets"},
            outputs=["ce"],
            weight=1.0,
        ),
        dict(
            type="torch.nn.MSELoss",
            inputs={"input": "p", "target": "t"},
            outputs=["mse"],
            weight=0.5,
        ),
    ]))
    assert isinstance(composite, CompositeLoss)
    assert len(composite.losses) == 2
    assert isinstance(composite.losses[0], WrapModuleLoss)
    assert isinstance(composite.losses[1], WrapModuleLoss)
    assert composite.losses[1].weight == 0.5
