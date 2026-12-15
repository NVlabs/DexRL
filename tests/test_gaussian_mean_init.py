"""Tests for configurable Gaussian action-mean initialization."""

from pathlib import Path

import pytest
import torch

from dex_rl.nn.blocks.action_heads.gaussian import (
    GaussianActionHeadBlock,
    GaussianActionHeadConfig,
)
from neural_blocks.utils.yaml_load import load_yaml

INPUT_DIM = 8
ACTION_DIM = 3


def _head(mean_init: str | None = None) -> GaussianActionHeadBlock:
    cfg = {
        "input_dim": INPUT_DIM,
        "action_dim": ACTION_DIM,
        "log_std_init": 0.0,
        "mean_activation": "none",
        "sigma_mode": "free",
        "sampling_mode": "icdf",
        "log_std_bounds": [float("-inf"), float("inf")],
        "inputs": {"emb": "emb", "action": "action"},
        "outputs": {
            "loc": "loc",
            "scale": "scale",
            "log_prob": "log_prob",
            "entropy": "entropy",
        },
    }
    if mean_init is not None:
        cfg["mean_init"] = mean_init
    return GaussianActionHeadBlock(GaussianActionHeadConfig(**cfg))


def test_preset_defaults_to_pytorch_mean_initialization() -> None:
    preset = load_yaml(
        Path(__file__).resolve().parents[1]
        / "configs"
        / "blocks"
        / "action_heads"
        / "gaussian.yaml"
    )
    assert preset["mean_init"] == "default"


def test_default_mean_init_retains_pytorch_weights() -> None:
    torch.manual_seed(0)
    head = _head()
    assert torch.count_nonzero(head.mean_layer.weight) > 0


def test_zero_mean_init_zeros_layer_and_output() -> None:
    head = _head("zero")
    assert torch.count_nonzero(head.mean_layer.weight) == 0
    assert torch.count_nonzero(head.mean_layer.bias) == 0

    out = head._forward_impl(
        torch.randn(5, INPUT_DIM),
        torch.randn(5, ACTION_DIM),
    )
    assert torch.equal(out["loc"], torch.zeros(5, ACTION_DIM))


def test_unknown_mean_init_fails_loud() -> None:
    with pytest.raises(ValueError, match="mean_init"):
        _head("bogus")
