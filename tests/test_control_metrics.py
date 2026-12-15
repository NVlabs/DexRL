"""Metric sums preserve control contributions and exclude invalid NaNs."""

import pytest
import torch

from dex_rl.utils.control_metrics import reduce_control_metric


@pytest.mark.parametrize("num_envs", [1, 3])
@pytest.mark.parametrize("masked", [False, True])
def test_metric_features_use_valid_row_denominator(num_envs: int, masked: bool) -> None:
    values = torch.arange(num_envs * 2, dtype=torch.float32).view(num_envs, 2)
    valid = torch.arange(num_envs) > 0 if masked else None
    if valid is not None:
        values[~valid] = float("nan")
    count = valid.sum() if masked else num_envs
    total, contributed = reduce_control_metric(
        values, num_envs=num_envs, valid=valid, valid_count=count, dtype=torch.float64
    )
    expected = torch.arange(num_envs * 2, dtype=torch.float64).view(num_envs, 2)
    assert total == (expected[1:].sum() if masked else expected.sum())
    assert contributed == (num_envs - int(masked)) * 2
    assert total.dtype == torch.float64


@pytest.mark.parametrize("value", [5.0, 5, torch.tensor(5.0), torch.tensor([5.0])])
def test_global_metrics_cannot_be_masked(value: torch.Tensor | int | float) -> None:
    total, count = reduce_control_metric(
        value, num_envs=3, valid=torch.zeros(3, dtype=torch.bool), valid_count=torch.tensor(0)
    )
    assert total == 5
    assert count == 1


def test_single_environment_vector_is_masked_but_scalar_is_global() -> None:
    kwargs = {"num_envs": 1, "valid": torch.tensor([False]), "valid_count": torch.tensor(0)}
    assert reduce_control_metric(torch.tensor([float("nan")]), **kwargs) == (0, 0)
    assert reduce_control_metric(torch.tensor(5.0), **kwargs) == (5, 1)


def test_metric_precision_and_unsupported_shapes() -> None:
    kwargs = {"num_envs": 3, "valid": None, "valid_count": 3}
    values = torch.tensor([2**24, 1, -(2**24)], dtype=torch.float32)
    assert reduce_control_metric(values, **kwargs)[0] == 0
    assert reduce_control_metric(values, dtype=torch.float64, **kwargs)[0] == 1
    assert reduce_control_metric(torch.ones(2, 4), **kwargs) is None
