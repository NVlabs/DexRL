"""Padding must not change running statistics, even when its values are invalid."""

import pytest
import torch

from dex_rl.utils.running_norm import RunningNorm


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), -1000.0])
def test_masked_running_norm_matches_only_valid_samples(invalid_value: float) -> None:
    masked = RunningNorm((2,), initial_count=0.0)
    reference = RunningNorm((2,), initial_count=0.0)
    valid = torch.tensor([True, False, True])
    samples = torch.tensor([[1.0, 2.0], [invalid_value, invalid_value], [5.0, 8.0]])
    for shift in (0.0, 2.0):
        masked.update(samples + shift, valid=valid)
        reference.update(samples[valid] + shift)
    for name in ("mean", "var", "count", "skipped"):
        torch.testing.assert_close(getattr(masked, name), getattr(reference, name))


def test_no_valid_running_norm_samples_leave_statistics_unchanged() -> None:
    normalizer = RunningNorm((2,), initial_count=0.0)
    normalizer.update(torch.tensor([[2.0, 4.0], [6.0, 10.0]]))
    before = {
        name: getattr(normalizer, name).clone() for name in ("mean", "var", "count", "skipped")
    }
    normalizer.update(torch.full((3, 2), float("nan")), valid=torch.zeros(3, dtype=torch.bool))
    for name, expected in before.items():
        torch.testing.assert_close(getattr(normalizer, name), expected)


def test_masked_sample_variance_refuses_one_valid_row() -> None:
    normalizer = RunningNorm((2,), variance_correction=1)
    with pytest.raises(ValueError, match="two"):
        normalizer.update(torch.ones(3, 2), valid=torch.tensor([True, False, False]))
