"""Bench-local pytest configuration.

Defines the ``gpu`` marker for the correctness gate so individual
cases that need CUDA can be deselected on CPU machines.
"""
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "gpu: test requires a CUDA device; skipped automatically when unavailable.",
    )


@pytest.fixture
def cuda_or_skip():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda")
