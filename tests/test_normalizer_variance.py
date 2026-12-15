"""Variance handling in RunningNorm and AuxLoss running stats.

Both combine batch variance via the M2 formula (``batch_var * n``), which
is population-variance math. Using unbiased (n-1) variance overestimates it
and returns NaN at n=1. AuxLoss additionally must flatten all leading
(batch/time) dims so sequence batches track per-feature stats.
"""
from __future__ import annotations

import torch

from dex_rl.algos.losses import AuxLoss, AuxLossConfig
from dex_rl.utils.running_norm import RunningNorm


def test_running_norm_matches_population_variance():
    n = RunningNorm((3,), initial_count=0.0)
    x = torch.randn(500, 3)
    n.update(x)
    assert torch.allclose(n.var.float(), x.var(0, unbiased=False), atol=1e-5)


def test_running_norm_single_sample_no_nan():
    n = RunningNorm((3,), initial_count=0.0)
    n.update(torch.randn(1, 3))
    assert torch.isfinite(n.var).all() and torch.isfinite(n.mean).all()


def _aux():
    return AuxLoss(
        [AuxLossConfig(prediction_key="p", target_key="t", loss_type="mse",
                       normalize=True)],
        name="aux")


def test_aux_single_sample_no_nan():
    w = _aux()._update_running_stats("p", torch.randn(1, 4))
    assert torch.isfinite(w).all()


def test_aux_sequence_batch_tracks_feature_stats():
    aux = _aux()
    aux._update_running_stats("p", torch.randn(8, 5, 4))  # (B, T, D=4)
    assert aux._running_var["p"].shape == (4,)
    assert aux._running_mean["p"].shape == (4,)


def test_running_norm_clip_does_not_launder_non_finite_values():
    """clamp() would turn ±inf into a plausible ±clip; a poisoned input stays non-finite so the
    loss it feeds fails loud (update() skips its statistics without a host read)."""
    n = RunningNorm((2,), clip=5.0, initial_count=0.0)
    out = n.normalize(torch.tensor([[float("inf"), 1e9], [float("nan"), -1e9]]))
    assert torch.isinf(out[0, 0]) and out[0, 1].item() == 5.0
    assert torch.isnan(out[1, 0]) and out[1, 1].item() == -5.0
