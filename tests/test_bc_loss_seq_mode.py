"""Regression tests for BCLoss with seq-shaped (B, T, action_dim) teacher params.

These tests exercise the Gaussian-specific BCLoss paths (smooth_l1, weighted_l2,
weighted_mse) with sequence-batched inputs — the shape that arrives during LSTM
training with seq_length > 1.  They were missing before and allowed a bug to
slip through where sigma_teacher[0] returned (T, action_dim) instead of
(action_dim,) for the inverse-variance weight computation.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.algos.losses import BCLoss

# ---------------------------------------------------------------------------
# Minimal stub for the student action head that BCLoss expects
# ---------------------------------------------------------------------------

class _FakeGaussianHead(nn.Module):
    """Minimal Gaussian head stub.

    Implements the distribution interface consumed by BCLoss.
    loc = Linear(emb), log_std fixed to 0 → scale = 1.
    """

    distribution_context_keys: tuple[str, ...] = ()

    def distribution_from_context(
        self, emb: Tensor, context: dict[str, Tensor]
    ) -> torch.distributions.Normal:
        return self.distribution(emb)

    def __init__(self, emb_dim: int, action_dim: int) -> None:
        super().__init__()
        self.mean_layer = nn.Linear(emb_dim, action_dim)
        nn.init.zeros_(self.mean_layer.weight)
        nn.init.zeros_(self.mean_layer.bias)

    def distribution(self, emb: Tensor) -> torch.distributions.Normal:
        loc = self.mean_layer(emb)
        scale = torch.ones_like(loc)
        return torch.distributions.Normal(loc, scale, validate_args=False)

    def distribution_from_params(self, params: dict) -> torch.distributions.Normal:
        return torch.distributions.Normal(params["loc"], params["scale"], validate_args=False)

    def params_from_distribution(
        self,
        dist: torch.distributions.Normal,
    ) -> dict[str, Tensor]:
        return {"loc": dist.mean, "scale": dist.stddev}

    @property
    def action_chunk_size(self) -> int:
        return 1

    @property
    def dist_param_specs(self):
        from dataclasses import dataclass
        @dataclass
        class Spec:
            name: str
        return [Spec("loc"), Spec("scale")]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

EMB_DIM    = 16
ACTION_DIM = 4
B, T       = 8, 6   # batch (windows) × time steps


@pytest.fixture
def head():
    return _FakeGaussianHead(EMB_DIM, ACTION_DIM)


def _make_teacher_params(shape):
    """Return loc/scale teacher params with the given leading shape."""
    return {
        "loc":   torch.randn(*shape, ACTION_DIM),
        "scale": torch.rand(*shape, ACTION_DIM).add(0.1),  # positive
    }


# ---------------------------------------------------------------------------
# Core regression: weight shape must be (action_dim,) regardless of batch shape
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("loss_type", ["smooth_l1", "weighted_l2", "weighted_mse"])
def test_weight_shape_flat_vs_seq_gives_same_shape_loss(head, loss_type):
    """sigma_teacher[0] must always yield (action_dim,) weights.

    If seq-shaped inputs cause sigma_teacher[0] to return (T, action_dim) the
    weight tensor broadcasts differently, potentially silently changing the loss
    value.  We verify that flat and seq batches with identical content produce
    the same scalar loss value — which is only true when the weight indexing is
    consistent.
    """
    torch.manual_seed(42)
    loss_fn = BCLoss(student_action_head=head, loss_type=loss_type, name="bc", weight=1.0)

    # Build a flat batch (B*T, action_dim) and repeat it as a seq batch (B, T, action_dim).
    teacher_flat = _make_teacher_params((B * T,))
    # Reshape into (B, T, action_dim) — same data, different shape.
    teacher_seq = {k: v.reshape(B, T, ACTION_DIM) for k, v in teacher_flat.items()}

    # Flat emb (B*T, EMB_DIM) and seq emb (B, T, EMB_DIM) — zeros so loc=0.
    emb_flat = torch.zeros(B * T, EMB_DIM)
    emb_seq  = emb_flat.reshape(B, T, EMB_DIM)

    loss_flat, _ = loss_fn.compute(emb_flat, **{f"teacher_{k}": v for k, v in teacher_flat.items()})
    loss_seq, _  = loss_fn.compute(emb_seq,  **{f"teacher_{k}": v for k, v in teacher_seq.items()})

    assert loss_flat.shape == ()                         # scalar
    assert loss_seq.shape  == ()
    assert torch.allclose(loss_flat, loss_seq, atol=1e-5), (
        f"Flat loss {loss_flat.item():.6f} != seq loss {loss_seq.item():.6f} "
        f"for loss_type={loss_type!r} — weight indexing is likely wrong."
    )


@pytest.mark.parametrize("loss_type", ["smooth_l1", "weighted_l2", "weighted_mse"])
def test_seq_mode_loss_is_scalar(head, loss_type):
    """Seq-shaped inputs must produce a scalar loss (not raise or produce wrong shape)."""
    loss_fn = BCLoss(student_action_head=head, loss_type=loss_type, name="bc", weight=1.0)
    emb     = torch.randn(B, T, EMB_DIM)
    teacher = _make_teacher_params((B, T))
    loss, _ = loss_fn.compute(emb, **{f"teacher_{k}": v for k, v in teacher.items()})
    assert loss.shape == (), f"Expected scalar, got shape {loss.shape}"
    assert loss.item() >= 0.0


def test_kl_loss_type_unaffected(head):
    """KL loss type doesn't use sigma_teacher[0] — verify it also works in seq mode."""
    loss_fn = BCLoss(student_action_head=head, loss_type="kl", name="bc", weight=1.0)
    emb     = torch.randn(B, T, EMB_DIM)
    teacher = _make_teacher_params((B, T))
    loss, _ = loss_fn.compute(emb, **{f"teacher_{k}": v for k, v in teacher.items()})
    assert loss.shape == ()
    assert loss.item() >= 0.0


def test_mse_loss_type_unaffected(head):
    """MSE loss type returns F.mse_loss directly — also verify seq mode."""
    loss_fn = BCLoss(student_action_head=head, loss_type="mse", name="bc", weight=1.0)
    emb     = torch.randn(B, T, EMB_DIM)
    teacher = _make_teacher_params((B, T))
    loss, _ = loss_fn.compute(emb, **{f"teacher_{k}": v for k, v in teacher.items()})
    assert loss.shape == ()
    assert loss.item() >= 0.0
