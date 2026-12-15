"""MonoCNNEncoderBlock shape handling.

Production hit a Conv2d 5-D error on the BPTT (seq_length>1) training
path because the buffer windows obs as ``(num_windows, T, C, H, W)``
and Conv2d only accepts 4-D ``(N, C, H, W)``. The rollout path uses
the 4-D step shape, so the bug only surfaced after the first horizon
landed in the learner. Pin both shapes.
"""
import pytest
import torch

from dex_rl.nn.blocks.encoders.mono_cnn import (
    MonoCNNEncoderBlock, MonoCNNEncoderConfig,
)


def _make(out_dim=32):
    return MonoCNNEncoderBlock(MonoCNNEncoderConfig(
        in_channels=1,
        input_height=120,
        input_width=160,
        output_dim=out_dim,
        inputs={"x": "depth"},
        outputs={"embedding": "depth_emb"},
    ))


class TestMonoCNNShapes:

    def test_step_4d(self):
        """Rollout path: (B, C, H, W) → (B, out_dim)."""
        block = _make()
        out = block._forward_impl(torch.zeros(8, 1, 120, 160))
        assert out["embedding"].shape == (8, 32)

    def test_step_3d_channel_implicit(self):
        """Convenience: (B, H, W) treated as single-channel."""
        block = _make()
        out = block._forward_impl(torch.zeros(8, 120, 160))
        assert out["embedding"].shape == (8, 32)

    def test_seq_5d_BTCHW(self):
        """BPTT path: (B, T, C, H, W) → (B, T, out_dim).

        The crash this pins: production hit ``RuntimeError: Expected
        3D (unbatched) or 4D (batched) input to conv2d, but got input
        of size: [256, 16, 1, 120, 160]`` when the algo's seq-windowed
        update tried to encode a sequence-shaped depth batch.
        """
        block = _make()
        out = block._forward_impl(torch.zeros(256, 16, 1, 120, 160))
        assert out["embedding"].shape == (256, 16, 32)

    def test_seq_5d_preserves_time_ordering(self):
        """Folding (B, T) into batch must not scramble the time axis."""
        block = _make()
        block.eval()
        with torch.no_grad():
            x = torch.randn(4, 3, 1, 120, 160)
            full = block._forward_impl(x)["embedding"]  # (4, 3, 32)
            # Per-timestep parity: encoding (B, C, H, W) of slice t must
            # match the (B, T, ...) result at index t.
            for t in range(3):
                step = block._forward_impl(x[:, t])["embedding"]  # (4, 32)
                assert torch.allclose(step, full[:, t], atol=1e-5)
