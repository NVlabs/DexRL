"""Monocular CNN encoder Block.

4×(Conv2d k=[6,4,4,4] s=2 → ReLU → LayerNorm) → AdaptiveAvgPool2d
→ flatten → Linear(128, output_dim).

Bus contract: ``inputs={x: <img_key>}``; accepts (B, C, H, W),
(B, H, W), or (B, T, C, H, W). Outputs ``{embedding: <out_key>}``
preserving any leading ``(B, T)`` shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch.nn as nn
from torch import Tensor

from neural_blocks import BlockConfig, register_block

from dex_rl.nn.blocks.encoders.base import EncoderBlock


def _conv_hw(h: int, w: int, kernel_size: int, stride: int, pad: int = 0) -> Tuple[int, int]:
    h_out = (h + 2 * pad - kernel_size) // stride + 1
    w_out = (w + 2 * pad - kernel_size) // stride + 1
    return h_out, w_out


@dataclass
class MonoCNNEncoderConfig(BlockConfig):
    """Config for :class:`MonoCNNEncoderBlock`."""

    in_channels: int
    input_height: int
    input_width: int
    output_dim: int


@register_block
class MonoCNNEncoderBlock(EncoderBlock):
    """Monocular CNN encoder — 4-conv tower (see module docstring)."""

    config_cls = MonoCNNEncoderConfig

    def __init__(self, cfg: MonoCNNEncoderConfig) -> None:
        super().__init__(cfg)
        h1, w1 = _conv_hw(cfg.input_height, cfg.input_width, 6, 2)
        h2, w2 = _conv_hw(h1, w1, 4, 2)
        h3, w3 = _conv_hw(h2, w2, 4, 2)
        h4, w4 = _conv_hw(h3, w3, 4, 2)
        self.conv_stack = nn.Sequential(
            nn.Conv2d(cfg.in_channels, 16, kernel_size=6, stride=2),
            nn.ReLU(inplace=True),
            nn.LayerNorm([16, h1, w1]),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.LayerNorm([32, h2, w2]),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.LayerNorm([64, h3, w3]),
            nn.Conv2d(64, 128, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.LayerNorm([128, h4, w4]),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(128, cfg.output_dim)

    def _forward_impl(self, x: Tensor) -> Dict[str, Tensor]:
        # Fold (B, T) into batch for conv; unfold after. Conv2d needs 4-D.
        lead = None
        if x.dim() == 5:
            lead = x.shape[:2]
            x = x.reshape(-1, *x.shape[2:])
        elif x.dim() == 3:
            x = x.unsqueeze(1)
        emb = self.fc(self.conv_stack(x).flatten(1))
        if lead is not None:
            emb = emb.reshape(*lead, -1)
        return {"embedding": emb}
