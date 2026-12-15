"""Test fixtures — simple blocks for framework-level tests."""

from dataclasses import dataclass
from typing import Dict

import torch.nn as nn
from torch import Tensor

from neural_blocks import Block, BlockConfig, register_block


@dataclass
class SimpleBlockConfig(BlockConfig):
    dim: int = 8


@register_block
class SimpleBlock(Block[SimpleBlockConfig]):
    """Minimal test block: linear layer, dict inputs/outputs."""

    config_cls = SimpleBlockConfig

    def __init__(self, cfg):
        super().__init__(cfg)
        self.net = nn.Linear(cfg.dim, cfg.dim)

    def _forward_impl(self, x: Tensor) -> Dict[str, Tensor]:
        B, T, D = x.shape
        out = self.net(x.reshape(B * T, D))
        return {"embedding": out.reshape(B, T, -1)}
