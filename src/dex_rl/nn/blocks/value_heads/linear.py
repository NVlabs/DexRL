"""Linear value head as a neural_blocks Block.

Replaces the implicit ``value_head = nn.Linear(emb_dim, 1)`` +
``.squeeze(-1)`` chain in the old ``ComposedPolicy``. Single linear
projection from the embedding to a per-sample scalar value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch.nn as nn
from torch import Tensor

from neural_blocks import BlockConfig, register_block

from dex_rl.nn.blocks.value_heads.base import ValueHeadBlock


@dataclass
class LinearValueHeadConfig(BlockConfig):
    """Config for :class:`LinearValueHeadBlock`."""

    input_dim: int


@register_block
class LinearValueHeadBlock(ValueHeadBlock):
    """Linear projection ``emb -> (B,)`` value scalar.

    Bus contract:
        inputs:  ``{"emb": <bus_key>}``
        outputs: ``{"value": <bus_key>}``

    ``forward`` and ``predict`` produce the same value — the head is
    stateless and deterministic.
    """

    config_cls = LinearValueHeadConfig

    def __init__(self, cfg: LinearValueHeadConfig) -> None:
        super().__init__(cfg)
        self.net = nn.Linear(cfg.input_dim, 1)

    def _forward_impl(self, emb: Tensor) -> Dict[str, Tensor]:
        return {"value": self.net(emb).squeeze(-1)}
