"""Categorical (C51) value head as a neural_blocks Block.

Emits logits over a fixed support instead of a scalar, so the critic learns a
*distribution* over returns and its estimate is bounded inside
``[v_min, v_max]`` by construction. A scalar critic can run away — the ant and
recurrent shadow-hand divergences are exactly that failure — while a categorical
one cannot leave its own support.

The value is recovered as ``E[Z] = Σ softmax(logits)·support``; the algorithm
does that through :meth:`~dex_rl.models.critics.q_critic.QCritic.expected_value`, so every
downstream consumer of a scalar Q is unchanged.

Reference: Bellemare et al. 2017 (C51); FastTD3 ``DistributionalQNetwork``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.nn.blocks.value_heads.base import ValueHeadBlock
from neural_blocks import BlockConfig, register_block


@dataclass
class CategoricalValueHeadConfig(BlockConfig):
    """Config for :class:`CategoricalValueHeadBlock`.

    ``v_min`` and ``v_max`` are independent rather than a single half-width: a
    task whose return is one-signed (shadow hand's is dominated by positive
    success bonuses) would otherwise spend half its resolution on values it can
    never reach.
    """

    input_dim:  int
    num_atoms:  int
    v_min:      float
    v_max:      float


@register_block
class CategoricalValueHeadBlock(ValueHeadBlock):
    """Linear projection ``emb -> (B, num_atoms)`` logits over a fixed support.

    Bus contract:
        inputs:  ``{"emb": <bus_key>}``
        outputs: ``{"value": <bus_key>}``

    The bus key is still ``value`` — what changes is its trailing dimension, and
    the loss that consumes it. ``forward`` and ``predict`` agree; the head is
    stateless and deterministic.

    ``support`` is a **non-persistent** buffer: the config is its single source,
    so a checkpoint can never restore a support that disagrees with the config
    it is being loaded into.
    """

    config_cls = CategoricalValueHeadConfig
    support: Tensor

    def __init__(self, cfg: CategoricalValueHeadConfig) -> None:
        super().__init__(cfg)
        if cfg.num_atoms < 2:
            raise ValueError(
                f"num_atoms must be >= 2 to span a support, got {cfg.num_atoms}. "
                f"A single atom would make every value the same constant.")
        if cfg.v_min >= cfg.v_max:
            raise ValueError(
                f"v_min must be < v_max, got v_min={cfg.v_min}, v_max={cfg.v_max}.")

        self.net = nn.Linear(cfg.input_dim, cfg.num_atoms)
        self.register_buffer(
            "support", torch.linspace(cfg.v_min, cfg.v_max, cfg.num_atoms),
            persistent=False)

    def _forward_impl(self, emb: Tensor) -> Dict[str, Tensor]:
        return {"value": self.net(emb)}
