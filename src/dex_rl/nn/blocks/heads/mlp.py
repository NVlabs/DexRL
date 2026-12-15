"""MLPHeadBlock — generic MLP head that writes any named prediction to the bus."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from typing import Dict, List

import torch.nn as nn
from torch import Tensor

from dex_rl.nn.blocks.heads.base import HeadBlock
from neural_blocks import BlockConfig, register_block, resolve_activation


def _build_mlp(input_dim: int, hidden_dims: List[int],
               output_dim: int, activation: str) -> nn.Module:
    act = resolve_activation(activation)
    layers: list = []
    dim = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(dim, h))
        layers.append(act())
        dim = h
    layers.append(nn.Linear(dim, output_dim))
    return nn.Sequential(*layers)


@dataclass
class MLPHeadConfig(BlockConfig):
    """Config for :class:`MLPHeadBlock`."""
    input_dim: int
    output_dim: int | None = field(default=None, kw_only=True)
    output_shape: tuple[int, ...] | None = field(default=None, kw_only=True)
    hidden_dims: List[int]
    activation: str


@register_block
class MLPHeadBlock(HeadBlock):
    """Generic MLP head: embedding → named prediction tensor.

    Bus contract:
        inputs:  ``{"emb": <bus_key>}``
        outputs: ``{"prediction": <bus_key>}``

    Output shape: ``(B, *output_shape)`` or ``(B, T, *output_shape)`` in seq mode.
    Legacy ``output_dim`` declares a vector event; auxiliary heads use ``(K, D)``.

    Typical use: auxiliary prediction targets paired with
    ``AuxLoss`` configured in ``algo_cfg.aux_prediction_losses``.
    The block itself contains no loss logic.
    """

    config_cls = MLPHeadConfig

    def __init__(self, cfg: MLPHeadConfig) -> None:
        super().__init__(cfg)
        if (cfg.output_dim is None) == (cfg.output_shape is None):
            raise ValueError("MLPHead requires exactly one of output_dim or output_shape")
        if cfg.output_shape is not None:
            self.output_shape: tuple[int, ...] = tuple(cfg.output_shape)
        else:
            assert cfg.output_dim is not None
            self.output_shape = (cfg.output_dim,)
        if not self.output_shape or any(
            not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in self.output_shape
        ):
            raise ValueError("MLPHead output_shape dimensions must be positive integers")
        self.net = _build_mlp(
            cfg.input_dim, cfg.hidden_dims, prod(self.output_shape), cfg.activation
        )

    def _forward_impl(self, emb: Tensor) -> Dict[str, Tensor]:
        if emb.dim() == 3 and emb.shape[-1] != self.cfg.input_dim:
            # Spatial tokens mode (e.g. one view's tokens from ImageEncoderBlock):
            # (B, N_tokens, D) → flatten → (B, N_tokens * D)
            emb = emb.reshape(emb.shape[0], -1)
            out = self.net(emb)
            if len(self.output_shape) > 1:
                out = out.view(emb.shape[0], *self.output_shape)
            return {"prediction": out}
        # Standard (B, D) or seq (B, T, D) mode — handled as before
        has_time = emb.dim() == 3
        if has_time:
            B, T = emb.shape[:2]
            emb = emb.reshape(B * T, -1)
        out = self.net(emb)
        if has_time:
            out = out.view(B, T, *self.output_shape)
        elif len(self.output_shape) > 1:
            out = out.view(out.shape[0], *self.output_shape)
        return {"prediction": out}
