"""MLP observation encoder Block.

Declares its inputs as a list of bus keys (one per obs modality),
concatenates them along the last dim, and runs a stack of
Linear+activation layers. The output embedding is written to a single
bus key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import torch
import torch.nn as nn
from torch import Tensor

from neural_blocks import BlockConfig, register_block, resolve_activation

from dex_rl.nn.blocks.encoders.base import EncoderBlock


@dataclass
class MLPEncoderConfig(BlockConfig):
    """Config for :class:`MLPEncoderBlock`."""

    input_dim: int
    hidden_dims: List[int]
    activation: str
    #: ``LayerNorm`` placement, before the activation. ``True`` inserts one after
    #: every linear — the arrangement FastSAC and FlashSAC use in both the actor
    #: and the critic, and the standard off-policy critic stabilizer. ``"first"``
    #: inserts one after the first linear only, leaving the later layers bare
    #: Linear+ReLU. Enabling either adds parameters, so an existing checkpoint only
    #: loads with the value it was trained under. Strict: an int ``1`` is rejected,
    #: not read as ``True``. Required, no dataclass default: the block preset
    #: (``configs/blocks/encoders/mlp.yaml``, ``false``) is the single source, and
    #: ``_migrate_snapshot_blocks`` fills pre-preset snapshots.
    interlayer_norm: bool | str = field(kw_only=True)
    #: Activation of the first linear when it differs from ``activation``
    #: (e.g. ``tanh`` on a normalized first layer, ``relu`` after). ``None`` uses
    #: ``activation`` throughout. Required, preset-sourced like ``interlayer_norm``
    #: (preset value ``null``).
    first_activation: str | None = field(kw_only=True)


@register_block
class MLPEncoderBlock(EncoderBlock):
    """MLP encoder. Concatenates ``inputs`` along the last dim, then
    runs a stack of Linear+activation layers.

    Bus contract:
        inputs:  list of obs bus keys (concatenated along dim=-1)
        outputs: ``{"embedding": <bus_key>}``
    """

    config_cls = MLPEncoderConfig

    def __init__(self, cfg: MLPEncoderConfig) -> None:
        super().__init__(cfg)
        if not (isinstance(cfg.interlayer_norm, bool) or cfg.interlayer_norm == "first"):
            raise ValueError(
                "MLPEncoderBlock: interlayer_norm must be True, False or 'first' "
                f"(got {cfg.interlayer_norm!r}).")
        if cfg.first_activation is not None and not isinstance(cfg.first_activation, str):
            raise ValueError(
                "MLPEncoderBlock: first_activation must be an activation name or null "
                f"(got {cfg.first_activation!r}).")
        activation = resolve_activation(cfg.activation)
        first_activation = (resolve_activation(cfg.first_activation)
                            if cfg.first_activation is not None else activation)
        layers: list = []
        in_dim = cfg.input_dim
        for idx, h in enumerate(cfg.hidden_dims):
            layers.append(nn.Linear(in_dim, h))
            if cfg.interlayer_norm is True or (cfg.interlayer_norm == "first" and idx == 0):
                layers.append(nn.LayerNorm(h))
            layers.append((first_activation if idx == 0 else activation)())
            in_dim = h
        self.net = nn.Sequential(*layers)

    def _forward_impl(self, *xs: Tensor) -> Dict[str, Tensor]:
        x = (
            torch.cat([t.float() for t in xs], dim=-1)
            if len(xs) > 1
            else xs[0].float()
        )
        return {"embedding": self.net(x)}
