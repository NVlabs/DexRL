"""Tactile FiLM CNN encoder Block — per-finger tactile maps → one embedding.

One CNN, shared across fingers, encodes each finger's pressure map; an
optional FiLM layer then modulates every finger's features from Fourier
features of that finger's FK anchor (where the fingertip is), so a single
set of conv weights serves all fingers while the embedding still knows
which finger felt what. The submodule names and indices are the
checkpoint layout: saved weights load by these state-dict keys.

Bus contract: ``inputs={tactile: <map_key>, anchor: <anchor_key>}`` with
``tactile`` ``(B, F, H, W)`` and ``anchor`` ``(B, F, A)``, both optionally
with a leading time axis ``(B, T, ...)`` on the BPTT path. Outputs
``{embedding: <out_key>}`` of ``(B, embed_dim)``, preserving ``(B, T)``.

The map must already be a unit-interval float (channel 0 = pressure), as
the observation pipeline delivers; ``binary_threshold`` is read on that
scale. An integer tensor reaching the block is a pipeline bug and raises.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.nn.blocks.encoders.base import EncoderBlock
from neural_blocks import BlockConfig, register_block

TACTILE_MODES = ("pressure", "binary", "pressure_binary")
AGGREGATES = ("flatten", "mean")
# FiLM starts close to identity: gamma/beta are damped so the shared conv
# features dominate at init and the anchor conditioning grows in through
# training.
FILM_MODULATION_SCALE = 0.1


@dataclass
class TactileFilmCNNEncoderConfig(BlockConfig):
    """Config for :class:`TactileFilmCNNEncoderBlock`."""

    tactile_mode: str
    num_fingers: int
    embed_dim: int
    per_finger_embed_dim: int
    anchor_dim: int
    anchor_fourier_bands: int
    film_hidden_dim: int
    binary_threshold: float
    use_film: bool
    aggregate: str


@register_block
class TactileFilmCNNEncoderBlock(EncoderBlock):
    """Shared per-finger tactile CNN with FK-anchor FiLM conditioning."""

    config_cls = TactileFilmCNNEncoderConfig

    def __init__(self, cfg: TactileFilmCNNEncoderConfig) -> None:
        super().__init__(cfg)
        if cfg.tactile_mode not in TACTILE_MODES:
            raise ValueError(
                f"tactile_mode must be one of {TACTILE_MODES}, got {cfg.tactile_mode!r}"
            )
        if cfg.aggregate not in AGGREGATES:
            raise ValueError(f"aggregate must be one of {AGGREGATES}, got {cfg.aggregate!r}")
        if cfg.num_fingers < 1 or cfg.anchor_dim < 1:
            raise ValueError(
                f"num_fingers and anchor_dim must be positive, got {cfg.num_fingers} and {cfg.anchor_dim}"
            )
        if cfg.anchor_fourier_bands < 0:
            raise ValueError(
                f"anchor_fourier_bands must be non-negative, got {cfg.anchor_fourier_bands}"
            )
        self._cfg = cfg

        in_channels = 2 if cfg.tactile_mode == "pressure_binary" else 1
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, cfg.per_finger_embed_dim),
            nn.LayerNorm(cfg.per_finger_embed_dim),
            nn.ELU(),
        )

        if cfg.use_film:
            encoded_dim = cfg.anchor_dim * (1 + 2 * cfg.anchor_fourier_bands)
            self.film_mlp: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(encoded_dim, cfg.film_hidden_dim),
                nn.ELU(),
                nn.Linear(cfg.film_hidden_dim, 2 * cfg.per_finger_embed_dim),
            )
        else:
            self.film_mlp = None

        if cfg.aggregate == "flatten":
            aggregate_dim = cfg.num_fingers * cfg.per_finger_embed_dim
        else:
            aggregate_dim = cfg.per_finger_embed_dim
        if aggregate_dim != cfg.embed_dim:
            self.output_proj: nn.Module = nn.Sequential(
                nn.Linear(aggregate_dim, cfg.embed_dim),
                nn.LayerNorm(cfg.embed_dim),
                nn.ELU(),
            )
        else:
            self.output_proj = nn.Identity()

    def _forward_impl(
        self, tactile: Optional[Tensor], anchor: Optional[Tensor] = None
    ) -> Dict[str, Tensor]:
        cfg = self._cfg
        if tactile is None:
            raise KeyError("tactile input is missing from the bus")
        if not tactile.is_floating_point():
            raise TypeError(
                "TactileFilmCNNEncoderBlock expects a unit-interval float map; "
                f"got dtype {tactile.dtype}. Byte-quantized observations are "
                "rescaled by the observation pipeline, not by the block."
            )
        if cfg.use_film and anchor is None:
            raise KeyError("anchor input is missing from the bus but use_film is true")

        # Fold (B, T) into the batch for conv; unfold after. A 5-D map is the
        # BPTT window shape (B, T, F, H, W) — the raw sensor map carries no
        # channel axis, so the shapes stay unambiguous.
        lead = None
        if tactile.dim() == 5:
            lead = tactile.shape[:2]
            tactile = tactile.reshape(-1, *tactile.shape[2:])
            if anchor is not None:
                if anchor.dim() != 4:
                    raise ValueError(
                        f"anchor must carry the map's time axis, got shape {tuple(anchor.shape)} "
                        f"for a map of shape {tuple(lead) + tuple(tactile.shape[1:])}"
                    )
                anchor = anchor.reshape(-1, *anchor.shape[2:])
        elif tactile.dim() != 4:
            raise ValueError(
                f"tactile map must be (B, F, H, W) or (B, T, F, H, W), got {tuple(tactile.shape)}"
            )

        n, f, h, w = tactile.shape
        if f != cfg.num_fingers:
            raise ValueError(f"Expected {cfg.num_fingers} tactile fingers, got {f}")

        pressure = tactile.unsqueeze(2)  # (N, F, 1, H, W)
        if cfg.tactile_mode == "pressure":
            channels = pressure
        elif cfg.tactile_mode == "binary":
            channels = (pressure >= cfg.binary_threshold).to(pressure.dtype)
        else:
            binary = (pressure >= cfg.binary_threshold).to(pressure.dtype)
            channels = torch.cat((pressure, binary), dim=2)
        c = channels.shape[2]
        features = self.cnn(channels.reshape(n * f, c, h, w)).reshape(
            n, f, cfg.per_finger_embed_dim
        )

        if self.film_mlp is not None:
            if anchor.dim() != 3 or anchor.shape[1] != f or anchor.shape[2] != cfg.anchor_dim:
                raise ValueError(
                    f"Expected anchor shape (B, {f}, {cfg.anchor_dim}), got {tuple(anchor.shape)}"
                )
            gamma, beta = self.film_mlp(self._encode_anchor(anchor)).chunk(2, dim=-1)
            features = (
                1.0 + FILM_MODULATION_SCALE * gamma
            ) * features + FILM_MODULATION_SCALE * beta

        if cfg.aggregate == "flatten":
            latent = features.reshape(n, f * cfg.per_finger_embed_dim)
        else:
            latent = features.mean(dim=1)
        emb = self.output_proj(latent)
        if lead is not None:
            emb = emb.reshape(*lead, -1)
        return {"embedding": emb}

    def _encode_anchor(self, anchor: Tensor) -> Tensor:
        bands = self._cfg.anchor_fourier_bands
        if bands <= 0:
            return anchor
        features = [anchor]
        for i in range(bands):
            freq = (2.0**i) * math.pi
            features.append(torch.sin(freq * anchor))
            features.append(torch.cos(freq * anchor))
        return torch.cat(features, dim=-1)
