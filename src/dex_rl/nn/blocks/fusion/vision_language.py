"""Read an image's patch tokens in the light of an instruction's tokens, into one vector."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dex_rl.nn.blocks.fusion.base import FusionBlock
from neural_blocks import BlockConfig, register_block


class _FusionLayer(nn.Module):
    """A pre-normalized self-attention layer whose attention a mask restricts."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, tokens: Tensor, allowed: Tensor) -> Tensor:
        """Attend where ``allowed`` (B, 1, S, S) is True; ``tokens`` is (B, S, width)."""
        batch, count, width = tokens.shape
        qkv = self.qkv(self.norm1(tokens)).reshape(batch, count, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed)
        tokens = tokens + self.projection(attended.transpose(1, 2).reshape(batch, count, width))
        return tokens + self.mlp(self.norm2(tokens))


def cross_modal_attention(num_vision_tokens: int, language_padding: Tensor) -> Tensor:
    """Which token of [summary | image tokens | instruction tokens] may attend to which.

    An image or instruction token attends to the summary and to the other modality, never
    to its own; the summary attends to everything; nothing attends to padding.

    Args:
        num_vision_tokens: The image's token count.
        language_padding: True where an instruction has no token, shape (B, L).

    Returns:
        (B, 1, S, S) bool with S = 1 + num_vision_tokens + L, True where the row's token
        may attend to the column's.
    """
    text = language_padding.shape[1]
    # 0 the summary, 1 the image, 2 the instruction.
    modality = torch.zeros(
        1 + num_vision_tokens + text, dtype=torch.long, device=language_padding.device
    )
    modality[1 : 1 + num_vision_tokens] = 1
    modality[1 + num_vision_tokens :] = 2
    across = (modality[:, None] != modality[None, :]) | (modality[:, None] == 0)
    present = F.pad(~language_padding, (1 + num_vision_tokens, 0), value=True)
    # scaled_dot_product_attention takes one mask and broadcasts it, so the pattern every
    # sample shares and each sample's padding reach it only as their conjunction: a byte
    # per (sample, query, key), where a layer's attention scores are a float per head.
    return across[None, None] & present[:, None, None, :]


@dataclass
class VisionLanguageFusionConfig(BlockConfig):
    """Config for :class:`VisionLanguageFusionBlock`."""

    vision_dim: int  # the image tokens' width
    num_tokens: int  # tokens per image
    width: int  # the fusion layers' width, which the instruction's tokens arrive at
    heads: int
    blocks: int  # fusion layers
    spatial_channels: int  # channels each fused image token keeps in the readout


@register_block
class VisionLanguageFusionBlock(FusionBlock):
    """Read an image's tokens in the light of an instruction, into one vector.

    A summary token, the image's tokens and the instruction's tokens pass through
    self-attention layers in which no token attends within its own modality: an image token
    attends to the summary and the instruction, an instruction token to the summary and the
    image. Each modality's encoder has already related its own tokens to each other, so
    what these layers add is what each makes of the other. The summary attends to everything.

    Inputs: ``vision_tokens`` (B, [T,] num_tokens, vision_dim), ``language_tokens``
    (B, [T,] L, width) and ``language_padding`` (B, [T,] L) bool, True at the positions an
    instruction does not fill, which nothing attends to. Output: ``embedding``
    (B, [T,] width + num_tokens * spatial_channels), the summary followed by
    ``spatial_channels`` of every image token in the image's order, which keeps where
    things are.
    """

    config_cls = VisionLanguageFusionConfig

    def __init__(self, cfg: VisionLanguageFusionConfig) -> None:
        super().__init__(cfg)
        for name in ("vision_dim", "num_tokens", "width", "heads", "blocks", "spatial_channels"):
            if getattr(cfg, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(cfg, name)}")
        if cfg.width % cfg.heads:
            raise ValueError(f"width {cfg.width} is not divisible by heads {cfg.heads}")
        self.vision_projection = nn.Linear(cfg.vision_dim, cfg.width)
        self.position_embedding = nn.Embedding(cfg.num_tokens, cfg.width)
        self.summary = nn.Parameter(torch.zeros(1, 1, cfg.width))
        self.layers = nn.ModuleList(_FusionLayer(cfg.width, cfg.heads) for _ in range(cfg.blocks))
        self.norm = nn.LayerNorm(cfg.width)
        self.spatial_projection = nn.Linear(cfg.width, cfg.spatial_channels)
        self._output_dim = cfg.width + cfg.num_tokens * cfg.spatial_channels

    def _forward_impl(
        self, vision_tokens: Tensor, language_tokens: Tensor, language_padding: Tensor
    ) -> dict[str, Tensor]:
        cfg = self.cfg
        leading = vision_tokens.shape[:-2]
        if vision_tokens.shape[-2:] != (cfg.num_tokens, cfg.vision_dim):
            raise ValueError(
                f"vision_tokens is {tuple(vision_tokens.shape)}, not "
                f"(B, [T,] {cfg.num_tokens}, {cfg.vision_dim})"
            )
        if language_tokens.shape[:-2] != leading or language_tokens.shape[-1] != cfg.width:
            raise ValueError(
                f"language_tokens is {tuple(language_tokens.shape)}, not "
                f"{(*leading, 'L', cfg.width)} beside vision_tokens"
            )
        if language_padding.shape != language_tokens.shape[:-1] or (
            language_padding.dtype != torch.bool
        ):
            raise ValueError(
                f"language_padding is {tuple(language_padding.shape)} {language_padding.dtype}, "
                f"not {tuple(language_tokens.shape[:-1])} bool beside language_tokens"
            )
        vision = self.vision_projection(vision_tokens.reshape(-1, cfg.num_tokens, cfg.vision_dim))
        text = language_tokens.flatten(0, -3)
        tokens = torch.cat(
            (
                self.summary.expand(vision.shape[0], -1, -1),
                vision + self.position_embedding.weight,
                text.to(vision.dtype),
            ),
            dim=1,
        )
        allowed = cross_modal_attention(cfg.num_tokens, language_padding.flatten(0, -2))
        for layer in self.layers:
            tokens = layer(tokens, allowed)
        tokens = self.norm(tokens)
        spatial = self.spatial_projection(tokens[:, 1 : 1 + cfg.num_tokens]).flatten(1)
        embedding = torch.cat((tokens[:, 0], spatial), dim=-1)
        return {"embedding": embedding.reshape(*leading, self._output_dim)}
