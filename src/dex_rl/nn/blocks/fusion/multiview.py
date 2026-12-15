"""MultiviewFusionBlock — cross-attention fusion of N per-view token sequences."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.nn.blocks.encoders.image_encoder import (
    TOKENS_PER_VIEW,
    require_view_keys,
    view_batch_dims,
)
from dex_rl.nn.blocks.fusion.base import FusionBlock
from neural_blocks import BlockConfig, register_block

# ---------------------------------------------------------------------------
# Cross-attention transformer internals
# ---------------------------------------------------------------------------


class _CrossAttentionBlock(nn.Module):
    """LayerNorm → MHA → Residual → LN → FFN → Residual."""

    def __init__(self, dim: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        h = self.norm1(x)
        # need_weights=False: the weights are unused, and requesting them makes
        # nn.MultiheadAttention materialize the (B, heads, tokens, tokens) maps for the
        # backward on every layer and skip the fused scaled_dot_product_attention path.
        h, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + h
        return x + self.ffn(self.norm2(x))


class _MultiviewTransformer(nn.Module):
    """Cross-attention transformer: every view's tokens ↔ the other views' tokens via CLS.

    Tokens attend across views and to the CLS token, never within their own view
    (the stereo left↔right pattern, generalized to N views).
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        n_blocks: int,
        num_views: int,
        tokens_per_view: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_views = num_views
        self.tokens_per_view = tokens_per_view
        total = num_views * tokens_per_view

        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        # Per-view segments in view order: segment i is tokens i*T .. (i+1)*T.
        self.pos_embed = nn.Parameter(torch.randn(1, total, embed_dim) * 0.02)
        self.input_proj = nn.Linear(embed_dim, embed_dim)
        self.blocks = nn.ModuleList(
            [_CrossAttentionBlock(embed_dim, n_heads, dropout) for _ in range(n_blocks)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self._register_cross_mask(total)

    def _register_cross_mask(self, total: int) -> None:
        T = self.tokens_per_view
        size = total + 1
        mask = torch.ones(size, size, dtype=torch.bool)  # True = blocked
        mask[0, :] = False  # CLS attends everywhere
        mask[:, 0] = False  # everything attends to CLS
        for i in range(self.num_views):
            rows = slice(1 + i * T, 1 + (i + 1) * T)
            for j in range(self.num_views):
                if i != j:
                    mask[rows, 1 + j * T : 1 + (j + 1) * T] = False  # view i → view j
        self.register_buffer("_cross_mask", mask)

    def forward(self, tokens: Tensor) -> Tensor:
        """tokens: ``(B, num_views*tokens_per_view, embed_dim)`` → ``(B, embed_dim)``."""
        B = tokens.shape[0]
        x = self.input_proj(tokens) + self.pos_embed
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        for block in self.blocks:
            x = block(x, attn_mask=self._cross_mask)
        return self.norm(x[:, 0])


# ---------------------------------------------------------------------------
# MultiviewFusionBlock
# ---------------------------------------------------------------------------


@dataclass
class MultiviewFusionConfig(BlockConfig):
    """Config for :class:`MultiviewFusionBlock`."""

    embed_dim: int
    n_heads: int
    n_blocks: int
    output_dim: int
    tokens_per_view: int = TOKENS_PER_VIEW
    #: attention / FFN dropout of the cross-attention blocks. 0.1 = the DAgger student's
    #: setting; 0.0 for on-policy training, where dropout makes the rollout action
    #: distribution differ from the learner's forward.
    dropout: float = 0.1


@register_block
class MultiviewFusionBlock(FusionBlock):
    """Cross-attention fusion: N per-view token sequences → one compact embedding.

    Bus contract:
        inputs:  ``[<tokens_key>, ...]`` — one per view, in view order, at least two
                 (from :class:`ImageEncoderBlock`)
        outputs: ``{"embedding": <bus_key>}``

    Input shape per token tensor: ``(B, tokens_per_view, embed_dim)`` or
    ``(B, T, tokens_per_view, embed_dim)`` for BPTT sequence mode.
    Output shape: ``(B, output_dim)`` or ``(B, T, output_dim)``.
    """

    config_cls = MultiviewFusionConfig

    def __init__(self, cfg: MultiviewFusionConfig) -> None:
        super().__init__(cfg)
        self._token_keys = require_view_keys(cfg.inputs, "inputs")
        if len(self._token_keys) < 2:
            raise ValueError(
                f"fusion needs at least two views; got inputs {self._token_keys}. A single "
                "image stream needs no fusion (see MonoCNNEncoderBlock)."
            )
        if cfg.predict_inputs is not None and len(
            require_view_keys(cfg.predict_inputs, "predict_inputs")
        ) != len(self._token_keys):
            raise ValueError(
                f"predict_inputs must name one key per view ({len(self._token_keys)}); "
                f"got {cfg.predict_inputs!r}"
            )
        self._transformer = _MultiviewTransformer(
            embed_dim=cfg.embed_dim,
            n_heads=cfg.n_heads,
            n_blocks=cfg.n_blocks,
            num_views=len(self._token_keys),
            tokens_per_view=cfg.tokens_per_view,
            dropout=cfg.dropout,
        )
        self._out_proj = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
            nn.GELU(),
            nn.Linear(cfg.embed_dim, cfg.output_dim),
        )

    def _forward_impl(self, *token_seqs: Tensor) -> dict[str, Tensor]:
        lead = view_batch_dims(token_seqs, self._token_keys, sample_rank=2)
        for key, tokens in zip(self._token_keys, token_seqs):
            if tokens.shape[-2] != self.cfg.tokens_per_view:
                raise ValueError(
                    f"{key!r} carries {tokens.shape[-2]} tokens per view, but this block was "
                    f"built for tokens_per_view={self.cfg.tokens_per_view}"
                )
        folded = [tokens.reshape(-1, *tokens.shape[-2:]) for tokens in token_seqs]
        emb = self._out_proj(self._transformer(torch.cat(folded, dim=1)))
        return {"embedding": emb.reshape(*lead, -1)}
