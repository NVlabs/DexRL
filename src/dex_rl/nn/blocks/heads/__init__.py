"""Generic head blocks: embedding → named output."""

from dex_rl.nn.blocks.heads.base import HeadBlock  # noqa: F401
from dex_rl.nn.blocks.heads.mlp import MLPHeadBlock, MLPHeadConfig  # noqa: F401

__all__ = ["HeadBlock", "MLPHeadBlock", "MLPHeadConfig"]
