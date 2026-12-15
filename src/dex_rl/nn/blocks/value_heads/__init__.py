"""Value-head blocks: emb -> scalar value, or logits over a return distribution."""

from dex_rl.nn.blocks.value_heads.base import ValueHeadBlock  # noqa: F401
from dex_rl.nn.blocks.value_heads.categorical import (  # noqa: F401
    CategoricalValueHeadBlock,
    CategoricalValueHeadConfig,
)
from dex_rl.nn.blocks.value_heads.linear import (  # noqa: F401
    LinearValueHeadBlock,
    LinearValueHeadConfig,
)

__all__ = [
    "ValueHeadBlock",
    "LinearValueHeadBlock", "LinearValueHeadConfig",
    "CategoricalValueHeadBlock", "CategoricalValueHeadConfig",
]
