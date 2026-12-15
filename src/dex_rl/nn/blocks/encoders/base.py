"""Base class for all encoder Blocks."""

from collections.abc import Callable

from torch import Tensor

from neural_blocks import Block


class EncoderBlock(Block):
    """Base for encoder blocks; input arity follows each block's declared wiring."""

    _forward_impl: Callable[..., Tensor | dict[str, Tensor]]
