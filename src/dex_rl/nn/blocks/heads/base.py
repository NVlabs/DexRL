"""HeadBlock — marker base class for all head blocks."""

from neural_blocks.core.block import Block


class HeadBlock(Block):
    """Marker base class for all head blocks.

    Head blocks read an embedding from the bus and produce outputs
    (action distributions, value estimates, auxiliary predictions, etc.).
    ``ComposedPolicy`` enforces that all head blocks appear after encoder
    and fusion blocks in the graph.
    """
    pass
