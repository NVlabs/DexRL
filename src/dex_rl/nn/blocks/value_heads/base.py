"""Base class for all value-head Blocks."""
from dex_rl.nn.blocks.heads.base import HeadBlock


class ValueHeadBlock(HeadBlock):
    """Marker base for value estimation heads.

    A container finds its value head by the bus key the block declares (``value``, through
    :func:`dex_rl.core.roles.one_block`), never by this class; the class groups the heads'
    presets and names the family in refusals.
    """
