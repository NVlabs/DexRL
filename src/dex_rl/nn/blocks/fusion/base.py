"""Base class for all fusion Blocks."""
from neural_blocks import Block


class FusionBlock(Block):
    """Base for fusion blocks — combine multiple bus tensors into one.

    Fusion blocks sit between encoders and heads in the graph, merging
    embeddings from heterogeneous sources (e.g. proprioceptive obs +
    stereo image embedding) before feeding a downstream encoder or head.
    """
