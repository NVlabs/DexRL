"""dex-rl block library, organized by role.

Importing this package registers every block with neural_blocks
and re-exports the classes flat for convenience.

Layout::

    heads/           generic head base + MLPHeadBlock    (HeadBlock)
    action_heads/    emb -> action distribution          (ActionHeadBlock)
    value_heads/     emb -> scalar value                 (ValueHeadBlock)
    encoders/        obs-dict -> embedding               (EncoderBlock)
    fusion/          combine multiple embeddings         (FusionBlock)

After ``import dex_rl.nn.blocks``, the following are callable via
``neural_blocks.BLOCKS``:

    - MLPEncoderBlock
    - LSTMEncoderBlock
    - ImageEncoderBlock
    - ConcatBlock
    - InstructionTokensBlock
    - MultiviewFusionBlock
    - VisionLanguageFusionBlock
    - GaussianActionHeadBlock
    - MotorGazeGaussianActionHeadBlock
    - LinearValueHeadBlock
    - MLPHeadBlock
"""

from dex_rl.nn.blocks.action_heads import (  # noqa: F401
    ActionHeadBlock,
    GaussianActionHeadBlock,
    GaussianActionHeadConfig,
    MotorGazeGaussianActionHeadBlock,
    MotorGazeGaussianActionHeadConfig,
)
from dex_rl.nn.blocks.encoders import (  # noqa: F401
    EncoderBlock,
    ImageEncoderBlock,
    ImageEncoderConfig,
    InstructionTokensBlock,
    InstructionTokensConfig,
    LSTMEncoderBlock,
    LSTMEncoderConfig,
    MLPEncoderBlock,
    MLPEncoderConfig,
)
from dex_rl.nn.blocks.fusion import (  # noqa: F401
    ConcatBlock,
    ConcatBlockConfig,
    FusionBlock,
    MultiviewFusionBlock,
    MultiviewFusionConfig,
    VisionLanguageFusionBlock,
    VisionLanguageFusionConfig,
)
from dex_rl.nn.blocks.heads import (  # noqa: F401
    HeadBlock,
    MLPHeadBlock,
    MLPHeadConfig,
)
from dex_rl.nn.blocks.value_heads import (  # noqa: F401
    LinearValueHeadBlock,
    LinearValueHeadConfig,
    ValueHeadBlock,
)

__all__ = [
    # Base classes
    "HeadBlock",
    "ActionHeadBlock",
    "EncoderBlock",
    "FusionBlock",
    "ValueHeadBlock",
    # Generic heads
    "MLPHeadBlock", "MLPHeadConfig",
    # Encoders
    "MLPEncoderBlock", "MLPEncoderConfig",
    "LSTMEncoderBlock", "LSTMEncoderConfig",
    "ImageEncoderBlock", "ImageEncoderConfig",
    "InstructionTokensBlock", "InstructionTokensConfig",
    # Fusion
    "ConcatBlock", "ConcatBlockConfig",
    "MultiviewFusionBlock", "MultiviewFusionConfig",
    "VisionLanguageFusionBlock", "VisionLanguageFusionConfig",
    # Action heads
    "GaussianActionHeadBlock", "GaussianActionHeadConfig",
    "MotorGazeGaussianActionHeadBlock", "MotorGazeGaussianActionHeadConfig",
    # Value heads
    "LinearValueHeadBlock", "LinearValueHeadConfig",
]
