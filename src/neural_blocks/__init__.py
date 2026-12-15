"""neural_blocks — domain-agnostic composable neural network framework.

It never imports dex_rl (tests/neural_blocks_tests/test_import_boundary.py), so another project can
depend on it alone.
"""

import neural_blocks.blocks  # noqa: F401, I001
import neural_blocks.losses  # noqa: F401
from neural_blocks.blocks.wrap_module import WrapModuleBlock, WrapModuleConfig
from neural_blocks.core.block import (
    Block,
    BlockConfig,
    BlockOutput,
    SharedBlock,
    SharedBlockConfig,
    StatefulBlock,
)
from neural_blocks.core.graph import BlockGraph, BlockGraphConfig
from neural_blocks.core.loss import CompositeLoss, CompositeLossConfig, Loss, LossConfig
from neural_blocks.core.spec import KeySpec, bus_keys
from neural_blocks.factory import (
    build_block_from_config,
    build_block_from_dict,
    build_loss_from_config,
    build_loss_from_dict,
    parse_block_config,
    parse_loss_config,
)
from neural_blocks.losses.wrap_module import WrapModuleLoss, WrapModuleLossConfig
from neural_blocks.registry import (
    BLOCKS,
    BLOCKS_BY_CONFIG,
    LOSSES,
    LOSSES_BY_CONFIG,
    activation_names,
    register_block,
    register_loss,
    resolve_activation,
)

__all__ = [
    "Block", "BlockConfig", "BlockOutput", "SharedBlock", "SharedBlockConfig", "StatefulBlock",
    "BlockGraph", "BlockGraphConfig", "KeySpec", "bus_keys",
    "CompositeLoss", "CompositeLossConfig", "Loss", "LossConfig",
    "WrapModuleBlock", "WrapModuleConfig", "WrapModuleLoss", "WrapModuleLossConfig",
    "BLOCKS", "BLOCKS_BY_CONFIG", "LOSSES", "LOSSES_BY_CONFIG",
    "activation_names", "register_block", "register_loss", "resolve_activation",
    "build_block_from_dict", "build_block_from_config",
    "build_loss_from_dict", "build_loss_from_config",
    "parse_block_config", "parse_loss_config",
]
