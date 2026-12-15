"""Factory — build blocks, graphs, and losses from config dicts."""

from __future__ import annotations

from typing import Any, Dict

from neural_blocks.blocks.wrap_module import WrapModuleBlock, WrapModuleConfig
from neural_blocks.core.block import (
    Block,
    BlockConfig,
    SharedBlock,
    SharedBlockConfig,
)
from neural_blocks.core.loss import Loss, LossConfig
from neural_blocks.losses.wrap_module import WrapModuleLoss, WrapModuleLossConfig
from neural_blocks.registry import BLOCKS, BLOCKS_BY_CONFIG, LOSSES, LOSSES_BY_CONFIG


def parse_block_config(cfg: Dict[str, Any]) -> BlockConfig:
    """Parse a raw config dict into a typed BlockConfig.

    Resolves 'type' to the right config subclass. Recursively parses 'inner'
    for wrapper blocks. Returns SharedBlockConfig for shared_with entries.
    Dotted paths (not in the registry) become WrapModuleConfig — the actual
    import is deferred to WrapModuleBlock construction.
    Does NOT instantiate any nn.Module — that is build_block_from_config's job.
    """
    cfg = dict(cfg)
    block_type = cfg.pop("type", None)

    if block_type in BLOCKS:
        cls = BLOCKS[block_type]
        inner_cfg = None
        if "inner" in cfg:
            inner_cfg = parse_block_config(dict(cfg.pop("inner")))
        config_cls = cls.config_cls
        if inner_cfg is not None:
            return config_cls.from_dict({**cfg, "inner": inner_cfg})
        return config_cls.from_dict(cfg)

    if block_type and "." in block_type:
        # Dotted path → WrapModuleConfig; import deferred to WrapModuleBlock.__init__
        return WrapModuleConfig.from_dict({**cfg, "module_cls": block_type})

    if block_type is None and "shared_with" in cfg:
        return SharedBlockConfig.from_dict(cfg)

    raise ValueError(
        f"Unknown block type '{block_type}'. "
        f"Available: {sorted(BLOCKS.keys())}"
    )


def build_block_from_config(
    block_cfg: BlockConfig,
    named_blocks: Dict[str, Block] | None = None,
) -> Block:
    """Instantiate a Block from a typed BlockConfig.

    Handles SharedBlock, WrapModuleBlock, and all registered Block subclasses.
    For wrapper blocks (those whose config has an `inner` field), recursively
    builds the inner block and passes it as `inner_block=`.
    """
    if named_blocks is None:
        named_blocks = {}

    if isinstance(block_cfg, SharedBlockConfig):
        if block_cfg.shared_with not in named_blocks:
            raise ValueError(
                f"shared_with '{block_cfg.shared_with}' not found. "
                f"Available: {sorted(named_blocks.keys())}"
            )
        source = named_blocks[block_cfg.shared_with]
        return SharedBlock(source, block_cfg)

    if isinstance(block_cfg, WrapModuleConfig):
        return WrapModuleBlock(block_cfg)

    cls = BLOCKS_BY_CONFIG.get(type(block_cfg))
    if cls is None:
        raise ValueError(
            f"No registered block found for config type '{type(block_cfg).__name__}'. "
            f"Ensure the block is decorated with @register_block."
        )

    inner_cfg = getattr(block_cfg, "inner", None)
    if inner_cfg is not None:
        inner_block = build_block_from_config(inner_cfg, named_blocks)
        return cls(block_cfg, inner_block=inner_block)
    return cls(block_cfg)


def build_block_from_dict(
    cfg: Dict[str, Any],
    named_blocks: Dict[str, Block] | None = None,
) -> Block:
    """Build a Block from a config dict.

    The 'type' key can be:
      - A registry name: 'MyBlock', 'GatedResidualBlock'
      - A dotted path to any nn.Module: 'torch.nn.Linear' (auto-wrapped via WrapModuleBlock)

    If 'shared_with' is set (and 'type' is omitted), returns a SharedBlock.
    """
    block_cfg = parse_block_config(dict(cfg))
    return build_block_from_config(block_cfg, named_blocks)



def parse_loss_config(cfg: Dict[str, Any]) -> LossConfig:
    """Parse a raw config dict into a typed LossConfig.

    Resolves 'type' to the right config subclass. Dotted paths become
    WrapModuleLossConfig — the actual import is deferred to WrapModuleLoss
    construction. Does NOT instantiate any nn.Module.
    """
    cfg = dict(cfg)
    loss_type = cfg.pop("type", None)

    if loss_type in LOSSES:
        cls = LOSSES[loss_type]
        return cls.config_cls.from_dict(cfg)

    if loss_type and "." in loss_type:
        return WrapModuleLossConfig.from_dict({**cfg, "module_cls": loss_type})

    raise ValueError(
        f"Unknown loss type '{loss_type}'. "
        f"Available: {sorted(LOSSES.keys())}"
    )


def build_loss_from_config(loss_cfg: LossConfig) -> Loss:
    """Instantiate a Loss from a typed LossConfig."""
    if isinstance(loss_cfg, WrapModuleLossConfig):
        return WrapModuleLoss(loss_cfg)

    cls = LOSSES_BY_CONFIG.get(type(loss_cfg))
    if cls is None:
        raise ValueError(
            f"No registered loss found for config type '{type(loss_cfg).__name__}'. "
            f"Ensure the loss is decorated with @register_loss."
        )
    return cls(loss_cfg)


def build_loss_from_dict(cfg: Dict[str, Any]) -> Loss:
    """Build a single Loss from a config dict."""
    return build_loss_from_config(parse_loss_config(cfg))


