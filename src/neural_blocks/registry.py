"""Registry — global dicts and decorators for blocks and losses."""

from __future__ import annotations

from typing import Dict, Type, Union

import torch.nn as nn

BLOCKS: Dict[str, Type] = {}
BLOCKS_BY_CONFIG: Dict[type, type] = {}
LOSSES: Dict[str, Type] = {}
LOSSES_BY_CONFIG: Dict[type, type] = {}


def register_block(cls):
    """Decorator to register a block class. Uses cls.__name__ as the key."""
    name = cls.__name__
    if name in BLOCKS:
        raise ValueError(f"Block '{name}' already registered by {BLOCKS[name].__name__}")
    BLOCKS[name] = cls
    BLOCKS_BY_CONFIG[cls.config_cls] = cls
    return cls


def register_loss(cls):
    """Decorator to register a loss class. Uses cls.__name__ as the key."""
    name = cls.__name__
    if name in LOSSES:
        raise ValueError(f"Loss '{name}' already registered by {LOSSES[name].__name__}")
    LOSSES[name] = cls
    LOSSES_BY_CONFIG[cls.config_cls] = cls
    return cls


_ACTIVATION_MAP: Dict[str, type] = {
    "relu": nn.ReLU,
    "elu": nn.ELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "leaky_relu": nn.LeakyReLU,
    "mish": nn.Mish,
}


def resolve_activation(name_or_type: Union[str, type]) -> type:
    """Resolve an activation name string to a torch.nn class."""
    if isinstance(name_or_type, type):
        return name_or_type
    key = name_or_type.lower()
    if key not in _ACTIVATION_MAP:
        raise ValueError(
            f"Unknown activation '{name_or_type}'. "
            f"Available: {sorted(_ACTIVATION_MAP.keys())}"
        )
    return _ACTIVATION_MAP[key]


def activation_names() -> list[str]:
    """Return the registered pointwise-activation names (the single source of
    truth other modules build gated-variant tables on top of)."""
    return sorted(_ACTIVATION_MAP)
