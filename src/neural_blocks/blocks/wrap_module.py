"""WrapModuleBlock — use any nn.Module as a Block without writing a subclass."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict

from neural_blocks.core.block import Block, BlockConfig, BlockOutput
from neural_blocks.registry import register_block
from neural_blocks.utils.imports import check_module_class, import_object

_BLOCK_CONFIG_KEYS = {f.name for f in fields(BlockConfig)}


@dataclass
class WrapModuleConfig(BlockConfig):
    module_cls: str = ""  # e.g. "torch.nn.LayerNorm"
    args: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WrapModuleConfig":
        data = dict(data)
        module_cls = data.pop("module_cls")
        known = {k: data.pop(k) for k in _BLOCK_CONFIG_KEYS if k in data}
        return cls(module_cls=module_cls, args=data, **known)


@register_block
class WrapModuleBlock(Block[WrapModuleConfig]):
    """Generic wrapper that turns any nn.Module into a Block.

    The factory auto-creates this when type is a dotted path to an nn.Module.
    Inputs are passed positionally (list inputs) or as kwargs (dict inputs).
    Output mapping is handled by Block._write_bus via the outputs spec.

    Usage in YAML:
        - type: torch.nn.LayerNorm
          normalized_shape: 184
          inputs: [stream]
          outputs: [stream]

        - type: torch.nn.LSTM
          input_size: 64
          hidden_size: 128
          batch_first: true
          inputs: [obs]
          outputs: [emb, lstm_h, lstm_c]
    """

    config_cls = WrapModuleConfig

    def __init__(self, cfg: WrapModuleConfig) -> None:
        super().__init__(cfg)
        cls = check_module_class(cfg.module_cls, import_object(cfg.module_cls))
        self.wrapped = cls(**cfg.args)

    def _forward_impl(self, *args, **kwargs) -> BlockOutput:
        clean_args = [v for v in args if v is not None]
        clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
        return self.wrapped(*clean_args, **clean_kwargs)
