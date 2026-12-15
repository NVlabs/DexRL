"""WrapModuleLoss — use any nn.Module / callable loss without a subclass."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict

from torch import Tensor

from neural_blocks.core.loss import Loss, LossConfig
from neural_blocks.registry import register_loss
from neural_blocks.utils.imports import check_module_class, import_object

_LOSS_CONFIG_KEYS = {f.name for f in fields(LossConfig)}


@dataclass
class WrapModuleLossConfig(LossConfig):
    module_cls: str = ""                                  # e.g. "torch.nn.MSELoss"
    args: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WrapModuleLossConfig":
        data = dict(data)
        module_cls = data.pop("module_cls")
        known = {k: data.pop(k) for k in _LOSS_CONFIG_KEYS if k in data}
        return cls(module_cls=module_cls, args=data, **known)


@register_loss
class WrapModuleLoss(Loss):
    """Wrap any nn.Module-style or callable loss as a Loss.

    The factory auto-creates this when `type` is a dotted path that
    isn't a registered Loss subclass. Inputs are passed as kwargs
    (matching the wrapped module's forward signature).

    Usage in YAML:
        - type: torch.nn.MSELoss
          inputs:  {input: prediction, target: returns}
          outputs: [mse]
          weight: 0.5
    """

    config_cls = WrapModuleLossConfig

    def __init__(self, cfg: WrapModuleLossConfig) -> None:
        super().__init__(cfg)
        # A class must be an nn.Module (checked before construction); a function is used as is
        # and takes no constructor arguments.
        target = import_object(cfg.module_cls)
        if isinstance(target, type):
            self.wrapped = check_module_class(cfg.module_cls, target)(**cfg.args)
            return
        if not callable(target):
            raise TypeError(
                f"module_cls '{cfg.module_cls}' is neither an nn.Module subclass nor callable"
            )
        if cfg.args:
            raise TypeError(
                f"module_cls '{cfg.module_cls}' is a function; it takes no arguments, "
                f"got {sorted(cfg.args)}"
            )
        self.wrapped = target

    def _compute_impl(self, *args, **kwargs) -> Tensor:
        clean_args = [v for v in args if v is not None]
        clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
        return self.wrapped(*clean_args, **clean_kwargs)
