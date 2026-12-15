"""Loss ABC + CompositeLoss.

Mirrors the Block pattern: each Loss declares `inputs` and `outputs`
(both `KeySpec` — list-positional or dict-named) plus a `weight`.
`_compute_impl(*args, **kwargs)` matches Block's `_forward_impl` shape;
return value can be a single scalar Tensor (bare-Tensor shorthand for
the common case) or `Dict[str, Tensor]` of named scalars when one
forward yields multiple components from a shared computation.

`Loss` and `CompositeLoss` both inherit from `nn.Module` so trainable
losses (learned discriminators, adaptive temperatures, class-weight
buffers, etc.) get standard PyTorch parameter / buffer registration,
device migration via `.to(...)`, and `state_dict` serialization.
`forward(bus)` reuses the shared `read_spec` / `write_spec` helpers
from `core.spec`. Inputs follow the bus shape rule: at least a batch dim.
Outputs are scalars; Loss does NOT write back to the bus, keeping the
bus contract intact. Per-loss values reach the trainer via
`CompositeLoss.components`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch.nn as nn
from torch import Tensor

from neural_blocks.core.spec import (
    ImplOutput,
    KeySpec,
    check_bus_shape,
    check_scalar,
    read_spec,
    write_spec,
)


@dataclass
class LossConfig:
    """Base config for all losses.

    Both `inputs` and `outputs` are required (no defaults). `outputs`
    names get used as keys in `CompositeLoss.components` for logging.
    `KeySpec` shape parallels Block: list (positional) or dict (named).
    """

    inputs: KeySpec   # param_name -> bus_key  (or [bus_key, ...] positional)
    outputs: KeySpec  # name       -> any      (only the names are used)
    weight: float = 1.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LossConfig":
        """Construct from a dict. Subclasses override for aliases /
        type coercion / schema migrations before delegating to `cls(**data)`."""
        return cls(**data)


class Loss(nn.Module, ABC):
    """Abstract base class for top-level losses.

    Subclasses implement `_compute_impl(*args, **kwargs) -> ImplOutput`,
    matching `Block._forward_impl` in signature. Result can be a single
    scalar Tensor (when the outputs spec has one entry) or a
    `Dict[str, Tensor]` of named scalars.
    """

    config_cls: type

    def __init__(self, cfg: LossConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.inputs: KeySpec = cfg.inputs
        self.outputs: KeySpec = cfg.outputs
        self.weight: float = cfg.weight

    @abstractmethod
    def _compute_impl(self, *args, **kwargs) -> ImplOutput:
        """Return a scalar Tensor or Dict[str, Tensor] of scalars."""

    def forward(self, bus: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Read inputs from bus, run `_compute_impl`, normalize the
        result to `{components_key: scalar}` per the `outputs` spec.
        Bare-Tensor return is allowed when `outputs` has a single entry.
        """
        args, kwargs = read_spec(bus, self.inputs, check_bus_shape)
        result = self._compute_impl(*args, **kwargs)
        return write_spec(self.outputs, result, check_scalar)


@dataclass
class CompositeLossConfig:
    """Typed config for a CompositeLoss — an ordered list of LossConfigs."""

    losses: List[LossConfig]
    verbose: bool = True

    @classmethod
    def from_dict(cls, raw: List[Dict[str, Any]], verbose: bool = True) -> "CompositeLossConfig":
        """Parse a list of raw loss config dicts into a CompositeLossConfig."""
        from neural_blocks.factory import parse_loss_config  # lazy — avoids circular import
        losses = [parse_loss_config(dict(entry)) for entry in raw]
        return cls(losses=losses, verbose=verbose)


class CompositeLoss(nn.Module):
    """Weighted sum over a list of Loss objects.

    `forward(bus)` returns `(total, components)`:
      - `total`      = weighted sum (Tensor) — feed to `.backward()`. Each
                       Loss's `weight` is applied to the sum of its
                       components, then summed across losses.
      - `components` = {name: unweighted_scalar} for logging. Names come
                       from each loss's `outputs` (list elements or dict values).

    Holds child losses in an `nn.ModuleList` so any trainable params /
    buffers in them are reachable via `composite.parameters()` /
    `composite.to(device)` / `composite.state_dict()`.
    """

    def __init__(self, losses: List[Loss]) -> None:
        super().__init__()
        self.losses = nn.ModuleList(losses)

    @classmethod
    def from_config(cls, cfg: CompositeLossConfig) -> "CompositeLoss":
        """Build a CompositeLoss from a typed CompositeLossConfig."""
        from neural_blocks.factory import build_loss_from_config  # lazy — avoids circular import
        losses = [build_loss_from_config(loss_cfg) for loss_cfg in cfg.losses]
        composite = cls(losses)
        if cfg.verbose:
            print(composite.summary())
        return composite

    def summary(self) -> str:
        """Return a human-readable summary of the composite loss."""
        lines = [f"losses ({len(self.losses)}):"]
        for loss in self.losses:
            inputs = dict(loss.inputs) if isinstance(loss.inputs, dict) else list(loss.inputs)
            outputs = dict(loss.outputs) if isinstance(loss.outputs, dict) else list(loss.outputs)
            lines.append(
                f"  {type(loss).__name__}  weight={loss.weight}"
                f"  inputs={inputs}  outputs={outputs}"
            )
        return "\n".join(lines)

    def forward(
        self, bus: Dict[str, Tensor]
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        components: Dict[str, Tensor] = {}
        total: Any = 0.0
        for loss in self.losses:
            named = loss(bus)                                  # Dict[str, Tensor]
            total = total + loss.weight * sum(named.values())  # weighted contribution
            components.update(named)
        return total, components
