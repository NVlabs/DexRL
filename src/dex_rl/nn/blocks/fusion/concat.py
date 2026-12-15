"""ConcatBlock — concatenates multiple bus tensors along a given dimension.

Inputs are listed in declaration order; output is the concatenated tensor
mapped to a single bus key via the ``outputs`` field.

Example YAML (list wiring: the block returns the one tensor)::

    - type: ConcatBlock
      inputs: [obs, stereo_emb]
      outputs: [obs_concat]

    - type: ConcatBlock
      inputs: [a, b]
      outputs: [stacked]
      concat_dim: 1
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from dex_rl.nn.blocks.fusion.base import FusionBlock
from neural_blocks import BlockConfig, register_block


@dataclass
class ConcatBlockConfig(BlockConfig):
    concat_dim: int = -1
    #: bus keys (from ``inputs``) that enter the concatenation as constants
    #: (``.detach()``): a stop-gradient on selected branches. Used by the PPO
    #: stereo-actor yaml so the object-position aux loss trains the visual path
    #: (stereo_emb) but never the LSTM trunk (emb) outside PPO's clipped step
    #: (aux losses bypass the trust region).
    detach_inputs: tuple = ()


@register_block
class ConcatBlock(FusionBlock):
    """Concatenate bus tensors along ``concat_dim`` (default: last dim).

    Inputs are positional args in YAML declaration order. Both step
    ``(B, D)`` and sequence ``(B, T, D)`` tensors are supported.
    """

    config_cls = ConcatBlockConfig

    def __init__(self, cfg: ConcatBlockConfig) -> None:
        super().__init__(cfg)
        names = list(cfg.inputs)
        unknown = set(cfg.detach_inputs) - set(names)
        if unknown:
            raise ValueError(
                f"ConcatBlock.detach_inputs {sorted(unknown)} not among inputs {names}")
        # per input, in declaration order: whether it enters the concatenation as a constant
        self._detach = tuple(name in cfg.detach_inputs for name in names) if cfg.detach_inputs else ()

    def _forward_impl(self, *args: Tensor) -> Tensor:
        if self._detach:
            args = tuple(a.detach() if detach else a for detach, a in zip(self._detach, args))
        return torch.cat(args, dim=self.cfg.concat_dim)
