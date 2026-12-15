"""Block ABC — the fundamental building unit of neural-blocks."""

from __future__ import annotations

from abc import ABC, ABCMeta, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Generic, Optional, TypeVar

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils._pytree import tree_map

from neural_blocks.core.spec import (
    ImplOutput,
    KeySpec,
    bus_keys,
    check_bus_shape,
    read_spec,
    write_spec,
)

C = TypeVar("C", bound="BlockConfig")

# Backward-compat alias: BlockOutput is the old name for ImplOutput.
BlockOutput = ImplOutput

__all__ = [
    "Block",
    "BlockConfig",
    "BlockOutput",
    "ImplOutput",
    "KeySpec",
    "SharedBlock",
    "SharedBlockConfig",
    "StatefulBlock",
    "bus_keys",
]



@dataclass
class BlockConfig:
    """Base config for all blocks.

    inputs/outputs are required. All other fields are keyword-only with
    defaults, so subclass configs can have required fields without default
    ordering issues.
    """

    inputs: KeySpec
    outputs: KeySpec
    freeze: bool = field(default=False, kw_only=True)
    checkpoint: Optional[str] = field(default=None, kw_only=True)
    checkpoint_prefix: Optional[str] = field(default=None, kw_only=True)
    predict_inputs: Optional[KeySpec] = field(default=None, kw_only=True)
    predict_outputs: Optional[KeySpec] = field(default=None, kw_only=True)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BlockConfig":
        """Construct from a dict. Subclasses can override to handle aliases,
        type coercion, or schema migrations before delegating to `cls(**data)`."""
        return cls(**data)


class _BlockMeta(ABCMeta):
    """Calls _init_weights() once after the outermost __init__ completes.

    Without this, subclasses constructed directly (not via the factory) skip
    checkpoint loading and freeze.
    """

    def __call__(cls, *args, **kwargs):
        instance = super().__call__(*args, **kwargs)
        instance._init_weights()
        return instance


class Block(nn.Module, ABC, Generic[C], metaclass=_BlockMeta):
    """Abstract base class for all neural blocks.

    inputs/outputs define bus wiring for forward().
    predict_inputs/predict_outputs define bus wiring for predict().
    If predict_* are not set, they default to inputs/outputs.

    inputs (input dispatch):
        - dict: {param_name: bus_key} -> _forward_impl(**{param: bus[key]})
        - list: [bus_key, ...]        -> _forward_impl(bus[key], ...)

    outputs (output mapping):
        - dict: {output_name: bus_key} -> dict return, maps by key
        - list: [bus_key, ...]         -> tuple/list/tensor, maps by position
    """

    config_cls: type
    is_recurrent: bool = False

    def __init__(self, cfg: C) -> None:
        super().__init__()
        self.cfg = cfg
        self.inputs: KeySpec = cfg.inputs
        self.outputs: KeySpec = cfg.outputs
        if cfg.predict_inputs is not None:
            self.predict_inputs: KeySpec = cfg.predict_inputs
        else:
            self.predict_inputs: KeySpec = cfg.inputs
        if cfg.predict_outputs is not None:
            self.predict_outputs: KeySpec = cfg.predict_outputs
        else:
            self.predict_outputs: KeySpec = cfg.outputs
        # Per-call diagnostics (typically scalar losses). Cleared at start
        # of every forward/predict; populated by _forward_impl writing to
        # `self.aux[key] = value`. Trainer reads after forward.
        self.aux: Dict[str, Tensor] = {}

    def freeze(self) -> None:
        """Freeze all parameters (set requires_grad=False)."""
        self.requires_grad_(False)

    def unfreeze(self) -> None:
        """Unfreeze all parameters (set requires_grad=True)."""
        self.requires_grad_(True)

    @property
    def is_frozen(self) -> bool:
        """True iff the block has parameters and all have requires_grad=False."""
        params = list(self.parameters())
        return bool(params) and not any(p.requires_grad for p in params)

    def _init_weights(self) -> None:
        """Load checkpoint and/or freeze params.

        Called by the factory after construction — not in __init__,
        because subclasses must build their layers first.
        """
        if self.cfg.checkpoint is not None:
            self._load_checkpoint(self.cfg.checkpoint, self.cfg.checkpoint_prefix)
        if self.cfg.freeze:
            self.freeze()

    def _load_checkpoint(
        self, path: str, prefix: Optional[str] = None
    ) -> None:
        """Load weights from a checkpoint file.

        If prefix is set, only keys starting with that prefix are loaded,
        and the prefix is stripped before matching.
        """
        state_dict = torch.load(path, map_location="cpu", weights_only=True)

        # Handle wrapped state dicts (e.g. from training frameworks)
        for wrapper_key in ("model_state_dict", "state_dict"):
            if wrapper_key in state_dict:
                state_dict = state_dict[wrapper_key]
                break

        if prefix is not None:
            state_dict = {
                k[len(prefix):]: v
                for k, v in state_dict.items()
                if k.startswith(prefix)
            }
            if not state_dict:
                raise ValueError(
                    f"No keys in {path} match prefix '{prefix}'"
                )

        result = self.load_state_dict(state_dict, strict=False)
        if result.missing_keys:
            print(
                f"[checkpoint] {type(self).__name__}: "
                f"missing keys: {result.missing_keys}"
            )
        if result.unexpected_keys:
            print(
                f"[checkpoint] {type(self).__name__}: "
                f"unexpected keys: {result.unexpected_keys}"
            )

    @abstractmethod
    def _forward_impl(
        self, *args: Tensor, **kwargs: Optional[Tensor]
    ) -> BlockOutput:
        """Training forward. Return Dict, Tuple, List, or single Tensor of tensors."""

    def _predict_impl(
        self, *args: Tensor, **kwargs: Optional[Tensor]
    ) -> BlockOutput:
        """Inference forward. Defaults to _forward_impl."""
        return self._forward_impl(*args, **kwargs)

    def forward(self, bus: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Read inputs from `bus`, run `_forward_impl`, return the output
        write-set as `{bus_key: value}`. The bus is NOT mutated — the
        caller (typically BlockGraph) decides where the writes go.
        """
        self.aux = {}
        args, kwargs = read_spec(bus, self.inputs, check_bus_shape)
        results = self._forward_impl(*args, **kwargs)
        return write_spec(self.outputs, results, check_bus_shape)

    def predict(self, bus: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Same as forward but uses predict_inputs/predict_outputs."""
        self.aux = {}
        args, kwargs = read_spec(bus, self.predict_inputs, check_bus_shape)
        results = self._predict_impl(*args, **kwargs)
        return write_spec(self.predict_outputs, results, check_bus_shape)


class StatefulBlock(Block[C], ABC):
    """Block with internal state. State lives on the block, not the bus.


    State is a torch pytree of tensors (tensor / tuple / list / dict / registered
    dataclass). Lazily initialized on the first forward via `init_state`, using
    batch_size/device/dtype read from the first input tensor.

    `_forward_impl` reads `self._state`, computes the output, and writes the
    new state back to `self._state` — no state in the signature.

    Lifecycle methods (called by collectors and trainers):
        - get_state() -> pytree
        - set_state(state) -> None     (e.g. BPTT window restore)
        - reset_state(dones) -> None   (zero state for finished envs)
        - detach_state() -> None       (truncate autograd for BPTT)

    `_apply` is overridden so .to() / .cuda() also moves _state.
    """

    is_recurrent: bool = True
    # Which dimension of state tensors is the batch dimension: 1, the
    # (layers, batch, hidden) layout of recurrent state; override for another.
    _state_batch_dim: int = 1

    def __init__(self, cfg: C) -> None:
        super().__init__(cfg)
        self._state: Any = None

    @abstractmethod
    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> Any:
        """Return initial state — a torch pytree of tensors. Called lazily on
        first forward; can also be triggered eagerly via BlockGraph.init_state."""

    @abstractmethod
    def _forward_impl(
        self, *args: Tensor, **kwargs: Optional[Tensor]
    ) -> BlockOutput:
        """Compute output. Read self._state, write self._state."""

    def get_state(self) -> Any:
        """Snapshot current state. None if not yet initialized."""
        return self._state

    def set_state(self, state: Any) -> None:
        """Restore state — used for BPTT window init and snapshot replay."""
        self._state = state

    def reset_state(self, dones: Tensor) -> None:
        """Zero state where dones[i] is True. No-op if state not yet initialized.

        Uses ``_state_batch_dim`` to place the mask on the correct dimension.
        Override ``_state_batch_dim`` in subclasses where batch is not dim 1.
        """
        if self._state is None:
            return
        mask = dones.bool()
        batch_dim = self._state_batch_dim

        def _reset(t):
            if not isinstance(t, Tensor):
                return t
            # Build view shape that broadcasts mask over all non-batch dims.
            view_shape = [1] * t.dim()
            view_shape[batch_dim] = -1
            return t.masked_fill(mask.view(*view_shape), 0.0)

        self._state = tree_map(_reset, self._state)

    def detach_state(self) -> None:
        """Detach state from autograd graph (for BPTT truncation)."""
        if self._state is None:
            return
        self._state = tree_map(
            lambda t: t.detach() if isinstance(t, Tensor) else t,
            self._state,
        )

    def set_parallel(self, parallel: bool) -> None:
        """Compute mode: True = parallel/windowed (training), False = sequential
        recurrence (single-step rollout). Numerically equivalent; efficiency
        only. No-op by default; sequence blocks (LRU/RegressionAttention/Mamba-2)
        override it."""
        return None

    def _ensure_state(self, ref: Tensor) -> None:
        """Lazy state init using batch/device/dtype from a reference input."""
        if self._state is None:
            self._state = self.init_state(ref.size(0), ref.device, ref.dtype)

    @staticmethod
    def _ref_input(args: tuple, kwargs: dict) -> Optional[Tensor]:
        """Pick a reference tensor from inputs to read shape/device/dtype off of."""
        if args:
            return args[0]
        for v in kwargs.values():
            if isinstance(v, Tensor):
                return v
        return None

    def forward(self, bus: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Read inputs, lazy-init state, return the output write-set."""
        self.aux = {}
        args, kwargs = read_spec(bus, self.inputs, check_bus_shape)
        ref = self._ref_input(args, kwargs)
        if ref is not None:
            self._ensure_state(ref)
        outputs = self._forward_impl(*args, **kwargs)
        return write_spec(self.outputs, outputs, check_bus_shape)

    def predict(self, bus: Dict[str, Tensor]) -> Dict[str, Tensor]:
        self.aux = {}
        args, kwargs = read_spec(bus, self.predict_inputs, check_bus_shape)
        ref = self._ref_input(args, kwargs)
        if ref is not None:
            self._ensure_state(ref)
        outputs = self._predict_impl(*args, **kwargs)
        return write_spec(self.predict_outputs, outputs, check_bus_shape)

    def _apply(self, fn, recurse: bool = True):
        """Override so .to()/.cuda()/.float() also move _state."""
        super()._apply(fn, recurse)
        if self._state is not None:
            self._state = tree_map(
                lambda t: fn(t) if isinstance(t, Tensor) else t,
                self._state,
            )
        return self


@dataclass
class SharedBlockConfig(BlockConfig):
    """Config for SharedBlock — shares another block's weights with independent wiring."""

    shared_with: str = field(default="", kw_only=True)


class SharedBlock(Block):
    """Shares another block's parameters with independent bus wiring.

    Created by the factory when shared_with is set. Delegates computation
    to the source block's _forward_impl/_predict_impl. Gradients from
    both paths accumulate on the shared weights.
    """

    config_cls = BlockConfig

    def __init__(self, source: Block, cfg: BlockConfig) -> None:
        super().__init__(cfg)
        self._source = source

    def _init_weights(self) -> None:
        # freeze/checkpoint would leak through parameters() override to the
        # source block — always a mistake. Set those on the source instead.
        if self.cfg.freeze or self.cfg.checkpoint is not None:
            raise ValueError(
                "SharedBlock cfg cannot specify freeze or checkpoint — "
                "set those on the source block instead"
            )

    def _forward_impl(
        self, *args: Tensor, **kwargs: Optional[Tensor]
    ) -> BlockOutput:
        return self._source._forward_impl(*args, **kwargs)

    def _predict_impl(
        self, *args: Tensor, **kwargs: Optional[Tensor]
    ) -> BlockOutput:
        return self._source._predict_impl(*args, **kwargs)

    def parameters(self, recurse=True):
        return self._source.parameters(recurse)

    def named_parameters(self, prefix="", recurse=True):
        return self._source.named_parameters(prefix, recurse)
