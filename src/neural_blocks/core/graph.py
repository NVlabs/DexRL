"""BlockGraph — the execution engine that runs blocks in order."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Set

import torch.nn as nn
from torch import Tensor

from neural_blocks.core.block import Block, BlockConfig, StatefulBlock
from neural_blocks.core.spec import bus_keys

Aux = Dict[str, Dict[str, Tensor]]

State = Dict[str, Any]


@dataclass
class BlockGraphConfig:
    """Typed config for a BlockGraph — a named, ordered dict of BlockConfigs."""

    blocks: Dict[str, BlockConfig]
    verbose: bool = True

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], verbose: bool = True) -> "BlockGraphConfig":
        """Parse a raw {name: block_cfg_dict} mapping into a BlockGraphConfig."""
        from neural_blocks.factory import parse_block_config  # lazy — avoids circular import
        blocks = {name: parse_block_config(dict(entry)) for name, entry in raw.items()}
        return cls(blocks=blocks, verbose=verbose)


class BlockGraph(nn.Module):
    """Executes blocks in order on a named tensor bus.

    Blocks are stored in an ordered dict (``nn.ModuleDict``). The dict key is
    the block's stable identity — used for state snapshots, aux keying, and
    weight-sharing references. Execution order follows insertion order.

    Stateful blocks (subclasses of StatefulBlock) own their state internally.
    ``forward(bus) -> bus`` ignores state; lifecycle methods on the graph
    (init_state/get_state/set_state/reset_state/detach_state) walk only the
    StatefulBlock instances and produce/consume a dict keyed by the block's
    graph name (top-level key, or ``{key}.{path}`` for nested blocks inside
    wrappers).
    """

    def __init__(self, blocks: Optional[Dict[str, Block]] = None) -> None:
        super().__init__()
        self.blocks = nn.ModuleDict(blocks or {})

    @classmethod
    def from_config(cls, cfg: BlockGraphConfig) -> "BlockGraph":
        """Build a BlockGraph from a typed BlockGraphConfig."""
        from neural_blocks.factory import build_block_from_config  # lazy — avoids circular import
        named_blocks: Dict[str, Block] = {}
        blocks: Dict[str, Block] = {}
        for name, block_cfg in cfg.blocks.items():
            block = build_block_from_config(block_cfg, named_blocks)
            named_blocks[name] = block
            blocks[name] = block
        graph = cls(blocks)
        if cfg.verbose:
            print(graph.summary())
        return graph

    def add(self, name: str, block: Block) -> "BlockGraph":
        """Add a named block to the graph. Returns self for chaining."""
        self.blocks[name] = block
        return self

    def forward(self, bus: Dict[str, Tensor]) -> Dict[str, Tensor]:
        bus = dict(bus)
        for block in self.blocks.values():
            bus.update(block.forward(bus))
        return bus

    def predict(self, bus: Dict[str, Tensor]) -> Dict[str, Tensor]:
        bus = dict(bus)
        for block in self.blocks.values():
            bus.update(block.predict(bus))
        return bus

    # ------- state lifecycle (delegates to every StatefulBlock) -------

    def _iter_stateful(self):
        """Yield (key, module) for every StatefulBlock in the module tree.

        Top-level blocks use their graph name as key. Blocks nested inside
        wrappers use ``{graph_name}.{nested_path}`` so they remain uniquely
        addressable.
        """
        for top_name, top_block in self.blocks.items():
            for path, m in top_block.named_modules():
                if isinstance(m, StatefulBlock):
                    key = top_name if path == "" else f"{top_name}.{path}"
                    yield key, m

    def init_state(self, batch_size: int, device, dtype) -> None:
        """Eagerly initialize state on every StatefulBlock."""
        for _, m in self._iter_stateful():
            m.set_state(m.init_state(batch_size, device, dtype))

    def get_state(self) -> State:
        """Snapshot per-block state, keyed by graph name."""
        return {key: m.get_state() for key, m in self._iter_stateful()}

    def set_state(self, state: State) -> None:
        """Restore per-block state from a snapshot. Missing keys are skipped."""
        for key, m in self._iter_stateful():
            if key in state:
                m.set_state(state[key])

    def reset_state(self, dones: Tensor) -> None:
        """Zero state for done envs across every StatefulBlock."""
        for _, m in self._iter_stateful():
            m.reset_state(dones)

    def detach_state(self) -> None:
        """Detach state from autograd across every StatefulBlock."""
        for _, m in self._iter_stateful():
            m.detach_state()

    # ------- aux: per-call diagnostics from every Block -------

    def get_aux(self) -> Aux:
        """Snapshot the ``aux`` dict from every Block (recursive walk).

        Keyed by graph name for top-level blocks, ``{name}.{path}`` for
        nested blocks inside wrappers.
        """
        out: Aux = {}
        for top_name, top_block in self.blocks.items():
            for path, m in top_block.named_modules():
                if isinstance(m, Block):
                    key = top_name if path == "" else f"{top_name}.{path}"
                    out[key] = dict(m.aux)
        return out

    def clear_state(self) -> None:
        """Null out state on every StatefulBlock; next forward lazily reinits."""
        for _, m in self._iter_stateful():
            m.set_state(None)

    def set_parallel(self, parallel: bool) -> None:
        """Set compute mode on every StatefulBlock (see
        ``StatefulBlock.set_parallel``)."""
        for _, m in self._iter_stateful():
            m.set_parallel(parallel)

    @property
    def is_recurrent(self) -> bool:
        """True iff the graph contains any StatefulBlock."""
        return any(b.is_recurrent for b in self.blocks.values())

    def find_block(self, name: str) -> "Optional[Block]":
        """Return the top-level block with the given graph name, or None."""
        return self.blocks.get(name)

    def validate(self, initial_keys: Set[str]) -> None:
        """Validate that every block's input bus keys are available."""
        available = set(initial_keys)
        for block_name, block in self.blocks.items():
            cls_name = type(block).__name__
            for bus_key in bus_keys(block.inputs):
                if bus_key not in available:
                    raise ValueError(
                        f"Graph validation: {block_name} ({cls_name}) requires "
                        f"bus key '{bus_key}' but no prior block writes it. "
                        f"Available: {sorted(available)}"
                    )
            for bus_key in bus_keys(block.predict_inputs):
                if bus_key not in available:
                    raise ValueError(
                        f"Graph validation: {block_name} ({cls_name}) predict "
                        f"requires bus key '{bus_key}' but no prior block "
                        f"writes it. Available: {sorted(available)}"
                    )
            available |= bus_keys(block.outputs)
            available |= bus_keys(block.predict_outputs)

    def summary(self) -> str:
        """Return a human-readable summary of the graph."""
        lines = [f"blocks ({len(self.blocks)}):"]
        for name, block in self.blocks.items():
            inputs = block.inputs
            outputs = block.outputs
            line = f"  {name}  ({type(block).__name__})"
            if isinstance(inputs, dict):
                line += f"  inputs: {dict(inputs)}"
            else:
                line += f"  inputs: {list(inputs)}"
            if isinstance(outputs, dict):
                line += f"  outputs: {dict(outputs)}"
            else:
                line += f"  outputs: {list(outputs)}"
            if hasattr(block, "inner") and block.inner is not None:
                line += f"  inner: {type(block.inner).__name__}"
            lines.append(line)
        return "\n".join(lines)
