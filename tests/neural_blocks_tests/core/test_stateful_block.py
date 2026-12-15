"""Tests for StatefulBlock + graph state lifecycle."""

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
from torch import Tensor

from neural_blocks import BlockConfig, BlockGraph
from neural_blocks.core.block import StatefulBlock

from ..helpers import SimpleBlock, SimpleBlockConfig


@dataclass
class CounterConfig(BlockConfig):
    dim: int = 8


class CounterBlock(StatefulBlock[CounterConfig]):
    """Toy stateful block: adds a per-block running step counter to its output.

    State is a single (B,) integer tensor incremented by 1 each forward.
    Output is `linear(x) + state[:, None, None]` — exposes whether state is being threaded.
    """

    config_cls = CounterConfig
    _state_batch_dim: int = 0  # state is (B,) — batch at dim 0

    def __init__(self, cfg: CounterConfig) -> None:
        super().__init__(cfg)
        self.net = nn.Linear(cfg.dim, cfg.dim)

    def init_state(self, batch_size: int, device, dtype) -> Tensor:
        return torch.zeros(batch_size, device=device, dtype=torch.long)

    def _forward_impl(self, x: Tensor) -> Dict[str, Tensor]:
        out = self.net(x) + self._state.view(-1, 1, 1).to(x.dtype)
        self._state = self._state + 1
        return {"embedding": out}


class TestStatefulBlockDirect:
    """StatefulBlock used directly (not via graph)."""

    def _block(self, **kw):
        return CounterBlock(CounterConfig(
            inputs={"x": "obs"}, outputs={"embedding": "emb"}, dim=8, **kw,
        ))

    def test_lazy_init_on_first_forward(self):
        block = self._block()
        assert block.get_state() is None
        block.forward({"obs": torch.randn(2, 3, 8)})
        assert block.get_state() is not None
        assert torch.all(block.get_state() == 1)

    def test_state_carries_across_calls(self):
        block = self._block()
        for _ in range(3):
            block.forward({"obs": torch.zeros(2, 3, 8)})
        assert torch.all(block.get_state() == 3)

    def test_set_state_overrides(self):
        block = self._block()
        block.forward({"obs": torch.zeros(2, 3, 8)})  # init + advance to 1
        block.set_state(torch.full((2,), 100, dtype=torch.long))
        block.forward({"obs": torch.zeros(2, 3, 8)})
        assert torch.all(block.get_state() == 101)

    def test_reset_state_zeros_done_envs(self):
        block = self._block()
        block.set_state(torch.tensor([5, 7, 9, 11], dtype=torch.long))
        block.reset_state(torch.tensor([True, False, True, False]))
        assert torch.equal(block.get_state(), torch.tensor([0, 7, 0, 11]))

    def test_reset_state_noop_before_init(self):
        block = self._block()
        block.reset_state(torch.tensor([True, False]))
        assert block.get_state() is None

    def test_detach_state_clears_grad_history(self):
        block = self._block()
        block.set_state(torch.zeros(2, requires_grad=False, dtype=torch.float32) * 1.0)
        # build some grad history on a fresh state with grad
        x = torch.zeros(2, requires_grad=True)
        block.set_state(x * 2)
        assert block.get_state().grad_fn is not None
        block.detach_state()
        assert block.get_state().grad_fn is None


class TestStatefulBlockInGraph:
    """StatefulBlock embedded in a BlockGraph."""

    def _graph(self, counter_name="counter"):
        graph = BlockGraph()
        graph.add("passthrough", SimpleBlock(SimpleBlockConfig(
            inputs={"x": "obs"}, outputs={"embedding": "stream"}, dim=8,
        )))
        graph.add(counter_name, CounterBlock(CounterConfig(
            inputs={"x": "stream"}, outputs={"embedding": "stream"}, dim=8,
        )))
        graph.add("output", SimpleBlock(SimpleBlockConfig(
            inputs={"x": "stream"}, outputs={"embedding": "out"}, dim=8,
        )))
        return graph

    def test_forward_returns_just_bus(self):
        """Graph forward returns the bus dict only — no state tuple."""
        graph = self._graph()
        bus = graph.forward({"obs": torch.randn(2, 1, 8)})
        assert isinstance(bus, dict)
        assert "out" in bus

    def test_get_state_keys_only_stateful_blocks(self):
        graph = self._graph()
        graph.forward({"obs": torch.zeros(2, 1, 8)})
        state = graph.get_state()
        assert len(state) == 1  # only the CounterBlock
        assert "counter" in state  # keyed by graph name

    def test_get_state_uses_block_name_when_set(self):
        graph = self._graph(counter_name="my_counter")
        graph.forward({"obs": torch.zeros(2, 1, 8)})
        state = graph.get_state()
        assert "my_counter" in state

    def test_eager_init_state(self):
        graph = self._graph()
        graph.init_state(batch_size=4, device="cpu", dtype=torch.float32)
        state = graph.get_state()
        assert state["counter"].shape == (4,)
        assert torch.all(state["counter"] == 0)

    def test_set_state_restores_snapshot(self):
        graph = self._graph()
        graph.forward({"obs": torch.zeros(2, 1, 8)})  # advances state to 1
        snap = graph.get_state()
        graph.forward({"obs": torch.zeros(2, 1, 8)})  # advances to 2
        graph.set_state(snap)                          # restore to 1
        assert torch.all(graph.get_state()["counter"] == 1)

    def test_reset_state_zeros_done_envs(self):
        graph = self._graph()
        graph.init_state(batch_size=4, device="cpu", dtype=torch.float32)
        graph.set_state({"counter": torch.tensor([5, 7, 9, 11], dtype=torch.long)})
        graph.reset_state(torch.tensor([True, False, True, False]))
        assert torch.equal(
            graph.get_state()["counter"],
            torch.tensor([0, 7, 0, 11]),
        )

    def test_stateless_graph_has_empty_state(self):
        graph = BlockGraph()
        graph.add("passthrough", SimpleBlock(SimpleBlockConfig(
            inputs={"x": "obs"}, outputs={"embedding": "out"}, dim=8,
        )))
        graph.forward({"obs": torch.randn(2, 1, 8)})
        assert graph.get_state() == {}

    def test_gradients_flow_through_stateful_block(self):
        graph = self._graph()
        bus = graph.forward({"obs": torch.randn(2, 1, 8)})
        bus["out"].sum().backward()
        for p in graph.parameters():
            assert p.grad is not None


class TestNestedStatefulBlock:
    """Stateful blocks nested inside other modules are still reachable."""

    def test_nested_via_wrapper_module(self):
        """A StatefulBlock inside a non-StatefulBlock parent is still found."""

        # Toy wrapper that holds a CounterBlock as a submodule
        class WrapperHoldingCounter(nn.Module):
            def __init__(self):
                super().__init__()
                self.counter = CounterBlock(CounterConfig(
                    inputs={"x": "stream"}, outputs={"embedding": "stream"}, dim=8,
                ))

        # Use a regular nn.Module as a graph entry to mimic nesting; the
        # graph walker should still find the nested counter.
        graph = BlockGraph()
        graph.add("passthrough", SimpleBlock(SimpleBlockConfig(
            inputs={"x": "obs"}, outputs={"embedding": "stream"}, dim=8,
        )))
        # Manually attach a non-block container holding a StatefulBlock
        # via nn.ModuleDict so named_modules walks into it.
        wrapper = WrapperHoldingCounter()
        graph.add("wrapper", wrapper)

        # Eagerly init — should reach the nested counter
        graph.init_state(batch_size=4, device="cpu", dtype=torch.float32)
        state = graph.get_state()
        assert "wrapper.counter" in state
        assert state["wrapper.counter"].shape == (4,)

    def test_clear_state_resets_internal_state(self):
        """clear_state nulls _state, triggering lazy reinit on next forward."""
        graph = BlockGraph()
        graph.add("counter", CounterBlock(CounterConfig(
            inputs={"x": "obs"}, outputs={"embedding": "out"}, dim=8,
        )))
        graph.forward({"obs": torch.zeros(2, 1, 8)})
        graph.forward({"obs": torch.zeros(2, 1, 8)})
        # state is now 2
        graph.clear_state()
        assert graph.get_state()["counter"] is None
        # Next forward lazy-reinits, advances to 1
        graph.forward({"obs": torch.zeros(2, 1, 8)})
        assert torch.all(graph.get_state()["counter"] == 1)


class TestApplyMovesState:
    """Block.to() / .cuda() / .float() should also move internal state."""

    def test_to_dtype_moves_state(self):
        block = CounterBlock(CounterConfig(
            inputs={"x": "obs"}, outputs={"embedding": "emb"}, dim=8,
        ))
        # Use a float state to make dtype change observable
        block.set_state(torch.zeros(2, dtype=torch.float32))
        assert block.get_state().dtype == torch.float32
        block.to(torch.float64)
        assert block.get_state().dtype == torch.float64
