"""Tests for Block.aux + BlockGraph.get_aux."""

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
from torch import Tensor

from neural_blocks import Block, BlockConfig, BlockGraph

from ..helpers import SimpleBlock, SimpleBlockConfig


@dataclass
class LossEmittingConfig(BlockConfig):
    dim: int = 8
    loss_value: float = 0.5


class LossEmittingBlock(Block[LossEmittingConfig]):
    """Toy block that writes a constant scalar to self.aux['loss']."""

    config_cls = LossEmittingConfig

    def __init__(self, cfg: LossEmittingConfig) -> None:
        super().__init__(cfg)
        self.net = nn.Linear(cfg.dim, cfg.dim)
        self._loss_value = cfg.loss_value

    def _forward_impl(self, x: Tensor) -> Dict[str, Tensor]:
        out = self.net(x)
        self.aux["loss"] = torch.tensor(self._loss_value, device=x.device)
        return {"embedding": out}


class TestBlockAux:
    def test_aux_initialized_empty(self):
        block = SimpleBlock(SimpleBlockConfig(
            inputs={"x": "obs"}, outputs={"embedding": "emb"}, dim=8,
        ))
        assert block.aux == {}

    def test_aux_populated_during_forward(self):
        block = LossEmittingBlock(LossEmittingConfig(
            inputs={"x": "obs"}, outputs={"embedding": "out"}, dim=8, loss_value=0.7,
        ))
        block.forward({"obs": torch.randn(2, 3, 8)})
        assert "loss" in block.aux
        assert torch.allclose(block.aux["loss"], torch.tensor(0.7))

    def test_aux_cleared_between_forwards(self):
        """A block whose aux fires only conditionally must not see stale values."""

        @dataclass
        class CondCfg(BlockConfig):
            dim: int = 8

        class Cond(Block[CondCfg]):
            config_cls = CondCfg

            def __init__(self, cfg):
                super().__init__(cfg)
                self.net = nn.Linear(cfg.dim, cfg.dim)
                self._emit = True

            def _forward_impl(self, x):
                if self._emit:
                    self.aux["loss"] = torch.tensor(1.0)
                return {"embedding": self.net(x)}

        block = Cond(CondCfg(inputs={"x": "obs"}, outputs={"embedding": "out"}, dim=8))
        block.forward({"obs": torch.randn(2, 3, 8)})
        assert "loss" in block.aux
        block._emit = False
        block.forward({"obs": torch.randn(2, 3, 8)})
        assert block.aux == {}, "aux must be cleared at start of each forward"

    def test_aux_not_on_bus(self):
        """Loss emitted via self.aux must not appear on the returned bus."""
        block = LossEmittingBlock(LossEmittingConfig(
            inputs={"x": "obs"}, outputs={"embedding": "out"}, dim=8,
        ))
        bus = block.forward({"obs": torch.randn(2, 3, 8)})
        assert "loss" not in bus
        assert "out" in bus  # only declared bus output is present


class TestGraphGetAux:
    def _graph(self):
        graph = BlockGraph()
        graph.add("passthrough", SimpleBlock(SimpleBlockConfig(
            inputs={"x": "obs"}, outputs={"embedding": "stream"}, dim=8,
        )))
        graph.add("loss_0", LossEmittingBlock(LossEmittingConfig(
            inputs={"x": "stream"}, outputs={"embedding": "stream"}, dim=8,
            loss_value=0.3,
        )))
        graph.add("loss_1", LossEmittingBlock(LossEmittingConfig(
            inputs={"x": "stream"}, outputs={"embedding": "out"}, dim=8,
            loss_value=0.4,
        )))
        return graph

    def test_get_aux_returns_per_block(self):
        graph = self._graph()
        graph.forward({"obs": torch.randn(2, 1, 8)})
        aux = graph.get_aux()
        # Every Block contributes a key (even SimpleBlock with empty aux)
        assert len(aux) == 3
        # Two emitting blocks have 'loss' in their aux
        loss_blocks = {k: v for k, v in aux.items() if "loss" in v}
        assert len(loss_blocks) == 2

    def test_get_aux_uses_block_name_if_set(self):
        graph = BlockGraph()
        graph.add("my_block", LossEmittingBlock(LossEmittingConfig(
            inputs={"x": "obs"}, outputs={"embedding": "out"}, dim=8,
        )))
        graph.forward({"obs": torch.randn(2, 1, 8)})
        aux = graph.get_aux()
        assert "my_block" in aux
        assert "loss" in aux["my_block"]

    def test_get_aux_finds_nested_blocks(self):
        """A loss-emitting block inside a wrapper module is still reached."""

        class Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = LossEmittingBlock(LossEmittingConfig(
                    inputs={"x": "stream"}, outputs={"embedding": "stream"},
                    dim=8, loss_value=0.9,
                ))

            def forward(self, bus):
                return self.inner.forward(bus)

        graph = BlockGraph()
        graph.add("passthrough", SimpleBlock(SimpleBlockConfig(
            inputs={"x": "obs"}, outputs={"embedding": "stream"}, dim=8,
        )))
        graph.add("wrapper", Wrapper())
        graph.forward({"obs": torch.randn(2, 1, 8)})

        aux = graph.get_aux()
        # The nested LossEmittingBlock is at path 'wrapper.inner'
        nested = aux.get("wrapper.inner")
        assert nested is not None
        assert torch.allclose(nested["loss"], torch.tensor(0.9))
