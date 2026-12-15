"""Tests for BlockGraph."""

import torch

from neural_blocks.core.graph import BlockGraph

from ..helpers import SimpleBlock, SimpleBlockConfig


def _make_block(name_in="obs", name_out="emb", dim=8):
    cfg = SimpleBlockConfig(
        inputs={"x": name_in},
        outputs={"embedding": name_out},
        dim=dim,
    )
    return SimpleBlock(cfg)


def _make_graph():
    """3-block graph: block1 -> block2 + block3."""
    b1 = _make_block("obs", "emb", 8)
    b2 = _make_block("emb", "emb2", 8)
    b3 = _make_block("obs", "emb3", 8)
    return BlockGraph({"encoder": b1, "proj": b2, "branch": b3})


class TestBlockGraphForward:
    def test_forward_populates_bus(self):
        """forward(bus): all blocks run, bus has expected keys."""
        graph = _make_graph()
        bus = {"obs": torch.randn(4, 3, 8)}
        bus = graph.forward(bus)
        assert "emb" in bus
        assert "emb2" in bus
        assert "emb3" in bus
        assert bus["emb"].shape == (4, 3, 8)
        assert bus["emb2"].shape == (4, 3, 8)
        assert bus["emb3"].shape == (4, 3, 8)

    def test_predict_populates_bus(self):
        """predict(bus): same as forward."""
        graph = _make_graph()
        bus = {"obs": torch.randn(4, 1, 8)}
        bus = graph.predict(bus)
        assert "emb" in bus
        assert "emb2" in bus
        assert "emb3" in bus
