"""Integration tests — build graphs and run forward/predict."""

import torch

from neural_blocks import BlockGraph

from .helpers import SimpleBlock, SimpleBlockConfig


def _simple(dim, inp, out):
    return SimpleBlock(SimpleBlockConfig(
        inputs={"x": inp}, outputs={"embedding": out}, dim=dim,
    ))


class TestBlockGraphIntegration:
    def test_pipeline(self):
        """Two blocks chained: obs -> emb -> out."""
        graph = BlockGraph()
        graph.add("encoder", _simple(8, "obs", "emb"))
        graph.add("decoder", _simple(8, "emb", "out"))

        out = graph.forward({"obs": torch.randn(4, 1, 8)})
        assert out["emb"].shape == (4, 1, 8)
        assert out["out"].shape == (4, 1, 8)

    def test_predict(self):
        graph = BlockGraph()
        graph.add("encoder", _simple(8, "obs", "emb"))
        graph.add("decoder", _simple(8, "emb", "out"))

        out = graph.predict({"obs": torch.randn(4, 1, 8)})
        assert out["out"].shape == (4, 1, 8)

    def test_gradient_flow(self):
        graph = BlockGraph()
        graph.add("encoder", _simple(8, "obs", "emb"))
        graph.add("decoder", _simple(8, "emb", "out"))

        out = graph.forward({"obs": torch.randn(2, 1, 8)})
        out["out"].sum().backward()

        for param in graph.parameters():
            assert param.grad is not None
