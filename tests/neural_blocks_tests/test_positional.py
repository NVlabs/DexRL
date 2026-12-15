"""Tests for positional (list) reads/writes and flexible return types."""

import torch

import neural_blocks  # noqa: F401
from neural_blocks import BlockGraph, BlockGraphConfig
from neural_blocks.factory import build_block_from_dict


class TestListReadsWrites:
    def test_list_reads_list_writes(self):
        """Positional in, positional out with a plain nn.Module."""
        cfg = {
            "type": "torch.nn.Linear",
            "in_features": 8,
            "out_features": 16,
            "inputs": ["obs"],
            "outputs": ["emb"],
        }
        block = build_block_from_dict(cfg)
        bus = {"obs": torch.randn(2, 3, 8)}
        bus = block.forward(bus)
        assert bus["emb"].shape == (2, 3, 16)

    def test_dict_reads_dict_writes(self):
        """Named input, named output — standard for registered blocks."""
        cfg = {
            "type": "SimpleBlock",
            "dim": 8,
            "inputs": {"x": "obs"},
            "outputs": {"embedding": "emb"},
        }
        block = build_block_from_dict(cfg)
        bus = {"obs": torch.randn(2, 3, 8)}
        bus = block.forward(bus)
        assert bus["emb"].shape == (2, 3, 8)

    def test_list_reads_list_writes_linear(self):
        """Positional input, positional output — nn.Module returns tensor."""
        cfg = {
            "type": "torch.nn.Linear",
            "in_features": 8,
            "out_features": 16,
            "inputs": ["obs"],
            "outputs": ["emb"],
        }
        block = build_block_from_dict(cfg)
        bus = {"obs": torch.randn(2, 3, 8)}
        bus = block.forward(bus)
        assert bus["emb"].shape == (2, 3, 16)


class TestTupleReturn:
    def test_lstm_positional(self):
        """nn.LSTM returns (output, (h, c)) — list writes map positionally."""
        cfg = {
            "type": "torch.nn.LSTM",
            "input_size": 8,
            "hidden_size": 16,
            "batch_first": True,
            "inputs": ["obs"],
            "outputs": ["emb", "h", "c"],
        }
        block = build_block_from_dict(cfg)
        bus = {"obs": torch.randn(2, 5, 8)}
        bus = block.forward(bus)
        assert bus["emb"].shape == (2, 5, 16)
        assert bus["h"].shape == (1, 2, 16)
        assert bus["c"].shape == (1, 2, 16)


class TestInGraph:
    def test_mixed_block_types(self):
        """Mix registered blocks and dotted-path modules with list reads/writes."""
        cfg = {
            "graph": {
                "input_proj": {
                    "type": "torch.nn.Linear",
                    "in_features": 8,
                    "out_features": 16,
                    "inputs": ["obs"],
                    "outputs": ["emb"],
                },
                "norm": {
                    "type": "torch.nn.LayerNorm",
                    "normalized_shape": 16,
                    "inputs": ["emb"],
                    "outputs": ["emb"],
                },
                "encoder": {
                    "type": "SimpleBlock",
                    "dim": 16,
                    "inputs": {"x": "emb"},
                    "outputs": {"embedding": "out"},
                },
            }
        }
        graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"]))
        bus = {"obs": torch.randn(2, 1, 8)}
        out = graph.forward(bus)
        assert out["out"].shape == (2, 1, 16)
