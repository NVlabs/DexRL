"""Tests for WrapModuleBlock — generic nn.Module wrapper."""

import pytest
import torch

import neural_blocks  # noqa: F401
from neural_blocks import BlockGraph, BlockGraphConfig
from neural_blocks.factory import build_block_from_dict


class TestWrapModuleBlockSingleOutput:
    def test_layer_norm(self):
        cfg = {
            "type": "torch.nn.LayerNorm",
            "normalized_shape": 16,
            "inputs": ["stream"],
            "outputs": ["stream"],
        }
        block = build_block_from_dict(cfg)
        bus = {"stream": torch.randn(2, 3, 16)}
        bus = block.forward(bus)
        assert bus["stream"].shape == (2, 3, 16)

    def test_linear(self):
        cfg = {
            "type": "torch.nn.Linear",
            "in_features": 8,
            "out_features": 16,
            "inputs": ["inp"],
            "outputs": ["out"],
        }
        block = build_block_from_dict(cfg)
        bus = {"inp": torch.randn(2, 3, 8)}
        bus = block.forward(bus)
        assert bus["out"].shape == (2, 3, 16)


class TestWrapModuleBlockTupleOutput:
    def test_lstm(self):
        """nn.LSTM returns (output, (h_n, c_n)) — list writes maps positionally."""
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
        assert bus["h"].shape == (1, 2, 16)  # (num_layers, batch, hidden)
        assert bus["c"].shape == (1, 2, 16)


class TestWrapModuleBlockInGraph:
    def test_in_pipeline(self):
        """Use dotted-path modules in a full graph."""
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


class _ConstructionRecorder:
    """A plain class: constructing it is the side effect the loader must not reach."""

    constructed = False

    def __init__(self, **kwargs):
        type(self).constructed = True


class TestWrapModuleBlockLoader:
    def test_class_that_is_not_a_module_is_refused_before_construction(self):
        cfg = {
            "type": f"{__name__}._ConstructionRecorder",
            "inputs": ["x"],
            "outputs": ["y"],
        }
        with pytest.raises(TypeError, match="must name an nn.Module subclass"):
            build_block_from_dict(cfg)
        assert not _ConstructionRecorder.constructed

    def test_missing_name_is_reported_with_its_module(self):
        cfg = {"type": "torch.nn.NoSuchLayer", "inputs": ["x"], "outputs": ["y"]}
        with pytest.raises(ValueError, match="module 'torch.nn' has no 'NoSuchLayer'"):
            build_block_from_dict(cfg)

    def test_function_is_refused(self):
        cfg = {"type": "collections.namedtuple", "inputs": ["x"], "outputs": ["y"]}
        with pytest.raises(TypeError, match="must name an nn.Module subclass"):
            build_block_from_dict(cfg)
