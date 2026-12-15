"""Tests for Factory + Registry."""

import pytest
import torch

import neural_blocks  # noqa: F401
from neural_blocks import BlockGraph, BlockGraphConfig
from neural_blocks.factory import build_block_from_dict


class TestBuildBlock:
    def test_builds_simple_block(self):
        """build_block_from_dict with type 'SimpleBlock'."""
        cfg = {
            "type": "SimpleBlock",
            "dim": 8,
            "inputs": {"x": "obs"},
            "outputs": {"embedding": "emb"},
        }
        block = build_block_from_dict(cfg)
        bus = {"obs": torch.randn(2, 1, 8)}
        bus = block.forward(bus)
        assert bus["emb"].shape == (2, 1, 8)

    def test_unknown_type_raises(self):
        """Unknown type raises ValueError."""
        cfg = {
            "type": "nonexistent_block",
            "inputs": {"x": "obs"},
            "outputs": {"embedding": "emb"},
        }
        with pytest.raises(ValueError):
            build_block_from_dict(cfg)

    def test_missing_type_raises(self):
        """Missing type raises an error."""
        cfg = {"inputs": {"x": "obs"}, "outputs": {"embedding": "emb"}}
        with pytest.raises((ValueError, TypeError, AttributeError)):
            build_block_from_dict(cfg)


class TestBuildBlockGraph:
    def test_builds_from_dict_config(self):
        cfg = {
            "encoder": {
                "type": "SimpleBlock",
                "dim": 8,
                "inputs": {"x": "obs"},
                "outputs": {"embedding": "emb"},
            },
            "decoder": {
                "type": "SimpleBlock",
                "dim": 8,
                "inputs": {"x": "emb"},
                "outputs": {"embedding": "out"},
            },
        }
        graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg))
        assert len(graph.blocks) == 2
        bus = {"obs": torch.randn(2, 1, 8)}
        bus = graph.forward(bus)
        assert "out" in bus
