"""Tests for graph validation at build time."""

import pytest

import neural_blocks  # noqa: F401
from neural_blocks import BlockGraph, BlockGraphConfig


class TestGraphValidation:
    def test_valid_graph_passes(self):
        cfg = {
            "graph": {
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
        }
        graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"]))
        graph.validate({"obs"})  # obs is in initial keys — should pass

    def test_missing_key_raises(self):
        cfg = {
            "graph": {
                "decoder": {
                    "type": "SimpleBlock",
                    "dim": 8,
                    "inputs": {"x": "emb"},
                    "outputs": {"embedding": "out"},
                },
            }
        }
        graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"]))
        with pytest.raises(ValueError, match="requires bus key 'emb'"):
            graph.validate({"obs"})  # emb not in initial keys or prior writes

    def test_typo_caught(self):
        cfg = {
            "graph": {
                "encoder": {
                    "type": "SimpleBlock",
                    "dim": 8,
                    "inputs": {"x": "obs"},
                    "outputs": {"embedding": "emd"},  # typo: emd instead of emb
                },
                "decoder": {
                    "type": "SimpleBlock",
                    "dim": 8,
                    "inputs": {"x": "emb"},
                    "outputs": {"embedding": "out"},
                },
            }
        }
        graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"]))
        with pytest.raises(ValueError, match="requires bus key 'emb'"):
            graph.validate({"obs"})

    def test_state_bus_keys_need_initial_keys(self):
        """State bus keys that a block reads must be in initial_keys
        or written by a prior block -- state_keys are no longer tracked
        by the graph itself."""
        cfg = {
            "graph": {
                "recurrent": {
                    "type": "SimpleBlock",
                    "dim": 8,
                    "inputs": {"x": "hidden_h"},
                    "outputs": {"embedding": "emb"},
                },
            }
        }
        graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"]))
        # hidden_h is not in initial_keys and not written by prior block
        with pytest.raises(ValueError, match="requires bus key 'hidden_h'"):
            graph.validate({"obs"})
        # Passes when hidden_h is explicitly provided as an initial key
        graph.validate({"obs", "hidden_h"})

    def test_chained_blocks(self):
        """Output of one block satisfies input of the next."""
        cfg = {
            "graph": {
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
        }
        graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"]))
        graph.validate({"obs"})

    def test_list_inputs_validated(self):
        cfg = {
            "graph": {
                "linear": {
                    "type": "torch.nn.Linear",
                    "in_features": 8,
                    "out_features": 16,
                    "inputs": ["missing_key"],
                    "outputs": ["emb"],
                },
            }
        }
        graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"]))
        with pytest.raises(ValueError, match="requires bus key 'missing_key'"):
            graph.validate({"obs"})
