"""Tests for checkpoint loading, freeze, and weight sharing."""

import os
import tempfile

import pytest
import torch

import neural_blocks  # noqa: F401
from neural_blocks import BlockGraph, BlockGraphConfig
from neural_blocks.core.block import SharedBlock
from neural_blocks.factory import build_block_from_dict

from .helpers import SimpleBlock, SimpleBlockConfig


class TestFreeze:
    def test_freeze_disables_gradients(self):
        cfg = {
            "type": "SimpleBlock",
            "dim": 8,
            "inputs": {"x": "obs"},
            "outputs": {"embedding": "emb"},
            "freeze": True,
        }
        block = build_block_from_dict(cfg)
        for param in block.parameters():
            assert not param.requires_grad

    def test_no_freeze_by_default(self):
        cfg = {
            "type": "SimpleBlock",
            "dim": 8,
            "inputs": {"x": "obs"},
            "outputs": {"embedding": "emb"},
        }
        block = build_block_from_dict(cfg)
        for param in block.parameters():
            assert param.requires_grad


class TestCheckpoint:
    def test_load_checkpoint(self):
        # Create a block and save its weights
        cfg = SimpleBlockConfig(
            inputs={"x": "obs"},
            outputs={"embedding": "emb"},
            dim=8,
        )
        original = SimpleBlock(cfg)

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            torch.save(original.state_dict(), f.name)
            path = f.name

        try:
            # Build a new block that loads from checkpoint
            load_cfg = {
                "type": "SimpleBlock",
                "dim": 8,
                "inputs": {"x": "obs"},
                "outputs": {"embedding": "emb"},
                "checkpoint": path,
            }
            loaded = build_block_from_dict(load_cfg)

            # Weights should match
            for p1, p2 in zip(original.parameters(), loaded.parameters()):
                torch.testing.assert_close(p1, p2)
        finally:
            os.unlink(path)

    def test_load_with_prefix(self):
        # Save a state dict with a prefix
        cfg = SimpleBlockConfig(
            inputs={"x": "obs"},
            outputs={"embedding": "emb"},
            dim=8,
        )
        original = SimpleBlock(cfg)
        prefixed = {"encoder." + k: v for k, v in original.state_dict().items()}

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            torch.save(prefixed, f.name)
            path = f.name

        try:
            load_cfg = {
                "type": "SimpleBlock",
                "dim": 8,
                "inputs": {"x": "obs"},
                "outputs": {"embedding": "emb"},
                "checkpoint": path,
                "checkpoint_prefix": "encoder.",
            }
            loaded = build_block_from_dict(load_cfg)

            for p1, p2 in zip(original.parameters(), loaded.parameters()):
                torch.testing.assert_close(p1, p2)
        finally:
            os.unlink(path)

    def test_bad_prefix_raises(self):
        cfg = SimpleBlockConfig(
            inputs={"x": "obs"},
            outputs={"embedding": "emb"},
            dim=8,
        )
        original = SimpleBlock(cfg)

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            torch.save(original.state_dict(), f.name)
            path = f.name

        try:
            load_cfg = {
                "type": "SimpleBlock",
                "dim": 8,
                "inputs": {"x": "obs"},
                "outputs": {"embedding": "emb"},
                "checkpoint": path,
                "checkpoint_prefix": "nonexistent.",
            }
            with pytest.raises(ValueError, match="No keys"):
                build_block_from_dict(load_cfg)
        finally:
            os.unlink(path)

    def test_freeze_with_checkpoint(self):
        cfg = SimpleBlockConfig(
            inputs={"x": "obs"},
            outputs={"embedding": "emb"},
            dim=8,
        )
        original = SimpleBlock(cfg)

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            torch.save(original.state_dict(), f.name)
            path = f.name

        try:
            load_cfg = {
                "type": "SimpleBlock",
                "dim": 8,
                "inputs": {"x": "obs"},
                "outputs": {"embedding": "emb"},
                "checkpoint": path,
                "freeze": True,
            }
            loaded = build_block_from_dict(load_cfg)

            # Weights loaded and frozen
            for p1, p2 in zip(original.parameters(), loaded.parameters()):
                torch.testing.assert_close(p1, p2)
                assert not p2.requires_grad
        finally:
            os.unlink(path)


class TestDirectConstruction:
    """Bypassing the factory must still apply freeze and checkpoint loading."""

    def test_freeze_via_direct_construction(self):
        cfg = SimpleBlockConfig(
            inputs={"x": "obs"}, outputs={"embedding": "emb"}, dim=8,
            freeze=True,
        )
        block = SimpleBlock(cfg)
        for param in block.parameters():
            assert not param.requires_grad

    def test_checkpoint_via_direct_construction(self):
        original = SimpleBlock(SimpleBlockConfig(
            inputs={"x": "obs"}, outputs={"embedding": "emb"}, dim=8,
        ))
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            torch.save(original.state_dict(), f.name)
            path = f.name
        try:
            loaded = SimpleBlock(SimpleBlockConfig(
                inputs={"x": "obs"}, outputs={"embedding": "emb"}, dim=8,
                checkpoint=path,
            ))
            for p1, p2 in zip(original.parameters(), loaded.parameters()):
                torch.testing.assert_close(p1, p2)
        finally:
            os.unlink(path)


class TestWeightSharing:
    def test_shared_block(self):
        cfg = {
            "graph": {
                "shared_enc": {
                    "type": "SimpleBlock",
                    "dim": 8,
                    "inputs": {"x": "left"},
                    "outputs": {"embedding": "left_emb"},
                },
                "shared_enc_right": {
                    "shared_with": "shared_enc",
                    "inputs": {"x": "right"},
                    "outputs": {"embedding": "right_emb"},
                },
            }
        }
        graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"]))

        assert isinstance(graph.blocks["shared_enc_right"], SharedBlock)

        # Same weights
        source_params = list(graph.blocks["shared_enc"].parameters())
        shared_params = list(graph.blocks["shared_enc_right"].parameters())
        for p1, p2 in zip(source_params, shared_params):
            assert p1 is p2  # same object, not just same value

        # Forward produces different outputs for different inputs
        bus = {
            "left": torch.randn(2, 1, 8),
            "right": torch.randn(2, 1, 8),
        }
        out = graph.forward(bus)
        assert "left_emb" in out
        assert "right_emb" in out

    def test_shared_block_rejects_freeze(self):
        source = SimpleBlock(SimpleBlockConfig(
            inputs={"x": "obs"}, outputs={"embedding": "emb"}, dim=8,
        ))
        with pytest.raises(ValueError, match="cannot specify freeze"):
            SharedBlock(source, SimpleBlockConfig(
                inputs={"x": "obs2"}, outputs={"embedding": "emb2"}, dim=8,
                freeze=True,
            ))

    def test_shared_block_rejects_checkpoint(self):
        source = SimpleBlock(SimpleBlockConfig(
            inputs={"x": "obs"}, outputs={"embedding": "emb"}, dim=8,
        ))
        with pytest.raises(ValueError, match="cannot specify.*checkpoint"):
            SharedBlock(source, SimpleBlockConfig(
                inputs={"x": "obs2"}, outputs={"embedding": "emb2"}, dim=8,
                checkpoint="/nonexistent.pt",
            ))

    def test_shared_with_rejects_stray_fields(self):
        cfg = {
            "graph": {
                "src": {
                    "type": "SimpleBlock", "dim": 8,
                    "inputs": {"x": "a"}, "outputs": {"embedding": "b"},
                },
                "shared_src": {
                    "shared_with": "src",
                    "dim": 8,  # stray
                    "inputs": {"x": "c"}, "outputs": {"embedding": "d"},
                },
            }
        }
        with pytest.raises((ValueError, TypeError)):
            BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"]))

    def test_shared_with_unknown_raises(self):
        cfg = {
            "graph": {
                "shared_block": {
                    "shared_with": "nonexistent",
                    "inputs": {"x": "obs"},
                    "outputs": {"embedding": "emb"},
                },
            }
        }
        with pytest.raises(ValueError, match="shared_with 'nonexistent' not found"):
            BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"]))

    def test_shared_gradients_accumulate(self):
        cfg = {
            "graph": {
                "enc": {
                    "type": "SimpleBlock",
                    "dim": 8,
                    "inputs": {"x": "left"},
                    "outputs": {"embedding": "left_emb"},
                },
                "enc_right": {
                    "shared_with": "enc",
                    "inputs": {"x": "right"},
                    "outputs": {"embedding": "right_emb"},
                },
            }
        }
        graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"]))
        bus = {
            "left": torch.randn(2, 1, 8),
            "right": torch.randn(2, 1, 8),
        }
        out = graph.forward(bus)
        loss = out["left_emb"].sum() + out["right_emb"].sum()
        loss.backward()

        # Gradients should exist on the shared weights
        for param in graph.blocks["enc"].parameters():
            assert param.grad is not None
