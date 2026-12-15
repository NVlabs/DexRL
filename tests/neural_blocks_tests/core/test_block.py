"""Tests for Block ABC contract."""

import pytest
import torch

from neural_blocks import build_block_from_dict

from ..helpers import SimpleBlock, SimpleBlockConfig


def _make_block(dim=8, inputs=None, outputs=None):
    if inputs is None:
        inputs = {"x": "obs"}
    if outputs is None:
        outputs = {"embedding": "emb"}
    cfg = SimpleBlockConfig(inputs=inputs, outputs=outputs, dim=dim)
    return SimpleBlock(cfg)


class TestBlockForward:
    def test_output_shape(self):
        """SimpleBlock forward: (B,T,D) -> (B,T,D) output shape."""
        block = _make_block(dim=8)
        bus = {"obs": torch.randn(4, 3, 8)}
        bus = block.forward(bus)
        assert "emb" in bus
        assert bus["emb"].shape == (4, 3, 8)

    def test_predict_same_as_forward(self):
        """predict defaults to forward when no override."""
        block = _make_block(dim=8)
        x = torch.randn(2, 5, 8)
        bus_fwd = block.forward({"obs": x.clone()})
        bus_pred = block.predict({"obs": x.clone()})
        torch.testing.assert_close(bus_fwd["emb"], bus_pred["emb"])


class TestShapeValidation:
    def test_2d_input_ok(self):
        """(B, T) input passes shape check — e.g. token indices."""
        block = build_block_from_dict({
            "type": "torch.nn.Embedding",
            "num_embeddings": 16,
            "embedding_dim": 8,
            "inputs": ["tokens"],
            "outputs": ["emb"],
        })
        bus = {"tokens": torch.randint(0, 16, (4, 10))}
        bus = block.forward(bus)

    def test_1d_input_ok(self):
        """(B,) per-sample scalars are valid on the bus.

        check_bus_shape now requires only a batch dim. Sequence- vs
        flat-shape consistency is a per-block concern, not a framework
        global rule.
        """
        # An Embedding block that accepts (B,) token ids → (B, D) emb.
        block = build_block_from_dict({
            "type": "torch.nn.Embedding",
            "num_embeddings": 16,
            "embedding_dim": 8,
            "inputs": ["tokens"],
            "outputs": ["emb"],
        })
        bus = block.forward({"tokens": torch.randint(0, 16, (4,))})
        assert bus["emb"].shape == (4, 8)

    def test_0d_input_raises(self):
        """0-D scalars belong on Block.aux, not the bus."""
        block = _make_block(dim=8)
        with pytest.raises(ValueError, match="expected at least 1 dim"):
            block.forward({"obs": torch.tensor(1.0)})


class TestReadsWrites:
    def test_custom_bus_keys(self):
        """reads/writes mapping: correct bus keys read and written."""
        block = _make_block(
            inputs={"x": "my_input"},
            outputs={"embedding": "my_output"},
        )
        bus = {"my_input": torch.randn(2, 1, 8)}
        # Block.forward returns its own write-set (does not mutate bus).
        writes = block.forward(bus)
        assert set(writes.keys()) == {"my_output"}
        assert "my_input" in bus  # bus unchanged

    def test_missing_bus_key_raises(self):
        block = _make_block(inputs={"x": "missing_key"})
        bus = {"obs": torch.randn(2, 1, 8)}
        with pytest.raises((KeyError, AttributeError, TypeError)):
            block.forward(bus)


class TestConfigFromDict:
    def test_default_from_dict_matches_kwargs_construction(self):
        d = {"inputs": {"x": "obs"}, "outputs": {"embedding": "emb"}, "dim": 16}
        a = SimpleBlockConfig.from_dict(d)
        b = SimpleBlockConfig(**d)
        assert a == b

    def test_subclass_can_override_from_dict(self):
        """A config subclass can override from_dict to handle legacy aliases."""
        from dataclasses import dataclass

        from neural_blocks import BlockConfig

        @dataclass
        class AliasingConfig(BlockConfig):
            new_field: int = 0

            @classmethod
            def from_dict(cls, data):
                data = dict(data)
                # Accept "old_field" as an alias for "new_field"
                if "old_field" in data:
                    data["new_field"] = data.pop("old_field")
                return cls(**data)

        cfg = AliasingConfig.from_dict({
            "inputs": {"x": "a"}, "outputs": {"y": "b"},
            "old_field": 42,
        })
        assert cfg.new_field == 42
