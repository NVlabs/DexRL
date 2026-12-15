"""MLPEncoderBlock's first-layer options: ``interlayer_norm: first`` and ``first_activation``.

A normalized first layer is Linear -> LayerNorm -> Tanh, then bare Linear -> ReLU; the block can
express that exactly, and the pre-existing ``True`` / ``False`` layouts are unchanged. Both fields are
required and preset-sourced, so the tests build the block from the dataclass and through the path a task
config takes: ``_include`` of the shipped preset plus overrides, ``load_yaml``, ``build_block_from_dict``.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch.nn as nn

from dex_rl.nn.blocks.encoders.mlp import MLPEncoderBlock, MLPEncoderConfig
from neural_blocks import build_block_from_dict
from neural_blocks.utils.yaml_load import load_yaml

PRESET = Path(__file__).resolve().parents[1] / "configs" / "blocks" / "encoders" / "mlp.yaml"


def _block(**kw: object) -> MLPEncoderBlock:
    cfg = dict(input_dim=4, hidden_dims=[8, 6, 5], activation="relu", interlayer_norm=False,
               first_activation=None, inputs=["obs"], outputs={"embedding": "emb"})
    cfg.update(kw)
    return MLPEncoderBlock(MLPEncoderConfig(**cfg))


def _layout(block: MLPEncoderBlock) -> list[str]:
    return [type(m).__name__ for m in block.net]


def test_first_norm_and_activation_give_the_normalized_first_layer():
    blk = _block(interlayer_norm="first", first_activation="tanh")
    assert _layout(blk) == ["Linear", "LayerNorm", "Tanh", "Linear", "ReLU", "Linear", "ReLU"]
    norms = [m for m in blk.net if isinstance(m, nn.LayerNorm)]
    assert [n.normalized_shape[0] for n in norms] == [8]


def test_existing_layouts_are_unchanged():
    assert _layout(_block()) == ["Linear", "ReLU", "Linear", "ReLU", "Linear", "ReLU"]
    assert _layout(_block(interlayer_norm=True)) == [
        "Linear", "LayerNorm", "ReLU", "Linear", "LayerNorm", "ReLU", "Linear", "LayerNorm", "ReLU"]


def test_first_activation_alone_leaves_norms_off():
    assert _layout(_block(first_activation="tanh")) == [
        "Linear", "Tanh", "Linear", "ReLU", "Linear", "ReLU"]


@pytest.mark.parametrize("bad", [1, 0, None, "all", "last", "yes", "true"])
def test_interlayer_norm_rejects_anything_but_bool_or_first(bad):
    with pytest.raises(ValueError, match="interlayer_norm"):
        _block(interlayer_norm=bad)


def test_unknown_or_non_string_first_activation_is_rejected():
    with pytest.raises(ValueError, match="Unknown activation"):
        _block(first_activation="not_an_activation")
    with pytest.raises(ValueError, match="MLPEncoderBlock: first_activation"):
        _block(first_activation=1)


def test_both_fields_are_required_without_a_dataclass_default():
    with pytest.raises(TypeError):
        MLPEncoderConfig(input_dim=4, hidden_dims=[8], activation="relu",
                         inputs=["obs"], outputs={"embedding": "emb"})


# ---------------------------------------------------------------- the production path: preset -> YAML -> builder

def _preset_block(tmp_path: Path, **overrides: object) -> MLPEncoderBlock:
    """A graph entry as a task config writes it: ``_include`` of the shipped preset plus overrides,
    resolved by ``load_yaml`` and built by ``build_block_from_dict``."""
    lines = ["encoder:", "  _include: dexrl:blocks/encoders/mlp.yaml", "  input_dim: 4",
             "  hidden_dims: [8, 6, 5]", "  activation: relu", "  inputs: [obs]",
             "  outputs: {embedding: emb}"]
    lines += [f"  {k}: {v}" for k, v in overrides.items()]
    path = tmp_path / "graph.yaml"
    path.write_text("\n".join(lines) + "\n")
    return build_block_from_dict(load_yaml(path)["encoder"])


def test_preset_defaults_are_off_and_are_the_single_source():
    preset = load_yaml(PRESET)
    assert preset["interlayer_norm"] is False and preset["first_activation"] is None


def test_preset_path_builds_the_default_layout(tmp_path):
    assert _layout(_preset_block(tmp_path)) == ["Linear", "ReLU", "Linear", "ReLU", "Linear", "ReLU"]


def test_preset_path_builds_the_first_layer_options(tmp_path):
    blk = _preset_block(tmp_path, interlayer_norm="first", first_activation="tanh")
    assert _layout(blk) == ["Linear", "LayerNorm", "Tanh", "Linear", "ReLU", "Linear", "ReLU"]


def test_preset_path_keeps_the_strict_norm_values(tmp_path):
    with pytest.raises(ValueError, match="interlayer_norm"):
        _preset_block(tmp_path, interlayer_norm=1)
