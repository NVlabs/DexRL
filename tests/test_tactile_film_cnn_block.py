"""TactileFilmCNNEncoderBlock: shapes, input contract, FiLM, preset and the
checkpoint module layout."""

from pathlib import Path

import pytest
import torch

from dex_rl.nn.blocks.encoders.tactile_film_cnn import (
    TactileFilmCNNEncoderBlock,
    TactileFilmCNNEncoderConfig,
)
from neural_blocks import build_block_from_dict
from neural_blocks.utils.yaml_load import load_yaml

PRESET = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "blocks"
    / "encoders"
    / "tactile_film_cnn.yaml"
)
FINGERS, H, W = 5, 60, 60
WIRING = {"inputs": {"tactile": "tac", "anchor": "anc"}, "outputs": {"embedding": "tac_emb"}}


def _make(**overrides) -> TactileFilmCNNEncoderBlock:
    fields = dict(
        tactile_mode="pressure_binary",
        num_fingers=FINGERS,
        embed_dim=40,
        per_finger_embed_dim=32,
        anchor_dim=3,
        anchor_fourier_bands=4,
        film_hidden_dim=128,
        binary_threshold=1.0 / 255.0,
        use_film=True,
        aggregate="flatten",
        **WIRING,
    )
    fields.update(overrides)
    return TactileFilmCNNEncoderBlock(TactileFilmCNNEncoderConfig(**fields))


def _tactile(*lead: int) -> torch.Tensor:
    return torch.randint(0, 256, (*lead, FINGERS, H, W), dtype=torch.uint8).float() / 255.0


def _anchor(*lead: int) -> torch.Tensor:
    return torch.randn(*lead, FINGERS, 3)


class TestShapes:
    def test_step_emits_embed_dim(self):
        out = _make()._forward_impl(_tactile(8), _anchor(8))
        assert out["embedding"].shape == (8, 40)
        assert torch.isfinite(out["embedding"]).all()

    def test_seq_folds_time_and_matches_per_step(self):
        block = _make().eval()
        tactile, anchor = _tactile(4, 3), _anchor(4, 3)
        with torch.no_grad():
            full = block._forward_impl(tactile, anchor)["embedding"]
            assert full.shape == (4, 3, 40)
            for t in range(3):
                step = block._forward_impl(tactile[:, t], anchor[:, t])["embedding"]
                assert torch.allclose(step, full[:, t], atol=1e-6)

    def test_seq_map_with_step_anchor_raises(self):
        with pytest.raises(ValueError, match="time axis"):
            _make()._forward_impl(_tactile(4, 3), _anchor(4))

    def test_wrong_finger_count_raises(self):
        with pytest.raises(ValueError, match="Expected 5 tactile fingers"):
            _make()._forward_impl(torch.zeros(2, 4, H, W), _anchor(2))

    def test_wrong_anchor_dim_raises(self):
        with pytest.raises(ValueError, match="anchor shape"):
            _make()._forward_impl(_tactile(2), torch.zeros(2, FINGERS, 2))

    def test_channel_axis_is_rejected(self):
        # A (B, F, C, H, W) map would be indistinguishable from a BPTT window.
        with pytest.raises(ValueError, match="time axis"):
            _make()._forward_impl(torch.zeros(2, FINGERS, 1, H, W), _anchor(2))


class TestInputContract:
    def test_uint8_map_raises(self):
        with pytest.raises(TypeError, match="unit-interval float"):
            _make()._forward_impl(torch.zeros(2, FINGERS, H, W, dtype=torch.uint8), _anchor(2))

    def test_missing_tactile_raises(self):
        with pytest.raises(KeyError, match="tactile"):
            _make()._forward_impl(None, _anchor(2))

    def test_missing_anchor_raises_when_film_is_on(self):
        with pytest.raises(KeyError, match="anchor"):
            _make()._forward_impl(_tactile(2))


class TestModes:
    def test_binary_mode_sees_only_the_threshold(self):
        block = _make(tactile_mode="binary", binary_threshold=0.5, use_film=False).eval()
        below_a = torch.full((2, FINGERS, H, W), 0.1)
        below_b = torch.full((2, FINGERS, H, W), 0.4)
        above = torch.full((2, FINGERS, H, W), 0.6)
        with torch.no_grad():
            same = block._forward_impl(below_a)["embedding"]
            assert torch.equal(same, block._forward_impl(below_b)["embedding"])
            assert not torch.allclose(same, block._forward_impl(above)["embedding"])

    def test_film_off_ignores_the_anchor(self):
        block = _make(use_film=False).eval()
        tactile = _tactile(3)
        with torch.no_grad():
            a = block._forward_impl(tactile, _anchor(3))["embedding"]
            b = block._forward_impl(tactile, _anchor(3))["embedding"]
            c = block._forward_impl(tactile)["embedding"]
        assert torch.equal(a, b) and torch.equal(a, c)
        assert block.film_mlp is None

    def test_film_on_depends_on_the_anchor(self):
        block = _make().eval()
        tactile = _tactile(3)
        with torch.no_grad():
            a = block._forward_impl(tactile, _anchor(3))["embedding"]
            b = block._forward_impl(tactile, _anchor(3))["embedding"]
        assert not torch.allclose(a, b)

    def test_mean_aggregate_without_projection(self):
        block = _make(aggregate="mean", embed_dim=32)
        assert isinstance(block.output_proj, torch.nn.Identity)
        assert block._forward_impl(_tactile(2), _anchor(2))["embedding"].shape == (2, 32)

    @pytest.mark.parametrize("field, value", [("tactile_mode", "raw"), ("aggregate", "sum")])
    def test_unknown_mode_raises_at_construction(self, field, value):
        with pytest.raises(ValueError, match=field):
            _make(**{field: value})


class TestLayout:
    def test_state_dict_keys_are_the_checkpoint_layout(self):
        # Saved weights load by these keys: renaming or reindexing a submodule
        # breaks every checkpoint trained with this block.
        keys = set(_make().state_dict())
        expected = {
            f"{name}.{param}"
            for name in (
                "cnn.0",
                "cnn.2",
                "cnn.6",
                "cnn.7",
                "film_mlp.0",
                "film_mlp.2",
                "output_proj.0",
                "output_proj.1",
            )
            for param in ("weight", "bias")
        }
        assert keys == expected

    def test_preset_builds_via_registry(self):
        preset = load_yaml(PRESET)
        assert preset["tactile_mode"] == "pressure_binary"
        assert preset["binary_threshold"] == pytest.approx(1.0 / 255.0)
        preset.update(num_fingers=FINGERS, embed_dim=40, **WIRING)
        block = build_block_from_dict(preset)
        assert isinstance(block, TactileFilmCNNEncoderBlock)
        assert block._forward_impl(_tactile(2), _anchor(2))["embedding"].shape == (2, 40)
