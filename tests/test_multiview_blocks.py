"""Tests for ImageEncoderBlock and MultiviewFusionBlock."""

import copy

import pytest
import torch
import torch.nn as nn

import dex_rl.nn.blocks  # noqa: F401  — registers all blocks
from dex_rl.models.factory import build_policy
from dex_rl.nn.blocks import (
    ImageEncoderBlock,
    ImageEncoderConfig,
    MultiviewFusionBlock,
    MultiviewFusionConfig,
)
from dex_rl.nn.blocks.encoders.image_encoder import (
    _POOL_H,
    _POOL_W,
    TOKENS_PER_VIEW,
    _make_resnet18,
)
from dex_rl.utils.checkpoint import _migrate_snapshot_blocks
from neural_blocks import build_block_from_dict
from neural_blocks.utils.yaml_load import load_yaml, resolve_path

EMBED = 32
LEFT_RIGHT = ("img_left", "img_right")
LEFT_RIGHT_TOKENS = ("left_tokens", "right_tokens")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _encoder(views=LEFT_RIGHT, tokens=LEFT_RIGHT_TOKENS, **overrides) -> ImageEncoderBlock:
    cfg = dict(
        inputs=list(views),
        outputs=list(tokens),
        model="resnet18",
        embed_dim=EMBED,
        bn_running_stats="update",
        pretrained=False,
    )
    cfg.update(overrides)
    return ImageEncoderBlock(ImageEncoderConfig(**cfg))


def _fusion(tokens=LEFT_RIGHT_TOKENS, **overrides) -> MultiviewFusionBlock:
    cfg = dict(
        inputs=list(tokens),
        outputs={"embedding": "fused"},
        embed_dim=EMBED,
        n_heads=2,
        n_blocks=1,
        output_dim=16,
    )
    cfg.update(overrides)
    return MultiviewFusionBlock(MultiviewFusionConfig(**cfg))


def _images(B=2, sizes=((64, 128), (64, 128)), keys=LEFT_RIGHT, T=None):
    lead = (B,) if T is None else (B, T)
    return {k: torch.randn(*lead, 3, h, w) for k, (h, w) in zip(keys, sizes)}


def _tokens(B=2, keys=LEFT_RIGHT_TOKENS, T=None, tokens_per_view=TOKENS_PER_VIEW):
    lead = (B,) if T is None else (B, T)
    return {k: torch.randn(*lead, tokens_per_view, EMBED) for k in keys}


def _batchnorms(block: nn.Module) -> list[nn.BatchNorm2d]:
    return [m for m in block.modules() if isinstance(m, nn.BatchNorm2d)]


def _bn_stats(block: nn.Module) -> list[torch.Tensor]:
    return [
        t.clone()
        for bn in _batchnorms(block)
        for t in (bn.running_mean, bn.running_var, bn.num_batches_tracked)
    ]


class _LegacyStereoEncoder(nn.Module):
    """The legacy stereo encoder forward: one call on the concatenated pair, reshape split.

    Same parameter layout as ``ImageEncoderBlock._encoder`` so weights load across.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.backbone = _make_resnet18(False)
        self.downproject = nn.Sequential(
            nn.Conv2d(512, embed_dim, kernel_size=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((_POOL_H, _POOL_W)),
        )
        self.register_buffer("_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, img_left, img_right):
        B = img_left.shape[0]
        x = torch.cat([img_left, img_right], dim=0)
        x = (x - self._mean) / self._std
        x = self.downproject(self.backbone.features(x))
        _, C, H, W = x.shape
        x = x.reshape(2, B, C, H * W).permute(1, 0, 2, 3)
        return x[:, 0].permute(0, 2, 1), x[:, 1].permute(0, 2, 1)


class _LegacyCrossAttentionBlock(nn.Module):
    """The pre-refactor attention block, calling ``nn.MultiheadAttention`` the
    historical way: ``need_weights=True`` (the old call's default) takes torch's
    explicit bmm + softmax path, independent of the production block's fused
    ``need_weights=False`` call, so the parity test detects a change in the
    production attention computation instead of sharing it. Parameter layout is
    identical, so strict state-dict loads are unchanged.
    """

    def __init__(self, dim, n_heads, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, attn_mask):
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, attn_mask=attn_mask)
        x = x + h
        return x + self.ffn(self.norm2(x))


class _LegacyStereoTransformer(nn.Module):
    """The legacy stereo transformer: two-segment positional embedding and left↔right mask."""

    def __init__(self, embed_dim, n_heads, n_blocks, tokens_per_img, dropout=0.1):
        super().__init__()
        total = 2 * tokens_per_img
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, total, embed_dim) * 0.02)
        self.input_proj = nn.Linear(embed_dim, embed_dim)
        self.blocks = nn.ModuleList(
            [_LegacyCrossAttentionBlock(embed_dim, n_heads, dropout) for _ in range(n_blocks)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        T, size = tokens_per_img, total + 1
        mask = torch.ones(size, size, dtype=torch.bool)
        mask[0, :] = False
        mask[:, 0] = False
        mask[1 : T + 1, T + 1 :] = False
        mask[T + 1 :, 1 : T + 1] = False
        self.register_buffer("_cross_mask", mask)

    def forward(self, tokens):
        x = self.input_proj(tokens) + self.pos_embed
        x = torch.cat([self.cls_token.expand(tokens.shape[0], -1, -1), x], dim=1)
        for block in self.blocks:
            x = block(x, attn_mask=self._cross_mask)
        return self.norm(x[:, 0])


# ---------------------------------------------------------------------------
# Config validation (construction-time, fail loud)
# ---------------------------------------------------------------------------


class TestEncoderValidation:
    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"model": "convnext"}, r"model must be one of .*'convnext'"),
            ({"bn_running_stats": "freeze"}, r"bn_running_stats must be one of .*'freeze'"),
            (
                {"inputs": {"left": "img_left", "right": "img_right"}},
                r"inputs must be a non-empty list",
            ),
            ({"outputs": ["left_tokens"]}, r"same number of views.*2 inputs.*1 outputs"),
            ({"inputs": []}, r"inputs must be a non-empty list"),
            (
                {"outputs": {"left_tokens": "a", "right_tokens": "b"}},
                r"outputs must be a non-empty list",
            ),
            (
                {"predict_inputs": {"left": "img_left", "right": "img_right"}},
                r"predict_inputs must be a non-empty list",
            ),
            (
                {"predict_outputs": ["only_one"]},
                r"predict_outputs must name one key per view \(2\)",
            ),
        ],
    )
    def test_bad_config_raises_naming_the_value(self, overrides, match):
        with pytest.raises(ValueError, match=match):
            _encoder(**overrides)

    def test_fusion_needs_two_views(self):
        with pytest.raises(ValueError, match=r"fusion needs at least two views.*\['left_tokens'\]"):
            _fusion(tokens=("left_tokens",))

    def test_fusion_rejects_dict_inputs(self):
        with pytest.raises(ValueError, match=r"inputs must be a non-empty list"):
            _fusion(inputs={"left_tokens": "a", "right_tokens": "b"})


# ---------------------------------------------------------------------------
# Encoder shapes
# ---------------------------------------------------------------------------


class TestEncoderShapes:
    def test_two_views_flat_and_sequence(self):
        enc = _encoder()
        out = enc.forward(_images(B=2))
        assert out["left_tokens"].shape == (2, TOKENS_PER_VIEW, EMBED)
        assert out["right_tokens"].shape == (2, TOKENS_PER_VIEW, EMBED)
        out = enc.forward(_images(B=2, T=3))
        assert out["left_tokens"].shape == (2, 3, TOKENS_PER_VIEW, EMBED)
        assert torch.isfinite(out["right_tokens"]).all()

    def test_single_view_feeds_the_backbone_without_a_copy(self):
        enc = _encoder(views=("img_left",), tokens=("left_tokens",))
        seen = []
        enc._encoder.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
        img = torch.randn(2, 3, 64, 128)
        out = enc.forward({"img_left": img})
        assert out["left_tokens"].shape == (2, TOKENS_PER_VIEW, EMBED)
        assert seen[0].data_ptr() == img.data_ptr()  # no torch.cat copy on one view

    def test_three_views(self):
        keys, toks = ("img_a", "img_b", "img_c"), ("tok_a", "tok_b", "tok_c")
        enc = _encoder(views=keys, tokens=toks)
        out = enc.forward(_images(B=2, sizes=((64, 128),) * 3, keys=keys))
        assert set(out) == set(toks)
        assert all(out[k].shape == (2, TOKENS_PER_VIEW, EMBED) for k in toks)

    def test_rejects_unequal_sizes_naming_views(self):
        enc = _encoder(("img_left", "img_wrist"), ("left_tokens", "wrist_tokens"))
        with pytest.raises(
            ValueError,
            match=r"share one image shape.*img_left \(3, 120, 160\), img_wrist \(3, 100, 160\)",
        ):
            enc.forward(
                _images(B=2, sizes=((120, 160), (100, 160)), keys=("img_left", "img_wrist"))
            )

    def test_views_must_share_leading_dims(self):
        enc = _encoder()
        bus = {"img_left": torch.randn(2, 3, 64, 128), "img_right": torch.randn(3, 3, 64, 128)}
        with pytest.raises(ValueError, match=r"leading \(B\) or \(B, T\) dims"):
            enc.forward(bus)

    @pytest.mark.parametrize(
        ("make", "bus", "match"),
        [
            (
                _encoder,
                {"img_left": torch.randn(2, 64, 128), "img_right": torch.randn(2, 3, 64, 128)},
                r"'img_left' must be \(B, \.\.\.\) or \(B, T, \.\.\.\) with 3 sample dims, "
                r"got shape \(2, 64, 128\)",
            ),
            (
                _encoder,
                {
                    "img_left": torch.randn(2, 3, 64, 128),
                    "img_right": torch.randn(2, 4, 3, 64, 128),
                },
                r"leading \(B\) or \(B, T\) dims; got img_left \(2, 3, 64, 128\), "
                r"img_right \(2, 4, 3, 64, 128\)",
            ),
            (
                _fusion,
                {
                    "left_tokens": torch.randn(TOKENS_PER_VIEW, EMBED),
                    "right_tokens": torch.randn(2, TOKENS_PER_VIEW, EMBED),
                },
                r"'left_tokens' must be .* with 2 sample dims, got shape \(128, 32\)",
            ),
            (
                _fusion,
                {
                    "left_tokens": torch.randn(2, TOKENS_PER_VIEW, EMBED),
                    "right_tokens": torch.randn(3, TOKENS_PER_VIEW, EMBED),
                },
                r"leading \(B\) or \(B, T\) dims; got left_tokens \(2, 128, 32\), "
                r"right_tokens \(3, 128, 32\)",
            ),
        ],
    )
    def test_rank_and_leading_dim_errors_name_the_view(self, make, bus, match):
        with pytest.raises(ValueError, match=match):
            make().forward(bus)

    def test_gradient_flows_to_inputs(self):
        enc = _encoder()
        bus = {k: v.requires_grad_(True) for k, v in _images().items()}
        out = enc.forward(bus)
        (out["left_tokens"].sum() + out["right_tokens"].sum()).backward()
        assert all(v.grad is not None for v in bus.values())


def _policy_cfg(img_shapes: dict, bn="update"):
    """Minimal policy: encoder → fusion → Gaussian head, images of the given shapes."""
    views = list(img_shapes)
    return {
        "obs_specs": {k: {"shape": list(s), "dtype": "float32"} for k, s in img_shapes.items()},
        "graph": {
            "encoder": {
                "type": "ImageEncoderBlock",
                "model": "resnet18",
                "embed_dim": EMBED,
                "bn_running_stats": bn,
                "pretrained": False,
                "inputs": views,
                "outputs": [f"{v}_tokens" for v in views],
            },
            "fusion": {
                "type": "MultiviewFusionBlock",
                "embed_dim": EMBED,
                "n_heads": 2,
                "n_blocks": 1,
                "output_dim": 16,
                "inputs": [f"{v}_tokens" for v in views],
                "outputs": {"embedding": "emb"},
            },
            "action_head": {
                "type": "GaussianActionHeadBlock",
                "inputs": {"emb": "emb", "action": "action"},
                "outputs": {
                    "loc": "loc",
                    "scale": "scale",
                    "log_prob": "log_prob",
                    "entropy": "entropy",
                },
                "predict_inputs": {"emb": "emb"},
                "predict_outputs": {
                    "loc": "loc",
                    "scale": "scale",
                    "action": "action",
                    "log_prob": "log_prob",
                    "entropy": "entropy",
                },
                "input_dim": 16,
                "action_dim": 4,
                "log_std_init": 0.0,
                "mean_activation": "none",
                "sigma_mode": "free",
                "sampling_mode": "icdf",
                "log_std_bounds": [float("-inf"), float("inf")],
            },
        },
    }


class TestEncoderInPolicy:
    def test_unequal_sizes_fail_at_policy_construction(self):
        cfg = _policy_cfg({"img_left": (3, 120, 160), "img_wrist": (3, 100, 160)})
        with pytest.raises(ValueError, match=r"share one image shape.*img_left.*img_wrist"):
            build_policy(cfg, num_envs=2, device="cpu")

    def test_separate_encoder_nodes_handle_unequal_sizes(self):
        cfg = _policy_cfg({"img_left": (3, 120, 160), "img_wrist": (3, 100, 160)})
        graph = cfg["graph"]
        shared = graph.pop("encoder")
        nodes = {
            f"encoder_{view}": {**shared, "inputs": [view], "outputs": [f"{view}_tokens"]}
            for view in ("img_left", "img_wrist")
        }
        cfg["graph"] = {**nodes, **graph}
        policy = build_policy(cfg, num_envs=2, device="cpu")
        out = policy.predict(
            {"img_left": torch.randn(2, 3, 120, 160), "img_wrist": torch.randn(2, 3, 100, 160)}
        )
        assert out["action"].shape == (2, 4)


# ---------------------------------------------------------------------------
# BatchNorm policy
# ---------------------------------------------------------------------------


class TestBatchNormPolicy:
    def test_frozen_holds_from_construction_without_train_call(self):
        enc = _encoder(bn_running_stats="frozen")
        assert enc.training is True
        assert all(bn.training is False for bn in _batchnorms(enc))
        before = _bn_stats(enc)
        enc.forward(_images())
        after = _bn_stats(enc)
        assert all(torch.equal(a, b) for a, b in zip(before, after))

    def test_frozen_survives_mode_round_trips(self):
        enc = _encoder(bn_running_stats="frozen")
        enc.train()
        enc.eval()
        enc.train()
        assert enc.training is True
        assert all(bn.training is False for bn in _batchnorms(enc))

    def test_frozen_affine_params_still_train(self):
        enc = _encoder(bn_running_stats="frozen")
        out = enc.forward(_images())
        (out["left_tokens"].sum() + out["right_tokens"].sum()).backward()
        assert all(
            bn.weight.grad is not None and bn.bias.grad is not None for bn in _batchnorms(enc)
        )

    def test_update_changes_running_stats_on_first_forward(self):
        enc = _encoder()
        before = _bn_stats(enc)
        enc.forward(_images())
        after = _bn_stats(enc)
        assert any(not torch.equal(a, b) for a, b in zip(before, after))
        assert all(int(bn.num_batches_tracked) == 1 for bn in _batchnorms(enc))

    def test_batched_frozen_is_allowed(self):
        enc = _encoder(bn_running_stats="frozen")
        before = _bn_stats(enc)
        enc.forward(_images())
        assert all(torch.equal(a, b) for a, b in zip(before, _bn_stats(enc)))


# ---------------------------------------------------------------------------
# Numeric parity with the legacy stereo blocks
# ---------------------------------------------------------------------------


class TestParity:
    def test_batched_two_views_equal_legacy_stereo_encoder(self):
        enc = _encoder().eval()
        legacy = _LegacyStereoEncoder(EMBED).eval()
        legacy.load_state_dict(enc._encoder.state_dict(), strict=True)
        bus = _images(B=3)
        with torch.no_grad():
            out = enc.forward(bus)
            left, right = legacy(bus["img_left"], bus["img_right"])
        assert torch.equal(out["left_tokens"], left)
        assert torch.equal(out["right_tokens"], right)

    def test_batched_two_views_equal_legacy_stereo_encoder_in_train_mode(self):
        """Joint BatchNorm statistics over the concatenated pair, and the running-stat update."""
        enc = _encoder().train()
        legacy = _LegacyStereoEncoder(EMBED).train()
        legacy.load_state_dict(enc._encoder.state_dict(), strict=True)
        bus = _images(B=3)
        out = enc.forward(bus)
        left, right = legacy(bus["img_left"], bus["img_right"])
        assert torch.equal(out["left_tokens"], left) and torch.equal(out["right_tokens"], right)
        for new_bn, old_bn in zip(_batchnorms(enc), _batchnorms(legacy)):
            assert torch.equal(new_bn.running_mean, old_bn.running_mean)
            assert torch.equal(new_bn.running_var, old_bn.running_var)
            assert torch.equal(new_bn.num_batches_tracked, old_bn.num_batches_tracked)

    def test_two_view_fusion_equals_legacy_stereo_transformer(self):
        fus = _fusion().eval()
        legacy = _LegacyStereoTransformer(EMBED, 2, 1, TOKENS_PER_VIEW).eval()
        legacy.load_state_dict(fus._transformer.state_dict(), strict=True)
        assert torch.equal(fus._transformer._cross_mask, legacy._cross_mask)
        bus = _tokens(B=3)
        with torch.no_grad():
            new = fus.forward(bus)["fused"]
            old = fus._out_proj(legacy(torch.cat([bus["left_tokens"], bus["right_tokens"]], dim=1)))
        # The twin computes attention explicitly (bmm + softmax); the production call
        # takes the fused SDPA path under need_weights=False — ~2e-6 apart, not bitwise.
        torch.testing.assert_close(new, old)


# ---------------------------------------------------------------------------
# Fusion shapes and mask structure
# ---------------------------------------------------------------------------


class TestFusion:
    def test_two_views_flat_and_sequence(self):
        fus = _fusion()
        assert fus.forward(_tokens(B=2))["fused"].shape == (2, 16)
        assert fus.forward(_tokens(B=2, T=3))["fused"].shape == (2, 3, 16)

    def test_three_views(self):
        keys = ("tok_a", "tok_b", "tok_c")
        fus = _fusion(tokens=keys)
        out = fus.forward(_tokens(B=2, keys=keys))["fused"]
        assert out.shape == (2, 16) and torch.isfinite(out).all()

    @pytest.mark.parametrize("num_views", [2, 3])
    def test_cross_mask_blocks_only_intra_view_attention(self, num_views):
        keys = tuple(f"tok_{i}" for i in range(num_views))
        mask = _fusion(tokens=keys)._transformer._cross_mask
        T = TOKENS_PER_VIEW
        assert mask.shape == (num_views * T + 1, num_views * T + 1)
        assert not mask[0].any() and not mask[:, 0].any()  # CLS attends everywhere and is attended
        for i in range(num_views):
            rows = slice(1 + i * T, 1 + (i + 1) * T)
            for j in range(num_views):
                cols = slice(1 + j * T, 1 + (j + 1) * T)
                assert bool(mask[rows, cols].all()) is (i == j)

    def test_token_count_mismatch_names_the_key(self):
        fus = _fusion()
        bus = _tokens(B=2)
        bus["right_tokens"] = torch.randn(2, TOKENS_PER_VIEW - 16, EMBED)
        with pytest.raises(
            ValueError, match=r"'right_tokens' carries 112 tokens.*tokens_per_view=128"
        ):
            fus.forward(bus)

    def test_gradient_flows_through(self):
        fus = _fusion()
        bus = {k: v.requires_grad_(True) for k, v in _tokens().items()}
        fus.forward(bus)["fused"].sum().backward()
        assert all(v.grad is not None for v in bus.values())


# ---------------------------------------------------------------------------
# Freeze / registry / presets
# ---------------------------------------------------------------------------


class TestFreezeAndRegistry:
    def test_freeze_via_config_and_dynamic_unfreeze(self):
        enc = _encoder(freeze=True)
        assert enc.is_frozen and not any(p.requires_grad for p in enc.parameters())
        enc.unfreeze()
        assert all(p.requires_grad for p in enc.parameters())

    def test_frozen_encoder_fusion_still_trains(self):
        enc, fus = _encoder(freeze=True), _fusion()
        bus = _images()
        bus.update(enc.forward(bus))
        fus.forward(bus)["fused"].sum().backward()
        assert not any(p.grad is not None for p in enc.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in fus.parameters())

    def test_registry_builds_the_multiview_types_exactly(self):
        enc = build_block_from_dict(
            {
                "type": "ImageEncoderBlock",
                "model": "resnet18",
                "embed_dim": EMBED,
                "bn_running_stats": "update",
                "pretrained": False,
                "inputs": ["img_left", "img_right"],
                "outputs": ["left_tokens", "right_tokens"],
            }
        )
        assert type(enc) is ImageEncoderBlock
        fus = build_block_from_dict(
            {
                "type": "MultiviewFusionBlock",
                "embed_dim": EMBED,
                "n_heads": 2,
                "n_blocks": 1,
                "output_dim": 16,
                "inputs": ["left_tokens", "right_tokens"],
                "outputs": {"embedding": "e"},
            }
        )
        assert type(fus) is MultiviewFusionBlock

    def test_presets_carry_the_stereo_defaults(self):
        enc_preset = load_yaml(resolve_path("dexrl:blocks/encoders/image_encoder.yaml"))
        assert enc_preset["type"] == "ImageEncoderBlock"
        assert (enc_preset["model"], enc_preset["bn_running_stats"]) == ("resnet18", "update")
        assert "dispatch" not in enc_preset  # interim field, retired with the per_view mode
        enc_preset.update(inputs=["img_left", "img_right"], outputs=["l", "r"], pretrained=False)
        assert type(build_block_from_dict(enc_preset)) is ImageEncoderBlock
        fus_preset = load_yaml(resolve_path("dexrl:blocks/fusion/multiview_fusion.yaml"))
        assert fus_preset["type"] == "MultiviewFusionBlock" and fus_preset["output_dim"] == 64
        assert "tokens_per_view" not in fus_preset  # single source: the encoder's TOKENS_PER_VIEW
        fus_preset.update(inputs=["l", "r"], outputs={"embedding": "e"})
        assert type(build_block_from_dict(fus_preset)) is MultiviewFusionBlock


# ---------------------------------------------------------------------------
# Checkpoint and snapshot compatibility
# ---------------------------------------------------------------------------

LEGACY_GRAPH = {
    "stereo_resnet": {
        "type": "ResNetStereoEncoderBlock",
        "inputs": {"right": "img_right", "left": "img_left"},  # reversed order on purpose
        "outputs": {"right_tokens": "right_tokens", "left_tokens": "left_tokens"},
        "embed_dim": EMBED,
        "pretrained": False,
        "freeze": True,
    },
    "stereo_fusion": {
        "type": "StereoFusionBlock",
        "inputs": {"right_tokens": "right_tokens", "left_tokens": "left_tokens"},
        "outputs": {"embedding": "stereo_emb"},
        "embed_dim": EMBED,
        "n_heads": 2,
        "n_blocks": 1,
        "output_dim": 16,
    },
}


class TestCompatibility:
    def test_two_view_state_dict_matches_the_stereo_layout(self):
        enc, fus = _encoder(), _fusion()
        enc_keys, fus_keys = set(enc.state_dict()), set(fus.state_dict())
        assert {
            "_encoder._mean",
            "_encoder._std",
            "_encoder.downproject.0.weight",
            "_encoder.downproject.0.bias",
            "_encoder.backbone.conv1.weight",
            "_encoder.backbone.layer4.1.bn2.running_var",
        } <= enc_keys
        assert all(k.startswith("_encoder.") for k in enc_keys)
        assert {
            "_transformer.cls_token",
            "_transformer.pos_embed",
            "_transformer.input_proj.weight",
            "_transformer.blocks.0.attn.in_proj_weight",
            "_transformer.norm.weight",
            "_transformer._cross_mask",
            "_out_proj.0.weight",
            "_out_proj.2.bias",
        } <= fus_keys
        assert fus.state_dict()["_transformer.pos_embed"].shape == (1, 2 * TOKENS_PER_VIEW, EMBED)
        assert fus.state_dict()["_transformer._cross_mask"].shape == (2 * TOKENS_PER_VIEW + 1,) * 2

    def test_legacy_shaped_state_dicts_match_and_load_strictly(self):
        """Key sets equal the legacy stereo layout, so old checkpoints load with strict=True."""
        legacy_enc_sd = {
            f"_encoder.{k}": v for k, v in _LegacyStereoEncoder(EMBED).state_dict().items()
        }
        enc = _encoder()
        assert set(enc.state_dict()) == set(legacy_enc_sd)
        enc.load_state_dict(legacy_enc_sd, strict=True)
        legacy_out_proj = nn.Sequential(nn.Linear(EMBED, EMBED), nn.GELU(), nn.Linear(EMBED, 16))
        legacy_transformer = _LegacyStereoTransformer(EMBED, 2, 1, TOKENS_PER_VIEW)
        legacy_fus_sd = {
            **{f"_transformer.{k}": v for k, v in legacy_transformer.state_dict().items()},
            **{f"_out_proj.{k}": v for k, v in legacy_out_proj.state_dict().items()},
        }
        fus = _fusion()
        assert set(fus.state_dict()) == set(legacy_fus_sd)
        fus.load_state_dict(legacy_fus_sd, strict=True)

    @pytest.mark.parametrize("reverse_keys", [False, True])
    def test_snapshot_migration_renames_types_and_translates_wiring_by_role(self, reverse_keys):
        graph = copy.deepcopy(LEGACY_GRAPH)
        if not reverse_keys:
            for node in graph.values():
                for key in ("inputs", "outputs"):
                    if isinstance(node[key], dict) and "embedding" not in node[key]:
                        node[key] = dict(sorted(node[key].items()))
        snapshot = {"policy": {"graph": graph}}
        migrated = _migrate_snapshot_blocks(copy.deepcopy(snapshot))
        enc, fus = (
            migrated["policy"]["graph"]["stereo_resnet"],
            migrated["policy"]["graph"]["stereo_fusion"],
        )
        assert enc["type"] == "ImageEncoderBlock"
        assert enc["inputs"] == ["img_left", "img_right"]  # by role name, not dict order
        assert enc["outputs"] == ["left_tokens", "right_tokens"]
        assert (enc["model"], enc["bn_running_stats"]) == ("resnet18", "update")
        assert "dispatch" not in enc
        assert enc["freeze"] is True
        assert fus["type"] == "MultiviewFusionBlock"
        assert fus["inputs"] == ["left_tokens", "right_tokens"]
        assert _migrate_snapshot_blocks(copy.deepcopy(migrated)) == migrated  # idempotent

    def test_snapshot_migration_keeps_explicit_values_and_translates_predict_wiring(self):
        node = {
            "type": "ResNetStereoEncoderBlock",
            "inputs": ["img_left", "img_wrist"],
            "outputs": ["l", "w"],
            "predict_inputs": {"right": "img_wrist", "left": "img_left"},
            "predict_outputs": {"left_tokens": "l", "right_tokens": "w"},
            "model": "resnet18",
            "bn_running_stats": "frozen",
            "embed_dim": EMBED,
            "pretrained": False,
        }
        fusion = {
            "type": "StereoFusionBlock",
            "inputs": ["l", "w"],
            "predict_inputs": {"right_tokens": "w", "left_tokens": "l"},
            "outputs": {"embedding": "e"},
            "embed_dim": EMBED,
            "n_heads": 2,
            "n_blocks": 1,
            "output_dim": 16,
            "tokens_per_img": TOKENS_PER_VIEW,
        }
        migrated = _migrate_snapshot_blocks({"graph": {"enc": node, "fus": fusion}})["graph"]
        assert migrated["enc"]["type"] == "ImageEncoderBlock"
        assert migrated["enc"]["inputs"] == ["img_left", "img_wrist"]  # list passes through
        assert migrated["enc"]["predict_inputs"] == ["img_left", "img_wrist"]
        assert migrated["enc"]["predict_outputs"] == ["l", "w"]
        assert migrated["enc"]["bn_running_stats"] == "frozen"  # explicit value kept
        assert migrated["fus"]["type"] == "MultiviewFusionBlock"
        assert migrated["fus"]["predict_inputs"] == ["l", "w"]
        assert "tokens_per_img" not in migrated["fus"]
        assert migrated["fus"]["tokens_per_view"] == TOKENS_PER_VIEW
        fus = build_block_from_dict(migrated["fus"])
        assert type(fus) is MultiviewFusionBlock
        enc = build_block_from_dict(migrated["enc"])
        assert type(enc) is ImageEncoderBlock
        assert enc.predict_inputs == ["img_left", "img_wrist"]

    def test_snapshot_migration_drops_batched_dispatch_and_rejects_per_view(self):
        """`dispatch` was an interim field: 'batched' became the block's only behavior
        (recorded by runs off the MR branch), 'per_view' was removed before release."""
        node = {
            "type": "ImageEncoderBlock",
            "inputs": ["img_left", "img_right"],
            "outputs": ["l", "r"],
            "model": "resnet18",
            "dispatch": "batched",
            "bn_running_stats": "update",
            "embed_dim": EMBED,
            "pretrained": False,
        }
        migrated = _migrate_snapshot_blocks({"graph": {"enc": copy.deepcopy(node)}})["graph"]
        assert "dispatch" not in migrated["enc"]
        assert type(build_block_from_dict(migrated["enc"])) is ImageEncoderBlock
        assert _migrate_snapshot_blocks({"graph": {"enc": dict(migrated["enc"])}})["graph"] == {
            "enc": migrated["enc"]
        }  # idempotent
        node["dispatch"] = "per_view"
        with pytest.raises(ValueError, match=r"dispatch 'per_view' on an ImageEncoderBlock"):
            _migrate_snapshot_blocks({"graph": {"enc": node}})

    @staticmethod
    def _legacy_policy_cfg() -> dict:
        cfg = _policy_cfg({"img_left": (3, 64, 64), "img_right": (3, 64, 64)})
        cfg["graph"]["encoder"] = copy.deepcopy(LEGACY_GRAPH["stereo_resnet"])
        cfg["graph"]["encoder"]["freeze"] = False
        cfg["graph"]["fusion"] = copy.deepcopy(LEGACY_GRAPH["stereo_fusion"])
        cfg["graph"]["fusion"]["outputs"] = {"embedding": "emb"}
        return cfg

    def test_legacy_type_names_build_only_through_the_migration(self):
        """Without the migration the stereo names are unknown blocks; with it they build."""
        with pytest.raises(ValueError, match=r"Unknown block type 'ResNetStereoEncoderBlock'"):
            build_policy(self._legacy_policy_cfg(), num_envs=2, device="cpu")

    def test_migrated_legacy_snapshot_builds_the_multiview_types_exactly(self):
        """The snapshot migration (run by load_policy / load_run_config) yields the new types."""
        cfg = _migrate_snapshot_blocks(self._legacy_policy_cfg())
        policy = build_policy(cfg, num_envs=2, device="cpu")
        assert type(policy.blocks["encoder"]) is ImageEncoderBlock
        assert type(policy.blocks["fusion"]) is MultiviewFusionBlock
        out = policy.predict(
            {"img_left": torch.randn(2, 3, 64, 64), "img_right": torch.randn(2, 3, 64, 64)}
        )
        assert out["action"].shape == (2, 4)
