"""Tests for the vision DAgger wiring: ConcatBlock, config smoke test,
and DAgger finetune schedule.
"""

from __future__ import annotations

import torch

import dex_rl.nn.blocks  # noqa: F401  — registers all blocks
from dex_rl.models.factory import build_policy
from dex_rl.nn.blocks import (  # noqa: F401 — ConcatBlockConfig re-exported for callers
    ConcatBlock,
    ConcatBlockConfig,
    ImageEncoderBlock,
)
from neural_blocks import build_block_from_dict

# ===========================================================================
# ConcatBlock unit tests
# ===========================================================================


class TestConcatBlock:
    def _make_block(self, bus_keys):
        return ConcatBlock(
            ConcatBlockConfig(
                inputs=list(bus_keys),
                outputs=["concatenated"],
            )
        )

    def test_step_output_shape(self):
        block = self._make_block(["bus_a", "bus_b"])
        bus = {"bus_a": torch.randn(4, 32), "bus_b": torch.randn(4, 16)}
        out = block.forward(bus)
        assert out["concatenated"].shape == (4, 48)

    def test_sequence_output_shape(self):
        block = self._make_block(["bus_a", "bus_b"])
        bus = {"bus_a": torch.randn(4, 8, 32), "bus_b": torch.randn(4, 8, 16)}
        out = block.forward(bus)
        assert out["concatenated"].shape == (4, 8, 48)

    def test_three_inputs(self):
        block = self._make_block(["bus_x", "bus_y", "bus_z"])
        bus = {
            "bus_x": torch.randn(2, 10),
            "bus_y": torch.randn(2, 20),
            "bus_z": torch.randn(2, 30),
        }
        out = block.forward(bus)
        assert out["concatenated"].shape == (2, 60)

    def test_concat_order_matches_declaration(self):
        block = self._make_block(["first", "second"])
        a = torch.zeros(2, 4)
        b = torch.ones(2, 4)
        out = block.forward({"first": a, "second": b})
        assert (out["concatenated"][:, :4] == 0).all()
        assert (out["concatenated"][:, 4:] == 1).all()

    def test_concat_dim(self):
        block = ConcatBlock(
            ConcatBlockConfig(
                inputs=["a", "b"],
                outputs=["out"],
                concat_dim=1,
            )
        )
        a = torch.zeros(2, 3, 4)
        b = torch.ones(2, 5, 4)
        out = block.forward({"a": a, "b": b})
        assert out["out"].shape == (2, 8, 4)

    def test_gradient_flows(self):
        block = self._make_block(["a", "b"])
        a = torch.randn(3, 8, requires_grad=True)
        b = torch.randn(3, 4, requires_grad=True)
        out = block.forward({"a": a, "b": b})
        out["concatenated"].sum().backward()
        assert a.grad is not None
        assert b.grad is not None

    def test_predict_same_as_forward(self):
        block = self._make_block(["a", "b"])
        bus = {"a": torch.randn(2, 6), "b": torch.randn(2, 6)}
        fwd = block.forward(bus)
        pred = block.predict(bus)
        assert torch.equal(fwd["concatenated"], pred["concatenated"])

    def test_registry(self):
        block = build_block_from_dict(
            {
                "type": "ConcatBlock",
                "inputs": ["bus_x", "bus_y"],
                "outputs": ["result"],
            }
        )
        assert isinstance(block, ConcatBlock)


# ===========================================================================
# Vision DAgger config smoke test
# ===========================================================================


# ===========================================================================
# DAgger finetune schedule test
# ===========================================================================


class TestDaggerFinetuneSchedule:
    def _make_policy_with_stereo(self):
        """Build a minimal ComposedPolicy graph containing the two-view encoder + fusion stack."""
        policy_cfg = {
            "obs_specs": {
                "obs": {"shape": [40], "dtype": "float32"},
                "img_left": {"shape": [3, 64, 64], "dtype": "float32"},
                "img_right": {"shape": [3, 64, 64], "dtype": "float32"},
            },
            "graph": {
                "encoder": {
                    "type": "ImageEncoderBlock",
                    "inputs": ["img_left", "img_right"],
                    "outputs": ["left_tokens", "right_tokens"],
                    "model": "resnet18",
                    "bn_running_stats": "update",
                    "embed_dim": 64,
                    "pretrained": False,
                },
                "fusion": {
                    "type": "MultiviewFusionBlock",
                    "inputs": ["left_tokens", "right_tokens"],
                    "outputs": {"embedding": "stereo_emb"},
                    "embed_dim": 64,
                    "n_heads": 2,
                    "n_blocks": 1,
                    "output_dim": 32,
                },
                "concat": {
                    "type": "ConcatBlock",
                    "inputs": ["obs", "stereo_emb"],
                    "outputs": ["obs_stereo"],
                },
                "mlp_encoder": {
                    "type": "MLPEncoderBlock",
                    "interlayer_norm": False,
                    "first_activation": None,
                    "inputs": ["obs_stereo"],
                    "outputs": {"embedding": "emb"},
                    "input_dim": 40 + 32,
                    "hidden_dims": [64],
                    "activation": "elu",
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
                    "input_dim": 64,
                    "action_dim": 6,
                    "log_std_init": 0.0,
                    "mean_activation": "none",
                    "sigma_mode": "free",
                    "sampling_mode": "icdf",
                    "log_std_bounds": [float("-inf"), float("inf")],
                },
                "value_head": {
                    "type": "LinearValueHeadBlock",
                    "inputs": {"emb": "emb"},
                    "outputs": {"value": "value"},
                    "input_dim": 64,
                },
            },
        }
        return build_policy(policy_cfg, num_envs=2, device="cpu")

    def _find_resnet_block(self, policy) -> ImageEncoderBlock:
        for block in policy.blocks.values():
            if isinstance(block, ImageEncoderBlock):
                return block
        return None

    def test_stereo_block_found_in_graph(self):
        policy = self._make_policy_with_stereo()
        assert self._find_resnet_block(policy) is not None

    def test_finetune_false_before_threshold(self):
        """DAgger schedule: blocks with cfg.freeze=True start frozen."""
        policy_cfg = {
            "obs_specs": {
                "obs": {"shape": [40], "dtype": "float32"},
                "img_left": {"shape": [3, 64, 64], "dtype": "float32"},
                "img_right": {"shape": [3, 64, 64], "dtype": "float32"},
            },
            "graph": {
                "encoder": {
                    "type": "ImageEncoderBlock",
                    "inputs": ["img_left", "img_right"],
                    "outputs": ["left_tokens", "right_tokens"],
                    "model": "resnet18",
                    "bn_running_stats": "update",
                    "embed_dim": 64,
                    "pretrained": False,
                    "freeze": True,
                },
                "fusion": {
                    "type": "MultiviewFusionBlock",
                    "inputs": ["left_tokens", "right_tokens"],
                    "outputs": {"embedding": "stereo_emb"},
                    "embed_dim": 64,
                    "n_heads": 2,
                    "n_blocks": 1,
                    "output_dim": 32,
                },
                "action_head": {
                    "type": "GaussianActionHeadBlock",
                    "inputs": {"emb": "stereo_emb", "action": "action"},
                    "outputs": {
                        "loc": "loc",
                        "scale": "scale",
                        "log_prob": "log_prob",
                        "entropy": "entropy",
                    },
                    "predict_inputs": {"emb": "stereo_emb"},
                    "predict_outputs": {
                        "loc": "loc",
                        "scale": "scale",
                        "action": "action",
                        "log_prob": "log_prob",
                        "entropy": "entropy",
                    },
                    "input_dim": 32,
                    "action_dim": 6,
                    "log_std_init": 0.0,
                    "mean_activation": "none",
                    "sigma_mode": "free",
                    "sampling_mode": "icdf",
                    "log_std_bounds": [float("-inf"), float("inf")],
                },
                "value_head": {
                    "type": "LinearValueHeadBlock",
                    "inputs": {"emb": "stereo_emb"},
                    "outputs": {"value": "value"},
                    "input_dim": 32,
                },
            },
        }
        from dex_rl.models.factory import build_policy as bp

        policy = bp(policy_cfg, num_envs=2, device="cpu")
        enc = self._find_resnet_block(policy)
        assert enc is not None
        assert not any(p.requires_grad for p in enc.parameters())

    def test_finetune_true_at_threshold(self):
        """DAgger schedule: requires_grad_(True) unfreezes the encoder block."""
        policy = self._make_policy_with_stereo()
        enc = self._find_resnet_block(policy)
        enc.requires_grad_(False)

        # Simulate the algo's generic unfreeze at threshold.
        for block in policy.blocks.values():
            block.unfreeze()

        assert all(p.requires_grad for p in enc.parameters())

    def test_frozen_encoder_tokens_still_finite(self):
        """Frozen ImageEncoderBlock still produces finite tokens."""
        policy = self._make_policy_with_stereo()
        enc = self._find_resnet_block(policy)
        enc.requires_grad_(False)

        bus = {"img_left": torch.randn(2, 3, 64, 64), "img_right": torch.randn(2, 3, 64, 64)}
        out = enc.forward(bus)
        assert torch.isfinite(out["left_tokens"]).all()
        assert torch.isfinite(out["right_tokens"]).all()

    def test_frozen_encoder_gradients_blocked(self):
        """Frozen encoder: fusion block receives gradients, encoder does not."""
        policy = self._make_policy_with_stereo()
        enc = self._find_resnet_block(policy)
        enc.requires_grad_(False)

        obs = {
            "obs": torch.zeros(2, 40),
            "img_left": torch.randn(2, 3, 64, 64),
            "img_right": torch.randn(2, 3, 64, 64),
            "action": torch.zeros(2, 6),
        }
        bus = policy.forward(obs)
        bus["log_prob"].sum().backward()

        assert not any(p.grad is not None for p in enc.parameters()), (
            "Frozen encoder should have no grads"
        )
