"""Regression tests for LSTM episode-boundary (done) masking.

Covers two scenarios that were missing:

1. Flat mode (seq_length=1): dones arrives as (B,) not (B, T). The block
   must read it as a length-1 window rather than index it by time.

2. Seq mode (seq_length > 1): the standard path, exercised here to make sure
   the done-zeroing resets state for finished envs and is a no-op for others.
"""
from __future__ import annotations

import torch
import pytest

from dex_rl.models.policies.composed import ComposedPolicy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lstm_policy_cfg(obs_dim: int = 8, action_dim: int = 3,
                     lstm_units: int = 16) -> dict:
    return {
        "obs_keys": ["obs"],
        "obs_specs": {"obs": {"shape": [obs_dim], "dtype": "float32"}},
        "graph": {
            "encoder": {
                "type": "LSTMEncoderBlock",
                "inputs": {"x": "obs", "dones": "_dones"},
                "predict_inputs": {"x": "obs"},
                "outputs": {"embedding": "emb"},
                "input_dim": obs_dim,
                "lstm_units": lstm_units,
                "lstm_layers": 1,
                "mlp_units": [],
                "activation": "elu",
                "layer_norm": False,
                "before_mlp": True,
                "concat_input": False,
                "concat_output": False,
            },
            "action_head": {
                "type": "GaussianActionHeadBlock",
                "inputs": {"emb": "emb", "action": "action"},
                "outputs": {"loc": "loc", "scale": "scale",
                            "log_prob": "log_prob", "entropy": "entropy"},
                "predict_inputs": {"emb": "emb"},
                "predict_outputs": {"loc": "loc", "scale": "scale",
                                    "action": "action",
                                    "log_prob": "log_prob",
                                    "entropy": "entropy"},
                "input_dim": lstm_units,
                "action_dim": action_dim,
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
                "input_dim": lstm_units,
            },
        },
    }


# ---------------------------------------------------------------------------
# Flat-mode (1-D dones) regression
# ---------------------------------------------------------------------------

class TestFlatModeDones:
    """seq_length=1: dones shape is (B,) not (B, T)."""

    def test_forward_with_1d_dones_no_episodes_done(self):
        """Flat-mode forward with all dones=False must not raise."""
        N = 4
        policy = ComposedPolicy(_lstm_policy_cfg(), num_envs=N)
        obs    = torch.randn(N, 8)
        action = torch.randn(N, 3)
        dones  = torch.zeros(N, dtype=torch.bool)   # (B,) — flat mode shape
        bus = policy.forward({"obs": obs, "action": action, "_dones": dones})
        assert bus["log_prob"].shape == (N,)
        assert bus["value"].shape    == (N,)

    def test_forward_with_1d_dones_some_episodes_done(self):
        """Flat-mode forward with some dones=True must not crash.

        A 1-D dones tensor is a length-1 window — the regression the
        batch_first change introduced (indexing dones by time on a 1-D tensor
        raised IndexError).
        """
        N = 4
        policy = ComposedPolicy(_lstm_policy_cfg(), num_envs=N)
        # Give the LSTM a non-zero initial state so boundary zeroing is visible.
        h = torch.full((1, N, 16), 1.0)
        c = torch.full((1, N, 16), 1.0)
        policy.set_hidden_states(h, c)

        obs    = torch.randn(N, 8)
        action = torch.randn(N, 3)
        dones  = torch.tensor([True, False, True, False])  # (B,) flat shape

        # Must not raise
        bus = policy.forward({"obs": obs, "action": action, "_dones": dones})
        assert bus["log_prob"].shape == (N,)

    def test_done_envs_get_state_zeroed_in_flat_mode(self):
        """Done envs must have their prior LSTM state discarded in flat mode.

        CleanRL convention: a done flag means this obs starts a *new* episode,
        so the prior hidden state is zeroed *before* the LSTM processes the
        step. The resulting state is therefore the new episode's first step —
        which is NOT zero. We verify the prior state was discarded by checking
        that done envs end up with the same state as a freshly-reset env, while
        envs that carried their state forward differ from it.
        """
        N = 4
        policy = ComposedPolicy(_lstm_policy_cfg(), num_envs=N)
        h = torch.full((1, N, 16), 1.0)
        c = torch.full((1, N, 16), 1.0)
        policy.set_hidden_states(h, c)

        obs    = torch.zeros(N, 8)
        action = torch.zeros(N, 3)
        # Envs 0 and 2 are done — their prior state should be discarded.
        dones  = torch.tensor([True, False, True, False])

        policy.forward({"obs": obs, "action": action, "_dones": dones})
        h_new, _ = policy.get_hidden_states()

        # Reference: same policy/weights and identical obs, but every env starts
        # from a zeroed state (no carried-over history).
        policy.set_hidden_states(torch.zeros(1, N, 16), torch.zeros(1, N, 16))
        policy.forward({"obs": obs, "action": action,
                        "_dones": torch.zeros(N, dtype=torch.bool)})
        h_ref, _ = policy.get_hidden_states()

        # Done envs (0, 2): prior state zeroed before the step → matches reset env.
        assert torch.allclose(h_new[:, 0], h_ref[:, 0], atol=1e-6), \
            "done env 0 should match a freshly-reset env"
        assert torch.allclose(h_new[:, 2], h_ref[:, 2], atol=1e-6), \
            "done env 2 should match a freshly-reset env"
        # Live envs (1, 3): carried state forward → differ from a reset env.
        assert not torch.allclose(h_new[:, 1], h_ref[:, 1], atol=1e-6), \
            "live env 1 should differ from a freshly-reset env"
        assert not torch.allclose(h_new[:, 3], h_ref[:, 3], atol=1e-6), \
            "live env 3 should differ from a freshly-reset env"


# ---------------------------------------------------------------------------
# Seq-mode (2-D dones) — standard path sanity checks
# ---------------------------------------------------------------------------

class TestSeqModeDones:
    """seq_length > 1: dones shape is (B, T)."""

    def test_forward_with_2d_dones_no_episodes_done(self):
        N, T = 4, 5
        policy = ComposedPolicy(_lstm_policy_cfg(), num_envs=N)
        obs    = torch.randn(N, T, 8)
        action = torch.randn(N, T, 3)
        dones  = torch.zeros(N, T, dtype=torch.bool)
        bus    = policy.forward({"obs": obs, "action": action, "_dones": dones})
        assert bus["log_prob"].shape == (N, T)
        assert bus["value"].shape    == (N, T)

    def test_forward_with_2d_dones_some_episodes_done(self):
        N, T = 4, 5
        policy = ComposedPolicy(_lstm_policy_cfg(), num_envs=N)
        obs    = torch.randn(N, T, 8)
        action = torch.randn(N, T, 3)
        dones  = torch.zeros(N, T, dtype=torch.bool)
        dones[0, 2] = True   # env 0 ends at t=2
        dones[2, 4] = True   # env 2 ends at t=4
        bus = policy.forward({"obs": obs, "action": action, "_dones": dones})
        assert bus["log_prob"].shape == (N, T)

    def test_done_boundary_resets_subsequent_state(self):
        """After a done at time t, the LSTM state is zeroed for that env.

        We verify this by running two identical trajectories — one with a
        done mid-sequence, one without — and checking that their post-boundary
        outputs differ (reset state ≠ carried state).
        """
        N, T = 2, 6
        torch.manual_seed(0)
        policy = ComposedPolicy(_lstm_policy_cfg(lstm_units=32), num_envs=N)

        obs    = torch.randn(N, T, 8)
        action = torch.randn(N, T, 3)

        dones_clean = torch.zeros(N, T, dtype=torch.bool)
        dones_reset = torch.zeros(N, T, dtype=torch.bool)
        dones_reset[0, 2] = True   # env 0 resets at t=2

        # Run with no dones.
        bus_clean = policy.forward({"obs": obs, "action": action, "_dones": dones_clean})

        # Reset policy state and run with a done for env 0.
        policy.reset_state(torch.ones(N, dtype=torch.bool))  # zero both envs
        bus_reset = policy.forward({"obs": obs, "action": action, "_dones": dones_reset})

        # Post-boundary outputs (t > 2) for env 0 must differ.
        assert not torch.allclose(
            bus_clean["log_prob"][0, 3:],
            bus_reset["log_prob"][0, 3:],
        ), "Done boundary should produce different post-boundary outputs"

        # Env 1 (no done) should be identical in both runs.
        assert torch.allclose(
            bus_clean["log_prob"][1],
            bus_reset["log_prob"][1],
            atol=1e-6,
        ), "Env with no done should be unaffected by other env's boundary"
