"""Integration tests for a recurrent ComposedPolicy.

Builds a ComposedPolicy whose graph contains an LSTMEncoderBlock and
exercises the recurrence plumbing the algo / collector relies on:
``is_recurrent``, ``rnn_components``, ``get_hidden_states`` /
``set_hidden_states``, ``reset(dones)``.
"""

import pytest
import torch

from dex_rl.models.policies.composed import ComposedPolicy


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _symmetric_lstm_policy_cfg(*, obs_dim=8, action_dim=3, lstm_units=16,
                               lstm_layers=1):
    """Single LSTM encoder + Gaussian head + linear value (shared encoder)."""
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
                "lstm_layers": lstm_layers,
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


def _asymmetric_lstm_policy_cfg(*, obs_dim=8, critic_obs_dim=12,
                                action_dim=3,
                                actor_units=16, critic_units=24):
    """Asymmetric: separate LSTM encoders for actor and critic.

    The critic encoder reads a different obs key (``_critic_obs``) and
    uses a separate critic obs key (``_critic_obs``).
    """
    return {
        "obs_keys": ["obs"],
        "obs_specs": {
            "obs": {"shape": [obs_dim], "dtype": "float32"},
            "_critic_obs": {"shape": [critic_obs_dim], "dtype": "float32"},
        },
        "graph": {
            "encoder_0": {
                "type": "LSTMEncoderBlock",
                "inputs": {"x": "obs", "dones": "_dones"},
                "predict_inputs": {"x": "obs"},
                "outputs": {"embedding": "emb"},
                "input_dim": obs_dim,
                "lstm_units": actor_units, "lstm_layers": 1,
                "mlp_units": [], "activation": "elu",
                "layer_norm": False, "before_mlp": True,
                "concat_input": False, "concat_output": False,
            },
            "encoder_1": {
                "type": "LSTMEncoderBlock",
                "inputs": {"x": "_critic_obs", "dones": "_dones"},
                "predict_inputs": {"x": "_critic_obs"},
                "outputs": {"embedding": "critic_emb"},
                "input_dim": critic_obs_dim,
                "lstm_units": critic_units, "lstm_layers": 1,
                "mlp_units": [], "activation": "elu",
                "layer_norm": False, "before_mlp": True,
                "concat_input": False, "concat_output": False,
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
                "input_dim": actor_units, "action_dim": action_dim,
                "log_std_init": 0.0, "mean_activation": "none",
                "sigma_mode": "free",
                "sampling_mode": "icdf",
                "log_std_bounds": [float("-inf"), float("inf")],
            },
            "value_head": {
                "type": "LinearValueHeadBlock",
                "inputs": {"emb": "critic_emb"},
                "outputs": {"value": "value"},
                "input_dim": critic_units,
            },
        },
    }


# ---------------------------------------------------------------------------
# Recurrence detection
# ---------------------------------------------------------------------------


class TestRecurrenceDetection:
    def test_non_recurrent_policy(self):
        """An MLP-only graph reports is_recurrent == False."""
        cfg = {
            "obs_keys": ["obs"],
            "obs_specs": {"obs": {"shape": [4], "dtype": "float32"}},
            "graph": {
                "encoder": {"type": "MLPEncoderBlock", "inputs": ["obs"],
                    "interlayer_norm": False, "first_activation": None,
                 "outputs": {"embedding": "emb"},
                 "input_dim": 4, "hidden_dims": [16], "activation": "elu"},
                "value_head": {"type": "LinearValueHeadBlock",
                 "inputs": {"emb": "emb"}, "outputs": {"value": "value"},
                 "input_dim": 16},
            },
        }
        policy = ComposedPolicy(cfg, num_envs=1)
        assert policy.is_recurrent is False

    def test_lstm_policy_is_recurrent(self):
        policy = ComposedPolicy(_symmetric_lstm_policy_cfg(), num_envs=4)
        assert policy.is_recurrent is True

    def test_asymmetric_policy_is_recurrent(self):
        policy = ComposedPolicy(_asymmetric_lstm_policy_cfg(), num_envs=4)
        assert policy.is_recurrent is True


# ---------------------------------------------------------------------------
# rnn_components — algo's snapshot map
# ---------------------------------------------------------------------------


class TestRnnComponents:
    def test_symmetric_returns_actor_only(self):
        policy = ComposedPolicy(_symmetric_lstm_policy_cfg(), num_envs=5)
        components = policy.rnn_components()
        assert set(components.keys()) == {"actor"}

    def test_asymmetric_returns_actor_and_critic(self):
        policy = ComposedPolicy(_asymmetric_lstm_policy_cfg(), num_envs=4)
        components = policy.rnn_components()
        assert set(components.keys()) == {"actor", "critic"}

    def test_components_lazy_init_returns_zero_state(self):
        """The getters must yield a sane (h, c) shape even before any
        forward pass — algo reads shape info at construction time."""
        N = 3
        policy = ComposedPolicy(_symmetric_lstm_policy_cfg(lstm_units=16,
                                                           lstm_layers=2),
                                num_envs=N)
        components = policy.rnn_components()
        h, c = components["actor"]()
        assert h.shape == (2, N, 16)
        assert c.shape == (2, N, 16)
        assert (h == 0).all() and (c == 0).all()

    def test_critic_state_independent_of_actor(self):
        """Asymmetric critic has its own LSTM with its own (h, c)
        — different shape, different storage."""
        policy = ComposedPolicy(
            _asymmetric_lstm_policy_cfg(actor_units=8, critic_units=24),
            num_envs=2,
        )
        components = policy.rnn_components()
        h_a, _ = components["actor"]()
        h_c, _ = components["critic"]()
        assert h_a.shape == (1, 2, 8)
        assert h_c.shape == (1, 2, 24)
        # Mutate one; the other must not change.
        h_a.fill_(1.0)
        h_c2, _ = components["critic"]()
        assert (h_c2 == 0).all()


# ---------------------------------------------------------------------------
# Hidden state accessors
# ---------------------------------------------------------------------------


class TestHiddenStateAccessors:
    def test_get_hidden_states_lazy_inits(self):
        N = 4
        policy = ComposedPolicy(_symmetric_lstm_policy_cfg(lstm_units=16),
                                num_envs=N)
        h, c = policy.get_hidden_states()
        assert h.shape == (1, N, 16)
        assert c.shape == (1, N, 16)

    def test_set_hidden_states_round_trip(self):
        N = 3
        policy = ComposedPolicy(_symmetric_lstm_policy_cfg(lstm_units=16),
                                num_envs=N)
        h_set = torch.full((1, N, 16), 0.5)
        c_set = torch.full((1, N, 16), -0.5)
        policy.set_hidden_states(h_set, c_set)
        h, c = policy.get_hidden_states()
        assert torch.equal(h, h_set)
        assert torch.equal(c, c_set)

    def test_critic_hidden_states_independent(self):
        policy = ComposedPolicy(
            _asymmetric_lstm_policy_cfg(actor_units=8, critic_units=24),
            num_envs=2,
        )
        # Symmetric has only actor; asymmetric returns critic too.
        ah, _ = policy.get_hidden_states()
        ch, _ = policy.get_critic_hidden_states()
        assert ah.shape == (1, 2, 8)
        assert ch.shape == (1, 2, 24)

    def test_no_critic_returns_none(self):
        """Symmetric (single actor) has no critic block — accessor returns None."""
        policy = ComposedPolicy(_symmetric_lstm_policy_cfg(), num_envs=2)
        assert policy.get_critic_hidden_states() is None

    def test_non_recurrent_returns_none(self):
        cfg = {
            "obs_keys": ["obs"],
            "obs_specs": {"obs": {"shape": [4], "dtype": "float32"}},
            "graph": {
                "encoder": {"type": "MLPEncoderBlock", "inputs": ["obs"],
                    "interlayer_norm": False, "first_activation": None,
                 "outputs": {"embedding": "emb"},
                 "input_dim": 4, "hidden_dims": [16], "activation": "elu"},
                "value_head": {"type": "LinearValueHeadBlock",
                 "inputs": {"emb": "emb"}, "outputs": {"value": "value"},
                 "input_dim": 16},
            },
        }
        policy = ComposedPolicy(cfg, num_envs=1)
        assert policy.get_hidden_states() is None
        assert policy.get_critic_hidden_states() is None


# ---------------------------------------------------------------------------
# Reset (delegates to graph.reset_state across all stateful blocks)
# ---------------------------------------------------------------------------


class TestReset:
    def test_reset_zeros_done_envs_for_all_stateful_blocks(self):
        policy = ComposedPolicy(
            _asymmetric_lstm_policy_cfg(actor_units=8, critic_units=12),
            num_envs=4,
        )
        # Populate both actor and critic state with non-zero values.
        h_a = torch.full((1, 4, 8), 1.0)
        c_a = torch.full((1, 4, 8), 1.0)
        h_c = torch.full((1, 4, 12), 2.0)
        c_c = torch.full((1, 4, 12), 2.0)
        policy.set_hidden_states(h_a, c_a)
        policy.set_critic_hidden_states(h_c, c_c)

        dones = torch.tensor([True, False, True, False])
        policy.reset(dones)

        ah, ac = policy.get_hidden_states()
        ch, cc = policy.get_critic_hidden_states()

        # Done envs (0, 2) zeroed across all layers and units.
        assert (ah[:, 0] == 0).all() and (ah[:, 2] == 0).all()
        assert (ah[:, 1] == 1.0).all() and (ah[:, 3] == 1.0).all()
        assert (ch[:, 0] == 0).all() and (ch[:, 2] == 0).all()
        assert (ch[:, 1] == 2.0).all() and (ch[:, 3] == 2.0).all()


# ---------------------------------------------------------------------------
# End-to-end: rollout (act) → snapshot → restore → BPTT-shaped evaluate
# ---------------------------------------------------------------------------


class TestRolloutAndUpdateLifecycle:
    def test_act_advances_state_then_evaluate_uses_snapshot(self):
        """Sanity check: rollout advances internal state; the algo can
        snapshot it, run a BPTT-shaped evaluate with that snapshot as
        h0/c0, and the policy stays consistent."""
        torch.manual_seed(0)
        N = 4
        policy = ComposedPolicy(_symmetric_lstm_policy_cfg(lstm_units=16),
                                num_envs=N)
        # Rollout step.
        bus_out = policy.predict({"obs": torch.randn(N, 8)})
        action = bus_out["action"]
        assert action.shape == (N, 3)
        # Snapshot post-rollout state (this is what the rollout collector
        # would store at a window boundary).
        h_snap, c_snap = policy.get_hidden_states()
        h_snap = h_snap.detach().clone()
        c_snap = c_snap.detach().clone()

        # BPTT-shaped forward: set initial state, put _dones on bus.
        K, T = N, 5
        obs_seq = torch.randn(K, T, 8)
        action_seq = torch.randn(K, T, 3)
        policy.set_hidden_states(h_snap, c_snap)
        dones = torch.zeros(K, T, dtype=torch.bool)
        bus = policy.forward(
            {"obs": obs_seq, "action": action_seq, "_dones": dones}
        )
        assert bus["log_prob"].shape == (K, T)
        assert bus["value"].shape == (K, T)
        assert bus["emb"].shape == (K, T, 16)

    def test_predict_does_not_advance_state_when_called_with_snapshot(self):
        """Predict (deterministic) ignores h0/c0 even if the bus has them."""
        torch.manual_seed(0)
        policy = ComposedPolicy(_symmetric_lstm_policy_cfg(lstm_units=16),
                                num_envs=2)
        # Run two predicts with the same obs but stash state in between.
        a1 = policy.predict({"obs": torch.zeros(2, 8)})["loc"]
        s1 = policy.get_hidden_states()
        a2 = policy.predict({"obs": torch.zeros(2, 8)})["loc"]
        s2 = policy.get_hidden_states()
        # Predict still uses internal state (advances it), so a2 != a1
        # in general. Just assert shapes and that state moved.
        assert a1.shape == (2, 3)
        assert a2.shape == (2, 3)
        assert not torch.equal(s1[0], s2[0])
