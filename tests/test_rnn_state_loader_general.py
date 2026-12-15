"""Regression: the recurrent-state load path is architecture-agnostic.

The learner-side loader used to hardcode LSTM keys (``_rnn_actor_{0,1}`` /
``_rnn_critic_{0,1}``), the ``(h, c)`` arity, and the cuDNN permute directly in
the algorithm. It now delegates to ``policy.load_rnn_state``, so any
``StatefulBlock`` layout — GRU (1 state), SSM/Mamba (N states), hierarchical
enc/dec components — loads through the same path with no assumptions in the
algorithm. These guard that generality so it can't silently regress to LSTM-only.
"""
import torch

from tests.fixtures import make_lstm_policy, make_ppo


def test_base_loader_delegates_without_key_assumptions():
    # _set_policy_rnn_state must hand the batch to policy.load_rnn_state without
    # assuming LSTM key names, so non-LSTM component names reach the policy.
    algo, _, _ = make_ppo(6, 3)
    received: dict = {}
    algo.policy.load_rnn_state = lambda state: received.update(state)
    batch = {
        "_rnn_enc_l0_0": torch.randn(4, 1, 8),   # SSM / hierarchical component names
        "_rnn_dec_l1_0": torch.randn(4, 1, 8),
        "advantage": torch.zeros(4),             # non-rnn keys must pass harmlessly
    }
    algo._set_policy_rnn_state(batch)
    assert "_rnn_enc_l0_0" in received and "_rnn_dec_l1_0" in received


def _capture_load_arity(n_states: int):
    """Drive ComposedPolicy.load_rnn_state with an arity-``n_states`` batch and
    capture what reaches the actor encoder's set_state (no real GRU/Mamba block
    exists yet, so the block is stubbed to record the loaded state)."""
    N, units = 4, 16
    policy = make_lstm_policy(6, 3, num_envs=N, lstm_units=units,
                              mlp_units=[8], layer_norm=True)
    recorded = []
    policy._actor_encoder.set_state = lambda state: recorded.append(state)
    batch = {f"_rnn_actor_{i}": torch.randn(N, 1, units) for i in range(n_states)}
    policy.load_rnn_state(batch)
    return recorded, N, units


def test_load_rnn_state_arity_general():
    # 1 (GRU), 2 (LSTM), 3 (hypothetical multi-state): the loader loads exactly
    # the arity present, never assuming the (h, c) pair.
    for n in (1, 2, 3):
        recorded, _, _ = _capture_load_arity(n)
        assert len(recorded) == 1
        assert len(recorded[0]) == n, f"arity {n} not loaded as a {n}-tuple"


def test_load_rnn_state_permutes_batch_first_to_layers_major():
    # (B, layers, U) batch-first -> cuDNN (layers, B, U): the policy owns this
    # layout conversion now, not the algorithm.
    recorded, N, units = _capture_load_arity(2)
    assert recorded[0][0].shape == (1, N, units)
