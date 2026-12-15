"""ComposedPolicy obs-dict validation.

The depth-E2E dex-scale rollout crashed with an uninformative
``'NoneType' object has no attribute 'float'`` inside LSTM
``_predict_impl`` because the env emitted ``{depth, proprio}`` but the
policy yaml declared ``obs_specs: {obs: ...}``. ``_build_bus`` silently
let the missing ``obs`` key through; the LSTM only blew up several
calls later. This pins the early, clear error.
"""
import pytest
import torch

from tests.fixtures import make_lstm_policy, make_policy


class TestObsSpecsKeysRequired:

    def test_predict_missing_obs_key_raises(self):
        policy = make_policy(obs_dim=8, action_dim=2)
        with pytest.raises(KeyError, match="obs_specs"):
            policy.predict({"depth": torch.zeros(4, 8)})

    def test_predict_missing_obs_key_message_lists_missing_and_provided(self):
        policy = make_policy(obs_dim=8, action_dim=2)
        with pytest.raises(KeyError) as ei:
            policy.predict({"depth": torch.zeros(4, 8), "proprio": torch.zeros(4, 8)})
        msg = str(ei.value)
        assert "'obs'" in msg
        assert "depth" in msg and "proprio" in msg

    def test_predict_extra_keys_tolerated(self):
        policy = make_policy(obs_dim=8, action_dim=2)
        out = policy.predict({
            "obs": torch.zeros(4, 8),
            "extra_unused": torch.zeros(4, 3),
        })
        assert "action" in out

    def test_predict_lstm_missing_obs_key_raises_before_lstm(self):
        """Specifically the depth-yaml bug shape: LSTM encoder + missing obs.
        Pre-fix this surfaced as a NoneType crash inside the LSTM block
        instead of a clear KeyError at the policy boundary.
        """
        policy = make_lstm_policy(obs_dim=8, action_dim=2, num_envs=4,
                                   lstm_units=16, mlp_units=[16],
                                   layer_norm=False)
        with pytest.raises(KeyError, match="obs_specs"):
            policy.predict({"depth": torch.zeros(4, 1, 12, 16),
                             "proprio": torch.zeros(4, 159)})

    def test_forward_missing_obs_key_raises(self):
        policy = make_lstm_policy(obs_dim=8, action_dim=2, num_envs=4,
                                   lstm_units=16, mlp_units=[16],
                                   layer_norm=False)
        bus = {
            "depth": torch.zeros(4, 8),
            "action": torch.zeros(4, 2),
            "_dones": torch.zeros(4, dtype=torch.bool),
        }
        with pytest.raises(KeyError, match="obs_specs"):
            policy(bus)
