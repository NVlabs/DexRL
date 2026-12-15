"""Contract tests for ``RolloutPolicy.act``.

These tests pin three behaviors that together close the
"silent critic-obs zeros" bug class:

1. With ``critic`` configured, ``act`` REQUIRES ``critic_obs`` —
   passing ``None`` raises ``ValueError``. (Previously this silently
   used the policy-head value and left ``buffer["critic_obs"]`` zero.)
2. ``record.value`` is the critic's estimate, NOT the policy
   head's. Old code patched this AFTER ``act`` returned; this contract
   bakes it into ``act`` itself so callers can't forget.
3. ``record.extras["critic_obs"]`` carries the slice that was used.
   The buffer's ``critic_obs`` slot is filled from this — if it's
   missing, the slot stays zero and the critic trains on zeros.

These reflect the bug pattern we just fixed in dex_scale's rollout
(reading ``env.last_critic_obs`` which didn't exist → silently None
→ critic loss 10–100× higher than baseline).
"""
import pytest
import torch
import torch.nn as nn

from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.types import RolloutRecord, TensorSpec

# ---------------------------------------------------------------------------
# Fixtures — minimal real Policy + Critic so .act() runs end-to-end
# ---------------------------------------------------------------------------

OBS_DIM = 5
CRITIC_DIM = 7
ACTION_DIM = 3
N = 4


class _FakePolicy(nn.Module):
    """Smallest viable Policy: produces action, log_prob, value bus dict.

    Mirrors :meth:`ComposedPolicy.predict` — returns a bus dict with
    ``action`` / ``log_prob`` / ``value`` keys (the contract
    ``RolloutPolicy.act`` reads).
    """

    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(OBS_DIM, 8)
        self.action_head = nn.Linear(8, ACTION_DIM)
        self.action_head.action_chunk_size = 1
        self.action_spec = TensorSpec("action", (ACTION_DIM,))
        self.value_head = nn.Linear(8, 1)
        self.is_recurrent = False
        self.value_normalizer = None
        # Sentinel value: any deterministic value from THIS head we can
        # check the critic override against later.
        self._sentinel_value = -42.0

    def predict(self, obs: dict):
        x = self.shared(obs["obs"])
        action = self.action_head(x)
        return {
            "action": action,
            "log_prob": torch.zeros(action.shape[0]),
            # Deterministic sentinel — overridden by critic when set.
            "value": torch.full((action.shape[0],), self._sentinel_value),
        }

    def prepare_observations(self, obs: dict, *, reuse_buffer: bool = True) -> dict:
        return obs

    def dist_param_keys(self):
        return ()

    def rnn_components(self):
        return {}


class _FakeCritic(nn.Module):
    """Smallest viable critic: returns a sentinel value distinct
    from the policy head's. Lets us assert the override actually happened."""

    SENTINEL = 99.0

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(CRITIC_DIM, 1)
        self.obs_keys = ["critic_obs"]
        self.additional_obs_keys = []

    def estimate(self, critic_obs, value_normalizer=None):
        return torch.full((critic_obs.shape[0],), self.SENTINEL)

    def get_hidden_states(self):
        return None


# ---------------------------------------------------------------------------
# Contract 1: critic requires critic_obs
# ---------------------------------------------------------------------------

class TestPrivCriticRequiresCriticObs:
    """The bug we're guarding against: ``critic_obs=None`` silently
    falls through to the policy head and the buffer's slot stays zero.
    """

    def test_critic_without_critic_obs_raises(self):
        rp = RolloutPolicy(policy=_FakePolicy(), critic=_FakeCritic())
        obs = {"obs": torch.randn(N, OBS_DIM)}
        with pytest.raises(ValueError, match="critic is configured"):
            rp.act(obs, critic_obs=None)

    def test_critic_error_message_mentions_bug_class(self):
        """The error message MUST mention the silent-zeros failure mode
        so future devs know why this raises rather than defaulting."""
        rp = RolloutPolicy(policy=_FakePolicy(), critic=_FakeCritic())
        obs = {"obs": torch.randn(N, OBS_DIM)}
        with pytest.raises(ValueError) as exc_info:
            rp.act(obs, critic_obs=None)
        msg = str(exc_info.value)
        # The message has three responsibilities: identify the trigger,
        # explain why None is rejected, point at the fix.
        assert "critic is configured" in msg
        assert "critic_obs" in msg
        assert "zero" in msg.lower() or "silent" in msg.lower(), \
            f"error must reference the silent-zeros failure mode, got: {msg}"

    def test_no_critic_no_critic_obs_is_fine(self):
        """Vanilla PPO (no asymmetric critic): critic_obs is never
        needed, ``act`` proceeds normally."""
        rp = RolloutPolicy(policy=_FakePolicy())  # no critic
        obs = {"obs": torch.randn(N, OBS_DIM)}
        record = rp.act(obs)  # no critic_obs kwarg
        assert isinstance(record, RolloutRecord)
        # Value comes from the policy head's sentinel
        assert torch.allclose(record.value,
                              torch.full((N,), _FakePolicy()._sentinel_value))


# ---------------------------------------------------------------------------
# Contract 2: record.value is the critic's output, not policy head's
# ---------------------------------------------------------------------------

class TestPrivCriticValueOverride:
    """The earlier silent bug pattern: dex_scale called ``act(obs)`` and
    got the policy head's value, then tried to override it later from
    ``env._critic_obs`` — but a misspelled attribute returned None and
    the override never happened. With the override INSIDE ``act``, the
    caller can't forget."""

    def test_record_value_comes_from_critic(self):
        rp = RolloutPolicy(policy=_FakePolicy(), critic=_FakeCritic())
        obs = {"obs": torch.randn(N, OBS_DIM)}
        critic_obs = torch.randn(N, CRITIC_DIM)

        record = rp.act(obs, critic_obs=critic_obs)

        # _FakeCritic always returns SENTINEL (99.0). _FakePolicy returns
        # -42.0. If the policy head's value leaked through, this fails.
        assert torch.allclose(record.value,
                              torch.full((N,), _FakeCritic.SENTINEL)), \
            "record.value must be the critic's output, not the policy " \
            "head's. If this fails, the critic override didn't happen."


# ---------------------------------------------------------------------------
# Contract 3: critic_obs lands in extras (buffer must see it)
# ---------------------------------------------------------------------------

class TestCriticObsInExtras:
    """The buffer's ``critic_obs`` slot is populated from
    ``record.extras["critic_obs"]``. The bug we fixed: the slot stayed
    at zeros because nothing wrote it, and the critic trained on
    zero input.
    """

    def test_critic_obs_present_in_extras(self):
        rp = RolloutPolicy(policy=_FakePolicy(), critic=_FakeCritic())
        obs = {"obs": torch.randn(N, OBS_DIM)}
        critic_obs = torch.randn(N, CRITIC_DIM)

        record = rp.act(obs, critic_obs=critic_obs)

        assert "critic_obs" in record.extras, \
            "record.extras must contain 'critic_obs' when critic is set"

    def test_critic_obs_in_extras_matches_input(self):
        """The value in extras must equal the critic_obs that was
        passed in. A bug that returned zeros or garbage here would
        train the critic on wrong data."""
        rp = RolloutPolicy(policy=_FakePolicy(), critic=_FakeCritic())
        obs = {"obs": torch.randn(N, OBS_DIM)}
        critic_obs = torch.randn(N, CRITIC_DIM)

        record = rp.act(obs, critic_obs=critic_obs)

        stashed = record.extras["critic_obs"]
        assert stashed.shape == critic_obs.shape
        assert torch.allclose(stashed, critic_obs), \
            "extras['critic_obs'] must equal the critic_obs passed in"

    def test_critic_obs_extras_borrows_the_consumed_input(self):
        """The collector durably stores inputs before the environment can mutate them."""
        rp = RolloutPolicy(policy=_FakePolicy(), critic=_FakeCritic())
        obs = {"obs": torch.randn(N, OBS_DIM)}
        critic_obs = torch.randn(N, CRITIC_DIM)

        record = rp.act(obs, critic_obs=critic_obs)
        stashed = record.extras["critic_obs"]

        assert stashed.data_ptr() == critic_obs.data_ptr()
        assert torch.equal(stashed, critic_obs)

    def test_critic_obs_absent_when_no_critic(self):
        """The contract is symmetric: no critic ⇒ no critic_obs key.
        Stale extras with critic-only keys would confuse the
        learner's tensor_specs alignment."""
        rp = RolloutPolicy(policy=_FakePolicy())  # no critic
        obs = {"obs": torch.randn(N, OBS_DIM)}
        record = rp.act(obs)
        assert "critic_obs" not in record.extras


# ---------------------------------------------------------------------------
# Contract 4: extra_records can still extend extras (downstream projects / DAgger flow)
# ---------------------------------------------------------------------------

class TestExtraRecordsStillWorks:
    """Custom rollout policies add auxiliary tensors through ``extra_records``.

    DAgger uses this hook for teacher outputs. It must work alongside
    critic_obs injection.
    """

    def test_extra_records_runs_after_critic_obs_injection(self):
        class _SubPolicy(RolloutPolicy):
            def extra_records(self, obs, extras):
                return {"phi_0": torch.tensor([1.0, 2.0, 3.0, 4.0])}

        rp = _SubPolicy(policy=_FakePolicy(), critic=_FakeCritic())
        obs = {"obs": torch.randn(N, OBS_DIM)}
        critic_obs = torch.randn(N, CRITIC_DIM)
        record = rp.act(obs, critic_obs=critic_obs)

        # Both keys present — critic_obs from base ``act``, phi_0 from
        # the subclass hook.
        assert "critic_obs" in record.extras
        assert "phi_0" in record.extras
        assert torch.allclose(record.extras["phi_0"],
                              torch.tensor([1.0, 2.0, 3.0, 4.0]))

    def test_extra_records_can_override_critic_obs(self):
        """Documented escape hatch: ``extra_records`` runs AFTER the
        base critic_obs injection, and its return overwrites by key.
        This lets a hypothetical subclass replace critic_obs with a
        transformed version (e.g. normalized) if it needs to."""
        sentinel = torch.full((N, CRITIC_DIM), 7.7)

        class _OverridingPolicy(RolloutPolicy):
            def extra_records(self, obs, extras):
                return {"critic_obs": sentinel}

        rp = _OverridingPolicy(policy=_FakePolicy(), critic=_FakeCritic())
        obs = {"obs": torch.randn(N, OBS_DIM)}
        critic_obs = torch.randn(N, CRITIC_DIM)
        record = rp.act(obs, critic_obs=critic_obs)

        assert torch.allclose(record.extras["critic_obs"], sentinel)
