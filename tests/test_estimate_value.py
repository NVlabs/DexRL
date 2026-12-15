"""RolloutPolicy.estimate_value — horizon-end bootstrap value for GAE.

Computed rollout-side; routes to the critic when present (rebuilding
critic_obs from its obs_keys when not pre-built), else the policy value head.
"""
import pytest
import torch
import torch.nn as nn

from dex_rl.core.rollout_policy import RolloutPolicy

OBS_DIM, CRITIC_DIM, ACTION_DIM, N = 5, 7, 3, 4


class _Policy(nn.Module):
    SENTINEL = -42.0

    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(OBS_DIM, 8)
        self.is_recurrent = False
        self.action_head = None
        self.value_normalizer = None

    def predict(self, obs: dict):
        return {"value": torch.full((obs["obs"].shape[0],), self.SENTINEL)}

    def rnn_components(self):
        return {}

    def get_state(self):
        return None

    def set_state(self, state):
        assert state is None


class _Critic(nn.Module):
    SENTINEL = 99.0

    def __init__(self, obs_keys=("critic_state",)):
        super().__init__()
        self.obs_keys = list(obs_keys)
        self.additional_obs_keys = []

    def estimate(self, critic_obs, value_normalizer=None):
        return torch.full((critic_obs.shape[0],), self.SENTINEL)

    def get_hidden_states(self):
        return None


def _rp(priv=False, obs_keys=("critic_state",)):
    return RolloutPolicy(policy=_Policy(),
                         critic=_Critic(obs_keys) if priv else None)


def test_critic_with_prebuilt_critic_obs():
    v = _rp(priv=True).estimate_value({"obs": torch.randn(N, OBS_DIM)},
                                      torch.randn(N, CRITIC_DIM))
    assert torch.allclose(v, torch.full((N,), _Critic.SENTINEL))


def test_critic_rebuilds_from_obs_keys():
    v = _rp(priv=True).estimate_value(
        {"obs": torch.randn(N, OBS_DIM), "critic_state": torch.randn(N, CRITIC_DIM)})
    assert torch.allclose(v, torch.full((N,), _Critic.SENTINEL))


def test_critic_takes_precedence_over_policy_head():
    v = _rp(priv=True).estimate_value({"obs": torch.randn(N, OBS_DIM)},
                                      torch.randn(N, CRITIC_DIM))
    assert torch.allclose(v, torch.full((N,), _Critic.SENTINEL))
    assert not torch.allclose(v, torch.full((N,), _Policy.SENTINEL))


def test_no_critic_uses_policy_head():
    v = _rp().estimate_value({"obs": torch.randn(N, OBS_DIM)})
    assert torch.allclose(v, torch.full((N,), _Policy.SENTINEL))


def test_flat_obs_wraps_to_dict():
    v = _rp().estimate_value(torch.randn(N, OBS_DIM))
    assert torch.allclose(v, torch.full((N,), _Policy.SENTINEL))


def test_critic_source_keys_exclude_separate_conditioning_inputs():
    critic = _Critic(("critic_state", "coefficient"))
    critic.additional_obs_keys = ["coefficient"]
    seen = {}

    def estimate(critic_obs, value_normalizer=None, *, inputs=None):
        seen["critic_obs"] = critic_obs
        seen["coefficient"] = inputs["coefficient"]
        return torch.full((N,), critic.SENTINEL)

    critic.estimate = estimate
    rp = RolloutPolicy(policy=_Policy(), critic=critic)
    obs = {"obs": torch.randn(N, OBS_DIM),
           "critic_state": torch.randn(N, CRITIC_DIM),
           "coefficient": torch.full((N, 1), 50.0)}
    assert rp.critic_obs_keys == ["critic_state"]
    rp.estimate_value(obs)
    torch.testing.assert_close(seen["critic_obs"], obs["critic_state"])
    torch.testing.assert_close(seen["coefficient"], obs["coefficient"])


# ── the boundary frame: transformed once by the caller, consumed as given ───────────────────────
class _Recording(_Policy):
    def __init__(self):
        super().__init__()
        self.seen = []

    def predict(self, obs: dict):
        self.seen.append(obs["obs"].clone())
        return super().predict(obs)


class _Marking(RolloutPolicy):
    """A transform that marks frames (stands in for augmentation / uint8 parity / code injection)."""
    MARK = 100.0

    def transform_obs(self, obs):
        return {**obs, "obs": obs["obs"] + self.MARK}


def test_estimate_value_consumes_the_frame_as_given_and_exposes_it_as_last_obs():
    """The caller hands estimate_value the boundary frame it already transformed; the bootstrap consumes
    exactly that frame (no second transform) and last_obs is it."""
    pol = _Recording()
    rp = _Marking(policy=pol, critic=None)
    raw = {"obs": torch.zeros(N, OBS_DIM)}
    boundary = rp.transform_obs(raw)
    rp.estimate_value(boundary)
    assert torch.equal(pol.seen[-1], torch.full((N, OBS_DIM), _Marking.MARK))     # the frame as transformed once
    assert rp.last_obs is boundary                                                # last_obs = the frame consumed
    rp.estimate_value(raw)
    assert torch.equal(pol.seen[-1], raw["obs"])                                  # a raw frame is NOT transformed here
    assert rp.last_obs is raw


def test_local_collector_stores_and_bootstraps_the_transformed_boundary_frame():
    """The collector's terminal_<key> and terminal_value use ONE transformed boundary frame (not the raw env obs)."""
    from dex_rl.collectors.local import LocalCollector
    from tests.fixtures import make_ppo
    num_envs, horizon, obs_dim = 2, 3, 4
    algo, policy, buffer = make_ppo(obs_dim, action_dim=2, num_envs=num_envs, horizon=horizon)

    class _Env:
        num_envs = 2

        def __init__(self):
            self.t = 0

        def reset(self):
            self.t = 0
            return {"obs": torch.zeros(num_envs, obs_dim)}, {}

        def step(self, action):
            self.t += 1
            return ({"obs": torch.full((num_envs, obs_dim), float(self.t))}, torch.zeros(num_envs),
                    torch.zeros(num_envs, dtype=torch.bool), torch.zeros(num_envs, dtype=torch.bool), {})

        def close(self):
            pass

    seen = []
    orig_predict = policy.predict

    def recording_predict(obs, *a, **k):
        seen.append(obs["obs"].clone())
        return orig_predict(obs, *a, **k)
    policy.predict = recording_predict
    rp = _Marking(policy=policy, critic=None)
    collector = LocalCollector(_Env(), policy=rp, buffer=buffer, rollout_horizon=horizon, num_envs=num_envs)
    next(iter(collector))
    final = torch.full((num_envs, obs_dim), float(horizon) + _Marking.MARK)
    assert torch.equal(seen[-1], final)                   # the bootstrap (the last predict) saw the transformed boundary frame
    assert torch.equal(rp.last_obs["obs"], final)         # and last_obs is that frame, for hosts that store terminal_<key> from it
    assert all(torch.equal(s, torch.full((num_envs, obs_dim), float(i) + _Marking.MARK)) for i, s in enumerate(seen[:horizon]))


def test_sapg_boundary_frame_carries_the_coefficient_once_and_estimate_value_does_not_transform():
    """The collector transforms the boundary frame once (the SAPG transform injects sapg_coefficient);
    SapgRolloutPolicy.estimate_value consumes that frame without calling transform_obs again."""
    from dex_rl.algos.sapg.algo import SapgRolloutPolicy
    from dex_rl.algos.sapg.ladder import build_ladder
    ladder = build_ladder(num_envs=N, block_size=2, entropy_coefficient_scale=0.0)
    rp = SapgRolloutPolicy(_Policy(), _Critic(), ladder)
    calls = []
    transform = rp.transform_obs
    rp.transform_obs = lambda obs: calls.append(1) or transform(obs)
    boundary = rp.transform_obs({"obs": torch.zeros(N, OBS_DIM)})
    assert torch.equal(boundary["sapg_coefficient"], ladder.local_block_ids.unsqueeze(-1))
    v = rp.estimate_value(boundary, torch.randn(N, CRITIC_DIM))
    assert len(calls) == 1 and rp.last_obs is boundary                            # one transform, in the caller
    assert torch.allclose(v, torch.full((N,), _Critic.SENTINEL))
    import pytest
    with pytest.raises(ValueError, match="privileged critic observations"):
        rp.estimate_value(boundary)


def _cloned(state):
    return None if state is None else [t.clone() for t in state]


def _same(before, after):
    return before is None and after is None or all(torch.equal(b, a) for b, a in zip(before, after))


def test_estimate_value_leaves_recurrent_actor_and_critic_state_unchanged_and_is_repeatable():
    """On a recurrent actor + recurrent critic the bootstrap over the transformed boundary frame leaves
    both hidden states exactly as the rollout left them and returns the same value when called again."""
    from dex_rl.algos.ppo import PPO
    from dex_rl.buffers.slot_buffer import SlotBuffer
    from tests.fixtures import make_lstm_critic, make_lstm_policy
    policy = make_lstm_policy(OBS_DIM, ACTION_DIM, num_envs=N, lstm_units=8)
    cfg = {"obs_shape": (OBS_DIM,), "action_shape": (ACTION_DIM,), "critic_obs_shape": (CRITIC_DIM,), "num_envs": N,
           "device": "cpu", "minibatch_size": N * 2, "num_epochs": 1, "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4}}
    critic_cfg = {"optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
                  "obs_specs": {"critic_obs": {"shape": [CRITIC_DIM], "dtype": "float32"}}}
    algo = PPO(policy, SlotBuffer(horizon=2, slots_per_round=N, device="cpu"), cfg,
               critic=make_lstm_critic(CRITIC_DIM, num_envs=N, lstm_units=8), critic_cfg=critic_cfg)
    critic = algo.critic                                                           # the wrapped recurrent critic
    rp = _Marking(policy=policy, critic=critic)
    obs = {"obs": torch.randn(N, OBS_DIM)}
    rp.act(rp.transform_obs(obs), torch.randn(N, CRITIC_DIM))                      # advance both RNNs once
    actor_before, critic_before = _cloned(policy.get_hidden_states()), _cloned(critic.get_hidden_states())
    actor_storage = [state.data_ptr() for state in policy.get_hidden_states()]
    boundary = rp.transform_obs({"obs": torch.randn(N, OBS_DIM)})
    critic_obs = torch.randn(N, CRITIC_DIM)
    first = rp.estimate_value(boundary, critic_obs)
    second = rp.estimate_value(boundary, critic_obs)
    assert torch.equal(first, second) and first.shape == (N,)
    assert _same(actor_before, policy.get_hidden_states()) and _same(critic_before, critic.get_hidden_states())
    # A separate critic never forwards the actor, so its state need not be copied or rebound.
    assert actor_storage == [state.data_ptr() for state in policy.get_hidden_states()]
    assert rp.last_obs is boundary


def test_critic_bootstrap_restores_recurrent_state_when_estimation_raises() -> None:
    class RaisingCritic(_Critic):
        def __init__(self) -> None:
            super().__init__()
            self.state = (torch.ones(1, N, 8), torch.full((1, N, 8), 2.0))

        def get_hidden_states(self) -> tuple[torch.Tensor, torch.Tensor]:
            return self.state

        def set_hidden_states(self, h: torch.Tensor, c: torch.Tensor) -> None:
            self.state = (h, c)

        def estimate(
            self, critic_obs: torch.Tensor, value_normalizer: nn.Module | None = None
        ) -> torch.Tensor:
            for state in self.state:
                state.add_(3.0)
            raise RuntimeError("critic forward failed")

    critic = RaisingCritic()
    before = _cloned(critic.get_hidden_states())
    rp = RolloutPolicy(policy=_Policy(), critic=critic)
    boundary = {"obs": torch.randn(N, OBS_DIM)}
    with pytest.raises(RuntimeError, match="critic forward failed"):
        rp.estimate_value(boundary, torch.randn(N, CRITIC_DIM))
    assert _same(before, critic.get_hidden_states())
    assert rp.last_obs is boundary


def test_estimate_value_snapshots_the_recurrent_state_once_through_get_state():
    """The whole-policy ``get_state`` / ``set_state`` round trip already carries every stateful
    block's recurrent state, so the bootstrap takes no second snapshot of the same hidden states
    through ``get_hidden_states``; the state still comes out exactly as it went in."""
    from tests.fixtures import make_lstm_policy
    policy = make_lstm_policy(OBS_DIM, ACTION_DIM, num_envs=N, lstm_units=8)
    rp = RolloutPolicy(policy=policy, critic=None)
    obs = {"obs": torch.randn(N, OBS_DIM)}
    rp.act(obs)
    before = {k: [t.clone() for t in v] for k, v in policy.get_state().items()}
    calls = {"get_state": 0, "set_state": 0, "get_hidden_states": 0, "get_critic_hidden_states": 0,
             "set_hidden_states": 0, "set_critic_hidden_states": 0}

    def counted(name, method):
        def call(*args, **kwargs):
            calls[name] += 1
            return method(*args, **kwargs)
        return call

    for name in calls:
        setattr(policy, name, counted(name, getattr(policy, name)))
    rp.estimate_value(obs)
    assert calls == {"get_state": 1, "set_state": 1, "get_hidden_states": 0, "get_critic_hidden_states": 0,
                     "set_hidden_states": 0, "set_critic_hidden_states": 0}
    after = policy.get_state()
    assert set(before) == set(after)
    assert all(torch.equal(b, a) for k in before for b, a in zip(before[k], after[k]))
