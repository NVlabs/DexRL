"""PPO with the target-anchored policy surrogates (PPOClipLossWithTarget /
DecoupledPPOLoss) wired via ``policy_surrogate``.

These exercise the losses *through the PPO algorithm* — the target actor
supplies ``log_prob_target`` (forwarded once per update and cached in the
per-sample snapshot). The off-policy data machinery (V-trace, circular replay
buffer) is intentionally out of scope; the data path is vanilla on-policy GAE.
"""
import copy
from pathlib import Path

import pytest
import torch

from dex_rl.algos.losses import DecoupledPPOLoss, PPOClipLoss, PPOClipLossWithTarget
from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from tests.fixtures import make_lstm_policy, make_policy
from tests.helpers import end_rollout, rollout_step

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs" / "cartpole"


# ---------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------

def _base_cfg(obs_dim, action_dim, N, T, **extra):
    cfg = {
        "obs_shape": (obs_dim,),
        "action_shape": (action_dim,),
        "num_envs": N,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        "minibatch_size": N * T,
        "num_epochs": 2,
        "clip_eps": 0.2,
    }
    cfg.update(extra)
    return cfg


def _ppo_with_target_cfg(obs_dim, action_dim, N, T, **extra):
    """A fully-specified ppo_with_target config; ``extra`` overrides any knob."""
    surrogate = dict(policy_surrogate="ppo_with_target", target_tau=0.9,
                     target_update_freq=1, target_ratio_clip=1.0,
                     surrogate_clip="standard")
    surrogate.update(extra)
    return _base_cfg(obs_dim, action_dim, N, T, **surrogate)


def _decoupled_cfg(obs_dim, action_dim, N, T, **extra):
    surrogate = dict(policy_surrogate="decoupled", target_tau=0.9,
                     target_update_freq=1, surrogate_clip="dual_clip",
                     dual_clip_c=3.0, behave_weight_threshold=2.0)
    surrogate.update(extra)
    return _base_cfg(obs_dim, action_dim, N, T, **surrogate)


def _run_ff(algo, obs_dim, N, T, n_updates=3, seed=0):
    """Run rollout + update cycles for a feed-forward policy."""
    torch.manual_seed(seed)
    logs = []
    for _ in range(n_updates):
        obs = {"obs": torch.randn(N, obs_dim)}
        for _ in range(T):
            rollout_step(algo, obs, torch.zeros(algo.num_envs),
                         torch.zeros(algo.num_envs, dtype=torch.bool))
            obs = {"obs": torch.randn(N, obs_dim)}
        end_rollout(algo, obs)
        logs.append(algo.update())
    return logs


def _assert_finite(logs):
    for log in logs:
        for k, v in log.items():
            assert torch.isfinite(torch.tensor(v)), f"{k} not finite: {v}"


# ---------------------------------------------------------------------------
# Construction: the surrogate is selected and the target actor is built
# ---------------------------------------------------------------------------

def test_ppo_with_target_builds_target_and_swaps_loss():
    policy = make_policy(6, 3, hidden_dims=[16, 16])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    algo = PPO(policy, buffer, _ppo_with_target_cfg(6, 3, 2, 4))
    assert algo.target_policy is not None
    assert algo.target_policy is not algo.policy
    assert all(not p.requires_grad for p in algo.target_policy.parameters())
    assert isinstance(algo.losses["policy_loss"], PPOClipLossWithTarget)


def test_decoupled_builds_target_and_swaps_loss():
    policy = make_policy(6, 3, hidden_dims=[16, 16])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    algo = PPO(policy, buffer, _decoupled_cfg(6, 3, 2, 4))
    assert algo.target_policy is not None
    assert isinstance(algo.losses["policy_loss"], DecoupledPPOLoss)


def test_vanilla_ppo_has_no_target():
    policy = make_policy(6, 3, hidden_dims=[16, 16])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    algo = PPO(policy, buffer, _base_cfg(6, 3, 2, 4))
    assert algo.target_policy is None
    assert not algo._use_target
    assert isinstance(algo.losses["policy_loss"], PPOClipLoss)


def test_hardsnap_target_uses_prepass_not_snapshot():
    """target_tau=1 + target_update_freq=1: the target IS the update-start
    policy, so its log-prob is recomputed by the fp32 anchor pre-pass — no
    deepcopy snapshot network is held."""
    policy = make_policy(6, 3, hidden_dims=[16, 16])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    algo = PPO(policy, buffer, _ppo_with_target_cfg(
        6, 3, 2, 4, target_tau=1.0, target_update_freq=1))
    assert algo._target_via_prepass
    assert algo.target_policy is None          # no second network held
    logs = _run_ff(algo, 6, 2, 4, n_updates=2)
    _assert_finite(logs)


def test_prepass_plans_one_epoch_without_drawing_the_next_permutation(monkeypatch):
    """EpochPermutation draws each epoch's permutation lazily, so a pre-pass that
    pulled the first epoch-1 minibatch to notice the boundary would spend one
    extra randperm per update and shift every later seeded permutation. The
    pre-pass plans one epoch: randperm calls per update are num_epochs + 1."""
    N, T, num_epochs = 4, 8, 3
    policy = make_policy(6, 3, hidden_dims=[16, 16])
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    algo = PPO(policy, buffer, _ppo_with_target_cfg(
        6, 3, N, T, target_tau=1.0, target_update_freq=1, num_epochs=num_epochs,
        shuffle_data=True, minibatch_size=16))
    assert algo._target_via_prepass
    real, calls = torch.randperm, []

    def counting_randperm(*args, **kwargs):
        calls.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "randperm", counting_randperm)
    _run_ff(algo, 6, N, T, n_updates=2)
    assert calls == [N * T] * (2 * (num_epochs + 1))


@pytest.mark.parametrize("tau,freq", [(0.9, 1), (1.0, 2)])
def test_lagged_target_keeps_snapshot(tau, freq):
    """A genuinely lagged target — EMA (tau<1) or hard-snap every freq>1
    updates — can't be recomputed from the current policy, so it keeps the
    deepcopy snapshot."""
    policy = make_policy(6, 3, hidden_dims=[16, 16])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    algo = PPO(policy, buffer, _ppo_with_target_cfg(
        6, 3, 2, 4, target_tau=tau, target_update_freq=freq))
    assert not algo._target_via_prepass
    assert algo.target_policy is not None


# ---------------------------------------------------------------------------
# Fail loud: required surrogate knobs must be declared explicitly
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("drop", [
    "target_tau", "target_update_freq", "surrogate_clip", "target_ratio_clip",
])
def test_ppo_with_target_missing_knob_raises(drop):
    policy = make_policy(6, 3, hidden_dims=[16])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    cfg = _ppo_with_target_cfg(6, 3, 2, 4)
    del cfg[drop]
    with pytest.raises(ValueError, match=drop):
        PPO(policy, buffer, cfg)


def test_dual_clip_requires_dual_clip_c():
    policy = make_policy(6, 3, hidden_dims=[16])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    cfg = _ppo_with_target_cfg(6, 3, 2, 4, surrogate_clip="dual_clip")
    # dual_clip_c omitted -> required only under dual_clip -> raises.
    with pytest.raises(ValueError, match="dual_clip_c"):
        PPO(policy, buffer, cfg)


def test_decoupled_missing_behave_weight_threshold_raises():
    policy = make_policy(6, 3, hidden_dims=[16])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    cfg = _decoupled_cfg(6, 3, 2, 4)
    del cfg["behave_weight_threshold"]
    with pytest.raises(ValueError, match="behave_weight_threshold"):
        PPO(policy, buffer, cfg)


def test_decoupled_behave_weight_threshold_may_be_null():
    # null is a valid explicit value (disables the hard mask) — must NOT raise.
    policy = make_policy(6, 3, hidden_dims=[16])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    cfg = _decoupled_cfg(6, 3, 2, 4, behave_weight_threshold=None)
    algo = PPO(policy, buffer, cfg)
    assert algo.behave_weight_threshold is None


def test_bad_policy_surrogate_raises():
    policy = make_policy(6, 3, hidden_dims=[16])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    with pytest.raises(ValueError, match="policy_surrogate"):
        PPO(policy, buffer, _base_cfg(6, 3, 2, 4, policy_surrogate="bogus"))


@pytest.mark.parametrize("tau", [0.0, 1.5, -0.1])
def test_bad_target_tau_raises(tau):
    policy = make_policy(6, 3, hidden_dims=[16])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    with pytest.raises(ValueError, match="target_tau"):
        PPO(policy, buffer, _ppo_with_target_cfg(6, 3, 2, 4, target_tau=tau))


# ---------------------------------------------------------------------------
# Full update: feed-forward
# ---------------------------------------------------------------------------

def test_ppo_with_target_feedforward_trains():
    policy = make_policy(6, 3, hidden_dims=[32, 32])
    buffer = SlotBuffer(horizon=8, slots_per_round=4, device="cpu")
    algo = PPO(policy, buffer, _ppo_with_target_cfg(6, 3, 4, 8, num_epochs=3))
    p0 = next(algo.policy.parameters()).clone()
    logs = _run_ff(algo, 6, 4, 8, n_updates=3)
    _assert_finite(logs)
    for log in logs:
        assert "policy_loss" in log and "value_loss" in log
    assert not torch.allclose(p0, next(algo.policy.parameters())), "policy did not move"


def test_decoupled_feedforward_trains():
    policy = make_policy(6, 3, hidden_dims=[32, 32])
    buffer = SlotBuffer(horizon=8, slots_per_round=4, device="cpu")
    algo = PPO(policy, buffer, _decoupled_cfg(6, 3, 4, 8, num_epochs=3))
    p0 = next(algo.policy.parameters()).clone()
    logs = _run_ff(algo, 6, 4, 8, n_updates=3)
    _assert_finite(logs)
    assert not torch.allclose(p0, next(algo.policy.parameters()))


# ---------------------------------------------------------------------------
# Full update: recurrent (BPTT) — exercises the target forward's RNN seeding
# ---------------------------------------------------------------------------

def test_ppo_with_target_recurrent_trains():
    torch.manual_seed(0)
    N, T, S, obs_dim, action_dim = 4, 8, 4, 6, 3
    policy = make_lstm_policy(obs_dim, action_dim, num_envs=N,
                              lstm_units=16, mlp_units=[8], layer_norm=True)
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    cfg = _ppo_with_target_cfg(obs_dim, action_dim, N, T, num_epochs=2,
                               seq_length=S, normalize_obs=True)
    algo = PPO(policy, buffer, cfg)
    assert algo.seq_length == S  # recurrent policy honoured seq_length

    p0 = next(algo.policy.parameters()).clone()
    logs = []
    for _ in range(3):
        obs = {"obs": torch.randn(N, obs_dim)}
        for _ in range(T):
            rollout_step(algo, obs, torch.zeros(N), torch.zeros(N, dtype=torch.bool))
            obs = {"obs": torch.randn(N, obs_dim)}
        end_rollout(algo, obs)
        logs.append(algo.update())
    _assert_finite(logs)
    assert not torch.allclose(p0, next(algo.policy.parameters()))


def test_target_load_rnn_state_single_state_rnn():
    # Single-state RNNs (GRU) store only `_rnn_actor_0`, so load_rnn_state must
    # load an arity-1 state rather than assume the LSTM (h, c) pair. No GRU
    # encoder block exists yet, so drive the seam the target's log-prob step uses
    # (``target_policy.load_rnn_state``) directly with a GRU-shaped batch and capture
    # what reaches the encoder's set_state.
    N, T, obs_dim, action_dim = 4, 8, 6, 3
    policy = make_lstm_policy(obs_dim, action_dim, num_envs=N,
                              lstm_units=16, mlp_units=[8], layer_norm=True)
    algo = PPO(policy, SlotBuffer(T, N, device="cpu"),
               _ppo_with_target_cfg(obs_dim, action_dim, N, T, seq_length=4))

    recorded = []
    algo.target_policy._actor_encoder.set_state = lambda state: recorded.append(state)

    layers, units = 1, 16
    batch = {"_rnn_actor_0": torch.randn(N, layers, units)}  # no _rnn_actor_1
    algo.target_policy.load_rnn_state(batch)  # must not raise

    assert len(recorded) == 1
    states = recorded[0]
    assert len(states) == 1                        # arity 1 (GRU), not (h, c)
    assert states[0].shape == (layers, N, units)   # permuted to layers-major


# ---------------------------------------------------------------------------
# Consistency: target_tau=1 (hard-snap) reduces to vanilla PPO
# ---------------------------------------------------------------------------

def test_target_tau1_reduces_to_vanilla_ppo():
    # With target_tau=1 the target hard-snaps to the policy at update start, so
    # (on-policy) log_prob_target == log_prob_behavior and the target surrogate is
    # exactly PPOClipLoss. Two algos from the same initial policy fed identical
    # rollouts must land on the same parameters.
    obs_dim, action_dim, N, T = 6, 3, 4, 8
    policy_a = make_policy(obs_dim, action_dim, hidden_dims=[32, 32])
    policy_b = copy.deepcopy(policy_a)

    common = dict(num_epochs=2, normalize_obs=False, normalize_value=False)
    algo_a = PPO(policy_a, SlotBuffer(T, N, device="cpu"),
                 _base_cfg(obs_dim, action_dim, N, T, **common))
    algo_b = PPO(policy_b, SlotBuffer(T, N, device="cpu"),
                 _ppo_with_target_cfg(obs_dim, action_dim, N, T,
                                      target_tau=1.0, target_ratio_clip=1.0,
                                      surrogate_clip="standard", **common))

    logs_a = _run_ff(algo_a, obs_dim, N, T, n_updates=2, seed=7)
    logs_b = _run_ff(algo_b, obs_dim, N, T, n_updates=2, seed=7)

    # policy_loss matches term-by-term...
    for la, lb in zip(logs_a, logs_b):
        assert la["policy_loss"] == pytest.approx(lb["policy_loss"], abs=1e-5)
    # ...and so do the final parameters.
    for pa, pb in zip(algo_a.policy.parameters(), algo_b.policy.parameters()):
        assert torch.allclose(pa, pb, atol=1e-5)


# ---------------------------------------------------------------------------
# EMA target lags the policy across updates
# ---------------------------------------------------------------------------

def test_target_ema_lags_policy():
    obs_dim, action_dim, N, T = 6, 3, 4, 8
    policy = make_policy(obs_dim, action_dim, hidden_dims=[32, 32])
    buffer = SlotBuffer(T, N, device="cpu")
    # tau<1 -> after training the target should differ from the moved policy
    # (it lags) yet also differ from the frozen initial snapshot (it moved).
    algo = PPO(policy, buffer,
               _ppo_with_target_cfg(obs_dim, action_dim, N, T, target_tau=0.5,
                                    normalize_obs=False))
    target_init = next(algo.target_policy.parameters()).clone()
    _run_ff(algo, obs_dim, N, T, n_updates=3)

    policy_p = next(algo.policy.parameters())
    target_p = next(algo.target_policy.parameters())
    assert not torch.allclose(policy_p, target_p), "target should lag the policy"
    assert not torch.allclose(target_p, target_init), "target should have moved (EMA)"


# ---------------------------------------------------------------------------
# Checkpoint round-trip preserves the (lagged) target
# ---------------------------------------------------------------------------

def test_checkpoint_roundtrip_preserves_target():
    obs_dim, action_dim, N, T = 6, 3, 4, 8
    policy = make_policy(obs_dim, action_dim, hidden_dims=[16, 16])
    algo = PPO(policy, SlotBuffer(T, N, device="cpu"),
               _ppo_with_target_cfg(obs_dim, action_dim, N, T, target_tau=0.5,
                                    normalize_obs=False))
    _run_ff(algo, obs_dim, N, T, n_updates=2)
    state = algo.checkpoint_state()
    assert "target_policy" in state

    # Fresh algo (its target starts as a plain copy of the fresh policy);
    # restoring must overwrite it with the saved lagged target.
    policy2 = make_policy(obs_dim, action_dim, hidden_dims=[16, 16])
    algo2 = PPO(policy2, SlotBuffer(T, N, device="cpu"),
                _ppo_with_target_cfg(obs_dim, action_dim, N, T, target_tau=0.5,
                                     normalize_obs=False))
    algo2.restore_checkpoint(state)
    for p1, p2 in zip(algo.target_policy.parameters(),
                      algo2.target_policy.parameters()):
        assert torch.allclose(p1, p2)


# ---------------------------------------------------------------------------
# Config files: the demo YAMLs select the right surrogate + are complete
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fname,surrogate,cls", [
    ("dex_rl_ppo_with_target_cfg.yaml", "ppo_with_target", PPOClipLossWithTarget),
    ("dex_rl_ppo_decoupled_cfg.yaml", "decoupled", DecoupledPPOLoss),
])
def test_demo_config_selects_surrogate(fname, surrogate, cls):
    from neural_blocks.utils.yaml_load import load_yaml
    data = load_yaml(CONFIGS_DIR / fname)
    algo_cfg = dict(data["algo_cfg"])
    assert algo_cfg["policy_surrogate"] == surrogate

    obs_dim, action_dim, N, T = 6, 3, 2, 4
    policy = make_policy(obs_dim, action_dim, hidden_dims=[32, 32])
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    algo_cfg.update({"num_envs": N, "device": "cpu",
                     "minibatch_size": N * T, "num_epochs": 1})
    algo = PPO(policy, buffer, algo_cfg)
    assert algo.target_policy is not None
    assert isinstance(algo.losses["policy_loss"], cls)
