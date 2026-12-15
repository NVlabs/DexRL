"""
Very thorough tests for the PPO + LSTM + asymmetric critic pipeline.

Covers:
- Full recurrent pipeline: rollout → buffer (with RNN/CV states) → compute_returns → update
- GAE with truncation
- Asymmetric critic normalizer updated from raw buffer data
- Sequential minibatch order and shapes
- Multiple updates (no NaNs, policy params change)
- Advantage/return finiteness and shapes
"""

import pytest
import torch

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.utils.batch import window_rollout
from dex_rl.utils.returns import compute_gae
from tests.fixtures import (
    make_lstm_critic, make_policy, make_critic,
)
from tests.helpers import read, end_rollout, rollout_step, fill_rounds


# ---------------------------------------------------------------------------
# Full LSTM + CV pipeline
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mixed_versions", [False, True])
def test_full_lstm_critic_pipeline_two_updates(mixed_versions):
    """Full path: LSTM policy + LSTM asymmetric critic, 2 rollouts, 2 updates; all finite."""
    torch.manual_seed(42)
    T, N, S = (24, 4, 24) if mixed_versions else (8, 4, 4)
    obs_dim, critic_dim, action_dim = 6, 10, 3
    lstm_units, layers = 16, 1

    from tests.fixtures import make_lstm_policy
    policy = make_lstm_policy(
        obs_dim, action_dim,
        num_envs=N, lstm_units=lstm_units, lstm_layers=layers,
        mlp_units=[8], layer_norm=True,
    )

    cv_net = make_lstm_critic(
        critic_dim, num_envs=N,
        lstm_units=12, mlp_units=[8], layer_norm=True, before_mlp=True,
    )

    cfg = {
        "obs_shape": (obs_dim,),
        "action_shape": (action_dim,),
        "critic_obs_shape": (critic_dim,),
        "gamma": 0.99,
        "lam": 0.95,
        "minibatch_size": 32,
        "num_epochs": 2,
        "num_envs": N,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "seq_length": S,
        "value_coef": 0.5,
        "normalization": {"obs": {"enabled": True, "clip": 5.0}, "value": {"enabled": True, "mode": "running", "clip": 5.0, "update_from": "values_and_returns"}, "advantage": {"enabled": True, "scope": "rollout"}},
        "clip_value": True,
    }
    cv_cfg = {
        "normalize_input": True,
        "minibatch_size": 32,
        "num_epochs": 2,
        "clip_value": True,
        "rnn": {"zero_rnn_on_done": True},
        "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}},
    }
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    algo = PPO(policy, buffer, cfg, critic=cv_net, critic_cfg=cv_cfg)
    if mixed_versions:
        state = algo.checkpoint_state()
        state["update_count"] = 2430
        algo.restore_checkpoint(state)

    for _ in range(2):
        obs = {"obs": torch.randn(N, obs_dim)}
        critic_obs = torch.randn(N, critic_dim)
        for step in range(T):
            rollout_step(algo, obs, torch.zeros(algo.num_envs),
                         torch.zeros(algo.num_envs, dtype=torch.bool),
                         critic_obs=critic_obs)
            next_obs = {"obs": torch.randn(N, obs_dim)}
            next_critic = torch.randn(N, critic_dim)
            reward = torch.randn(N) * 0.1
            done = torch.zeros(N, dtype=torch.bool)
            if step == T - 2:
                done[0] = True
            if done.any():
                algo.rollout_policy.reset(done)
            obs = next_obs
            critic_obs = next_critic
        end_rollout(algo, obs, critic_obs)
        if mixed_versions:
            with buffer.acquire() as batch:
                # External collectors may finish their slots on different policy
                # versions. Each slot still has one version for its whole horizon.
                versions = torch.tensor([2430, 2431, 2431, 2432])
                batch.data["_version"] = versions.unsqueeze(0).expand(T, -1).clone()
                logs = algo.train_on(batch)
        else:
            logs = algo.update()

        assert "policy_loss" in logs and "value_loss" in logs
        assert "critic_loss" in logs
        for k in ("approx_kl", "old_approx_kl", "clip_frac",
                  "explained_variance", "value_mse"):
            assert k in logs, f"missing diagnostic {k!r}"
        for k, v in logs.items():
            assert torch.isfinite(torch.tensor(v)), f"{k} not finite: {v}"


def test_gae_truncation_correction():
    """With truncated=1 at last step, advantage uses bootstrap (not zero)."""
    T, N = 4, 2
    buf = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    buf.create_tensor("obs", (3,))
    buf.create_tensor("value", ())
    buf.create_tensor("reward", ())
    buf.create_tensor("done", (), dtype=torch.bool)
    buf.create_tensor("truncated", ())

    gamma, lam = 0.99, 0.95
    fill_rounds(buf, 1, lambda: dict(
            obs=torch.zeros(N, 3),
            value=torch.full((N,), 1.0),
            reward=torch.zeros(N),
            done=torch.zeros(N, dtype=torch.bool),
            truncated=torch.zeros(N),))
    data = read(buf)
    data["truncated"][T - 1] = 1.0
    adv, ret = compute_gae(data["value"], data["reward"],
                           data["done"], torch.full((N,), 2.0), torch.zeros(N), gamma, lam,
                           truncated=data["truncated"] if "truncated" in data else None)
    assert adv.shape == (T, N)
    assert ret.shape == (T, N)
    assert torch.isfinite(adv).all()
    last_adv = adv[T - 1]
    last_ret = ret[T - 1]
    assert last_adv.abs().sum() > 0
    assert last_ret.abs().sum() > 0


def test_critic_normalizer_updated_from_raw_buffer():
    """After update with normalize_input=True, CV normalizer reflects raw buffer data."""
    torch.manual_seed(123)
    N, T, obs_dim, critic_dim, action_dim = 4, 4, 4, 5, 2
    policy = make_policy(obs_dim, action_dim, hidden_dims=[8])
    cv = make_critic(critic_dim, hidden_dims=[16])
    cfg = {
        "obs_shape": (obs_dim,),
        "critic_obs_shape": (critic_dim,),
        "action_shape": (action_dim,),
        "num_envs": N,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "minibatch_size": 16,
        "num_epochs": 1,
    }
    cv_cfg = {
        "normalize_input": True, "minibatch_size": 16, "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}},
    }
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    algo = PPO(policy, buffer, cfg, critic=cv, critic_cfg=cv_cfg)

    mean_raw = torch.randn(critic_dim)
    obs = {"obs": torch.randn(N, obs_dim)}
    for t in range(T):
        critic_raw = mean_raw.unsqueeze(0).expand(N, -1) + torch.randn(N, critic_dim) * 0.1
        rollout_step(algo, obs, torch.zeros(algo.num_envs), torch.zeros(algo.num_envs, dtype=torch.bool),
                     critic_obs=critic_raw)
        obs = {"obs": torch.randn(N, obs_dim)}
    end_rollout(algo, obs, mean_raw.unsqueeze(0).expand(N, -1))

    raw_mean = read(algo.buffer)["critic_obs"].reshape(-1, critic_dim).mean(0).clone()
    algo.update()

    assert algo.critic_obs_normalizer is not None
    norm_mean = algo.critic_obs_normalizer.mean
    norm_var = algo.critic_obs_normalizer.var
    assert torch.isfinite(norm_mean).all()
    assert (norm_var >= 0).all()
    expected_mean = raw_mean.to(dtype=norm_mean.dtype) * (N * T) / (1.0 + N * T)
    assert torch.allclose(norm_mean, expected_mean, atol=1e-4), (
        "CV normalizer mean should match raw buffer mean"
    )


def test_recurrent_minibatches_sequential_order_and_shapes():
    """Sequential order: first batch = first windows; all batches have correct shapes."""
    T, N, S = 12, 4, 4
    buf = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    buf.create_tensor("obs", (5,))
    buf.create_tensor("action", (2,))
    buf.create_tensor("log_prob", ())
    buf.create_tensor("value", ())
    buf.create_tensor("reward", ())
    buf.create_tensor("done", (), dtype=torch.bool)
    buf.create_tensor("_rnn_actor_0", (1, 8))
    buf.create_tensor("_rnn_actor_1", (1, 8))

    fill_rounds(buf, 1, lambda: dict(
            obs=torch.randn(N, 5),
            action=torch.randn(N, 2),
            log_prob=torch.randn(N),
            value=torch.randn(N),
            reward=torch.randn(N),
            done=torch.zeros(N, dtype=torch.bool),
            _rnn_actor_0=torch.randn(N, 1, 8),
            _rnn_actor_1=torch.randn(N, 1, 8),))
    data = read(buf)
    adv, ret = compute_gae(data["value"], data["reward"],
                           data["done"], torch.zeros(N), torch.zeros(N), 0.99, 0.95)

    seqs, rnn_init = window_rollout(read(buf), buf.T, buf.N, S, extra={"advantage": adv, "return": ret})
    num_windows = (T // S) * N
    windows_per_batch = max(16 // S, 1)

    # Manually slice into minibatches
    batches = []
    for i in range(0, num_windows, windows_per_batch):
        mb = {k: v[i:i + windows_per_batch] for k, v in seqs.items()}
        # Add RNN initials transposed to (layers, batch, units)
        for rk, rv in rnn_init.items():
            mb[rk] = rv[i:i + windows_per_batch].permute(1, 0, 2)
        batches.append(mb)

    expected_batches = (num_windows + windows_per_batch - 1) // windows_per_batch
    assert len(batches) == expected_batches

    ref = read(buf)["obs"].permute(1, 0, 2).reshape(num_windows, S, 5)
    first_batch_obs = batches[0]["obs"]
    assert first_batch_obs.shape == (windows_per_batch, S, 5)
    assert torch.allclose(first_batch_obs, ref[:windows_per_batch])
    assert "_rnn_actor_0" in batches[0]
    assert batches[0]["_rnn_actor_0"].shape == (1, windows_per_batch, 8)


def test_three_updates_no_nan_policy_changes():
    """Three rollouts + updates: no NaNs; policy parameters change."""
    torch.manual_seed(0)
    N, T, obs_dim, action_dim = 4, 6, 5, 2
    policy = make_policy(obs_dim, action_dim, hidden_dims=[16, 8])
    cfg = {
        "obs_shape": (obs_dim,),
        "action_shape": (action_dim,),
        "gamma": 0.99,
        "lam": 0.95,
        "minibatch_size": 12,
        "num_epochs": 2,
        "num_envs": N,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    algo = PPO(policy, buffer, cfg)

    params_before = [p.data.clone() for p in policy.parameters()]
    for _ in range(3):
        obs = {"obs": torch.randn(N, obs_dim)}
        for _ in range(T):
            rollout_step(algo, obs, torch.zeros(algo.num_envs), torch.zeros(algo.num_envs, dtype=torch.bool))
            next_obs = {"obs": torch.randn(N, obs_dim)}
            reward = torch.randn(N) * 0.1
            done = torch.zeros(N, dtype=torch.bool)
            obs = next_obs
        end_rollout(algo, obs)
        logs = algo.update()
        for k, v in logs.items():
            assert torch.isfinite(torch.tensor(v)), f"{k} not finite: {v}"

    params_after = [p.data for p in policy.parameters()]
    changed = any(not torch.allclose(a, b) for a, b in zip(params_before, params_after))
    assert changed, "Policy parameters should change after 3 updates"


def test_advantage_return_shapes_and_finiteness_after_compute_returns():
    """After compute_returns, advantage and return have correct shape and are finite."""
    T, N = 5, 3
    buf = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    buf.create_tensor("obs", (2,))
    buf.create_tensor("value", ())
    buf.create_tensor("reward", ())
    buf.create_tensor("done", (), dtype=torch.bool)

    fill_rounds(buf, 1, lambda: dict(
            obs=torch.randn(N, 2),
            value=torch.randn(N),
            reward=torch.randn(N) * 0.1,
            done=torch.zeros(N, dtype=torch.bool),))
    tv = torch.randn(N)
    data = read(buf)
    adv, ret = compute_gae(data["value"], data["reward"],
                           data["done"], tv, torch.zeros(N), 0.99, 0.95)
    assert adv.shape == (T, N)
    assert ret.shape == (T, N)
    assert torch.isfinite(adv).all()
    assert torch.isfinite(ret).all()


def test_recurrent_batch_contains_dones():
    """Recurrent minibatch from PPO has _dones in obs_batch for LSTM."""
    torch.manual_seed(0)
    N, T, S, obs_dim, action_dim = 4, 8, 4, 4, 2
    from tests.fixtures import make_lstm_policy
    policy = make_lstm_policy(
        obs_dim, action_dim,
        num_envs=N, lstm_units=8, mlp_units=[4],
        layer_norm=True,
    )
    cfg = {
        "obs_shape": (obs_dim,),
        "action_shape": (action_dim,),
        "minibatch_size": 16,
        "num_epochs": 1,
        "num_envs": N,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "seq_length": S,
    }
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    algo = PPO(policy, buffer, cfg)

    for _ in range(T):
        rollout_step(algo, {"obs": torch.randn(N, obs_dim)}, torch.zeros(algo.num_envs), torch.zeros(algo.num_envs, dtype=torch.bool))
    end_rollout(algo, {"obs": torch.randn(N, obs_dim)})

    seqs, rnn_init = window_rollout(read(buffer), buffer.T, buffer.N, S)
    # Take first minibatch worth of windows
    windows_per_batch = max(algo.minibatch_size // S, 1)
    batch = {k: v[:windows_per_batch] for k, v in seqs.items()}
    for rk, rv in rnn_init.items():
        batch[rk] = rv[:windows_per_batch].permute(1, 0, 2)
    batch = algo._prepare_batch(batch)
    bus = algo._build_bus(batch)
    # RNN state keys are not in the bus (injected via set_hidden_states).
    # _dones IS in the bus — LSTM reads it via its YAML inputs declaration.
    assert "_dones" in bus
    assert "_rnn_actor_0" not in bus
    assert "obs" in bus
