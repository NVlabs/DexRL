"""PPO's opt-in NaN guard (config ``nan_guard``, default off).

Replaces the kl_vs_behavior runaway guard, which over-killed on a soft signal
(a run at kl_vs_behavior=13.9 with a still-finite checkpoint). The NaN guard
fires only on a hard non-finite training metric, and only when explicitly
enabled — backward_step already skips non-finite-grad steps, so by default a
transient spike rides through instead of killing the run.
"""
import pytest
import torch

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from tests.fixtures import make_policy
from tests.helpers import end_rollout, rollout_step


def _run_update(nan_guard: bool, inject_nan: bool, seed: int = 0):
    obs_dim, action_dim, N, T = 4, 2, 4, 8
    torch.manual_seed(seed)
    policy = make_policy(obs_dim, action_dim)
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    cfg = {
        "obs_shape": (obs_dim,), "action_shape": (action_dim,),
        "num_envs": N, "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-2},
        "minibatch_size": N * T, "num_epochs": 2, "nan_guard": nan_guard,
    }
    algo = PPO(policy, buffer, cfg)
    if inject_nan:
        # value_mse is a reported metric, not part of the objective, so poisoning
        # the one ValueLoss hands back leaves the loss and its backward intact.
        value_loss = algo.losses["value_loss"]
        original = value_loss.compute

        def poisoned(**kw):
            loss, metrics = original(**kw)
            return loss, {**metrics, "value_mse": torch.tensor(float("nan"))}

        value_loss.compute = poisoned
    obs = {"obs": torch.randn(N, obs_dim)}
    for _ in range(T):
        rollout_step(algo, obs, torch.zeros(N), torch.zeros(N, dtype=torch.bool))
        obs = {"obs": torch.randn(N, obs_dim)}
    end_rollout(algo, obs)
    return algo.update()


def test_guard_on_raises_on_nonfinite_metric():
    with pytest.raises(RuntimeError, match="non-finite"):
        _run_update(nan_guard=True, inject_nan=True)


def test_off_by_default_rides_through_a_nan_metric():
    # Same injected NaN, guard off (the default) → no raise; the run continues.
    log = _run_update(nan_guard=False, inject_nan=True)
    assert log is not None


def test_guard_on_allows_a_healthy_update():
    log = _run_update(nan_guard=True, inject_nan=False)
    assert "value_mse" in log and log["value_mse"] == log["value_mse"]  # finite
