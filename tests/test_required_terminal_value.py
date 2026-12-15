"""``terminal_value`` is rollout-computed and read verbatim for GAE.

The bootstrap value for GAE (value of the horizon-end ``obs[T]``) is computed
on the rollout side with the live LSTM state and stored in
``buffer["terminal_value"]``. The learner reads that slot directly — never
recomputes, which would use the learner's mutated critic state (the
f4a4108 regression: stale bootstrap → outlier advantage → KL spike).

Pinned here:
  - ``terminal_value`` is a declared (``per_timestep=False``) spec, so every
    buffer reserves the slot;
  - the collector populates it during rollout;
  - the learner update reads the slot, with no recompute path.
"""
from __future__ import annotations

import inspect

import pytest
import torch

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from tests.fixtures import make_policy, DummyCritic
from tests.helpers import read, rollout_step, end_rollout


def _make_ppo(num_envs=4, horizon=4, obs_dim=4, action_dim=2, critic=False):
    policy = make_policy(obs_dim, action_dim, hidden_dims=[16])
    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu")
    cfg = {
        "obs_shape": (obs_dim,), "action_shape": (action_dim,),
        "num_envs": num_envs, "device": "cpu",
        "minibatch_size": num_envs * horizon, "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    pc_net = DummyCritic(5) if critic else None
    pc_cfg = {
        "minibatch_size": num_envs * horizon, "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [5], "dtype": "float32"}},
    } if critic else None
    if critic:
        cfg["critic_obs_shape"] = (5,)
    return PPO(policy, buffer, cfg, critic=pc_net, critic_cfg=pc_cfg)


def test_ppo_declares_terminal_value_spec():
    """Declared per_timestep=False so every buffer reserves the slot."""
    specs = _make_ppo(critic=True).algo_tensor_specs()
    tv = next((s for s in specs if s.name == "terminal_value"), None)
    assert tv is not None, "PPO.algo_tensor_specs() must declare 'terminal_value'"
    assert getattr(tv, "per_timestep", True) is False, "one bootstrap per env, not per step"


def test_local_rollout_populates_terminal_value_in_buffer():
    """A full rollout leaves terminal_value populated and finite."""
    algo = _make_ppo(num_envs=4, horizon=4)
    obs = {"obs": torch.randn(4, 4)}
    for _ in range(4):
        rollout_step(algo, obs, torch.zeros(4), torch.zeros(4, dtype=torch.bool))
    end_rollout(algo, obs)

    data = read(algo.buffer)
    assert "terminal_value" in data, "rollout left no 'terminal_value' in the buffer"
    assert torch.isfinite(data["terminal_value"]).all()


def test_update_reads_terminal_value_without_recompute():
    """GAE reads the rollout slot verbatim; no learner-side recompute
    (estimate_value) may creep back into the update path."""
    src = inspect.getsource(PPO.train_on)
    assert 'data["terminal_value"]' in src, "update must read the rollout terminal_value slot"
    assert "estimate_value" not in src, "learner must not recompute terminal_value (stale state)"
