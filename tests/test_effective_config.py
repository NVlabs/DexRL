"""``exp.algo_cfg`` is the effective config: the algorithm fills it in place.

``save_metadata`` writes ``exp.to_dict()`` to ``dex_rl_exp.yaml`` and W&B; that
snapshot is only worth having if it holds the resolved defaults, not the thinner
YAML. PPO once rebuilt its config as a new dict, so the caller's ``algo_cfg``
gained nothing while OffPolicy's backfill kept working — two algorithms
disagreeing about what a run records.
"""
from __future__ import annotations

from dex_rl.algos.ppo import PPO
from dex_rl.algos.ppo.config import TARGET_SURROGATE_KNOBS
from dex_rl.buffers import SlotBuffer
from tests.fixtures import apply_lr_cfg, apply_norm_cfg, make_policy


def _cfg(num_envs=2):
    cfg = {"obs_shape": (4,), "action_shape": (2,), "num_envs": num_envs, "device": "cpu",
           "minibatch_size": 8, "num_epochs": 1}
    overrides = {}
    num_updates = apply_lr_cfg(cfg, overrides)
    apply_norm_cfg(cfg, overrides)
    return cfg, num_updates


def test_ppo_fills_the_callers_algo_cfg_in_place():
    cfg, num_updates = _cfg()
    before = set(cfg)
    algo = PPO(make_policy(4, 2), SlotBuffer(horizon=4, slots_per_round=2, device="cpu"),
               cfg, num_updates=num_updates)
    assert algo._cfg is cfg                                    # the caller's dict IS the record
    gained = set(cfg) - before
    assert {"gamma", "clip_eps", "policy_surrogate", "amp_dtype", "nan_guard"} <= gained
    assert cfg["gamma"] == algo.gamma and cfg["amp_dtype"] == "fp16"
    # the target-surrogate knobs stay absent under a plain surrogate: their
    # presence is meaningful (absent -> raise when a target surrogate is picked)
    assert not (gained & TARGET_SURROGATE_KNOBS), gained & TARGET_SURROGATE_KNOBS


def test_explicit_values_are_never_overwritten():
    cfg, num_updates = _cfg()
    cfg["gamma"] = 0.123
    PPO(make_policy(4, 2), SlotBuffer(horizon=4, slots_per_round=2, device="cpu"),
        cfg, num_updates=num_updates)
    assert cfg["gamma"] == 0.123
