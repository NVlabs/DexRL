"""Tests for algo_cfg.policy_update_after — the PPO critic warm-up phase.

For the first N updates only the critic trains; the policy, its
optimizer, and its obs-normalizer stats stay untouched so a warm-started
behaviour (--init_policy_ckpt) survives until the critic can supply usable
advantages.
"""
import copy

import pytest
import torch

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from tests.fixtures import make_critic, make_critic_cfg, make_policy, make_rnd_cfg
from tests.helpers import end_rollout, rollout_step

NUM_ENVS = 4
HORIZON = 4
OBS_DIM = 5
CRITIC_DIM = 7
ACTION_DIM = 2


def _make_algo(policy_update_after: int, lr_scheduler: dict | None = None,
               with_critic: bool = True, **overrides) -> PPO:
    policy = make_policy(OBS_DIM, ACTION_DIM, hidden_dims=[16, 16])
    cv = make_critic(CRITIC_DIM) if with_critic else None
    cfg = {
        "obs_shape": (OBS_DIM,),
        "critic_obs_shape": (CRITIC_DIM,) if with_critic else None,
        "action_shape": (ACTION_DIM,),
        "num_envs": NUM_ENVS,
        "device": "cpu",
        "minibatch_size": NUM_ENVS * HORIZON,
        "num_epochs": 1,
        "num_updates": 10,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "lr_scheduler": lr_scheduler,
        "policy_update_after": policy_update_after,
        "normalization": {"obs": {"enabled": True, "clip": 5.0}},
    }
    cfg.update(overrides)
    cv_cfg = None
    if with_critic:
        cv_cfg = make_critic_cfg(CRITIC_DIM)
        cv_cfg.update({"minibatch_size": NUM_ENVS * HORIZON, "num_epochs": 1,
                       "normalize_input": True})
    buffer = SlotBuffer(horizon=HORIZON, slots_per_round=NUM_ENVS,
                        device="cpu")
    return PPO(policy, buffer, cfg, critic=cv, critic_cfg=cv_cfg)


def _run_one_update(algo: PPO) -> dict:
    obs = {"obs": torch.randn(NUM_ENVS, OBS_DIM)}
    for _ in range(HORIZON):
        critic_obs = torch.randn(NUM_ENVS, CRITIC_DIM)
        rollout_step(algo, obs, torch.randn(NUM_ENVS),
                     torch.zeros(NUM_ENVS, dtype=torch.bool),
                     critic_obs=critic_obs)
        obs = {"obs": torch.randn(NUM_ENVS, OBS_DIM)}
    end_rollout(algo, obs, torch.randn(NUM_ENVS, CRITIC_DIM))
    return algo.update()


def _policy_state(algo: PPO) -> dict:
    return copy.deepcopy(algo.policy.state_dict())


def _states_equal(a: dict, b: dict) -> bool:
    return all(torch.equal(a[k], b[k]) for k in a)


def test_frozen_phase_leaves_policy_untouched_then_trains():
    torch.manual_seed(0)
    algo = _make_algo(policy_update_after=2)

    before = _policy_state(algo)
    logs = _run_one_update(algo)
    assert logs["Train/policy_frozen"] == 1.0
    assert "critic_loss" in logs
    # Policy weights AND obs-normalizer stats (submodules of the policy
    # state dict) are untouched during the frozen phase.
    assert _states_equal(before, _policy_state(algo))
    assert not algo.optimizer.state, "policy optimizer must not step while frozen"

    logs = _run_one_update(algo)
    assert logs["Train/policy_frozen"] == 1.0
    assert _states_equal(before, _policy_state(algo))

    logs = _run_one_update(algo)
    assert logs["Train/policy_frozen"] == 0.0
    assert not _states_equal(before, _policy_state(algo))
    assert algo.optimizer.state, "policy optimizer must step after the phase"


def test_frozen_phase_counts_updates_and_trains_critic():
    torch.manual_seed(1)
    algo = _make_algo(policy_update_after=1)
    critic_before = copy.deepcopy(algo.critic.graph.state_dict())

    logs = _run_one_update(algo)
    assert algo._update_count == 1
    assert torch.isfinite(torch.tensor(logs["critic_loss"]))
    critic_after = algo.critic.graph.state_dict()
    assert not _states_equal(critic_before, critic_after), \
        "the critic must train during the frozen phase"


def test_frozen_phase_steps_per_update_lr_schedule():
    torch.manual_seed(2)
    algo = _make_algo(
        policy_update_after=1,
        lr_scheduler={"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler",
                      "lr_min": 0.0},
    )
    lr_before = algo.optimizer.param_groups[0]["lr"]
    logs = _run_one_update(algo)
    assert logs["lr"] < lr_before, \
        "linear LR schedule must advance during the frozen phase"


def test_policy_update_after_requires_a_critic():
    with pytest.raises(ValueError, match="requires a critic"):
        _make_algo(policy_update_after=1, with_critic=False)


def test_negative_policy_update_after_raises():
    with pytest.raises(ValueError, match="policy_update_after"):
        _make_algo(policy_update_after=-1)


def test_policy_update_after_must_leave_policy_updates():
    # _make_algo budgets num_updates=10: a warm-up that long (or longer) would
    # train only the critic for the whole run and exit 0.
    with pytest.raises(ValueError, match="below num_updates"):
        _make_algo(policy_update_after=10)
    assert _make_algo(policy_update_after=9).policy_update_after == 9


def test_resume_past_phase_skips_freeze():
    torch.manual_seed(3)
    algo = _make_algo(policy_update_after=2)
    algo.restore_checkpoint({"update_count": 2})  # resume past the phase
    before = _policy_state(algo)
    logs = _run_one_update(algo)
    assert logs["Train/policy_frozen"] == 0.0
    assert not _states_equal(before, _policy_state(algo))


def test_nan_guard_covers_the_frozen_phase():
    """A diverging critic during warm-up must trip nan_guard like any other
    non-finite training metric — the frozen phase shares the update tail."""
    torch.manual_seed(4)
    algo = _make_algo(policy_update_after=1, nan_guard=True)
    for p in algo.critic.graph.parameters():
        p.data.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="nan_guard"):
        _run_one_update(algo)


def test_policy_update_after_rejects_exploration():
    """The exploration predictor only trains inside the policy epoch loop the
    warm-up skips, so the combination is refused at construction."""
    with pytest.raises(ValueError, match="policy_update_after > 0 is not supported"):
        _make_algo(policy_update_after=1,
                   exploration=make_rnd_cfg(OBS_DIM),
                   obs_keys_shapes={"obs": (OBS_DIM,)})


def test_exploration_without_warm_up_still_constructs():
    # Control for the guard above: the same exploration cfg is valid on its
    # own, so the rejection is the combination, not the cfg.
    algo = _make_algo(policy_update_after=0,
                      exploration=make_rnd_cfg(OBS_DIM),
                      obs_keys_shapes={"obs": (OBS_DIM,)})
    assert algo.exploration is not None
