import math
from copy import deepcopy

import pytest
import torch

from dex_rl.core.policy import OBS_NORMALIZER_MODULE
from dex_rl.utils.checkpoint import value_statistics_keys
from tests.fixtures import fill_replay, make_off_policy, make_ppo
from tests.helpers import end_rollout, rollout_step


def _fill_ppo_rollout(algo, obs_dim: int = 3) -> None:
    obs = {"obs": torch.randn(algo.num_envs, obs_dim)}
    for _ in range(algo.buffer.T):
        rollout_step(algo, obs, torch.zeros(algo.num_envs), torch.zeros(algo.num_envs, dtype=torch.bool))
        obs = {"obs": torch.randn(algo.num_envs, obs_dim)}
    end_rollout(algo, obs)


@pytest.mark.parametrize("factory", [make_ppo, make_off_policy])
def test_validation_is_nonmutating_and_unknown_paths_reject_whole_request(factory):
    algo, policy, _ = factory(3, 2)
    before = deepcopy(algo.checkpoint_state())
    original_clip = algo.max_grad_norm
    with pytest.raises(ValueError, match="n_step"):
        algo.prepare_modification({"max_grad_norm": 2., "n_step": 5})
    assert algo.max_grad_norm == original_clip
    for name, tensor in policy.state_dict().items():
        torch.testing.assert_close(tensor, before["policy"][name])


@pytest.mark.parametrize("factory", [make_ppo, make_off_policy])
def test_weights_only_loads_the_init_policy_ckpt_scope_and_preserves_the_rest(factory):
    """Weights plus obs-normalizer statistics travel; the value normalizer, optimizer,
    counters and storage stay (the ``--init_policy_ckpt`` scope, docs/design_record.md "Two
    checkpoint verbs")."""
    algo, policy, _ = factory(3, 2)
    state = deepcopy(algo.checkpoint_state())
    parameters = dict(policy.named_parameters())
    addresses = {key: p.data_ptr() for key, p in parameters.items()}
    buffers = {key: b.clone() for key, b in policy.named_buffers()}
    # Observation merge baselines are rebuilt by the module loader; value state stays put.
    saved = [k for k in buffers if k in state["policy"]]
    obs_norm = [k for k in saved if k.startswith(f"{OBS_NORMALIZER_MODULE}.")]
    value_norm = value_statistics_keys(policy, saved)
    assert obs_norm or factory is make_ppo   # the off-policy fixture normalizes observations
    for key in parameters:
        state["policy"][key].fill_(.123)
    for key in obs_norm + value_norm:
        state["policy"][key].fill_(7.)
    state["update_count"] = 90
    change = algo.prepare_modification({}, checkpoint=state)
    assert algo.checkpoint_state()["update_count"] == 0
    algo.apply_modification(change)
    for name, param in parameters.items():
        assert param.data_ptr() == addresses[name]
        torch.testing.assert_close(param, torch.full_like(param, .123))
    for name, buf in policy.named_buffers():
        if name.startswith(f"{OBS_NORMALIZER_MODULE}.") and "._synced_" in name:
            continue  # The cross-rank merge regression checks these baselines.
        expected = torch.full_like(buf, 7.) if name in obs_norm else buffers[name]
        torch.testing.assert_close(buf, expected)
    assert algo.checkpoint_state()["update_count"] == 0
    assert algo.checkpoint_state()["optimizer"] == state["optimizer"]


def test_weights_only_requires_the_observation_normalizer_statistics():
    algo, policy, _ = make_off_policy(3, 2)
    state = deepcopy(algo.checkpoint_state())
    stats = [k for k in state["policy"] if k.startswith(f"{OBS_NORMALIZER_MODULE}.")]
    del state["policy"][stats[0]]
    with pytest.raises(ValueError, match="observation-normalizer"):
        algo.prepare_modification({}, checkpoint=state)


def test_bounds_loss_is_removed_at_zero_and_training_continues():
    algo, _, _ = make_ppo(3, 2, num_envs=4, bounds_loss_coef=.1)
    _fill_ppo_rollout(algo)
    algo.update()
    assert algo.losses["bounds_loss"].weight == .1
    algo.apply_modification(algo.prepare_modification({"bounds_loss_coef": 0}))
    assert "bounds_loss" not in algo.losses
    _fill_ppo_rollout(algo)
    assert all(math.isfinite(v) for v in algo.update().values())
    algo.apply_modification(algo.prepare_modification({"bounds_loss_coef": .2}))
    assert algo.losses["bounds_loss"].weight == .2
    _fill_ppo_rollout(algo)
    algo.update()


def test_num_updates_moves_the_linear_ramp_horizon_with_the_budget():
    algo, _, _ = make_ppo(3, 2, lr_scheduler={"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler"}, num_updates=10)
    assert algo.lr_scheduler.num_updates == 10
    algo.apply_modification(algo.prepare_modification({"num_updates": 40}))
    assert algo.num_updates == 40 and algo.lr_scheduler.num_updates == 40
    assert algo._cfg["num_updates"] == 40


def test_num_updates_must_exceed_the_completed_and_frozen_updates():
    algo, _, _ = make_ppo(3, 2, num_updates=10)
    algo._update_count = 6
    with pytest.raises(ValueError, match="must exceed policy_update_after 0 and the 6 completed updates"):
        algo.prepare_modification({"num_updates": 6})
    algo.prepare_modification({"num_updates": 7})


def test_clip_eps_reaches_the_asymmetric_critic():
    from dex_rl.algos.ppo import PPO
    from dex_rl.buffers.slot_buffer import SlotBuffer
    from tests.fixtures import make_critic, make_critic_cfg, make_policy

    policy = make_policy(3, 2, hidden_dims=[32, 32])
    buffer = SlotBuffer(horizon=4, slots_per_round=1, device="cpu")
    cfg = {"obs_shape": (3,), "action_shape": (2,), "critic_obs_shape": (5,), "num_envs": 1,
           "device": "cpu", "minibatch_size": 4, "num_epochs": 1,
           "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
           "lr_scheduler": {"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler"}}
    critic_cfg = make_critic_cfg(5)
    critic_cfg["lr_scheduler"] = {"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler"}
    algo = PPO(policy, buffer, cfg, critic=make_critic(5), critic_cfg=critic_cfg, num_updates=10)
    assert algo.critic.clip_eps == algo.clip_eps and algo.critic.lr_scheduler.num_updates == 10
    algo.apply_modification(algo.prepare_modification({"clip_eps": .15, "num_updates": 30}))
    assert algo.critic.clip_eps == .15 and algo.losses["policy_loss"].clip_eps == .15
    assert algo.lr_scheduler.num_updates == 30 and algo.critic.lr_scheduler.num_updates == 30


def test_max_grad_norm_inf_switches_clipping_off_and_nan_is_refused():
    algo, _, _ = make_off_policy(3, 2)
    algo.apply_modification(algo.prepare_modification({"max_grad_norm": math.inf}))
    assert algo.max_grad_norm == math.inf
    assert all(s.max_grad_norm == math.inf for s in algo.step_runner.optimizer_steps if s.clip)
    with pytest.raises(ValueError, match="max_grad_norm"):
        algo.prepare_modification({"max_grad_norm": math.nan})
    with pytest.raises(ValueError, match="num_epochs"):
        make_ppo(3, 2)[0].prepare_modification({"num_epochs": math.inf})


def test_real_offpolicy_training_continues_after_modification_and_full_restore():
    algo, policy, buffer = make_off_policy(3, 2, 4)
    fill_replay(buffer, 4, 3, 2)
    algo.update()
    saved = deepcopy(algo.checkpoint_state())
    change = algo.prepare_modification({"target.tau": .2, "policy_delay": 3,
                                       "gradient_steps": 1, "max_grad_norm": 2.})
    algo.apply_modification(change)
    assert algo.target_tau == .2 and algo.policy_delay == 3
    assert all(s.max_grad_norm == 2. for s in algo.step_runner.optimizer_steps if s.clip)
    algo.update()
    restore = algo.prepare_modification({}, checkpoint=saved, restore_training_state=True)
    algo.apply_modification(restore)
    assert algo.checkpoint_state()["update_count"] == saved["update_count"]
    assert all(torch.isfinite(torch.tensor(v)) for v in algo.update().values())


def test_loss_objects_change_and_bad_checkpoints_do_not_mutate():
    algo, policy, _ = make_ppo(3, 2)
    algo.apply_modification(algo.prepare_modification({"entropy_coef": .02, "clip_eps": .15}))
    assert algo.losses["entropy_loss"].weight == .02
    assert algo.losses["policy_loss"].clip_eps == .15
    state = deepcopy(algo.checkpoint_state())
    first = next(iter(dict(policy.named_parameters())))
    state["policy"][first] = torch.zeros(999)
    with pytest.raises(ValueError, match="shape"):
        algo.prepare_modification({"entropy_coef": .5}, checkpoint=state)
    assert algo.entropy_coef == .02


def test_full_restore_requires_complete_compatible_state():
    algo, _, _ = make_off_policy(3, 2)
    with pytest.raises(ValueError, match="missing"):
        algo.prepare_modification({}, checkpoint={"policy": {}}, restore_training_state=True)
    with pytest.raises(ValueError, match="checkpoint"):
        algo.prepare_modification({}, restore_training_state=True)


def test_recording_invalidation_preserves_registered_training_state():
    from unittest.mock import Mock

    from dex_rl.core.step_runner import StepRunner

    runner = object.__new__(StepRunner)
    runner._in_gradient_step = False
    runner.compile_mode = None
    runner.mode = Mock()
    runner.optimizer_steps = [object()]
    steps = runner.optimizer_steps
    runner.invalidate_recordings()
    runner.mode.retire.assert_called_once_with()
    assert runner.optimizer_steps is steps
    runner._in_gradient_step = True
    with pytest.raises(RuntimeError):
        runner.invalidate_recordings()
    assert runner.mode.retire.call_count == 1


def test_full_restore_tolerates_another_collector_size_in_the_per_env_return():
    """A live full restore keeps this run's per-env accumulator, as a startup load does."""
    reward = {"enabled": True, "mode": "return_std", "g_max": 10.0}
    donor, _, _ = make_ppo(3, 2, num_envs=4, reward=reward)
    algo, _, _ = make_ppo(3, 2, num_envs=2, reward=reward)
    state = donor.checkpoint_state()
    assert state["reward_normalizer"]["G"].shape != algo.reward_normalizer.G.shape
    algo.apply_modification(algo.prepare_modification({}, checkpoint=state, restore_training_state=True))
    assert tuple(algo.reward_normalizer.G.shape) == (2,)
    bad = deepcopy(state)   # every other statistic stays strict
    key = next(k for k in bad["reward_normalizer"] if k != "G")
    bad["reward_normalizer"][key] = torch.zeros(3, dtype=bad["reward_normalizer"][key].dtype)
    with pytest.raises(ValueError, match=f"reward_normalizer.{key}"):
        algo.prepare_modification({}, checkpoint=bad, restore_training_state=True)


@pytest.mark.parametrize("kind", ["sac", "td3"])
@pytest.mark.parametrize("budget", [4, 5])
def test_off_policy_refuses_exhausted_live_budget(kind, budget):
    algo, _, _ = make_off_policy(3, 2, policy_loss=kind)
    algo._update_count = 5
    with pytest.raises(ValueError, match="num_updates.*completed"):
        algo.prepare_modification({"num_updates": budget})
    algo.prepare_modification({"num_updates": 6})


def test_live_full_restore_tolerates_rnd_collector_size_only():
    from tests.fixtures import make_rnd_cfg

    exploration = make_rnd_cfg(4, predictor_update="first_epoch")
    exploration["reward_normalization"] = {
        "enabled": True, "mode": "return_std", "g_max": 10.0, "clip": None}
    donor = make_ppo(4, 2, num_envs=4, exploration=exploration, obs_keys_shapes={"obs": (4,)})[0]
    target = make_ppo(4, 2, num_envs=2, exploration=exploration, obs_keys_shapes={"obs": (4,)})[0]
    state = donor.checkpoint_state()
    target.apply_modification(target.prepare_modification({}, checkpoint=state, restore_training_state=True))
    assert target.exploration.reward_normalizer.G.shape == (2,)
    bad = deepcopy(state)
    bad["exploration"]["reward_normalizer"]["G"] = torch.zeros(4, dtype=torch.float32)
    with pytest.raises(ValueError, match="exploration.reward_normalizer.G"):
        target.prepare_modification({}, checkpoint=bad, restore_training_state=True)
    bad = deepcopy(state)
    key = next(k for k in bad["exploration"]["reward_normalizer"] if k != "G")
    bad["exploration"]["reward_normalizer"][key] = torch.zeros(3)
    with pytest.raises(ValueError, match="reward_normalizer"):
        target.prepare_modification({}, checkpoint=bad, restore_training_state=True)


def test_live_validation_resizes_a_per_env_buffer_along_its_collector_axis_alone():
    """The per-task return accumulator is ``(num_tasks, num_envs)``: a live restore from another
    collector count passes validation, a checkpoint holding the one-row ``(num_envs,)`` layout or
    another task count is refused by path with both shapes before anything is applied, the same
    rule the normalizer's own loader holds."""
    from dex_rl.core.modification import validate_state

    path = "checkpoint.exploration.reward_normalizer"
    resizable = frozenset({f"{path}.G"})
    current = {"G": torch.zeros(2, 6, dtype=torch.float64)}
    validate_state(current, {"G": torch.zeros(2, 8, dtype=torch.float64)}, path, resizable=resizable)
    with pytest.raises(ValueError, match=r"reward_normalizer\.G: the checkpoint holds shape \(6,\), this run has shape \(2, 6\)"):
        validate_state(current, {"G": torch.zeros(6, dtype=torch.float64)}, path, resizable=resizable)
    with pytest.raises(ValueError, match=r"reward_normalizer\.G: the checkpoint holds shape \(3, 6\)"):
        validate_state(current, {"G": torch.zeros(3, 6, dtype=torch.float64)}, path, resizable=resizable)
    with pytest.raises(ValueError, match="shape or dtype differs"):
        validate_state(current, {"G": torch.zeros(2, 8, dtype=torch.float64)}, path)


