"""Environment-resolved algorithms declare storage before a host attaches it."""

from copy import deepcopy

import pytest
import torch

from dex_rl.algos.dagger.algo import DAgger
from dex_rl.algos.off_policy.algo import OffPolicy
from dex_rl.algos.ppo.algo import PPO
from dex_rl.buffers import ReplayRules, SlotBuffer
from dex_rl.buffers.sampling import OldestFirst, UniformWindows
from dex_rl.core.types import TensorSpec
from tests.fixtures import (
    make_lstm_policy,
    make_off_policy_algo_cfg,
    make_policy,
    make_q_critic_cfg,
)

pytestmark = pytest.mark.replay_buffer


def _cfg() -> dict:
    return {
        "obs_shape": (3,),
        "action_shape": (2,),
        "num_envs": 2,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "num_epochs": 1,
        "minibatch_size": 8,
    }


@pytest.mark.parametrize("algorithm", [PPO, DAgger])
def test_declaration_before_binding_matches_direct_construction(algorithm: type) -> None:
    policy = make_policy(3, 2, num_envs=2)
    direct_buffer = SlotBuffer(4, 2)
    direct = algorithm(deepcopy(policy), direct_buffer, _cfg())
    deferred = algorithm(deepcopy(policy), None, _cfg(), rollout_horizon=4)

    assert deferred.buffer is None
    assert deferred.tensor_specs() == direct.tensor_specs()
    assert deferred.consumer_granularity == "slot"
    assert deferred.min_draw_span == 0
    buffer = SlotBuffer(4, 2)
    deferred.bind_buffer(buffer)
    assert deferred.buffer is buffer
    assert isinstance(deferred.sampling, OldestFirst)
    assert buffer.declared_keys == direct_buffer.declared_keys
    assert buffer.declared_batch_keys == direct_buffer.declared_batch_keys
    for name in buffer.timestep_keys:
        torch.testing.assert_close(buffer._tensors[name], direct_buffer._tensors[name])


def test_recurrent_declarations_preserve_subclass_hook_before_binding() -> None:
    class ExtraPPO(PPO):
        def algo_tensor_specs(self) -> list[TensorSpec]:
            return super().algo_tensor_specs() + [TensorSpec("extra", (5,))]

    cfg = _cfg()
    cfg["seq_length"] = 2
    algo = ExtraPPO(make_lstm_policy(3, 2, num_envs=2), None, cfg, rollout_horizon=8)
    declared = {spec.name: spec for spec in algo.tensor_specs()}
    recurrent = [spec for key, spec in declared.items() if key.startswith("_rnn_")]
    assert recurrent
    assert all(spec.time_steps == 4 for spec in recurrent)
    assert declared["extra"].shape == (5,)
    algo.bind_buffer(SlotBuffer(8, 2))
    assert "extra" in algo.buffer.declared_keys


@pytest.mark.parametrize("mode", ["default", "logical", "trailing"])
def test_off_policy_declares_selective_context_before_storage(mode: str) -> None:
    policy = make_policy(
        3,
        2,
        num_envs=2,
        value_head=False,
        sigma_mode="predicted_diagonal",
        squash="tanh",
        action_bounds=[-1.0, 1.0],
    )
    cfg = make_off_policy_algo_cfg(3, 2, 2, n_step=3)
    algo = OffPolicy(
        policy,
        None,
        cfg,
        q_critic_cfg=make_q_critic_cfg(5, 2, obs_key="critic_obs"),
        rollout_horizon=4,
    )
    assert algo.buffer is None
    assert algo.consumer_granularity == "window"
    assert algo.min_draw_span == 4
    assert isinstance(algo.sampling, UniformWindows)
    specs = algo.tensor_specs(mode)
    tails = {spec.name: spec.trailing_steps for spec in specs if spec.trailing_steps}
    expected = {
        "obs": 3,
        "critic_obs": 3,
        "reward": 2,
        "terminated": 2,
        "truncated": 2,
    }
    assert tails == (expected if mode == "trailing" else {})
    buffer = SlotBuffer(
        4,
        2,
        capacity_slots=32,
        min_complete_slots=2,
        window_mode=mode,
        replay_rules=ReplayRules.from_config({"retention": "RecycleOldest"}),
    )
    algo.bind_buffer(buffer)
    assert algo.buffer is buffer
    assert buffer.trailing_steps == tails
    assert algo.tensor_specs(mode) == specs
    assert not any(spec.trailing_steps for spec in algo.tensor_specs())


def test_binding_is_single_use_and_preserves_declared_horizon() -> None:
    algo = PPO(make_policy(3, 2), None, _cfg(), rollout_horizon=4)
    with pytest.raises(ValueError, match="horizon"):
        algo.bind_buffer(SlotBuffer(8, 2))
    assert algo.buffer is None
    assert algo.rollout_horizon == 4
    buffer = SlotBuffer(4, 2)
    algo.bind_buffer(buffer)
    with pytest.raises(RuntimeError, match="already bound"):
        algo.bind_buffer(SlotBuffer(4, 2))
    assert algo.buffer is buffer


def test_invalid_composition_does_not_bind_buffer() -> None:
    algo = PPO(make_policy(3, 2), None, _cfg(), rollout_horizon=4)
    buffer = SlotBuffer(4, 2, min_complete_slots=2)
    with pytest.raises(ValueError, match="min_complete_slots"):
        algo.bind_buffer(buffer)
    assert algo.buffer is None


def test_storage_free_construction_requires_explicit_geometry() -> None:
    with pytest.raises(ValueError, match="rollout_horizon"):
        PPO(make_policy(3, 2), None, _cfg())
    with pytest.raises(ValueError, match="horizon"):
        PPO(make_policy(3, 2), SlotBuffer(4, 2), _cfg(), rollout_horizon=8)


def test_whole_horizon_algorithm_rejects_window_layouts_before_allocation() -> None:
    algo = PPO(make_policy(3, 2), None, _cfg(), rollout_horizon=4)
    for mode in ("logical", "trailing", "unknown"):
        with pytest.raises(ValueError, match="window_mode"):
            algo.tensor_specs(mode)
