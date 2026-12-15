import math

import pytest

from dex_rl.algos.off_policy import OffPolicy
from dex_rl.buffers import ReplayRules, SlotBuffer
from dex_rl.models.policies.composed import ComposedPolicy
from tests.fixtures import (
    fill_replay,
    make_off_policy_algo_cfg,
    make_policy_cfg,
    make_q_critic_cfg,
    make_shared_trunk_q_critic_cfg,
)


def make_conditioned_sac(*, detach_shared: bool = False) -> OffPolicy:
    cfg = make_policy_cfg(5, 2, hidden_dims=[8], value_head=False, squash="tanh")
    head = cfg["graph"]["action_head"]
    head["sigma_mode"] = "external_diagonal"
    head["inputs"]["log_std"] = "provided_log_std"
    head["predict_inputs"]["log_std"] = "provided_log_std"
    cfg["graph"] = {
        "encoder": cfg["graph"]["encoder"],
        "scale_provider": {
            "type": "MLPHeadBlock",
            "input_dim": 8,
            "output_dim": 2,
            "hidden_dims": [],
            "activation": "elu",
            "inputs": {"emb": "emb"},
            "outputs": {"prediction": "provided_log_std"},
        },
        "action_head": head,
    }
    policy = ComposedPolicy(cfg, num_envs=4)
    replay = {"retention": "RecycleOldest", "min_complete_slots": 1}
    buffer = SlotBuffer(
        horizon=4,
        slots_per_round=4,
        capacity_slots=16,
        device="cpu",
        min_complete_slots=1,
        replay_rules=ReplayRules.from_config(replay),
    )
    algorithm = make_off_policy_algo_cfg(5, 2, 4, replay=replay, batch_size=8, gradient_steps=1)
    critic = make_q_critic_cfg(5, 2, hidden_dims=[8])
    if detach_shared:
        critic = make_shared_trunk_q_critic_cfg(8, 2, hidden_dims=[8], detach=True)
    return OffPolicy(policy, buffer, algorithm, q_critic_cfg=critic)


def test_sac_reconstructs_the_distribution_with_external_scale() -> None:
    algo = make_conditioned_sac()
    fill_replay(algo.buffer, 4, 5, 2, rows=8)
    result = algo.update()
    assert result and all(math.isfinite(value) for value in result.values())
    algo.close()


def test_external_scale_cannot_bypass_detached_shared_trunk_contract() -> None:
    with pytest.raises(ValueError, match="conditioning.*detach"):
        make_conditioned_sac(detach_shared=True)
