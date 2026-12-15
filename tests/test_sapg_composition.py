import copy

import pytest
import torch

from dex_rl.algos.sapg import SapgPolicy, models

from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.nn.blocks.action_heads.gaussian import GaussianActionHeadBlock
from tests.sapg_fixtures import OBS_DIM, sapg_cfg


def test_legacy_constructor_builds_shared_policy_and_head_without_mutating_input() -> None:
    config = sapg_cfg()["policy"]
    before = copy.deepcopy(config)
    policy = SapgPolicy(config, num_envs=64)
    assert isinstance(policy, ComposedPolicy)
    assert type(policy.action_head) is GaussianActionHeadBlock
    assert set(policy.rnn_components()) == {"actor"}
    assert config == before
    lookups = [
        block
        for block in policy.blocks.values()
        if isinstance(block, models.SapgCoefficientLogStdBlock)
    ]
    assert len(lookups) == 1
    assert not any(name.endswith("action_head.log_std") for name, _ in policy.named_parameters())
    output = policy.predict({"obs": torch.zeros(64, OBS_DIM)})
    assert torch.equal(output["sapg_coefficient"], torch.full((64, 1), 31, dtype=torch.int64))
    assert torch.equal(output["scale"], torch.ones_like(output["scale"]))


def test_conditioning_cannot_be_replaced_with_state_predicted_variance() -> None:
    cfg = sapg_cfg()["policy"]
    cfg["graph"]["action_head_log_std"] = {
        "type": "MLPEncoderBlock",
        "input_dim": OBS_DIM,
        "hidden_dims": [3],
        "activation": "elu",
        "interlayer_norm": False,
        "first_activation": None,
        "inputs": ["obs"],
        "outputs": {"embedding": "action_head_log_std"},
    }
    with pytest.raises(ValueError, match="coefficient table"):
        SapgPolicy(cfg, num_envs=64)




@pytest.mark.parametrize("initial", [float("nan"), float("inf")])
def test_scale_initialization_must_be_finite(initial: float) -> None:
    cfg = sapg_cfg()["policy"]
    cfg["graph"]["action_head_log_std"]["log_std_init"] = initial
    with pytest.raises(ValueError, match="finite"):
        SapgPolicy(cfg, num_envs=64)


def test_scale_lookup_must_read_the_training_coefficient() -> None:
    cfg = sapg_cfg()["policy"]
    cfg["obs_specs"]["other"] = {"shape": [1], "dtype": "int64"}
    cfg["graph"]["action_head_log_std"]["inputs"] = {"coefficient": "other"}
    with pytest.raises(ValueError, match="sapg_coefficient"):
        SapgPolicy(cfg, num_envs=64)
