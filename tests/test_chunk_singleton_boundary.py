"""Public action and auxiliary boundaries preserve ordinary vector events."""

import copy

import pytest
import torch

from dex_rl.models.policies.composed import ComposedPolicy
from tests.fixtures import make_policy_cfg


@pytest.mark.parametrize("chunk_size", [1, 3])
def test_auxiliary_validation_accepts_list_outputs_without_mutating_head(chunk_size: int) -> None:
    cfg = make_policy_cfg(3, 2, hidden_dims=[8])
    cfg["graph"]["action_head"]["action_chunk_size"] = chunk_size
    cfg["graph"] = {
        "concat": {"type": "ConcatBlock", "inputs": ["obs"], "outputs": ["combined"]},
        **cfg["graph"],
    }
    cfg["graph"]["encoder"]["inputs"] = ["combined"]
    shape = (3,) if chunk_size == 1 else (chunk_size, 3)
    cfg["graph"]["aux"] = {
        "type": "MLPHeadBlock",
        "inputs": {"emb": "emb"},
        "outputs": {"prediction": "prediction"},
        "input_dim": 8,
        "output_shape": shape,
        "hidden_dims": [],
        "activation": "elu",
    }
    policy = ComposedPolicy(cfg)
    head_config = copy.deepcopy(policy.blocks["aux"].cfg)
    policy.configure_auxiliary_predictions(("prediction",), chunk_size)
    assert policy.blocks["aux"].cfg == head_config
    assert policy.predict_bus_specs["prediction"].shape == shape
    assert policy.predict({"obs": torch.zeros(2, 3)})["prediction"].shape == (2, *shape)


def test_single_action_auxiliary_producer_can_be_a_generic_block() -> None:
    cfg = make_policy_cfg(3, 2)
    cfg["graph"] = {
        "aux": {"type": "ConcatBlock", "inputs": ["obs"], "outputs": ["prediction"]},
        **cfg["graph"],
    }
    policy = ComposedPolicy(cfg)
    policy.configure_auxiliary_predictions(("prediction",), 1)
    assert policy.predict_bus_specs["prediction"].shape == (3,)


@pytest.mark.parametrize("sigma_mode", ["free", "predicted_full"])
def test_single_action_masked_statistics_keep_batch_rows(sigma_mode: str) -> None:
    cfg = make_policy_cfg(3, 2, sigma_mode=sigma_mode)
    policy = ComposedPolicy(cfg)
    head = policy.action_head
    output = policy.predict({"obs": torch.zeros(3, 3)})
    params = {spec.name: output[spec.name] for spec in head.dist_param_specs}
    valid = torch.tensor([True, False, True])
    scored = head.action_statistics_from_params(params, output["action"], valid)
    assert scored["log_prob"].shape == (3,)
    torch.testing.assert_close(scored["log_prob"], torch.where(valid, output["log_prob"], 0.0))
    kl = head.kl_from_params(params, params, valid)
    torch.testing.assert_close(kl, torch.zeros(3))
