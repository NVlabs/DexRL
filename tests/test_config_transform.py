from __future__ import annotations

import pytest

from dex_rl.utils.dex_rl_cfg import (
    apply_dex_rl_config_transform,
    apply_dex_rl_overrides,
)


def derive_placement(config: dict) -> None:
    organization = config["vision_organization"]
    config.setdefault("policy", {})["derived_organization"] = organization
    config.setdefault("env", {})["derived_organization"] = organization


def replace_config(config: dict) -> dict:
    return dict(config)


def test_project_transform_runs_after_each_override_pass() -> None:
    config = {
        "_config_transform": "tests.test_config_transform:derive_placement",
        "vision_organization": "frozen",
        "policy": {},
        "env": {},
    }
    apply_dex_rl_config_transform(config)
    assert config["policy"]["derived_organization"] == "frozen"
    assert config["env"]["derived_organization"] == "frozen"

    apply_dex_rl_overrides(config, ["vision_organization=half_frozen"])
    assert config["policy"]["derived_organization"] == "half_frozen"
    assert config["env"]["derived_organization"] == "half_frozen"


@pytest.mark.parametrize(
    "target",
    [
        "missing_separator",
        ":function",
        "module:",
    ],
)
def test_project_transform_rejects_invalid_targets(target: str) -> None:
    with pytest.raises(ValueError, match="_config_transform|Invalid"):
        apply_dex_rl_config_transform({"_config_transform": target})


def test_project_transform_cannot_replace_shared_config_mapping() -> None:
    with pytest.raises(TypeError, match="must mutate"):
        apply_dex_rl_config_transform(
            {"_config_transform": "tests.test_config_transform:replace_config"}
        )


@pytest.mark.parametrize("token", ["privileged_critic.minibatch_size=24576", "asymmetric_critic.optimizer.lr=1e-3"])
def test_a_renamed_section_prefix_raises_instead_of_dropping_the_override(token) -> None:
    """The block is ``critic`` now. An override still spelling the old prefix
    used to fall through the section pass as an unknown namespace — the
    YAML's minibatch stayed in force and the critic silently trained at the
    wrong size. It names the new prefix instead."""
    cfg = {"algorithm": "ppo", "algo_cfg": {}, "critic": {"minibatch_size": 16384}}
    with pytest.raises(ValueError, match=r"was renamed to 'critic' — write critic\."):
        apply_dex_rl_overrides(cfg, [token])
    assert cfg["critic"]["minibatch_size"] == 16384
    apply_dex_rl_overrides(cfg, ["critic.minibatch_size=24576"])
    assert cfg["critic"]["minibatch_size"] == 24576
