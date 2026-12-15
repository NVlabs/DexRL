"""``${state_obs_dim}`` resolution for multi-modal students.

Legacy rule: every policy obs key not in ``algo_cfg.vision_obs_keys``.
Explicit rule: the top-level ``state_obs_keys`` list, for policies whose
non-state keys are not all vision keys (a tactile map with its own encoder
would otherwise be folded into the trunk width).
"""

import pytest

from dex_rl.config import TrainingRunConfig
from dex_rl.utils.env import EnvInfo
from tests.fixtures import _action_head_cfg

SHAPES = {
    "img": (3, 8, 8),
    "tactile": (5, 6, 6),
    "anchor": (5, 3),
    "joint_pos": (29,),
    "fk_pos": (7,),
}
OBS_KEYS = list(SHAPES)


def _cfg(**top_level) -> dict:
    # DAgger is the algorithm that reads ``algo_cfg.vision_obs_keys``; PPO
    # refuses the key at config construction.
    return {
        "algorithm": "dagger",
        "action_dim": "???",
        "state_obs_dim": "???",
        "policy": {
            "obs_specs": {k: "???" for k in OBS_KEYS},
            "graph": {
                "encoder": {
                    "type": "MLPEncoderBlock",
                    "inputs": ["joint_pos", "fk_pos"],
                    "outputs": {"embedding": "emb"},
                    "input_dim": "${state_obs_dim}",
                    "hidden_dims": [16],
                    "activation": "elu",
                },
                "action_head": _action_head_cfg(
                    16, 4, "free", None, None, "none", None, False, 0.0
                ),
            },
        },
        "algo_cfg": {"num_updates": 1, "vision_obs_keys": ["img"]},
        "obs_groups": {"obs": OBS_KEYS, "states": []},
        "evaluation": {"enabled": False},
        **top_level,
    }


def _env_info(shapes: dict | None = None) -> EnvInfo:
    shapes = SHAPES if shapes is None else shapes
    return EnvInfo(
        obs_dim=sum(int(_prod(s)) for s in shapes.values()),
        action_dim=4,
        obs_groups={"obs": OBS_KEYS, "states": []},
        obs_space_shapes=shapes,
    )


def _resolve_exp(exp: TrainingRunConfig, shapes: dict | None = None) -> dict:
    exp.set_env_info(_env_info(shapes))
    exp.resolve_env_info()
    return exp.policy


def _resolve(cfg: dict) -> dict:
    return _resolve_exp(TrainingRunConfig.from_yaml(cfg))


def _from_dex_rl_cfg(cfg: dict) -> TrainingRunConfig:
    return TrainingRunConfig.from_dex_rl_cfg(
        cfg, task_id="Isaac-Test", algorithm="dagger", num_envs=2, device="cpu"
    )


def _prod(shape) -> int:
    dim = 1
    for extent in shape:
        dim *= int(extent)
    return dim


def test_legacy_rule_counts_every_non_vision_key():
    policy = _resolve(_cfg())
    assert policy["graph"]["encoder"]["input_dim"] == _prod(SHAPES["tactile"]) + 15 + 29 + 7


def test_state_obs_keys_sum_only_the_listed_keys():
    policy = _resolve(_cfg(state_obs_keys=["joint_pos", "fk_pos"]))
    assert policy["graph"]["encoder"]["input_dim"] == 36


def test_state_obs_keys_apply_without_vision_keys():
    cfg = _cfg(state_obs_keys=["joint_pos", "fk_pos"])
    del cfg["algo_cfg"]["vision_obs_keys"]
    assert _resolve(cfg)["graph"]["encoder"]["input_dim"] == 36


def test_state_obs_keys_outside_the_policy_group_raise():
    with pytest.raises(ValueError, match="not in obs_groups.obs"):
        _resolve(_cfg(state_obs_keys=["joint_pos", "object_pos"]))


def test_state_obs_keys_must_be_a_non_empty_list():
    with pytest.raises(ValueError, match="non-empty list"):
        _resolve(_cfg(state_obs_keys=[]))


def test_state_obs_keys_entries_must_be_key_names():
    # A nested list (a stray "- - joint_pos" in YAML) is unhashable; it must
    # surface as the configuration error, not a TypeError from the repeat check.
    with pytest.raises(ValueError, match=r"key names \(str\)"):
        _resolve(_cfg(state_obs_keys=["joint_pos", ["fk_pos"]]))


def test_state_obs_keys_must_be_distinct():
    # A repeated key would be summed twice while the graph's concat consumes
    # it once, sizing the trunk wrong.
    with pytest.raises(ValueError, match=r"more than once.*joint_pos"):
        _resolve(_cfg(state_obs_keys=["joint_pos", "joint_pos", "fk_pos"]))


def test_every_constructor_reads_state_obs_keys():
    # A declared field: the gym-spec path, the generic dict path and the file
    # path build the same network from the same dict.
    keys = ["joint_pos", "fk_pos"]
    for build in (TrainingRunConfig.from_yaml, TrainingRunConfig.from_yaml_dict, _from_dex_rl_cfg):
        exp = build(_cfg(state_obs_keys=keys))
        assert exp.state_obs_keys == keys
        assert _resolve_exp(exp)["graph"]["encoder"]["input_dim"] == 36


def test_to_dict_records_state_obs_keys():
    listed = TrainingRunConfig.from_yaml(_cfg(state_obs_keys=["joint_pos"])).to_dict()
    assert listed["state_obs_keys"] == ["joint_pos"]
    assert TrainingRunConfig.from_yaml(_cfg()).to_dict()["state_obs_keys"] is None


def test_graph_can_reference_state_obs_keys():
    # ``inputs: ${state_obs_keys}`` keeps the wiring and the width on one list.
    cfg = _cfg(state_obs_keys=["joint_pos", "fk_pos"])
    cfg["policy"]["graph"]["encoder"]["inputs"] = "${state_obs_keys}"
    encoder = _resolve(cfg)["graph"]["encoder"]
    assert encoder["inputs"] == ["joint_pos", "fk_pos"]
    assert encoder["input_dim"] == 36


def test_state_obs_keys_without_an_env_shape_raise():
    shapes = {k: v for k, v in SHAPES.items() if k != "fk_pos"}
    exp = TrainingRunConfig.from_yaml(_cfg(state_obs_keys=["joint_pos", "fk_pos"]))
    with pytest.raises(ValueError, match="has no env shape"):
        _resolve_exp(exp, shapes)


def test_state_obs_keys_null_selects_the_complement_rule():
    # ``null`` is what a recorded run config writes for an undeclared list, so a
    # reload of a legacy snapshot must land on the legacy rule.
    legacy = _resolve(_cfg())["graph"]["encoder"]["input_dim"]
    assert _resolve(_cfg(state_obs_keys=None))["graph"]["encoder"]["input_dim"] == legacy
    snapshot = TrainingRunConfig.from_yaml(_cfg()).to_dict()
    assert snapshot["state_obs_keys"] is None
    reloaded = TrainingRunConfig.from_yaml(
        {**_cfg(), **{"state_obs_keys": snapshot["state_obs_keys"]}}
    )
    assert _resolve_exp(reloaded)["graph"]["encoder"]["input_dim"] == legacy


def test_state_obs_dim_placeholder_without_a_rule_raises():
    cfg = _cfg()
    del cfg["algo_cfg"]["vision_obs_keys"]
    with pytest.raises(ValueError, match="needs state_obs_keys or algo_cfg.vision_obs_keys"):
        _resolve(cfg)
