import re

import pytest

from dex_rl.utils.normalization import ADVANTAGE_EPS, parse_normalization_cfg


def test_absent_block_all_off():
    n = parse_normalization_cfg({})
    assert n["normalize_obs"] is False
    assert n["normalize_value"] is False
    assert n["normalize_advantage"] is False          # advantage opts in like the rest
    assert n["reward"] == {}                            # no default_reward_cfg
    assert n["obs_clip"] is None and n["value_clip"] is None
    assert n["value_update_from"] is None and n["advantage_scope"] is None
    assert n["advantage_eps"] == ADVANTAGE_EPS


def test_reward_block_is_a_closed_key_set():
    """A key ``normalization.reward`` does not take is refused by name rather than dropped, which
    would train under the remaining keys' normalization without notice."""
    with pytest.raises(ValueError, match=r"normalization\.reward has unknown key\(s\) \['per_task'\]"):
        parse_normalization_cfg({"normalization": {"reward": {
            "enabled": True, "mode": "return_std", "g_max": 8.0,
            "per_task": {"key": "context", "kind": "onehot", "num_tasks": 4}}}})
    n = parse_normalization_cfg({"normalization": {"reward": {"enabled": True, "mode": "scalar", "scale": 0.5}}})
    assert n["reward"] == {"enabled": True, "mode": "scalar", "scale": 0.5}


@pytest.mark.parametrize("key", ["gamma", "eps"])
def test_reward_block_removed_fields_keep_their_guidance(key):
    """The parser checks the reward keys before ``RewardNormalizer.from_config`` sees them, so
    the removed fields must get their own message there, not the generic unknown-key one."""
    message = rf"algo_cfg\.normalization\.reward has removed field\(s\) \['{key}'\]"
    with pytest.raises(ValueError, match=message):
        parse_normalization_cfg({"normalization": {"reward": {
            "enabled": True, "mode": "return_std", "g_max": 8.0, key: 0.9}}})


def test_full_block_parsed():
    n = parse_normalization_cfg({"normalization": {
        "obs": {"enabled": True, "clip": 3.0, "ignore_keys": ["depth"]},
        "reward": {"enabled": True, "mode": "return_std", "g_max": 8.0},
        "value": {"enabled": True, "mode": "running", "clip": 4.0, "update_from": "returns"},
        "advantage": {"enabled": True, "scope": "minibatch", "cross_rank": True},
    }})
    assert n["normalize_obs"] and n["obs_clip"] == 3.0 and n["ignore_keys_normalize"] == ["depth"]
    assert n["reward"] == {"enabled": True, "mode": "return_std", "g_max": 8.0}
    assert n["normalize_value"] and n["value_clip"] == 4.0 and n["value_update_from"] == "returns"
    assert n["normalize_advantage"] and n["advantage_scope"] == "minibatch"
    assert n["advantage_cross_rank"] is True and n["advantage_eps"] == ADVANTAGE_EPS


def test_disabled_blocks_are_off():
    n = parse_normalization_cfg({"normalization": {
        "obs": {"enabled": False},
        "value": {"enabled": False},
        "advantage": {"enabled": False},
    }})
    assert n["normalize_obs"] is False
    assert n["normalize_value"] is False
    assert n["normalize_advantage"] is False


def test_clip_null_passes_through():
    n = parse_normalization_cfg({"normalization": {
        "obs": {"enabled": True, "clip": None},
        "value": {"enabled": True, "mode": "running", "clip": None, "update_from": "returns"}}})
    assert n["obs_clip"] is None and n["value_clip"] is None


@pytest.mark.parametrize("block", [
    {"obs": {"enabled": True}},                                                  # obs clip required
    {"value": {"enabled": True, "clip": 1.0, "update_from": "returns"}},          # value mode required
    {"value": {"enabled": True, "mode": "running", "update_from": "returns"}},    # value clip required
    {"value": {"enabled": True, "mode": "running", "clip": 1.0}},                 # value update_from required
    {"value": {"enabled": True, "mode": "bogus", "clip": 1.0, "update_from": "returns"}},   # bad mode
    {"value": {"enabled": True, "mode": "running", "clip": 1.0, "update_from": "bad"}},     # bad update_from
    {"advantage": {"enabled": True}},                                            # scope required
    {"advantage": {"enabled": True, "scope": "bad"}},                            # bad scope
    {"advantage": {"enabled": True, "scope": "rollout", "eps": 1e-6}},           # eps no longer configurable
])
def test_invalid_values_raise(block):
    with pytest.raises(ValueError):
        parse_normalization_cfg({"normalization": block})


def test_value_and_advantage_blocks_are_closed_and_record_their_defaults():
    """A misspelled key raises instead of silently leaving a field at its default; the advantage
    default is written back so the run config records it."""
    raw = {"normalization": {"value": {"enabled": True, "mode": "running", "clip": 5.0, "update_from": "values_and_returns"},
                             "advantage": {"enabled": True, "scope": "rollout"}}}
    parse_normalization_cfg(raw)
    assert raw["normalization"]["advantage"]["group_by"] == "pooled"
    with pytest.raises(ValueError, match="unknown key"):
        parse_normalization_cfg({"normalization": {"value": {**raw["normalization"]["value"], "clipp": 5.0}}})
    with pytest.raises(ValueError, match="unknown key"):
        parse_normalization_cfg({"normalization": {"advantage": {"enabled": True, "scope": "rollout", "groupby": "pooled"}}})


@pytest.mark.parametrize("block, where, key", [
    ({"rewards": {"enabled": True}}, "algo_cfg.normalization", "rewards"),
    ({"obs": {"enabled": True, "clip": 5.0, "clipp": 10.0}}, "algo_cfg.normalization.obs", "clipp"),
    # a misspelled switch would leave the sub-block off
    ({"obs": {"enabeld": True, "clip": 5.0}}, "algo_cfg.normalization.obs", "enabeld"),
    # judged whether or not the sub-block is enabled
    ({"obs": {"enabled": False, "ignore_key": ["depth"]}}, "algo_cfg.normalization.obs", "ignore_key"),
    ({"value": {"enabled": False, "update_form": "returns"}}, "algo_cfg.normalization.value", "update_form"),
    ({"advantage": {"enabeld": True, "scope": "rollout"}}, "algo_cfg.normalization.advantage", "enabeld"),
    ({"reward": {"enabeld": True, "mode": "scalar", "scale": 0.1}}, "algo_cfg.normalization.reward", "enabeld"),
])
def test_unknown_keys_raise_naming_the_block(block, where, key):
    with pytest.raises(ValueError, match=rf"^{re.escape(where)} has unknown key\(s\) \['{key}'\]; it takes "):
        parse_normalization_cfg({"normalization": block})


def test_unknown_key_message_lists_the_keys_taken_there():
    with pytest.raises(ValueError) as e:
        parse_normalization_cfg({"normalization": {"obs": {"enabled": True, "clip": 5.0, "clipp": 10.0}}})
    assert str(e.value) == ("algo_cfg.normalization.obs has unknown key(s) ['clipp']; "
                            "it takes ['enabled', 'clip', 'ignore_keys']")


def test_a_yaml_bool_key_is_named_rather_than_failing_to_sort():
    """YAML 1.1 reads a bare ``on:`` key as ``True``; the message must still sort it with str keys."""
    with pytest.raises(ValueError, match=r"has unknown key\(s\) \[True, 'clipp'\]"):
        parse_normalization_cfg({"normalization": {"obs": {"enabled": True, "clip": 5.0, True: 1, "clipp": 2}}})


def test_advantage_group_by_needs_an_enabled_advantage_block():
    """``group_by`` on a disabled advantage block is refused: it would describe a standardization
    that never runs."""
    with pytest.raises(ValueError, match=r"advantage\.group_by is set but advantage normalization is not enabled"):
        parse_normalization_cfg({"normalization": {"advantage": {"enabled": False, "group_by": "pooled"}}})
