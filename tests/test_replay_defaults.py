"""Each algorithm owns its replay defaults: a YAML states only what differs, the
constructor writes the resolved block back into ``algo_cfg`` (so snapshots and W&B
show the rules in force), and every shipped YAML resolves to the same rules it
spelled out before the trim."""
import glob
from pathlib import Path

import pytest

import dex_rl  # noqa: F401  registers the algorithms
from dex_rl.algos.dagger.algo import DAgger
from dex_rl.algos.off_policy.algo import OffPolicy
from dex_rl.algos.ppo.algo import PPO
from dex_rl.algos.registry import get_algorithm_class
from dex_rl.buffers import ReplayRules
from neural_blocks.utils.yaml_load import load_yaml

pytestmark = pytest.mark.replay_buffer

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_whole_horizon_defaults_are_the_on_policy_read():
    for cls in (PPO, DAgger):
        assert cls.resolve_replay_config(None) == {
            "retention": "FreeAfterUse", "flow_control": "NoFlowControl", "sampling": "OldestFirst"}
        assert cls.resolve_replay_config({})["sampling"] == "OldestFirst"
        assert cls.PLANNER_DEFAULT == "EpochPermutation"


def test_whole_horizon_sampling_default_follows_the_retention_rule():
    resolved = PPO.resolve_replay_config({"retention": {"type": "KeepKUses", "k": 2}})
    assert resolved["sampling"] == "LeastTrainedFirst"
    assert PPO.resolve_replay_config({"retention": "KeepKUses", "sampling": "OldestFirst"})["sampling"] == "OldestFirst"


def test_off_policy_defaults_are_a_replay_pool_and_intake_has_no_default():
    resolved = OffPolicy.resolve_replay_config({"min_complete_slots": 64})
    assert resolved == {"sampling": "UniformWindows", "retention": "RecycleOldest",
                        "flow_control": "NoFlowControl", "min_complete_slots": 64}
    assert "min_complete_slots" not in OffPolicy.resolve_replay_config(None)
    assert ReplayRules.from_config(resolved).retaining


def test_explicit_keys_win_none_counts_as_omitted_and_unknown_keys_are_refused():
    assert OffPolicy.resolve_replay_config({"sampling": None, "retention": "KeepKUses"})["retention"] == "KeepKUses"
    assert OffPolicy.resolve_replay_config({"sampling": None})["sampling"] == "UniformWindows"
    with pytest.raises(ValueError, match="unknown key"):
        PPO.resolve_replay_config({"warmup": 3})


def test_constructor_writes_the_resolved_rules_and_planner_into_algo_cfg():
    from tests.test_algorithm_buffer_setup import _cfg, make_policy
    cfg = _cfg()
    cfg.pop("replay", None)
    cfg.pop("planner", None)
    algo = PPO(make_policy(3, 2), None, cfg, rollout_horizon=4)
    assert cfg["replay"] == {"retention": "FreeAfterUse", "flow_control": "NoFlowControl", "sampling": "OldestFirst"}
    assert cfg["planner"] == "EpochPermutation"
    assert algo._cfg is cfg                               # the caller's dict IS the saved config


def test_every_shipped_yaml_resolves_to_the_rules_it_used_to_spell():
    """The trim removed only keys equal to the defaults; this pins the effective rules."""
    expected_by_algo = {
        "ppo": {"retention": "FreeAfterUse", "flow_control": "NoFlowControl", "sampling": "OldestFirst"},
        "dagger": {"retention": "FreeAfterUse", "flow_control": "NoFlowControl", "sampling": "OldestFirst"},
        "sac": {"sampling": "UniformWindows", "retention": "RecycleOldest", "flow_control": "NoFlowControl"},
        "td3": {"sampling": "UniformWindows", "retention": "RecycleOldest", "flow_control": "NoFlowControl"},
    }
    from tests.test_per_task_configs import ALL_CONFIG_PATHS
    seen = 0
    for path in ALL_CONFIG_PATHS:                       # includes the 10 _logical / _trailing variants
        d = load_yaml(path) or {}                       # the repo loader: resolves _include
        assert "algorithm" in d and "algo_cfg" in d, path
        cls = get_algorithm_class(d["algorithm"])
        replay = dict(d["algo_cfg"].get("replay") or {})
        assert not ({"sampling", "retention", "flow_control"} & set(replay)) or replay != cls.REPLAY_DEFAULTS, \
            f"{path} restates the defaults"
        resolved = cls.resolve_replay_config(replay)
        expected = dict(expected_by_algo[d["algorithm"]])
        if d["algorithm"] in ("sac", "td3"):
            assert isinstance(resolved.get("min_complete_slots"), int), f"{path}: SAC/TD3 must state min_complete_slots"
            expected["min_complete_slots"] = resolved["min_complete_slots"]
        assert resolved == expected, path
        seen += 1
    # The count pins the corpus itself: a yaml the glob stopped finding would otherwise pass by
    # absence. Update it when a shipped yaml is added or removed.
    assert seen == len(ALL_CONFIG_PATHS) == 36


def test_training_run_config_carries_the_resolved_rules_for_every_snapshot():
    """dextrah's agent_cfg.yaml and dex-scale's W&B config are taken from the run
    config before any algorithm exists, so the config resolves the block itself."""
    from dex_rl.config import TrainingRunConfig
    exp = TrainingRunConfig(algorithm="ppo", algo_cfg={"replay": {"retention": {"type": "KeepKUses", "k": 2}}})
    assert exp.to_dict()["algo_cfg"]["replay"] == {"retention": {"type": "KeepKUses", "k": 2}, "flow_control": "NoFlowControl", "sampling": "LeastTrainedFirst"}
    assert exp.to_dict()["algo_cfg"]["planner"] == "EpochPermutation"
    sac = TrainingRunConfig(algorithm="sac", algo_cfg={"replay": {"min_complete_slots": 8}})
    assert sac.algo_cfg["replay"]["retention"] == "RecycleOldest" and "planner" not in sac.algo_cfg
