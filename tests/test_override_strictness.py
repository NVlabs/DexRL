"""An override that cannot take effect raises; nothing is dropped silently.

``apply_dex_rl_overrides`` used to let a bare key the YAML did not spell, or a
prefix that was not a section of the YAML, no-op without a word — which is how
a typo'd knob and a block of stale ``agent.params.*`` tokens shipped. The
membership test is one pure function, ``unknown_overrides``, that dex_scale
calls on the same dict before forwarding, so both hosts judge identically.
Leaves below a known section are deliberately NOT judged here (class 3, an
interim printed notice; the readers' required-or-raise migration owns it).
"""
from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

import dex_rl  # noqa: F401 — registers the dexrl: include scheme
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.dex_rl_cfg import (
    RUN_CONFIG_TOP_LEVEL_KEYS,
    apply_dex_rl_overrides,
    apply_overrides,
    unknown_overrides,
)
from neural_blocks.utils.yaml_load import load_yaml

REPO = Path(__file__).resolve().parents[1]
# Match the construction corpus: buffer_*.yaml files are nested includes,
# exercised through the runnable configs that load them.
CONFIGS = sorted((REPO / "configs").glob("*/dex_rl_*.yaml"))


def _ppo_shaped() -> dict:
    return {"algorithm": "ppo", "rollout_horizon": 16, "clip_actions": 1.0,
            "algo_cfg": {"optimizer": {"lr": 3e-4}, "seq_length": 1},
            "policy": {"obs_specs": {}}, "buffer": {"learner_read": "zero_copy"}}


# ── the raises, each naming the offending token ─────────────────────────────

def test_bare_key_the_yaml_does_not_spell_is_a_task_override():
    """A bare ``key=value`` dex-rl does not own belongs to the task's own parser (Isaac
    Lab's ``physics=NAME``): recorded verbatim under ``task_overrides``, later tokens
    replacing an earlier one with the same key, never set as a dex-rl scalar."""
    cfg = _ppo_shaped()
    apply_dex_rl_overrides(cfg, ["physics=newton_mjwarp", "renderer=isaacsim_rtx", "physics=physx"])
    assert cfg["task_overrides"] == ["physics=physx", "renderer=isaacsim_rtx"]
    assert "physics" not in cfg and "renderer" not in cfg
    assert unknown_overrides(_ppo_shaped(), ["physics=physx"]) == []


def test_typoed_prefix_raises():
    with pytest.raises(ValueError, match=r"\['algocfg.optimizer.lr=1e-3'\]"):
        apply_dex_rl_overrides(_ppo_shaped(), ["algocfg.optimizer.lr=1e-3"])


@pytest.mark.parametrize("token", ["q_critic.num_critics=3", "critic.minibatch_size=8",
                                   "obs_groups.obs=[a]", "embedding.dim=4"])
def test_a_section_the_yaml_does_not_spell_raises_even_when_it_is_a_default_prefix(token):
    cfg = _ppo_shaped()
    assert token.split(".")[0] not in cfg
    with pytest.raises(ValueError, match=re.escape(token)):
        apply_dex_rl_overrides(cfg, [token])


def test_bare_token_naming_a_section_raises():
    with pytest.raises(ValueError, match=r"\['algo_cfg=1'\]"):
        apply_dex_rl_overrides(_ppo_shaped(), ["algo_cfg=1"])


def test_a_missing_block_is_created_silently_and_the_algorithm_refuses_a_typo(capsys):
    """``algo_cfg.optimizr.lr`` (a typo) and ``algo_cfg.replay.sampling`` on a YAML
    with no ``replay:`` block (a legally omitted block) are indistinguishable from
    the YAML alone, so the walk creates both without comment; the algorithm, which
    owns its config surface, refuses the one it does not read when the run config
    is built — at config load, before anything runs."""
    from dex_rl.config import TrainingRunConfig

    cfg = _ppo_shaped()
    apply_dex_rl_overrides(cfg, ["algo_cfg.replay.sampling=LeastTrainedFirst", "algo_cfg.replay.retention=KeepKUses"])
    assert capsys.readouterr().out == ""
    exp = TrainingRunConfig(algorithm="ppo", algo_cfg=cfg["algo_cfg"])
    assert exp.algo_cfg["replay"]["sampling"] == "LeastTrainedFirst"      # the omitted block, now set

    typo = _ppo_shaped()
    apply_dex_rl_overrides(typo, ["algo_cfg.optimizr.lr=1e-3"])
    assert typo["algo_cfg"]["optimizr"] == {"lr": 1e-3} and typo["algo_cfg"]["optimizer"]["lr"] == 3e-4
    with pytest.raises(ValueError, match=r"does not read: \['optimizr'\]"):
        TrainingRunConfig(algorithm="ppo", algo_cfg=typo["algo_cfg"])


def test_a_section_without_an_owner_check_keeps_the_notice(capsys):
    """`policy` / `critic` / `q_critic` have no surface validator yet, so a created
    path there is still announced (silence would hide `policy.grph`)."""
    cfg = _ppo_shaped()
    apply_dex_rl_overrides(cfg, ["policy.grph.encoder.hidden_dims=[8]"])
    out = capsys.readouterr().out
    assert "'policy.grph.encoder.hidden_dims'" in out and "nothing validates this section yet" in out


class _RobotCfg:
    def __init__(self):
        self.joint_ordering = None
        self.enable_gravity = True


class _EnvCfg:
    def __init__(self):
        self.robot = _RobotCfg()
        self.episode_length_s = 10.0


def test_an_unknown_attribute_on_a_typed_object_raises_and_names_the_nearest():
    # A typed cfg object declares its surface; setting what it lacks used to print a
    # warning and attach a phantom attribute nobody reads - the knob shipped silently.
    cfg = _EnvCfg()
    with pytest.raises(ValueError, match=r"override 'env.robot.enable_gravty=false' could not be applied") as e:
        apply_overrides(cfg, ["env.robot.enable_gravty=false"], "env")
    assert "'_RobotCfg' has no attribute 'enable_gravty'" in str(e.value)
    assert "did you mean 'enable_gravity'" in str(e.value)
    assert not hasattr(cfg.robot, "enable_gravty") and cfg.robot.enable_gravity is True


def test_a_declared_attribute_on_a_typed_object_is_set():
    cfg = _EnvCfg()
    apply_overrides(cfg, ["env.robot.enable_gravity=false", "env.episode_length_s=4"], "env")
    assert cfg.robot.enable_gravity is False and cfg.episode_length_s == 4


def test_a_recorded_env_block_naming_an_unknown_attribute_raises():
    from dex_rl.utils.env import apply_env_block
    cfg = _EnvCfg()
    with pytest.raises(AttributeError, match=r"has no attribute 'episode_len' \(override 'env.episode_len'\)"):
        apply_env_block(cfg, {"episode_len": 4})
    assert cfg.episode_length_s == 10.0


def test_walking_into_a_scalar_raises():
    cfg = _ppo_shaped()
    with pytest.raises(ValueError, match=r"override 'algo_cfg.seq_length.x=1' could not be applied"):
        apply_dex_rl_overrides(cfg, ["algo_cfg.seq_length.x=1"])
    assert cfg["algo_cfg"]["seq_length"] == 1


def test_the_message_lists_what_is_known():
    with pytest.raises(ValueError) as e:
        apply_dex_rl_overrides(_ppo_shaped(), ["nope.x=1"])
    msg = str(e.value)
    assert "known sections" in msg and "'algo_cfg'" in msg and "'env'" in msg
    assert "'score_to_win'" in msg and "'rollout_horizon'" in msg
    assert "task override" in msg                # any other bare key goes to the task parser


def test_nothing_is_applied_when_one_token_is_unknown():
    cfg = _ppo_shaped()
    with pytest.raises(ValueError):
        apply_dex_rl_overrides(cfg, ["algo_cfg.seq_length=4", "nope.x=1"])
    assert cfg["algo_cfg"]["seq_length"] == 1


# ── what stays known ─────────────────────────────────────────────────────────

def test_env_and_evaluation_are_known_without_a_section_in_the_yaml():
    cfg = _ppo_shaped()
    assert "env" not in cfg and "evaluation" not in cfg
    assert unknown_overrides(cfg, ["env.use_camera=false", "evaluation.enabled=true"]) == []
    apply_dex_rl_overrides(cfg, ["env.use_camera=false", "evaluation.enabled=true"])
    assert cfg["evaluation"]["enabled"] is True
    # env.* is applied to the env cfg by the builders, and recorded here so the
    # snapshot carries it (the builders flatten it back to dotted leaf paths).
    assert cfg["env"] == {"use_camera": False}


def test_run_config_keys_apply_when_the_yaml_omits_them():
    cfg = _ppo_shaped()
    assert "score_to_win" not in cfg
    apply_dex_rl_overrides(cfg, ["score_to_win=100.0", "save_interval=10", "rollout_horizon=8"])
    assert cfg["score_to_win"] == 100.0 and cfg["save_interval"] == 10 and cfg["rollout_horizon"] == 8
    assert TrainingRunConfig.from_yaml(cfg).score_to_win == 100.0


def test_run_config_keys_are_exactly_the_scalars_from_dex_rl_cfg_reads():
    from dex_rl.utils.normalization import resolve_raw_observation_clip

    src = inspect.getsource(TrainingRunConfig.from_dex_rl_cfg)
    assert "resolve_raw_observation_clip(cfg)" in src
    src += inspect.getsource(resolve_raw_observation_clip)
    # Include the raw-clip resolver's indexed read, where absent and null differ.
    indexed = set(re.findall(r'(?<![\w.])cfg\["(\w+)"\]', src))
    # ``cfg.get(...)`` / ``cfg.pop(...)`` on the YAML dict itself — not ``algo_cfg.get``.
    read = set(re.findall(r'(?<![\w.])cfg\.(?:get|pop)\("(\w+)"', src))
    mappings = {"policy", "algo_cfg", "buffer", "critic", "q_critic",
                "obs_groups", "env", "embedding", "evaluation", "pbt",
                "task_overrides",   # a list the YAML may spell; bare tokens fill it, see TASK_OVERRIDES_KEY
                "state_obs_keys"}   # a list the YAML may spell; sizes ${state_obs_dim}
    assert (read | indexed) - mappings == set(RUN_CONFIG_TOP_LEVEL_KEYS), (
        (read | indexed) - mappings, RUN_CONFIG_TOP_LEVEL_KEYS
    )
    assert "num_updates" not in RUN_CONFIG_TOP_LEVEL_KEYS   # top-level num_updates raises by design


def test_flags_and_bare_words_are_not_judged():
    assert unknown_overrides(_ppo_shaped(), ["--headless", "-v", "justaword"]) == []


def test_unknown_leaf_under_a_known_section_is_created_and_the_algorithm_refuses_it():
    """The walk cannot tell ``minibatch_sizee`` from a knob the YAML legally omits,
    so it sets it without comment; the algorithm refuses the key it does not read
    when the run config is built, naming its surface."""
    from dex_rl.config import TrainingRunConfig

    cfg = _ppo_shaped()
    apply_dex_rl_overrides(cfg, ["algo_cfg.minibatch_sizee=1"])
    assert cfg["algo_cfg"]["minibatch_sizee"] == 1
    with pytest.raises(ValueError, match=r"does not read: \['minibatch_sizee'\]"):
        TrainingRunConfig(algorithm="ppo", algo_cfg=cfg["algo_cfg"])


def test_a_typoed_normalization_leaf_is_created_and_the_block_parser_refuses_it():
    """``algo_cfg.normalization.obs.clipp`` is created like any leaf under a known
    section; ``parse_normalization_cfg``, which owns the block, refuses it instead of
    leaving ``clip`` at the YAML's value."""
    from dex_rl.utils.normalization import parse_normalization_cfg

    cfg = _ppo_shaped()
    cfg["algo_cfg"]["normalization"] = {"obs": {"enabled": True, "clip": 5.0}}
    apply_dex_rl_overrides(cfg, ["algo_cfg.normalization.obs.clipp=10"])
    assert cfg["algo_cfg"]["normalization"]["obs"] == {"enabled": True, "clip": 5.0, "clipp": 10}
    with pytest.raises(ValueError, match=r"algo_cfg\.normalization\.obs has unknown key\(s\) \['clipp'\]"):
        parse_normalization_cfg(cfg["algo_cfg"])


def test_dagger_refuses_algo_cfg_image_aug_at_config_construction():
    """``algo_cfg.image_aug`` has no reader — each augmentation is switched by
    ``embedding.augmentation.<part>.enabled`` — so an override that writes it dies
    when the run config is built, on every host, not later at assembly."""
    cfg = _ppo_shaped()
    apply_dex_rl_overrides(cfg, ["algo_cfg.image_aug=false"])
    assert cfg["algo_cfg"]["image_aug"] is False
    with pytest.raises(ValueError, match=r"DAgger does not read: \['image_aug'\]"):
        TrainingRunConfig(algorithm="dagger", algo_cfg=cfg["algo_cfg"])


def test_a_subclass_inherits_the_parent_surface_and_extends_it():
    """A subclass that declares no ``CONFIG_CLASS`` of its own runs the parent's
    code, so it is judged on the parent's surface; it admits only what it adds
    through ``EXTRA_CONFIG_KEYS``, and those union along the MRO so a grandchild
    cannot drop its parent's extras by declaring its own."""
    from dex_rl.algos.ppo.algo import PPO

    class Bare(PPO):
        pass

    class Play(PPO):
        EXTRA_CONFIG_KEYS = frozenset({"play_loss_coef"})

    class Child(Play):
        EXTRA_CONFIG_KEYS = frozenset({"child_knob"})

    cfg = _ppo_shaped()["algo_cfg"]
    Bare.validate_config_keys(cfg)
    with pytest.raises(ValueError, match=r"Bare does not read: \['play_loss_coef'\]"):
        Bare.validate_config_keys({**cfg, "play_loss_coef": 1.0})
    Play.validate_config_keys({**cfg, "play_loss_coef": 1.0})
    with pytest.raises(ValueError, match=r"Play does not read: \['play_loss_coeff'\]"):
        Play.validate_config_keys({**cfg, "play_loss_coeff": 1.0})
    Child.validate_config_keys({**cfg, "play_loss_coef": 1.0, "child_knob": 2})
    assert {"play_loss_coef", "child_knob"} <= Child.config_keys()


# ── regression: every currently-valid override still applies on every shipped config ──

@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_shipped_config_accepts_the_overrides_it_can_take(path):
    cfg = load_yaml(path)
    tokens = ["algo_cfg.replay.sampling=OldestFirst", "buffer.learner_read=zero_copy",
              "algo_cfg.optimizer.lr=1e-4", "policy.obs_specs.obs=???",
              "env.use_camera=false", "evaluation.enabled=false",
              f"algorithm={cfg['algorithm']}", "rollout_horizon=8", "score_to_win=1e9",
              "save_interval=25", "clip_actions=1.0"]
    for section in ("critic", "q_critic"):
        if section in cfg:
            tokens.append(f"{section}.optimizer.lr=1e-4")
    assert unknown_overrides(cfg, tokens) == []
    apply_dex_rl_overrides(cfg, tokens)
    assert cfg["algo_cfg"]["replay"]["sampling"] == "OldestFirst"
    assert cfg["rollout_horizon"] == 8 and cfg["score_to_win"] == 1e9


def test_recorded_mapping_override_initializes_declared_none_block():
    from dex_rl.utils.env import apply_env_block
    cfg = _EnvCfg()
    cfg.fabric_control = None
    apply_env_block(cfg, {"fabric_control": {"gain": 2.0, "limits": {"max": 4}}})
    assert cfg.fabric_control == {"gain": 2.0, "limits": {"max": 4}}
    assert isinstance(cfg.robot, _RobotCfg)


def test_nested_override_refuses_explicit_null_in_dictionary():
    cfg = {"algo_cfg": {"optional": None}}
    with pytest.raises(ValueError, match="whole block"):
        apply_overrides(cfg["algo_cfg"], ["algo_cfg.optional.gain=2"], "algo_cfg")
    assert cfg == {"algo_cfg": {"optional": None}}


class _NoiseCfg:
    def __init__(self):
        self.std = 0.0


class _TypedEnvCfg:
    """An Isaac-Lab-style cfg: optional sub-configs are annotated, a mapping block is too."""
    noise: _NoiseCfg | None
    ranges: dict | None

    def __init__(self):
        self.noise = None
        self.ranges = None


def test_null_typed_sub_config_still_raises_under_a_nested_override():
    from dex_rl.utils.env import apply_env_block
    cfg = _TypedEnvCfg()
    with pytest.raises(ValueError, match="not a mapping"):
        apply_env_block(cfg, {"noise": {"std": 0.01}})
    assert cfg.noise is None


def test_null_mapping_annotated_block_is_materialized():
    from dex_rl.utils.env import apply_env_block
    cfg = _TypedEnvCfg()
    apply_env_block(cfg, {"ranges": {"mass": [0.5, 1.5]}})
    assert cfg.ranges == {"mass": [0.5, 1.5]}


def test_sequence_override_preserves_existing_typed_tuple():
    from types import SimpleNamespace

    cfg = SimpleNamespace(scene=SimpleNamespace(size=(1.0, 2.0)), names=["old"], optional=None)
    apply_overrides(cfg, ["env.scene.size=[3.0, 4.0]", "env.names=[new]", "env.optional=null"], "env")
    assert cfg.scene.size == (3.0, 4.0)
    assert isinstance(cfg.scene.size, tuple)
    assert cfg.names == ["new"]
    assert cfg.optional is None
    mapping = {"size": [1.0, 2.0]}
    apply_overrides(mapping, ["env.size=[3.0, 4.0]"], "env")
    assert mapping["size"] == [3.0, 4.0]


class _AdrEnvCfg:
    """A typed env cfg whose ADR fields are declared and defaulted as tuples."""

    def __init__(self):
        self.adr_range = (0.0, 1.0)
        self.adr_ranges = {"mass": (0.5, 1.5), "names": ["a"]}
        self.adr_levels = ((0.0, 0.1), (0.0, 0.2))
        self.mixed = ((0.0, 1.0), [2.0])
        self.gains = [1.0, 2.0]
        self.scale = 1.0
        self.label = "x"


def test_list_over_a_tuple_field_is_stored_as_a_tuple():
    from dex_rl.utils.env import apply_env_block
    cfg = _AdrEnvCfg()
    apply_env_block(cfg, {"adr_range": [0.2, 0.8]})
    assert cfg.adr_range == (0.2, 0.8) and type(cfg.adr_range) is tuple


def test_list_over_a_list_field_stays_a_list():
    from dex_rl.utils.env import apply_env_block
    cfg = _AdrEnvCfg()
    apply_env_block(cfg, {"gains": [3.0, 4.0]})
    assert cfg.gains == [3.0, 4.0] and type(cfg.gains) is list


def test_dict_leaf_over_a_tuple_value_is_stored_as_a_tuple():
    from dex_rl.utils.env import apply_env_block
    cfg = _AdrEnvCfg()
    apply_env_block(cfg, {"adr_ranges": {"mass": [0.8, 1.2], "names": ["b"], "new": [1, 2]}})
    assert cfg.adr_ranges["mass"] == (0.8, 1.2) and type(cfg.adr_ranges["mass"]) is tuple
    assert type(cfg.adr_ranges["names"]) is list           # a list value keeps its list
    assert type(cfg.adr_ranges["new"]) is list             # nothing to match: stored as given


def test_non_sequence_values_are_stored_as_given():
    from dex_rl.utils.env import apply_env_block
    cfg = _AdrEnvCfg()
    apply_env_block(cfg, {"adr_range": 0.5, "scale": 2, "label": "y", "gains": None})
    assert cfg.adr_range == 0.5 and cfg.scale == 2 and type(cfg.scale) is int
    assert cfg.label == "y" and cfg.gains is None


def test_nested_lists_over_a_tuple_of_tuples_convert_only_where_tuples_were():
    from dex_rl.utils.env import apply_env_block
    cfg = _AdrEnvCfg()
    apply_env_block(cfg, {"adr_levels": [[0.0, 0.3], [0.0, 0.4], [0.0, 0.5]],
                          "mixed": [[0.0, 2.0], [3.0], [4.0]]})
    assert cfg.adr_levels == ((0.0, 0.3), (0.0, 0.4), (0.0, 0.5))
    assert all(type(level) is tuple for level in cfg.adr_levels)    # the grown row too
    assert type(cfg.mixed) is tuple and type(cfg.mixed[0]) is tuple
    assert type(cfg.mixed[1]) is list and type(cfg.mixed[2]) is list  # no all-tuple template
