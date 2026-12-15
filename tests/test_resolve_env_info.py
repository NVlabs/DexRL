"""Regression tests for ``TrainingRunConfig.resolve_env_info`` +
``dagger.build_teacher_cfg``.

Two of the regressions they cover:

1. **Graph placeholders.** ``resolve_env_info`` substitutes
   ``${obs_dim}`` and ``${action_dim}`` into ``policy.graph``. An
   unresolved placeholder would reach ``BlockGraph.from_config`` as a
   string instead of a block size.

2. **DAgger teacher architecture source.** For vision DAgger the student
   has a vision+LSTM encoder but the teacher checkpoint was trained
   with a plain LSTM.  ``build_teacher_cfg`` must read the teacher's
   architecture from its saved ``dex_rl_exp.yaml`` (next to the
   checkpoint), not reuse ``exp.policy``.

All run without booting Isaac Sim — pure dict + dataclass
construction.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import pytest
import torch
import yaml
from omegaconf.errors import InterpolationKeyError

from dex_rl.config import TrainingRunConfig
from dex_rl.utils.env import EnvInfo

# ---------------------------------------------------------------------------
# resolve_env_info: num_envs propagation
# ---------------------------------------------------------------------------

def _make_exp(policy: dict, num_envs: int = 192) -> TrainingRunConfig:
    """Build a minimal TrainingRunConfig with a custom policy block."""
    return TrainingRunConfig(
        experiment_name="t", task="Test-v0",
        num_envs=num_envs, device="cpu",
        rollout_horizon=16, num_updates=10, save_interval=5, seed=42,
        policy=policy,
        algo_cfg={"optimizer": {"lr": 3e-4}},
    )


def test_resolve_substitutes_graph_placeholders():
    """resolve_env_info substitutes ${obs_dim}/${action_dim} into the
    graph config so BlockGraph.from_config sees concrete dims."""
    exp = _make_exp({
        "graph": {
            "encoder": {"type": "MLPEncoderBlock",
                "interlayer_norm": False, "first_activation": None,
             "inputs": ["obs"], "outputs": {"embedding": "emb"},
             "input_dim": "${obs_dim}", "hidden_dims": [32]},
            "action_head": {"type": "GaussianActionHeadBlock",
             "inputs": {"emb": "emb", "action": "action"},
             "outputs": {"loc": "loc", "scale": "scale",
                         "log_prob": "log_prob", "entropy": "entropy"},
             "input_dim": 32, "action_dim": "${action_dim}"},
            "value_head": {"type": "LinearValueHeadBlock",
             "inputs": {"emb": "emb"}, "outputs": {"value": "value"},
             "input_dim": 32},
        },
    }, num_envs=128)
    exp.set_env_info(EnvInfo(obs_dim=42, action_dim=8))
    exp.resolve_env_info()
    assert exp.policy["graph"]["encoder"]["input_dim"] == 42
    assert exp.policy["graph"]["action_head"]["action_dim"] == 8


# ---------------------------------------------------------------------------
# resolve_env_info: action bounds and the Q-critic section
# ---------------------------------------------------------------------------

MISSING = "???"


def _squashed_policy(action_bounds) -> dict:
    head = {
        "type": "GaussianActionHeadBlock",
        "inputs": {"emb": "emb", "action": "action"},
        "outputs": {"loc": "loc", "scale": "scale",
                    "log_prob": "log_prob", "entropy": "entropy"},
        "predict_inputs": {"emb": "emb"},
        "predict_outputs": {"loc": "loc", "scale": "scale", "action": "action",
                            "mode": "mode", "log_prob": "log_prob",
                            "entropy": "entropy"},
        "input_dim": 32, "action_dim": "${action_dim}",
        "log_std_init": 0.0, "mean_activation": "none",
        "sigma_mode": "predicted_diagonal", "log_std_bounds": [-5.0, 2.0],
        "sampling_mode": "icdf",
        "squash": "tanh", "action_bounds": action_bounds,
    }
    return {
        "obs_specs": {"obs": {"shape": ["${obs_dim}"], "dtype": "float32"}},
        "graph": {
            "encoder": {"type": "MLPEncoderBlock", "inputs": ["obs"],
                "interlayer_norm": False, "first_activation": None,
                        "outputs": {"embedding": "emb"},
                        "input_dim": "${obs_dim}", "hidden_dims": [32]},
            "action_head": head,
        },
    }


def _resolve_with_clip(action_bounds, clip_actions):
    exp = _make_exp(_squashed_policy(action_bounds), num_envs=8)
    exp.clip_actions = clip_actions
    exp.set_env_info(EnvInfo(obs_dim=42, action_dim=8,
                             obs_groups={"obs": ["obs"]},
                             obs_space_shapes={"obs": (42,)}))
    return exp.resolve_env_info()


def test_action_bounds_are_filled_from_clip_actions():
    exp = _resolve_with_clip(MISSING, clip_actions=1.0)
    assert exp.policy["graph"]["action_head"]["action_bounds"] == [-1.0, 1.0]


def test_action_bounds_placeholder_without_clip_actions_raises():
    with pytest.raises(ValueError, match="declares no clip_actions"):
        _resolve_with_clip(MISSING, clip_actions=None)


def test_explicit_action_bounds_inside_the_clip_are_kept():
    exp = _resolve_with_clip([-0.5, 0.5], clip_actions=1.0)
    assert exp.policy["graph"]["action_head"]["action_bounds"] == [-0.5, 0.5]


def test_action_bounds_wider_than_the_env_clip_raise():
    """The env clamps on the way into the sim, so a wider actor box would store
    actions that were never executed."""
    with pytest.raises(ValueError, match="never executed"):
        _resolve_with_clip([-2.0, 2.0], clip_actions=1.0)


def test_per_dim_action_bounds_are_checked_elementwise():
    with pytest.raises(ValueError, match="never executed"):
        _resolve_with_clip([[-0.5] * 8, [0.5] * 7 + [3.0]], clip_actions=1.0)


def test_unsquashed_head_ignores_the_clip_comparison():
    """action_bounds is inert for an unbounded Gaussian — every PPO config
    carries the preset default, and it must not trip the check."""
    policy = _squashed_policy([-1.0, 1.0])
    policy["graph"]["action_head"]["squash"] = "none"
    policy["graph"]["action_head"]["action_bounds"] = [-5.0, 5.0]
    exp = _make_exp(policy, num_envs=8)
    exp.clip_actions = 1.0
    exp.set_env_info(EnvInfo(obs_dim=42, action_dim=8,
                             obs_groups={"obs": ["obs"]},
                             obs_space_shapes={"obs": (42,)}))
    exp.resolve_env_info()
    assert exp.policy["graph"]["action_head"]["action_bounds"] == [-5.0, 5.0]


def test_q_critic_obs_specs_resolve_from_the_env():
    exp = _make_exp(_squashed_policy(MISSING), num_envs=8)
    exp.clip_actions = 1.0
    exp.q_critic = {
        "num_critics": 2,
        "obs_specs": {"critic_obs": MISSING},
        "graph": {
            "concat": {"type": "ConcatBlock", "inputs": ["critic_obs", "action"],
                       "outputs": ["q_in"]},
            "encoder": {"type": "MLPEncoderBlock", "inputs": ["q_in"],
                "interlayer_norm": False, "first_activation": None,
                        "outputs": {"embedding": "q_emb"},
                        "input_dim": "${eval:'${critic_obs_dim} + ${action_dim}'}",
                        "hidden_dims": [32]},
            "q_head": {"type": "LinearValueHeadBlock", "inputs": {"emb": "q_emb"},
                       "outputs": {"value": "value"}, "input_dim": 32},
        },
    }
    exp.set_env_info(EnvInfo(
        obs_dim=42, action_dim=8, critic_obs_dim=17,
        obs_groups={"obs": ["obs"], "states": ["priv_a", "priv_b"]},
        obs_space_shapes={"obs": (42,), "priv_a": (10,), "priv_b": (7,)}))
    exp.resolve_env_info()
    assert exp.q_critic["obs_specs"]["critic_obs"]["shape"] == [17]
    assert exp.q_critic["graph"]["encoder"]["input_dim"] == 25


def test_q_critic_obs_spec_for_an_unknown_key_raises():
    exp = _make_exp(_squashed_policy(MISSING), num_envs=8)
    exp.clip_actions = 1.0
    exp.q_critic = {"obs_specs": {"nonexistent": MISSING}, "graph": {}}
    exp.set_env_info(EnvInfo(obs_dim=42, action_dim=8,
                             obs_groups={"obs": ["obs"]},
                             obs_space_shapes={"obs": (42,)}))
    with pytest.raises(ValueError, match="does not expose it"):
        exp.resolve_env_info()


# ---------------------------------------------------------------------------
# resolve_env_info: the algorithm block rides the same root
# ---------------------------------------------------------------------------

ALGO_WITH_CONTEXT = {
    "optimizer": {"lr": 3e-4},
    "exploration": {
        "obs_specs": {"obs": MISSING, "context": {"shape": ["${context_dim}"], "dtype": "float32"}},
        "target_graph": {"embed": {"type": "MLPHeadBlock", "input_dim": "${exploration_obs_dim}",
                                   "output_dim": 16, "hidden_dims": [32],
                                   "inputs": {"emb": "rnd_in"}, "outputs": {"prediction": "rnd_emb"}}},
    },
}


def _yaml_exp(context_dim: int, algo_cfg: dict) -> TrainingRunConfig:
    """A run config from a yaml-shaped dict: ``from_yaml`` keeps the yaml's top-level
    scalars (here ``context_dim``) for ``${name}`` references in every resolved section."""
    policy = {"obs_specs": {"obs": MISSING, "context": MISSING},
              "graph": {"encoder": {"type": "MLPEncoderBlock", "inputs": ["obs"],
                                    "interlayer_norm": False, "first_activation": None,
                                    "outputs": {"embedding": "emb"},
                                    "input_dim": "${obs_dim}", "hidden_dims": [32]}}}
    return TrainingRunConfig.from_yaml({"num_envs": 8, "device": "cpu", "context_dim": context_dim,
                                        "policy": policy, "algo_cfg": algo_cfg})


def _context_env(context_dim: int) -> EnvInfo:
    return EnvInfo(obs_dim=42 + context_dim, action_dim=8, critic_obs_dim=17,
                   obs_groups={"obs": ["obs", "context"], "states": ["priv"]},
                   obs_space_shapes={"obs": (42,), "context": (context_dim,), "priv": (17,)})


def test_algo_cfg_resolves_the_yamls_scalars_and_the_exploration_width():
    """``algo_cfg`` resolves against the root the policy and critic use: the yaml's own
    scalar reaches the exploration block, a ``???`` exploration spec
    fills from the env, ``${exploration_obs_dim}`` is the specs' flat width, and the
    snapshot ``to_dict`` writes holds no interpolation."""
    exp = _yaml_exp(4, copy.deepcopy(ALGO_WITH_CONTEXT)).set_env_info(_context_env(4)).resolve_env_info()
    exploration = exp.algo_cfg["exploration"]
    assert exploration["obs_specs"]["obs"] == {"shape": [42], "dtype": "float32"}
    assert exploration["obs_specs"]["context"]["shape"] == [4]
    assert exploration["target_graph"]["embed"]["input_dim"] == 42 + 4
    assert exp.algo_cfg["num_envs"] == 8 and exp.algo_cfg["obs_shape"] == (46,)   # the runtime fields still land
    assert "${" not in yaml.safe_dump(exp.to_dict(), sort_keys=False)


def test_the_snapshot_records_the_yaml_constants_its_sizes_derive_from():
    """``to_dict`` writes the yaml's top-level constants (``context_dim``) beside the resolved
    sections, so a snapshot states the count it was built for and a reload through ``from_yaml``
    stashes the constant again; the runtime dims come from the env and are not recorded."""
    exp = _yaml_exp(4, copy.deepcopy(ALGO_WITH_CONTEXT)).set_env_info(_context_env(4)).resolve_env_info()
    snapshot = yaml.safe_load(yaml.safe_dump(exp.to_dict(), sort_keys=False))
    assert snapshot["context_dim"] == 4
    assert not {"obs_dim", "action_dim", "critic_obs_dim"} & set(snapshot)
    again = TrainingRunConfig.from_yaml(snapshot)
    assert again.yaml_constants() == {"context_dim": 4}


def test_algo_cfg_interpolation_the_root_does_not_answer_is_refused_by_key():
    algo_cfg = copy.deepcopy(ALGO_WITH_CONTEXT)
    algo_cfg["exploration"]["obs_specs"]["context"]["shape"] = ["${nope}"]
    exp = _yaml_exp(4, algo_cfg).set_env_info(_context_env(4))
    with pytest.raises(InterpolationKeyError, match="nope") as excinfo:
        exp.resolve_env_info()
    assert "algo_cfg.exploration.obs_specs.context.shape" in str(excinfo.value)


def test_exploration_spec_with_no_known_shape_is_refused_by_key():
    algo_cfg = copy.deepcopy(ALGO_WITH_CONTEXT)
    algo_cfg["exploration"]["obs_specs"] = {"nonexistent": MISSING}
    exp = _yaml_exp(4, algo_cfg).set_env_info(_context_env(4))
    with pytest.raises(ValueError, match="declares 'nonexistent' with \\?\\?\\?"):
        exp.resolve_env_info()


# ---------------------------------------------------------------------------
# build_teacher_cfg: teacher arch from saved dex_rl_exp.yaml
# ---------------------------------------------------------------------------

def _write_saved_run_cfg(ckpt_dir: str, run_cfg: dict) -> str:
    """Layout a checkpoint dir matching what dex-rl writes.

    Returns the checkpoint path (``<run_dir>/nn/best.pth``) that
    ``load_run_config`` resolves to a sibling ``configs/dex_rl_exp.yaml``.
    """
    nn_dir = os.path.join(ckpt_dir, "nn")
    cfg_dir = os.path.join(ckpt_dir, "configs")
    os.makedirs(nn_dir, exist_ok=True)
    os.makedirs(cfg_dir, exist_ok=True)
    with open(os.path.join(cfg_dir, "dex_rl_exp.yaml"), "w") as f:
        yaml.safe_dump(run_cfg, f, sort_keys=False)
    ckpt_path = os.path.join(nn_dir, "best.pth")
    # Touch an empty file at the checkpoint path so it looks real.
    with open(ckpt_path, "wb") as f:
        f.write(b"")
    return ckpt_path


def test_build_teacher_cfg_rejects_legacy_backbone_format(tmp_path):
    """Teacher checkpoints trained with the legacy backbone/head format must
    raise ValueError — graph format is required on this branch."""
    from dex_rl.algos.dagger import build_teacher_cfg

    teacher_run_cfg = {
        "policy": {
            "backbone": {"type": "lstm", "lstm_units": 1024},
            "head":     {"type": "gaussian"},
            "obs_keys": ["proprio_noisy"],
        },
    }
    ckpt = _write_saved_run_cfg(str(tmp_path), teacher_run_cfg)
    exp = _make_exp({"graph": {}, "obs_specs": {"obs": {"shape": [23], "dtype": "float32"}}},
                    num_envs=4)
    exp.teacher_ckpt = ckpt
    import pytest
    with pytest.raises(ValueError, match="legacy backbone/head format"):
        build_teacher_cfg(exp)


def test_build_teacher_cfg_uses_saved_teacher_arch(tmp_path):
    """Regression: when student is vision+LSTM but teacher checkpoint is
    plain LSTM (graph format), build_teacher_cfg must return the LSTM arch
    from the saved teacher cfg — not the student's vision arch."""
    from dex_rl.algos.dagger import build_teacher_cfg

    # Saved teacher run cfg: plain LSTM in graph format.
    teacher_run_cfg = {
        "policy": {
            "obs_specs": {
                "proprio_noisy":     {"shape": [23], "dtype": "float32"},
                "object_state_noisy":{"shape": [13], "dtype": "float32"},
            },
            "graph": {
                "encoder": {"type": "LSTMEncoderBlock",
                 "inputs": {"x": "obs", "dones": "_dones"},
                 "predict_inputs": {"x": "obs"},
                 "outputs": {"embedding": "emb"},
                 "input_dim": 36, "lstm_units": 1024, "lstm_layers": 1,
                 "mlp_units": [512], "activation": "elu", "layer_norm": True,
                 "before_mlp": True, "concat_input": False, "concat_output": False},
                "action_head": {"type": "GaussianActionHeadBlock",
                 "inputs": {"emb": "emb", "action": "action"},
                 "outputs": {"loc": "loc", "scale": "scale",
                             "log_prob": "log_prob", "entropy": "entropy"},
                 "predict_inputs": {"emb": "emb"},
                 "predict_outputs": {"loc": "loc", "scale": "scale",
                                     "action": "action", "log_prob": "log_prob",
                                     "entropy": "entropy"},
                 "input_dim": 512, "action_dim": 8, "log_std_init": 0.0,
                 "mean_activation": "none", "sigma_mode": "free",
                 "log_std_bounds": [float("-inf"), float("inf")],
                 "sampling_mode": "icdf"},
                "value_head": {"type": "LinearValueHeadBlock",
                 "inputs": {"emb": "emb"}, "outputs": {"value": "value"},
                 "input_dim": 512},
            },
        },
    }
    ckpt = _write_saved_run_cfg(str(tmp_path), teacher_run_cfg)

    # Student: vision + LSTM inner — different arch.
    exp = _make_exp({
        "obs_specs": {
            "img_left":      {"shape": [3, 84, 84], "dtype": "float32"},
            "img_right":     {"shape": [3, 84, 84], "dtype": "float32"},
            "proprio_noisy": {"shape": [23],         "dtype": "float32"},
        },
        "graph": {},  # student graph omitted for brevity; build_teacher_cfg doesn't need it
    }, num_envs=4)
    exp.algo_cfg = {"action_shape": (8,)}
    exp.teacher_ckpt = ckpt

    obs_groups = {"obs": ["img_left", "img_right", "proprio_noisy"],
                  "teacher": ["proprio_noisy", "object_state_noisy"]}

    class _FakeObsSpace:
        spaces = {
            "img_left":            type("Box", (), {"shape": (4, 3, 84, 84)})(),
            "img_right":           type("Box", (), {"shape": (4, 3, 84, 84)})(),
            "proprio_noisy":       type("Box", (), {"shape": (4, 23)})(),
            "object_state_noisy":  type("Box", (), {"shape": (4, 13)})(),
        }

    teacher_cfg, teacher_obs_keys = build_teacher_cfg(
        exp, obs_groups, _FakeObsSpace())

    # Teacher must use the SAVED graph (LSTM), not the student's vision arch.
    assert "graph" in teacher_cfg, "teacher_cfg must have graph format"
    assert teacher_cfg["graph"]["encoder"]["type"] == "LSTMEncoderBlock"
    assert teacher_cfg["graph"]["encoder"]["lstm_units"] == 1024
    assert "obs_specs" in teacher_cfg
    assert set(teacher_cfg["obs_specs"].keys()) == {"proprio_noisy", "object_state_noisy"}
    assert teacher_obs_keys == ["proprio_noisy", "object_state_noisy"]


def test_build_teacher_cfg_falls_back_to_student_when_no_saved_cfg(tmp_path):
    """When the saved cfg isn't reachable (no dex_rl_exp.yaml), fall
    back to reusing the student's policy.  Correct for state-based
    DAgger where teacher and student share architecture; safest default
    for users without saved cfgs (e.g. legacy checkpoints)."""
    from dex_rl.algos.dagger import build_teacher_cfg

    # Bare checkpoint with NO configs/ sibling.
    nn_dir = tmp_path / "nn"
    nn_dir.mkdir()
    ckpt = nn_dir / "ckpt.pth"
    ckpt.write_bytes(b"")

    exp = _make_exp({
        "backbone": {"type": "lstm", "lstm_units": 256,
                      "mlp_units": [], "activation": "elu"},
        "head":     {"type": "gaussian"},
        "obs_keys": ["obs"],
    }, num_envs=4)
    exp.algo_cfg = {"obs_shape": (16,), "action_shape": (3,)}
    exp.teacher_ckpt = str(ckpt)

    teacher_cfg, teacher_obs_keys = build_teacher_cfg(
        exp, obs_groups=None, obs_space=None)
    assert teacher_cfg["backbone"]["type"] == "lstm"
    assert teacher_cfg["backbone"]["lstm_units"] == 256
    # No teacher key in obs_groups → use student's obs keys.
    assert teacher_obs_keys is None
    assert teacher_cfg["obs_keys"] == ["obs"]
