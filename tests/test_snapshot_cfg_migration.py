"""Stored run-config snapshots vs preset-sourced required fields.

GaussianActionHeadConfig's sigma_mode / log_std_bounds are required
kw-only, with canonical values in the block preset. Saved dex_rl_exp.yaml
snapshots are fully resolved and never pass through the preset, so every
older checkpoint needs these values. load_run_config migrates them.
"""
import copy
import math

import pytest
import torch
import yaml

from dex_rl.models.factory import build_policy
from dex_rl.utils.checkpoint import _migrate_snapshot_blocks, load_run_config
from dex_rl.utils.policy_player import PolicyPlayer
from tests.fixtures import make_policy_cfg

_LEGACY_SNAPSHOT = {
    "policy": {
        "graph": {
            "lstm_encoder": {"type": "LSTMEncoderBlock", "hidden_dim": 512},
            "action_head": {
                "type": "GaussianActionHeadBlock",
                "input_dim": 512,
                "action_dim": 11,
                "log_std_init": 0.0,
                "mean_activation": "none",
                "inputs": {"emb": "emb", "action": "action"},
                "outputs": {"loc": "loc", "scale": "scale"},
            },
        },
    },
}


def test_migration_fills_legacy_gaussian_head():
    cfg = _migrate_snapshot_blocks(yaml.safe_load(yaml.safe_dump(_LEGACY_SNAPSHOT)))
    head = cfg["policy"]["graph"]["action_head"]
    assert head["sigma_mode"] == "free"
    assert head["sampling_mode"] == "icdf"
    lo, hi = head["log_std_bounds"]
    assert math.isinf(lo) and lo < 0 and math.isinf(hi) and hi > 0
    # non-gaussian blocks untouched
    assert "sigma_mode" not in cfg["policy"]["graph"]["lstm_encoder"]


def test_migration_keeps_explicit_values():
    cfg = {
        "policy": {"graph": {"action_head": {
            "type": "GaussianActionHeadBlock",
            "sigma_mode": "predicted_diagonal",
            "log_std_bounds": [-5.0, 2.0],
            "sampling_mode": "clamp",
        }}},
    }
    out = _migrate_snapshot_blocks(cfg)
    head = out["policy"]["graph"]["action_head"]
    assert head["sigma_mode"] == "predicted_diagonal"
    assert head["log_std_bounds"] == [-5.0, 2.0]
    assert head["sampling_mode"] == "clamp"


def test_load_run_config_migrates_local_snapshot(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "configs").mkdir(parents=True)
    (run_dir / "nn").mkdir()
    (run_dir / "configs" / "dex_rl_exp.yaml").write_text(
        yaml.safe_dump(_LEGACY_SNAPSHOT), encoding="utf-8")
    ckpt = run_dir / "nn" / "latest.pth"
    ckpt.write_bytes(b"")

    cfg = load_run_config(str(ckpt))
    head = cfg["policy"]["graph"]["action_head"]
    assert head["sigma_mode"] == "free"
    assert head["sampling_mode"] == "icdf"

    # The migrated snapshot must now satisfy the config class.
    from dex_rl.nn.blocks.action_heads.gaussian import GaussianActionHeadConfig
    parsed = dict(head)
    parsed.pop("type")
    GaussianActionHeadConfig(**parsed)


def test_save_metadata_strips_runtime_shape_fields(tmp_path):
    """Runtime shapes must be rediscovered from the active environment rather
    than copied into a reusable config from the previous run."""
    from dex_rl.utils.checkpoint import CheckpointManager

    m = CheckpointManager(str(tmp_path / "run" / "nn"), "exp", save_interval=1)
    m.save_metadata({
        "policy": {"obs_specs": {}},
        "algo_cfg": {"gamma": 0.99,
                     "env_obs_shapes": {"object_state": (16,)},
                     "obs_keys_shapes": {"obs": (4,)}},
    })
    path = tmp_path / "run" / "configs" / "dex_rl_exp.yaml"
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "env_obs_shapes" not in saved["algo_cfg"]
    assert "obs_keys_shapes" not in saved["algo_cfg"]
    assert saved["algo_cfg"]["gamma"] == 0.99


def test_exploration_block_survives_save_load_round_trip(tmp_path):
    """The resolved exploration block deliberately ships its concrete dims —
    unlike the stripped runtime shape fields, a resumed run must rebuild RND
    from the snapshot alone. Pin the round trip: the block reaches the saved
    yaml intact (inf/null included), stays safe_load-parseable, and the
    loaded copy still builds the module."""
    from dex_rl.utils.checkpoint import CheckpointManager

    exploration = {
        "type": "dex_rl.algos.exploration.rnd.RND",
        "weight": 0.5,
        "obs_specs": {"obs": {"shape": [6], "dtype": "float32"}},
        "obs_clip": 5.0,
        "reward_normalization": {"enabled": True, "mode": "return_std",
                                 "g_max": float("inf"), "clip": None},
        "update_proportion": 1.0,
        "predictor_update": "first_epoch",
        "optimizer": {"type": "torch.optim.Adam", "lr": 1.0e-4},
        "target_graph": {"embed": {
            "type": "MLPHeadBlock", "input_dim": 6, "output_dim": 16,
            "hidden_dims": [32], "activation": "elu",
            "inputs": {"emb": "obs"}, "outputs": {"prediction": "rnd_emb"}}},
        "predictor_graph": {"embed": {
            "type": "MLPHeadBlock", "input_dim": 6, "output_dim": 16,
            "hidden_dims": [32, 32], "activation": "elu",
            "inputs": {"emb": "obs"}, "outputs": {"prediction": "rnd_emb"}}},
    }

    m = CheckpointManager(str(tmp_path / "run" / "nn"), "exp", save_interval=1)
    m.save_metadata({
        "policy": {"obs_specs": {}},
        "algo_cfg": {"gamma": 0.99,
                     "exploration": yaml.safe_load(yaml.safe_dump(exploration)),
                     "obs_keys_shapes": {"obs": (6,)}},
    })
    ckpt = tmp_path / "run" / "nn" / "latest.pth"
    ckpt.write_bytes(b"")

    cfg = load_run_config(str(ckpt))
    assert cfg["algo_cfg"]["exploration"] == exploration

    import torch

    from dex_rl.algos.exploration import build_exploration_module

    torch.manual_seed(0)
    module = build_exploration_module(
        cfg["algo_cfg"]["exploration"],
        algo_cfg={"obs_shape": (6,), "action_shape": (2,),
                  "critic_obs_shape": None, "obs_keys_shapes": {"obs": (6,)},
                  "num_envs": 4},
        num_envs=4, gamma=0.99, device="cpu")
    bonus, _ = module.score_rollout(
        {"obs": torch.randn(3, 4, 6), "terminal_obs": torch.randn(4, 6)})
    assert bonus.shape == (3, 4)


def test_mlp_encoder_snapshots_get_the_preset_sourced_fields():
    """Pre-preset snapshots carry ``MLPEncoderBlock`` entries without ``interlayer_norm`` /
    ``first_activation`` (both required kw-only now); the migration fills the values that
    reproduce what those snapshots built -- a plain Linear+activation stack."""
    from neural_blocks import build_block_from_dict

    snap = {"policy": {"graph": {"encoder": {"type": "MLPEncoderBlock", "input_dim": 4, "hidden_dims": [8],
                                             "activation": "elu", "inputs": ["obs"],
                                             "outputs": {"embedding": "emb"}}}}}
    out = _migrate_snapshot_blocks(snap)
    enc = out["policy"]["graph"]["encoder"]
    assert enc["interlayer_norm"] is False and enc["first_activation"] is None
    assert [type(m).__name__ for m in build_block_from_dict(enc).net] == ["Linear", "ELU"]
    # A snapshot that already records the fields keeps them.
    kept = _migrate_snapshot_blocks({"type": "MLPEncoderBlock", "interlayer_norm": "first",
                                     "first_activation": "tanh"})
    assert kept["interlayer_norm"] == "first" and kept["first_activation"] == "tanh"


def test_policy_player_migrates_a_caller_supplied_snapshot(tmp_path):
    """Restore seams that take the caller's config — ``PolicyPlayer``, the algorithms'
    ``load_policy``, deploy scripts — bypass ``load_run_config``; ``factory.load_policy`` applies
    the same idempotent migration to a supplied snapshot (on a copy), so a pre-preset checkpoint
    still builds and loads strictly."""
    policy_cfg = make_policy_cfg(6, 3)
    ckpt = tmp_path / "latest.pth"
    torch.save({"policy": build_policy(policy_cfg, num_envs=1, device="cpu").state_dict()}, ckpt)
    # The snapshot as a pre-preset run wrote it: no interlayer_norm / first_activation on the encoder.
    snapshot = copy.deepcopy({"algorithm": "ppo", "policy": policy_cfg,
                              "clip_actions": None, "algo_cfg": {}})
    for key in ("interlayer_norm", "first_activation"):
        del snapshot["policy"]["graph"]["encoder"][key]

    player = PolicyPlayer(str(ckpt), snapshot, device="cpu", num_envs=1)
    assert player.step({"obs": torch.zeros(1, 6)}).shape == (1, 3)
    # The caller's dict is left as it was.
    assert "interlayer_norm" not in snapshot["policy"]["graph"]["encoder"]


def test_viewport_settings_survive_checkpoint_metadata_round_trip(tmp_path):
    """Viewport tuples must remain loadable when a checkpoint becomes a teacher."""
    from dataclasses import asdict

    from dex_rl.config import EvaluationViewportVideoConfig
    from dex_rl.utils.checkpoint import CheckpointManager

    viewport = EvaluationViewportVideoConfig(
        resolution=(1280, 720),
        origin_type="env",
        env_index=0,
        eye=(2.0, 1.0, 1.5),
        lookat=(0.0, 0.0, 0.5),
    )
    manager = CheckpointManager(str(tmp_path / "run" / "nn"), "exp", save_interval=1)
    manager.save_metadata({"evaluation": {"video": {"viewport": asdict(viewport)}}})
    checkpoint = tmp_path / "run" / "nn" / "teacher.pth"
    checkpoint.write_bytes(b"")

    loaded = load_run_config(str(checkpoint))
    restored = EvaluationViewportVideoConfig(**loaded["evaluation"]["video"]["viewport"])
    assert restored == viewport


@pytest.mark.parametrize("existing_snapshot", [False, True])
def test_save_metadata_serialization_failure_preserves_destination(tmp_path, existing_snapshot):
    from unittest.mock import Mock

    from dex_rl.utils.checkpoint import CheckpointManager

    logger = Mock()
    manager = CheckpointManager(str(tmp_path / "run" / "nn"), "exp", logger=logger)
    path = tmp_path / "run" / "configs" / "dex_rl_exp.yaml"
    if existing_snapshot:
        manager.save_metadata({"policy": {"obs_specs": {"obs": {"shape": [4]}}}})
        original_bytes = path.read_bytes()
        logger.reset_mock()

    with pytest.raises(yaml.representer.RepresenterError):
        manager.save_metadata({"evaluation": {"unsupported": object()}})

    if existing_snapshot:
        assert path.read_bytes() == original_bytes
    else:
        assert not path.exists()
    logger.save_file.assert_not_called()
