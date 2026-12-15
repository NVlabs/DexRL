"""Regression tests for checkpoint policy reconstruction contracts."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from dex_rl.algos.dagger import assembly as dagger_assembly
from dex_rl.models.factory import build_policy
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.policy_player import PolicyPlayer
from dex_rl.utils.running_norm import RunningNorm, RunningNormDict
from tests.fixtures import make_policy_cfg

OBS_DIM = 6
TRAINED_CLIP = 10.0
# Far enough from the running mean that the trained clip, not 5.0, bounds the normalized value.
FAR_OBS = torch.full((1, OBS_DIM), 8.0)


def _algo_cfg(
    obs_clip: float | None, *, obs_enabled: bool = True, value_clip: float | None = None
) -> dict:
    normalization = {"obs": {"enabled": obs_enabled, "clip": obs_clip}}
    if value_clip is not None:
        normalization["value"] = {
            "enabled": True,
            "mode": "running",
            "clip": value_clip,
            "update_from": "returns",
        }
    return {"normalization": normalization}


def _save_run(
    root: Path, algorithm: str, *, obs_clip: float, value_clip: float | None = None
) -> tuple[Path, dict, RunningNormDict]:
    """Write ``root/nn/latest.pth`` and its recorded ``root/configs/dex_rl_exp.yaml`` for a run
    that trained with an obs-normalizer clip of ``obs_clip`` (and, given ``value_clip``, a value
    normalizer clipped there); return the checkpoint, the run config and the training-time obs
    normalizer."""
    policy_cfg = make_policy_cfg(OBS_DIM, 3)
    policy = build_policy(policy_cfg, num_envs=1, device="cpu")
    norm = RunningNormDict({"obs": (OBS_DIM,)}, clip=obs_clip, initial_count=1.0)
    norm.norms["obs"].mean.zero_()
    norm.norms["obs"].var.fill_(0.25)
    policy.set_obs_normalizer(norm)
    if value_clip is not None:
        policy.set_value_normalizer(RunningNorm((1,), clip=value_clip, initial_count=1.0))
    run_cfg = {
        "algorithm": algorithm,
        "policy": policy_cfg,
        "clip_actions": None,
        "algo_cfg": _algo_cfg(obs_clip, value_clip=value_clip),
    }
    (root / "nn").mkdir(parents=True)
    (root / "configs").mkdir()
    ckpt = root / "nn" / "latest.pth"
    torch.save({"policy": policy.state_dict()}, ckpt)
    (root / "configs" / "dex_rl_exp.yaml").write_text(yaml.safe_dump(run_cfg))
    return ckpt, run_cfg, norm


@pytest.mark.parametrize("algorithm", ["ppo", "dagger", "sac"])
def test_player_restores_the_runs_obs_clip(tmp_path: Path, algorithm: str) -> None:
    """``PolicyPlayer`` (``play.py`` and the deployment policy driver load through it) reads the
    clip from the run config: a run trained at clip 10 normalizes exactly as it did in training."""
    ckpt, run_cfg, trained = _save_run(tmp_path, algorithm, obs_clip=TRAINED_CLIP)

    player = PolicyPlayer(str(ckpt), run_cfg, device="cpu", num_envs=1)

    restored = player.policy.obs_normalizer
    assert restored.norms["obs"].clip == TRAINED_CLIP
    expected = trained.normalize({"obs": FAR_OBS})["obs"]
    assert expected.max() > 5.0
    torch.testing.assert_close(restored.normalize({"obs": FAR_OBS})["obs"], expected)


def _build_teacher(ckpt: Path, policy_cfg: dict, monkeypatch: pytest.MonkeyPatch) -> ComposedPolicy:
    """Build the DAgger teacher from ``ckpt`` for a student whose own obs clip is 5.0."""
    monkeypatch.setattr(
        "dex_rl.algos.dagger.build_teacher_cfg",
        lambda exp: (copy.deepcopy(policy_cfg), []),
    )
    exp = SimpleNamespace(
        teacher_ckpt=str(ckpt), num_envs=1, algo_cfg=_algo_cfg(5.0), embedding=None
    )
    teacher, _, _ = dagger_assembly._build_teacher_and_transform(exp, "cpu", None, None)
    return teacher


def test_teacher_restores_its_own_runs_obs_clip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The DAgger teacher's normalizer takes the clip the teacher trained with, from the run
    config recorded beside its checkpoint, not the student's block."""
    ckpt, run_cfg, trained = _save_run(tmp_path, "ppo", obs_clip=TRAINED_CLIP)

    teacher = _build_teacher(ckpt, run_cfg["policy"], monkeypatch)

    assert teacher.obs_normalizer.norms["obs"].clip == TRAINED_CLIP
    torch.testing.assert_close(
        teacher.obs_normalizer.normalize({"obs": FAR_OBS})["obs"],
        trained.normalize({"obs": FAR_OBS})["obs"],
    )


def test_teacher_without_a_recorded_run_config_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt, run_cfg, _ = _save_run(tmp_path, "ppo", obs_clip=TRAINED_CLIP)
    (tmp_path / "configs" / "dex_rl_exp.yaml").unlink()

    with pytest.raises(ValueError, match="has no recorded run config"):
        _build_teacher(ckpt, run_cfg["policy"], monkeypatch)


def test_teacher_run_config_without_algo_cfg_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt, run_cfg, _ = _save_run(tmp_path, "ppo", obs_clip=TRAINED_CLIP)
    recorded = {key: value for key, value in run_cfg.items() if key != "algo_cfg"}
    (tmp_path / "configs" / "dex_rl_exp.yaml").write_text(yaml.safe_dump(recorded))

    with pytest.raises(ValueError, match="has no algo_cfg"):
        _build_teacher(ckpt, run_cfg["policy"], monkeypatch)


def test_obs_statistics_under_a_disabled_obs_block_raise(tmp_path: Path) -> None:
    """A run config that disables the obs normalizer does not describe a checkpoint carrying
    its statistics, so no clip can be read for them."""
    ckpt, run_cfg, _ = _save_run(tmp_path, "ppo", obs_clip=TRAINED_CLIP)
    reload_cfg = {**run_cfg, "algo_cfg": _algo_cfg(None, obs_enabled=False)}

    with pytest.raises(ValueError, match="normalization.obs disabled"):
        PolicyPlayer(str(ckpt), reload_cfg, device="cpu", num_envs=1)


def test_player_restores_the_runs_value_clip(tmp_path: Path) -> None:
    ckpt, run_cfg, _ = _save_run(tmp_path, "ppo", obs_clip=TRAINED_CLIP, value_clip=0.5)

    player = PolicyPlayer(str(ckpt), run_cfg, device="cpu", num_envs=1)

    assert player.policy.value_normalizer.clip == 0.5


def test_value_statistics_under_a_disabled_value_block_raise(tmp_path: Path) -> None:
    ckpt, run_cfg, _ = _save_run(tmp_path, "ppo", obs_clip=TRAINED_CLIP, value_clip=0.5)
    reload_cfg = {**run_cfg, "algo_cfg": _algo_cfg(TRAINED_CLIP)}

    with pytest.raises(ValueError, match="normalization.value disabled"):
        PolicyPlayer(str(ckpt), reload_cfg, device="cpu", num_envs=1)
