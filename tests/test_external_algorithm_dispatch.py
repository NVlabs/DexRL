"""Generic launch/config behavior for externally registered algorithms."""

from __future__ import annotations

import argparse
import os
from types import SimpleNamespace

import pytest
import yaml

from dex_rl.algos.registry import (
    algorithm_requires_teacher,
    get_algorithm_config_family,
    register_algorithm,
)
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.launch import (
    build_train_parser,
    configure_training_cameras,
    evaluation_requires_viewport,
    model_requires_cameras,
    prepare_play_args,
    validate_train_args,
)

pytestmark = pytest.mark.usefixtures("isolate_algorithm_registry")

ALGORITHM = "test_external_foveated_dagger"


def _register() -> None:
    register_algorithm(
        ALGORITHM,
        config_family="dagger",
        requires_teacher=True,
    )


def test_external_algorithm_resume_restriction_is_declared_in_registry(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    name = "test_resume_restricted_algorithm"

    class Restricted:
        supports_distributed_resume = False

    register_algorithm(name, cls=Restricted)
    monkeypatch.setenv("WORLD_SIZE", "2")
    parser = build_train_parser()
    args = parser.parse_args(["--task", "Task", "--algorithm", name, "--resume", "parent.pth"])
    with pytest.raises(SystemExit):
        validate_train_args(args, [], parser)
    message = capsys.readouterr().err
    assert "--init_policy_ckpt" in message and "--resume" in message
    assert "use --retries" not in message
    args = parser.parse_args(
        ["--task", "Task", "--algorithm", name, "--init_policy_ckpt", "parent.pth"]
    )
    validate_train_args(args, [], parser)


def test_external_algorithm_metadata_and_open_ended_parser():
    _register()
    parser = build_train_parser()
    args = parser.parse_args(
        [
            "--algorithm",
            ALGORITHM,
            "--task",
            "Test-Task",
            "--teacher_ckpt",
            "/tmp/teacher.pth",
        ]
    )

    validate_train_args(args, [], parser)

    assert args.algorithm == ALGORITHM
    assert get_algorithm_config_family(ALGORITHM) == "dagger"
    assert algorithm_requires_teacher(ALGORITHM)


@pytest.mark.parametrize(
    "query",
    [
        get_algorithm_config_family,
        algorithm_requires_teacher,
    ],
)
def test_algorithm_metadata_queries_reject_unknown_names(query):
    with pytest.raises(ValueError, match="Unknown algorithm"):
        query("not_registered")


def test_camera_requirement_comes_from_policy_model():
    assert model_requires_cameras({"policy": {"requires_cameras": True}})
    assert not model_requires_cameras({"policy": {}})
    with pytest.raises(TypeError, match="requires_cameras"):
        model_requires_cameras({"policy": {"requires_cameras": "yes"}})


@pytest.mark.parametrize(
    ("algorithm", "requires_cameras"),
    [
        pytest.param("ppo", True, id="vision-ppo"),
        pytest.param(ALGORITHM, True, id="vision-dagger"),
        pytest.param("ppo", False, id="state-ppo"),
    ],
)
def test_training_camera_requirement_uses_selected_model_for_any_algorithm(
    tmp_path,
    monkeypatch,
    algorithm,
    requires_cameras,
):
    monkeypatch.delenv("ENABLE_CAMERAS", raising=False)
    _register()
    config = tmp_path / "external.yaml"
    with config.open("w") as file:
        yaml.safe_dump(
            {
                "algorithm": algorithm,
                "policy": {"requires_cameras": requires_cameras},
                "algo_cfg": {},
            },
            file,
        )
    args = SimpleNamespace(
        algorithm=algorithm,
        task="Test-Task",
        config_path=str(config),
        distill_modality="state",
    )

    configure_training_cameras(args, [])

    assert args.enable_cameras is requires_cameras
    assert os.environ.get("ENABLE_CAMERAS") == ("1" if requires_cameras else None)


def test_viewport_evaluation_requires_cameras_for_camera_less_policy(
    tmp_path,
    monkeypatch,
):
    monkeypatch.delenv("ENABLE_CAMERAS", raising=False)
    _register()
    config = tmp_path / "external.yaml"
    with config.open("w") as file:
        yaml.safe_dump(
            {
                "algorithm": "ppo",
                "policy": {"requires_cameras": False},
                "algo_cfg": {},
                "evaluation": {
                    "enabled": True,
                    "video": {"enabled": True, "type": "viewport"},
                },
            },
            file,
        )
    args = SimpleNamespace(
        algorithm="ppo",
        task="Test-Task",
        config_path=str(config),
        distill_modality="state",
    )

    run_cfg = configure_training_cameras(args, [])

    assert evaluation_requires_viewport(run_cfg)
    assert args.enable_cameras is True
    assert os.environ["ENABLE_CAMERAS"] == "1"


@pytest.mark.parametrize(
    "evaluation",
    [
        None,
        {},
        {"enabled": True, "video": {"enabled": False, "type": "viewport"}},
        {"enabled": True, "video": {"enabled": True, "type": "observations"}},
    ],
)
def test_non_viewport_evaluation_does_not_require_viewport(evaluation) -> None:
    run_cfg = {"policy": {}}
    if evaluation is not None:
        run_cfg["evaluation"] = evaluation

    assert not evaluation_requires_viewport(run_cfg)


def test_no_prelaunch_config_means_no_viewport_not_a_crash() -> None:
    """For a task whose module imports Isaac Lab, ``configure_training_cameras``
    returns ``None`` before the app launches (cameras off, by design); the
    viewport check must read that as "no viewport", not raise. A task-only
    invocation without ``--config_path`` must not look up evaluation settings
    in ``None``."""
    assert evaluation_requires_viewport(None) is False
    assert evaluation_requires_viewport({}) is False
    assert (
        evaluation_requires_viewport(
            {"evaluation": {"enabled": True, "video": {"enabled": True, "type": "viewport"}}}
        )
        is True
    )


def test_invalid_disabled_evaluation_with_enabled_video_fails_before_launch() -> None:
    with pytest.raises(ValueError, match="requires evaluation.enabled=true"):
        evaluation_requires_viewport(
            {
                "evaluation": {
                    "enabled": False,
                    "video": {"enabled": True, "type": "viewport"},
                }
            }
        )


def test_external_teacher_requirement_uses_registry_metadata():
    _register()
    parser = build_train_parser()
    args = parser.parse_args(
        [
            "--algorithm",
            ALGORITHM,
            "--task",
            "Test-Task",
        ]
    )

    with pytest.raises(SystemExit):
        validate_train_args(args, [], parser)


def test_training_config_resolves_external_dagger_entry_family(
    tmp_path,
    monkeypatch,
):
    _register()
    config = tmp_path / "external.yaml"
    with config.open("w") as file:
        yaml.safe_dump(
            {
                "algorithm": ALGORITHM,
                "policy": {},
                "algo_cfg": {},
            },
            file,
        )
    calls = []

    def _resolve(task_id, algorithm, modality):
        calls.append((task_id, algorithm, modality))
        return str(config)

    monkeypatch.setattr(
        "dex_rl.utils.dex_rl_cfg.resolve_dex_rl_entry_point",
        _resolve,
    )
    args = SimpleNamespace(
        task="Test-Task",
        algorithm=ALGORITHM,
        distill_modality="vision",
        config_path=None,
        num_envs=8,
        device="cpu",
        seed=1,
        experiment_name=None,
        task_module=None,
        amp=False,
        teacher_ckpt="/tmp/teacher.pth",
        init_policy_ckpt=None,
    )

    exp = TrainingRunConfig.from_args(args, [])

    assert calls == [("Test-Task", "dagger", "vision")]
    assert exp.algorithm == ALGORITHM


def test_play_camera_requirement_uses_saved_policy_model(
    tmp_path,
    monkeypatch,
):
    _register()
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.touch()
    run_cfg = {
        "algorithm": ALGORITHM,
        "policy": {"requires_cameras": True},
        "algo_cfg": {},
    }
    monkeypatch.setattr(
        "dex_rl.utils.checkpoint.resolve_checkpoint",
        lambda path: str(checkpoint),
    )
    monkeypatch.setattr(
        "dex_rl.utils.checkpoint.load_run_config",
        lambda path: dict(run_cfg),
    )
    args = argparse.Namespace(
        task="Test-Task",
        checkpoint=str(checkpoint),
        task_module=None,
        best=False,
        gpu=None,
    )

    prepare_play_args(args)

    assert args.enable_cameras is True
    assert args._algorithm == ALGORITHM


def test_play_rejects_checkpoint_without_saved_policy_config(
    tmp_path,
    monkeypatch,
):
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.touch()
    monkeypatch.setattr(
        "dex_rl.utils.checkpoint.resolve_checkpoint",
        lambda path: str(checkpoint),
    )
    monkeypatch.setattr(
        "dex_rl.utils.checkpoint.load_run_config",
        lambda path: {},
    )
    args = argparse.Namespace(
        task="Test-Task",
        checkpoint=str(checkpoint),
        task_module=None,
        best=False,
        gpu=None,
    )

    with pytest.raises(ValueError, match="configs/dex_rl_exp.yaml"):
        prepare_play_args(args)


def test_unresolvable_vision_config_refuses_to_launch_with_cameras_off(monkeypatch):
    """A vision run must not start with cameras silently disabled.

    An unresolved config leaves camera rendering off, and Kit then trains on
    blank images or dies later somewhere unrelated instead of failing here.
    """
    monkeypatch.delenv("ENABLE_CAMERAS", raising=False)
    _register()
    args = SimpleNamespace(
        algorithm="dagger",
        task="Unregistered-Task",
        config_path=None,
        distill_modality="vision",
    )

    with pytest.raises(ValueError, match="distill_modality=vision"):
        configure_training_cameras(args, [])


def test_unresolvable_vision_config_is_accepted_when_cameras_forced_on(monkeypatch):
    """``--enable_cameras`` answers the question the config could not."""
    monkeypatch.delenv("ENABLE_CAMERAS", raising=False)
    _register()
    args = SimpleNamespace(
        algorithm="dagger",
        task="Unregistered-Task",
        config_path=None,
        distill_modality="vision",
        enable_cameras=True,
    )

    assert configure_training_cameras(args, []) is None
    assert args.enable_cameras is True
    assert os.environ.get("ENABLE_CAMERAS") == "1"


def test_unresolvable_state_config_still_launches_without_cameras(monkeypatch):
    """State-only runs need no cameras, so an unresolved config is not fatal."""
    monkeypatch.delenv("ENABLE_CAMERAS", raising=False)
    _register()
    args = SimpleNamespace(
        algorithm="ppo",
        task="Unregistered-Task",
        config_path=None,
        distill_modality="state",
    )

    assert configure_training_cameras(args, []) is None
    assert args.enable_cameras is False
    assert os.environ.get("ENABLE_CAMERAS") is None
