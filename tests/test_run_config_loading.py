"""A present but malformed teacher config must never look like a missing file."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from dex_rl.utils.checkpoint import load_run_config


@pytest.fixture
def wandb_files(tmp_path, monkeypatch):
    import wandb

    files = {}
    requested = []

    def file(name):
        def download(*, root, replace):
            requested.append(name)
            if name not in files:
                raise ValueError(f"File {name} does not exist")
            target = Path(root) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(files[name], encoding="utf-8")

        return SimpleNamespace(name=name, download=download, direct_url=None)

    monkeypatch.setattr(
        wandb, "Api", lambda *, timeout: SimpleNamespace(run=lambda ref: SimpleNamespace(files=lambda names: [file(name) for name in names if name in files]))
    )
    return files, requested


@pytest.mark.parametrize("filename", ["configs/dex_rl_exp.yaml", "dex_rl_exp.yaml"])
@pytest.mark.parametrize(
    "contents",
    [
        "eye: !!python/tuple [1, 2, 3]",
        "policy: [unterminated",
        "scalar",
        "[1, 2]",
        "[]",
        "false",
        "0",
        "",
        " \n  \n",
        "# snapshot metadata\n",
        "null\n",
        "~\n",
    ],
)
def test_present_invalid_wandb_config_raises_instead_of_using_a_fallback(
    wandb_files, filename, contents
):
    files, requested = wandb_files
    files[filename] = contents
    if filename.startswith("configs/"):
        files["dex_rl_exp.yaml"] = "policy: {name: incorrect_fallback}"

    with pytest.raises(yaml.YAMLError, match="dex_rl_exp.yaml"):
        load_run_config("wandb:entity/project/teacher#latest")

    assert requested[-1] == filename


@pytest.mark.parametrize("filename", ["configs/dex_rl_exp.yaml", "dex_rl_exp.yaml"])
def test_wandb_config_loads_and_migrates_from_either_supported_location(wandb_files, filename):
    files, _ = wandb_files
    files[filename] = yaml.safe_dump(
        {
            "policy": {"graph": {"action": {"type": "GaussianActionHeadBlock"}}},
            "evaluation": {"eye": (1.0, 2.0, 3.0)},
        }
    )
    cfg = load_run_config("wandb:entity/project/teacher#best")
    assert cfg["policy"]["graph"]["action"]["sigma_mode"] == "free"
    assert cfg["evaluation"]["eye"] == [1.0, 2.0, 3.0]


def test_missing_wandb_config_preserves_optional_config_behavior(wandb_files):
    _, requested = wandb_files
    assert load_run_config("wandb:entity/project/teacher") == {}
    assert requested == []


@pytest.mark.parametrize(
    "contents",
    [
        "eye: !!python/tuple [1, 2, 3]",
        "scalar",
        "[1]",
        "[]",
        "false",
        "0",
        "",
        " \n  \n",
        "# snapshot metadata\n",
        "null\n",
        "~\n",
    ],
)
def test_invalid_local_config_names_the_file_and_how_to_resave_it(tmp_path, contents):
    config = tmp_path / "configs" / "dex_rl_exp.yaml"
    config.parent.mkdir()
    config.write_text(contents, encoding="utf-8")
    with pytest.raises(yaml.YAMLError, match="Re-save.*CheckpointManager"):
        load_run_config(str(tmp_path / "nn" / "teacher.pth"))


def test_remote_config_transport_failure_is_not_absence(monkeypatch):
    import wandb
    def failed(*args, **kwargs):
        raise ConnectionError("gateway unavailable")
    monkeypatch.setattr(wandb, "Api", lambda **kwargs: SimpleNamespace(run=failed))
    with pytest.raises(ConnectionError, match="gateway unavailable"):
        load_run_config("wandb:entity/project/run")


def test_run_config_uses_verified_direct_download(tmp_path, monkeypatch):
    import wandb

    from dex_rl.utils import checkpoint
    file = SimpleNamespace(name='configs/dex_rl_exp.yaml', direct_url='https://storage/config', size=21, md5='hash')
    monkeypatch.setattr(wandb, 'Api', lambda **kwargs: SimpleNamespace(
        run=lambda ref: SimpleNamespace(files=lambda **kwargs: [file])))
    def download(url, destination, **kwargs):
        assert url == file.direct_url and kwargs == {'expected_size': 21, 'expected_md5': 'hash'}
        Path(destination).write_text('policy: {name: teacher}')
    monkeypatch.setattr(checkpoint, 'download_verified', download)
    assert load_run_config('wandb:entity/project/run')['policy']['name'] == 'teacher'


def test_resume_config_download_failure_is_broadcast_before_raising(monkeypatch):
    from unittest.mock import Mock

    import torch.distributed as dist

    from dex_rl.utils import checkpoint
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    ctx = SimpleNamespace(is_distributed=True, world_size=2, global_rank=0,
                          broadcast_object=Mock(side_effect=lambda value: value))
    monkeypatch.setattr(checkpoint, 'load_run_config', Mock(side_effect=ConnectionError('gateway')))
    with pytest.raises(RuntimeError, match='gateway'):
        checkpoint.load_run_config_for_resume('wandb:e/p/r', ctx)
    assert ctx.broadcast_object.call_args.args[0] == (None, 'ConnectionError: gateway')
