"""Direct-URL checkpoint download: streamed, size- and md5-verified, never leaves a partial file."""

import base64
import hashlib
from unittest.mock import MagicMock, patch

import pytest

from dex_rl.utils import checkpoint


def _response(chunks):
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.return_value = iter(chunks)
    response.raise_for_status.return_value = None
    return response


def _session(response):
    """``_storage_session()`` stand-in: a context manager whose ``get`` yields ``response``."""
    session = MagicMock()
    session.__enter__.return_value = session
    session.get.return_value = response
    return session


def _failing_chunks():
    yield b"abc"
    raise ConnectionError("stream reset")


def test_download_verified_writes_and_checks(tmp_path):
    payload = b"policy-bytes" * 1000
    md5 = base64.b64encode(hashlib.md5(payload).digest()).decode()
    dest = tmp_path / "best.pth"
    with patch.object(checkpoint, "_storage_session", return_value=_session(_response([payload[:5000], payload[5000:]]))):
        assert checkpoint.download_verified("http://x/f", str(dest), expected_size=len(payload), expected_md5=md5) == str(dest)
    assert dest.read_bytes() == payload
    assert not (tmp_path / "best.pth.part").exists()


@pytest.mark.parametrize("kwargs", [{"expected_size": 1}, {"expected_md5": "bogus"}])
def test_download_verified_rejects_mismatch_and_cleans_up(tmp_path, kwargs):
    dest = tmp_path / "best.pth"
    with patch.object(checkpoint, "_storage_session", return_value=_session(_response([b"abc"]))):
        with pytest.raises(OSError):
            checkpoint.download_verified("http://x/f", str(dest), **kwargs)
    assert not dest.exists() and not (tmp_path / "best.pth.part").exists()


def test_download_verified_interrupted_stream_leaves_no_partial_file(tmp_path):
    dest = tmp_path / "best.pth"
    response = _response([])
    response.iter_content.side_effect = lambda **kwargs: _failing_chunks()
    with patch.object(checkpoint, "_storage_session", return_value=_session(response)):
        with pytest.raises(ConnectionError):
            checkpoint.download_verified("http://x/f", str(dest))
    assert not dest.exists() and not (tmp_path / "best.pth.part").exists()


def test_storage_session_retries_and_carries_wandb_headers():
    from wandb.sdk import wandb_setup
    settings = MagicMock()
    settings.x_extra_http_headers = {"X-Proxy": "1"}
    with patch.object(wandb_setup, "singleton", return_value=MagicMock(settings=settings)), \
            patch("wandb.setup", side_effect=AssertionError("service startup")):
        session = checkpoint._storage_session()
    retry = session.get_adapter("https://x").max_retries
    assert retry.total == 16 and 503 in retry.status_forcelist and 401 not in retry.status_forcelist
    assert session.headers["X-Proxy"] == "1"


def _fresh_run(monkeypatch, tmp_path, run_id, files):
    import sys
    import tempfile

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    dl_dir = str(tmp_path / f"dex_rl_ckpt_example_project_{run_id}")
    fake_run = MagicMock()
    fake_run.files = MagicMock(return_value=files)
    fake_api = MagicMock()
    fake_api.run = MagicMock(return_value=fake_run)
    fake_wandb = MagicMock()
    fake_wandb.Api = MagicMock(return_value=fake_api)
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    return dl_dir


def test_resolver_takes_the_direct_url_branch(monkeypatch, tmp_path):
    f = MagicMock()
    f.name = "latest_t.pth"
    f.direct_url = "https://storage/x/latest_t.pth?sig=1"
    f.size = 0  # W&B reports 0 for an unknown size; the resolver must not demand 0 bytes
    f.md5 = "abc="
    dl_dir = _fresh_run(monkeypatch, tmp_path, "direct", [f])
    seen = {}

    def fake_download(url, destination, *, expected_size=None, expected_md5=None):
        seen.update(url=url, destination=destination, expected_size=expected_size, expected_md5=expected_md5)
        with open(destination, "wb") as out:
            out.write(b"bytes")
        return destination

    with patch.object(checkpoint, "download_verified", side_effect=fake_download):
        resolved = checkpoint.resolve_checkpoint("wandb:example/project/direct")
    assert resolved == f"{dl_dir}/nn/latest_t.pth"
    assert seen["url"] == f.direct_url and seen["expected_size"] is None and seen["expected_md5"] == "abc="
    f.download.assert_not_called()


def test_resolver_without_direct_url_keeps_file_download(monkeypatch, tmp_path):
    f = MagicMock()
    f.name = "latest_t.pth"
    f.direct_url = None

    def legacy_download(root, replace):
        with open(f"{root}/latest_t.pth", "wb") as out:
            out.write(b"bytes")

    f.download = MagicMock(side_effect=legacy_download)
    dl_dir = _fresh_run(monkeypatch, tmp_path, "legacy", [f])
    with patch.object(checkpoint, "download_verified", side_effect=AssertionError("direct branch taken")):
        resolved = checkpoint.resolve_checkpoint("wandb:example/project/legacy")
    assert resolved == f"{dl_dir}/nn/latest_t.pth"
    f.download.assert_called_once()


def test_interrupted_body_retries_from_zero(tmp_path):
    import requests
    def broken():
        yield b"partial"
        raise requests.exceptions.ChunkedEncodingError("reset")
    first = _response([])
    first.iter_content.side_effect = lambda **kwargs: broken()
    good = _response([b"complete"])
    dest = tmp_path / "policy.pth"
    with patch.object(checkpoint, "_storage_session", side_effect=[_session(first), _session(good)]):
        checkpoint.download_verified("https://x/file", str(dest), expected_size=8)
    assert dest.read_bytes() == b"complete"


@pytest.mark.parametrize('changes_again', [False, True])
def test_mutable_run_file_refreshes_metadata_once(monkeypatch, tmp_path, changes_again):
    from types import SimpleNamespace
    payload = b'new version'
    fresh = SimpleNamespace(name='latest.pth', direct_url='https://x/new', size=len(payload), md5=None)
    old = SimpleNamespace(name='latest.pth', direct_url='https://x/old', size=1, md5=None)
    run = MagicMock()
    run.file.return_value = old if changes_again else fresh
    monkeypatch.setattr(checkpoint, '_storage_session', lambda: _session(_response([payload])))
    if changes_again:
        with pytest.raises(OSError):
            checkpoint.download_run_file(old, str(tmp_path), run=run)
        assert not (tmp_path / 'latest.pth').exists()
    else:
        result = checkpoint.download_run_file(old, str(tmp_path), run=run)
        assert open(result, 'rb').read() == payload
    run.file.assert_called_once_with('latest.pth')
    assert not (tmp_path / 'latest.pth.part').exists()


def test_artifact_config_ref_does_not_query_a_run(monkeypatch):
    with patch('wandb.Api') as api:
        with pytest.raises(ValueError, match='artifact'):
            checkpoint.load_run_config('wandb:entity/project/model:v3')
        api.assert_not_called()


@pytest.mark.parametrize("status", [401, 403, 404])
def test_storage_auth_error_refreshes_metadata_once(monkeypatch, tmp_path, status):
    from types import SimpleNamespace

    import requests

    file = SimpleNamespace(name="latest.pth", direct_url="https://x/old", size=1, md5=None)
    fresh = SimpleNamespace(name="latest.pth", direct_url="https://x/new", size=1, md5=None)
    response = requests.Response()
    response.status_code = status
    error = requests.HTTPError(response=response)
    download = MagicMock(side_effect=[error, None])
    monkeypatch.setattr(checkpoint, "download_verified", download)
    run = MagicMock()
    run.file.return_value = fresh
    if status == 404:
        with pytest.raises(requests.HTTPError):
            checkpoint.download_run_file(file, str(tmp_path), run=run)
        run.file.assert_not_called()
    else:
        checkpoint.download_run_file(file, str(tmp_path), run=run)
        run.file.assert_called_once_with("latest.pth")
        assert download.call_args.args[0] == fresh.direct_url
        download.side_effect = [error, error]
        with pytest.raises(requests.HTTPError):
            checkpoint.download_run_file(file, str(tmp_path), run=run)
        assert download.call_count == 4


@pytest.mark.parametrize("failure", [KeyboardInterrupt, SystemExit])
def test_resume_interrupt_notifies_peers_before_reraising(monkeypatch, failure):
    from types import SimpleNamespace

    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    error = failure("interrupted")
    monkeypatch.setattr(checkpoint, "load_run_config", MagicMock(side_effect=error))
    broadcast = MagicMock(side_effect=lambda result: result)
    ctx = SimpleNamespace(is_distributed=True, world_size=2, global_rank=0, broadcast_object=broadcast)
    with pytest.raises(failure, match="interrupted"):
        checkpoint.load_run_config_for_resume("resume.pth", ctx)
    payload = broadcast.call_args.args[0]
    assert payload[0] is None and failure.__name__ in payload[1]
    peer = SimpleNamespace(is_distributed=True, world_size=2, global_rank=1,
                           broadcast_object=MagicMock(return_value=payload))
    with pytest.raises(RuntimeError, match=failure.__name__):
        checkpoint.load_run_config_for_resume("resume.pth", peer)


def test_cached_checkpoint_repairs_missing_sibling_config(tmp_path, monkeypatch):
    from types import SimpleNamespace

    nn = tmp_path / "nn"
    nn.mkdir()
    saved = nn / "latest.pth"
    saved.touch()
    cfg = tmp_path / "configs"
    cfg.mkdir()
    remote_config = SimpleNamespace(name="configs/dex_rl_exp.yaml")
    run = SimpleNamespace(files=lambda: [remote_config])

    def download(file, destination, **kwargs):
        assert file is remote_config
        path = cfg / "dex_rl_exp.yaml"
        path.write_text("policy: {marker: teacher}\n")
        return str(path)

    monkeypatch.setattr(checkpoint, "download_run_file", download)
    resolved = checkpoint._resolve_run_under_lock(
        run=run, run_id="probe", nn_dir=str(nn), cfg_dir=str(cfg), prefer="latest")
    assert resolved == str(saved)
    assert checkpoint.load_run_config(resolved)["policy"]["marker"] == "teacher"


def test_run_artifact_uses_the_cache_sibling_config(tmp_path):
    from pathlib import Path
    from types import SimpleNamespace

    nn, cfg = tmp_path / "cache/nn", tmp_path / "cache/configs"
    nn.mkdir(parents=True)
    cfg.mkdir()
    (cfg / "dex_rl_exp.yaml").write_text("policy: {marker: teacher}\n")

    def download(root=None):
        directory = Path(root) if root is not None else tmp_path / "artifact"
        directory.mkdir(exist_ok=True)
        (directory / "model.pth").touch()
        (directory / "model_meta.pkl").write_bytes(b"attachment")
        return str(directory)

    artifact = SimpleNamespace(type="model", aliases=["latest"], name="probe", download=download)
    run = SimpleNamespace(files=lambda: [], logged_artifacts=lambda: [artifact])
    resolved = checkpoint._resolve_run_under_lock(
        run=run, run_id="probe", nn_dir=str(nn), cfg_dir=str(cfg), prefer="latest")
    assert checkpoint.load_run_config(resolved)["policy"]["marker"] == "teacher"
    assert Path(resolved).with_name("model_meta.pkl").read_bytes() == b"attachment"


def test_explicit_selector_reverification_is_logged_not_printed(monkeypatch, tmp_path, caplog, capsys):
    """An explicit selector over a populated cache re-verifies against the remote run; the
    notice goes through the module logger, not stdout."""
    import logging
    from pathlib import Path
    from types import SimpleNamespace

    nn, cfg = tmp_path / "cache/nn", tmp_path / "cache/configs"
    nn.mkdir(parents=True)
    cfg.mkdir()
    (cfg / "dex_rl_exp.yaml").write_text("policy: {}\n")
    (nn / "latest_x.pth").write_bytes(b"stale")
    remote = SimpleNamespace(name="nn/latest_x.pth")
    run = SimpleNamespace(files=lambda: [remote])

    def download(file, destination, **kwargs):
        assert file is remote
        path = Path(destination) / "latest_x.pth"
        path.write_bytes(b"fresh")
        return str(path)

    monkeypatch.setattr(checkpoint, "download_run_file", download)
    with caplog.at_level(logging.INFO, logger="dex_rl.utils.checkpoint"):
        resolved = checkpoint._resolve_run_under_lock(
            run=run, run_id="probe", nn_dir=str(nn), cfg_dir=str(cfg), prefer="latest", verify_remote=True)
    assert resolved == str(nn / "latest_x.pth") and (nn / "latest_x.pth").read_bytes() == b"fresh"
    [record] = [r for r in caplog.records if "re-verifying" in r.getMessage()]
    assert record.levelno == logging.INFO
    assert record.getMessage() == (f"[checkpoint] cache {nn} has 1 file(s); explicit selector → "
                                   "re-verifying against the remote run")
    assert "re-verifying" not in capsys.readouterr().out
