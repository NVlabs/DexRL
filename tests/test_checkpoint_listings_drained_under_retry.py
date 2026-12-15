"""W&B listings and lookups in the checkpoint module are drained whole under the bounded retry.

A listing whose lazy iterator fails on a late page is discarded with its partial rows and
taken again from the start, so a resolve never acts on half a file list or half an artifact
list; the client construction and the artifact lookup are retried the same way while the
artifact byte transfer stays single-shot. Fake SDK objects, no service calls."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from dex_rl.utils import checkpoint as ck


class Pages:
    def __init__(self, stale, good, *, forever=False):
        self.stale, self.good = stale, good
        self.forever = forever
        self.calls = []
        self.error = RuntimeError("busy on page two")

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.forever or len(self.calls) == 1:
            yield from self.stale
            raise self.error
        yield from self.good


@pytest.fixture
def sleeps(monkeypatch):
    result = []
    monkeypatch.setattr(ck.time, "sleep", result.append)
    return result


def inner(run, root, prefer="latest"):
    nn, cfg = root / "nn", root / "configs"
    nn.mkdir(exist_ok=True)
    cfg.mkdir(exist_ok=True)
    return ck._resolve_run_under_lock(run=run, run_id="r1", nn_dir=str(nn),
                                     cfg_dir=str(cfg), prefer=prefer, group_tag=None)


def test_config_partial_dictionary_discarded(monkeypatch, tmp_path, sleeps):
    pages = Pages([NS(name="configs/dex_rl_exp.yaml", text="stale: true")],
                  [NS(name="dex_rl_exp.yaml", text="fresh: true")])
    run = NS(files=pages)
    lookups = []
    def lookup(ref):
        lookups.append(ref)
        return run
    monkeypatch.setitem(sys.modules, "wandb", NS(Api=lambda timeout: NS(run=lookup)))
    downloads = []
    def download(f, directory, **kwargs):
        assert len(pages.calls) == 2
        assert kwargs["run"] is run
        downloads.append(f.name)
        path = Path(directory) / "dex_rl_exp.yaml"
        path.write_text(f.text)
        return str(path)
    monkeypatch.setattr(ck, "download_run_file", download)
    assert ck.load_run_config("wandb:e/p/r#best") == {"fresh": True}
    assert downloads == ["dex_rl_exp.yaml"]
    assert lookups == ["e/p/r"]
    assert pages.calls == [{"names": ["configs/dex_rl_exp.yaml", "dex_rl_exp.yaml"]}] * 2
    assert len(sleeps) == 1


def test_run_partial_list_discarded_and_attachment_order(monkeypatch, tmp_path, sleeps):
    names = ["configs/dex_rl_exp.yaml", "nn/latest_1.pth", "nn/latest_1_meta.pkl"]
    pages = Pages([NS(name="nn/latest_999.pth")], [NS(name=n) for n in names])
    run = NS(files=pages)
    downloads = []
    def download(f, directory, **kwargs):
        assert len(pages.calls) == 2
        assert kwargs["run"] is run
        downloads.append(f.name)
        return str(Path(directory) / Path(f.name).name)
    monkeypatch.setattr(ck, "download_run_file", download)
    assert inner(run, tmp_path).endswith("/latest_1.pth")
    assert downloads == [names[0], names[2], names[1]]
    assert len(sleeps) == 1


@pytest.mark.parametrize("prefer,expected", [("best", "B"), ("latest", "C")])
def test_partial_artifacts_discarded(monkeypatch, tmp_path, sleeps, prefer, expected):
    downloads = []
    def artifact(name, aliases):
        def download(root):
            downloads.append(name)
            dest = Path(root) / name
            dest.mkdir()
            (dest / "model.pth").write_bytes(b"fake")
            return str(dest)
        return NS(name=name, aliases=aliases, type="model", download=download)
    pages = Pages([artifact("stale", ["best"])],
                  [artifact("B", ["best"]), artifact("C", [])])
    run = NS(files=lambda: [], logged_artifacts=pages)
    assert Path(inner(run, tmp_path, prefer)).parent.name == expected
    assert downloads == [expected]
    assert len(pages.calls) == 2 and len(sleeps) == 1


def test_exhausted_pagination_preserves_exception_and_has_no_downloads(monkeypatch, tmp_path, sleeps):
    pages = Pages([NS(name="nn/latest_1.pth")], [], forever=True)
    def forbidden(*args, **kwargs):
        pytest.fail("partial listing must not download")
    monkeypatch.setattr(ck, "download_run_file", forbidden)
    with pytest.raises(RuntimeError) as exc:
        inner(NS(files=pages), tmp_path)
    assert exc.value is pages.error
    assert len(pages.calls) == 5 and len(sleeps) == 4


@pytest.mark.parametrize("transfer_error", [False, True])
def test_artifact_lookup_retries_but_transfer_not_retried(monkeypatch, tmp_path, sleeps, transfer_error):
    constructions, lookups, downloads = [], [], []
    (tmp_path / "model.pth").write_bytes(b"fake")
    error = RuntimeError("transfer failed")
    def download():
        downloads.append(1)
        if transfer_error:
            raise error
        return str(tmp_path)
    def lookup(ref, type):
        lookups.append((ref, type))
        if len(lookups) == 1:
            raise RuntimeError("lookup busy")
        return NS(download=download)
    def api(timeout):
        constructions.append(timeout)
        if len(constructions) == 1:
            raise RuntimeError("constructor busy")
        return NS(artifact=lookup)
    monkeypatch.setitem(sys.modules, "wandb", NS(Api=api))
    if transfer_error:
        with pytest.raises(RuntimeError) as exc:
            ck.resolve_checkpoint("wandb:e/p/model:best")
        assert exc.value is error
    else:
        assert ck.resolve_checkpoint("wandb:e/p/model:best") == str(tmp_path / "model.pth")
    assert constructions == [120, 120]
    assert lookups == [("e/p/model:best", "model")] * 2
    assert downloads == [1] and len(sleeps) == 2
