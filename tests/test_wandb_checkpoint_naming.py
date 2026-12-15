"""Pin the wandb checkpoint upload naming contract.

The bug this guards against: ``WandbLogger.save_checkpoint`` previously
hard-coded ``latest_{name}.pth`` regardless of the ``is_best`` flag, so
every checkpoint — periodic AND best — overwrote the same file in
wandb. On a long-running teacher that collapses (lift→0 around iter
~5000 in the dex setup), the FINAL ``latest_*.pth`` ended up
being a degenerate post-collapse checkpoint. Downstream distillation
pulling the teacher via ``wandb:entity/project/run_id`` then got that
useless checkpoint and produced useless students.

Fix (pinned here):

  1. ``is_best=True``  → uploads as ``best_{name}.pth`` (stable across
     iters; only overwritten when reward improves).
  2. ``is_best=False`` → uploads as ``latest_{name}.pth`` (periodic).
  3. ``resolve_checkpoint`` for a plain ``wandb:`` run ref defaults to
     ``latest_*.pth``. ``best_*.pth`` is opt-in via a ``#best`` suffix
     because on ADR-curriculum runs (dextrah FMB, classic, graph), peak
     rolling reward — which is what triggers a ``best_*.pth`` save —
     lands in the trivial-difficulty opening phase, NOT at the trained-
     out policy. Defaulting to ``best`` silently misreports eval results
     by 2-3× and looks like a play-script bug.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def _make_fake_wandb_run(run_dir: str):
    """A minimal stand-in for wandb's run object — just enough for
    ``WandbLogger.save_checkpoint``'s file-copy path. We never hit the
    network; we only verify the on-disk naming.
    """
    fake = MagicMock()
    fake.run = MagicMock()
    fake.run.dir = run_dir
    # Capture all save() calls so the test can introspect what got
    # "uploaded" (which here means: copied into run_dir and registered
    # with wandb.save).
    fake.save = MagicMock()
    return fake


def test_save_checkpoint_uses_best_prefix_when_is_best_true(tmp_path):
    """``is_best=True`` → file is named ``best_{name}.pth``.

    Without this, every "best" reward checkpoint clobbered the prior
    "latest" upload, so the wandb run files only ever showed one
    ``latest_*.pth`` reflecting the most recent (possibly post-collapse)
    state.
    """
    from dex_rl.utils.logger import WandbLogger

    src = tmp_path / "src_ckpt.pth"
    src.write_bytes(b"\x00" * 16)
    run_dir = tmp_path / "wandb_run"
    run_dir.mkdir()

    # Construct without going through __init__ (which would require a
    # live wandb session). Inject the stub directly.
    logger = WandbLogger.__new__(WandbLogger)
    logger._wandb = _make_fake_wandb_run(str(run_dir))
    logger._owns_run = False

    logger.save_checkpoint(str(src), name="my_run", is_best=True)

    expected = run_dir / "nn" / "best_my_run.pth"
    assert expected.exists(), (
        f"Expected ``nn/best_my_run.pth`` to be created in run_dir, but "
        f"only found: {[str(p.relative_to(run_dir)) for p in run_dir.rglob('*') if p.is_file()]}"
    )
    logger._wandb.save.assert_called_once_with(
        str(expected), base_path=str(run_dir), policy="now")


def test_save_checkpoint_uses_latest_prefix_when_is_best_false(tmp_path):
    """``is_best=False`` → file is named ``latest_{name}.pth``.

    Pinned so periodic uploads stay on the ``latest_*.pth`` slot and
    don't collide with the ``best_*.pth`` slot.
    """
    from dex_rl.utils.logger import WandbLogger

    src = tmp_path / "src_ckpt.pth"
    src.write_bytes(b"\x00" * 16)
    run_dir = tmp_path / "wandb_run"
    run_dir.mkdir()

    logger = WandbLogger.__new__(WandbLogger)
    logger._wandb = _make_fake_wandb_run(str(run_dir))
    logger._owns_run = False

    logger.save_checkpoint(str(src), name="my_run", is_best=False)

    expected = run_dir / "nn" / "latest_my_run.pth"
    assert expected.exists()
    logger._wandb.save.assert_called_once_with(
        str(expected), base_path=str(run_dir), policy="now")


def test_save_checkpoint_bucket_tag_naming(tmp_path):
    """``tag`` namespaces a per-bucket best → ``best_{tag}_{name}.pth``.

    Used by per-ADR best selection (``BestCheckpointPolicy`` with a
    ``group_by``): each curriculum bucket gets its own stable file, fetched
    later via ``wandb:...#best:{tag}``. Empty tag keeps the historical
    ``best_{name}.pth`` (covered by the test above).
    """
    from dex_rl.utils.logger import WandbLogger

    src = tmp_path / "src_ckpt.pth"
    src.write_bytes(b"\x00" * 16)
    run_dir = tmp_path / "wandb_run"
    run_dir.mkdir()

    logger = WandbLogger.__new__(WandbLogger)
    logger._wandb = _make_fake_wandb_run(str(run_dir))
    logger._owns_run = False

    logger.save_checkpoint(str(src), name="my_run", is_best=True, tag="adr8")

    expected = run_dir / "nn" / "best_adr8_my_run.pth"
    assert expected.exists(), (
        f"Expected ``nn/best_adr8_my_run.pth``, found: "
        f"{[str(p.relative_to(run_dir)) for p in run_dir.rglob('*') if p.is_file()]}")
    logger._wandb.save.assert_called_once_with(
        str(expected), base_path=str(run_dir), policy="now")


def test_save_checkpoint_best_and_latest_coexist(tmp_path):
    """Repeated calls produce two distinct files (best vs latest) that
    don't overwrite each other. End state: both exist on the run.

    Captures the real production pattern: ``CheckpointManager.step()``
    calls ``_upload(periodic_path)`` then ``_upload(best_path, is_best=
    True)`` when reward improves. Before the fix, the second call
    overwrote the first because both resolved to ``latest_my_run.pth``.
    """
    from dex_rl.utils.logger import WandbLogger

    src = tmp_path / "src_ckpt.pth"
    src.write_bytes(b"\x00" * 16)
    run_dir = tmp_path / "wandb_run"
    run_dir.mkdir()

    logger = WandbLogger.__new__(WandbLogger)
    logger._wandb = _make_fake_wandb_run(str(run_dir))
    logger._owns_run = False

    logger.save_checkpoint(str(src), name="my_run", is_best=False)
    logger.save_checkpoint(str(src), name="my_run", is_best=True)

    nn_dir = run_dir / "nn"
    files = sorted(p.name for p in nn_dir.iterdir())
    assert files == ["best_my_run.pth", "latest_my_run.pth"], (
        f"Expected both files to coexist under ``nn/`` after periodic + best "
        f"upload. Got: {files}"
    )


def test_save_checkpoint_renames_paired_attachments(tmp_path):
    """Attachments use the same stable latest stem as their checkpoint."""
    from dex_rl.utils.logger import WandbLogger

    src = tmp_path / "last_run_ep_10.pth"
    src.write_bytes(b"checkpoint")
    metadata = tmp_path / "last_run_ep_10_meta.pkl"
    metadata.write_bytes(b"metadata")
    run_dir = tmp_path / "wandb_run"
    run_dir.mkdir()

    logger = WandbLogger.__new__(WandbLogger)
    logger._wandb = _make_fake_wandb_run(str(run_dir))
    logger._owns_run = False

    logger.save_checkpoint(
        str(src),
        name="my_run",
        attachments={"_meta.pkl": str(metadata)},
    )

    nn_dir = run_dir / "nn"
    assert (nn_dir / "latest_my_run.pth").read_bytes() == b"checkpoint"
    assert (nn_dir / "latest_my_run_meta.pkl").read_bytes() == b"metadata"
    assert logger._wandb.save.call_count == 2


# ---------------------------------------------------------------------------
# Resolver-side: default is ``latest_*.pth``; ``#best`` opts into ``best``
# ---------------------------------------------------------------------------


def _setup_fake_wandb_run(tmp_path, monkeypatch):
    """Common wandb mock for resolver tests.

    Resolver writes to a deterministic per-node path
    ``<platform temp directory>/dex_rl_ckpt_<entity>_<project>_<run_id>/nn/`` (the
    flock-guarded layout that lets multi-rank training on the same node
    share a single download). We pre-populate that directory with
    ``best_*.pth`` + ``latest_*.pth`` so the resolver's idempotency
    check picks them up without going through the (mocked) wandb API.

    Returns ``(best_path, latest_path)`` for assertions.
    """
    import os
    import shutil
    # Match what resolve_checkpoint builds for "wandb:example/project/teacher123".
    dl_dir = os.path.join(tempfile.gettempdir(), "dex_rl_ckpt_example_project_teacher123")
    # Clean any stale state from a prior test run BEFORE writing the
    # fresh fixture files. monkeypatch's undo doesn't clean filesystem
    # side effects.
    shutil.rmtree(dl_dir, ignore_errors=True)
    try:
        os.unlink(dl_dir + ".lock")
    except FileNotFoundError:
        pass

    nn_dir = os.path.join(dl_dir, "nn")
    cfg_dir = os.path.join(dl_dir, "configs")
    os.makedirs(nn_dir, exist_ok=True)
    os.makedirs(cfg_dir, exist_ok=True)
    best_path = os.path.join(nn_dir, "best_teacher.pth")
    latest_path = os.path.join(nn_dir, "latest_teacher.pth")
    with open(best_path, "wb") as f:
        f.write(b"best")
    with open(latest_path, "wb") as f:
        f.write(b"latest")

    def _make_run_file(name):
        f = MagicMock()
        f.name = name
        f.download = MagicMock()  # no-op — files already on disk
        return f

    fake_run = MagicMock()
    fake_run.files = MagicMock(return_value=[
        _make_run_file("best_teacher.pth"),
        _make_run_file("latest_teacher.pth"),
    ])
    fake_api = MagicMock()
    fake_api.run = MagicMock(return_value=fake_run)
    fake_wandb = MagicMock()
    fake_wandb.Api = MagicMock(return_value=fake_api)
    monkeypatch.setitem(__import__("sys").modules, "wandb", fake_wandb)

    return Path(best_path), Path(latest_path)


def test_resolve_defaults_to_latest(tmp_path, monkeypatch):
    """Plain ``wandb:entity/project/run_id`` resolves to ``latest_*.pth``.

    On ADR-curriculum runs (FMB, classic Kuka-Allegro, the dex
    graph variants), ``best_*.pth`` is saved at peak rolling reward — which
    occurs in the trivial-difficulty opening phase (ADR ~5) and is NOT the
    trained-out policy.  Playing the ``best`` checkpoint back at full
    difficulty underreports success by 2-3× and looks like a play-script
    bug.  Default to ``latest`` so eval matches what wandb's training
    rolling-mean shows at the latest step.
    """
    from dex_rl.utils import checkpoint as ckpt_mod

    _, latest_path = _setup_fake_wandb_run(tmp_path, monkeypatch)
    resolved = ckpt_mod.resolve_checkpoint("wandb:example/project/teacher123")

    assert resolved == str(latest_path), (
        f"Resolver returned {resolved!r}, expected {str(latest_path)!r}. "
        f"A plain wandb run URI must default to ``latest_*.pth`` — "
        f"``best_*.pth`` is opt-in via the ``#best`` suffix."
    )


def test_resolve_best_suffix_opts_into_best(tmp_path, monkeypatch):
    """``wandb:entity/project/run_id#best`` returns ``best_*.pth``.

    Opt-in lane for non-curriculum runs / distillation teachers where
    peak training reward genuinely corresponds to peak policy
    competence.
    """
    from dex_rl.utils import checkpoint as ckpt_mod

    best_path, _ = _setup_fake_wandb_run(tmp_path, monkeypatch)
    resolved = ckpt_mod.resolve_checkpoint("wandb:example/project/teacher123#best")

    assert resolved == str(best_path), (
        f"Resolver returned {resolved!r}, expected {str(best_path)!r}. "
        f"The ``#best`` suffix must select ``best_*.pth`` when both "
        f"flavors are present in the run."
    )


def test_resolve_latest_suffix_is_explicit_default(tmp_path, monkeypatch):
    """``wandb:.../run_id#latest`` is equivalent to no suffix.

    Provided for symmetry with ``#best`` and explicitness — pinning
    behaviour so a future docstring or convention change can't
    accidentally remap it.
    """
    from dex_rl.utils import checkpoint as ckpt_mod

    _, latest_path = _setup_fake_wandb_run(tmp_path, monkeypatch)
    resolved = ckpt_mod.resolve_checkpoint("wandb:example/project/teacher123#latest")

    assert resolved == str(latest_path)


def test_resolve_uses_deterministic_per_run_dir(tmp_path, monkeypatch):
    """Resolver writes to ``<platform temp directory>/dex_rl_ckpt_<entity>_<project>_<run_id>``
    so same-node ranks converge on a single download.

    Multi-node OSMO DDP used to crash with ``FileNotFoundError`` here:
    the previous implementation broadcast a random ``tempfile.mkdtemp``
    path from rank 0, which only existed on rank-0's machine. Other
    nodes inherited a path pointing nowhere, ``torch.load`` raised,
    NCCL collectives in the downstream DDP wrap deadlocked.

    Pinning the deterministic path keyed on the run identifier makes
    each node's resolution local to that node — no cross-node FS
    assumption — and same-node ranks see the same path (so one rank's
    download is reused by siblings).
    """
    from dex_rl.utils import checkpoint as ckpt_mod
    _setup_fake_wandb_run(tmp_path, monkeypatch)
    resolved = ckpt_mod.resolve_checkpoint("wandb:example/project/teacher123")
    assert resolved.startswith(os.path.join(tempfile.gettempdir(), "dex_rl_ckpt_example_project_teacher123/")), (
        f"Expected resolver to write to "
        f"{tempfile.gettempdir()}/dex_rl_ckpt_example_project_teacher123/... but got {resolved!r}. "
        f"Deterministic path keyed on (entity, project, run_id) is what "
        f"lets same-node multi-rank training share a single download."
    )


def test_resolve_unknown_suffix_raises(tmp_path, monkeypatch):
    """Misspelled suffix (``#latset``, ``#best_policy``, …) raises rather
    than silently falling through to a default that the user didn't ask
    for."""
    from dex_rl.utils import checkpoint as ckpt_mod

    _setup_fake_wandb_run(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="suffix"):
        ckpt_mod.resolve_checkpoint("wandb:example/project/teacher123#latset")


# ---------------------------------------------------------------------------
# Selective download: resolve fetches ONLY the chosen checkpoint, not all
# ---------------------------------------------------------------------------


def _setup_multi_ckpt_run(monkeypatch, run_id):
    """Fake wandb run with MANY ``.pth`` files and an EMPTY local cache, so
    the resolver exercises the DOWNLOAD path (not the idempotency cache).

    Each file's ``.download()`` writes a stub so ``_download_to`` succeeds;
    the per-file mocks let the test assert exactly which files were fetched.
    Returns ``{key: fake_file}``.
    """
    import os
    import shutil

    dl_dir = os.path.join(tempfile.gettempdir(), f"dex_rl_ckpt_example_project_{run_id}")
    shutil.rmtree(dl_dir, ignore_errors=True)
    try:
        os.unlink(dl_dir + ".lock")
    except FileNotFoundError:
        pass

    def _make_run_file(name):
        f = MagicMock()
        f.name = name

        def _dl(root, replace=True, _n=name):
            dest = os.path.join(root, _n)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "wb") as fh:
                fh.write(b"x")

        f.download = MagicMock(side_effect=_dl)
        return f

    files = {
        "best_adr0":  _make_run_file("nn/best_adr0_run.pth"),
        "best_adr10": _make_run_file("nn/best_adr10_run.pth"),
        "best_adr10_meta": _make_run_file("nn/best_adr10_run_meta.pkl"),
        "latest":     _make_run_file("nn/latest_run.pth"),
        "latest_meta": _make_run_file("nn/latest_run_meta.pkl"),
        "cfg":        _make_run_file("configs/dex_rl_exp.yaml"),
    }
    fake_run = MagicMock()
    fake_run.files = MagicMock(return_value=list(files.values()))
    fake_api = MagicMock()
    fake_api.run = MagicMock(return_value=fake_run)
    fake_wandb = MagicMock()
    fake_wandb.Api = MagicMock(return_value=fake_api)
    monkeypatch.setitem(__import__("sys").modules, "wandb", fake_wandb)
    return files


def test_resolve_downloads_only_selected_bucket(tmp_path, monkeypatch):
    """``#best:adrN`` must download ONLY that bucket's checkpoint (+ the
    sibling config), not every ``best_adr*.pth`` in the run.

    Regression: ``_resolve_run_under_lock`` used to download every ``.pth``
    then keep one. On an ADR-curriculum teacher (one file per bucket,
    ``best_adr0``..``best_adr23``, plus ``latest``) that was 20+ full
    checkpoint downloads — minutes of stall before training could start.
    """
    from dex_rl.utils import checkpoint as ckpt_mod

    files = _setup_multi_ckpt_run(monkeypatch, run_id="multi456")
    resolved = ckpt_mod.resolve_checkpoint("wandb:example/project/multi456#best:adr10")

    assert os.path.basename(resolved) == "best_adr10_run.pth"
    assert files["best_adr10"].download.called
    assert not files["best_adr0"].download.called, "must not download sibling buckets"
    assert not files["latest"].download.called, "must not download latest when a bucket is asked"
    assert files["cfg"].download.called, "sibling config is still fetched"
    assert files["best_adr10_meta"].download.called, "the bucket's own attachments come along"
    assert not files["latest_meta"].download.called, "other checkpoints' attachments stay remote"


def test_resolve_latest_skips_best_downloads(tmp_path, monkeypatch):
    """A plain run ref (default ``latest``) downloads only ``latest_*.pth``,
    none of the ``best_*`` buckets."""
    from dex_rl.utils import checkpoint as ckpt_mod

    files = _setup_multi_ckpt_run(monkeypatch, run_id="multi789")
    resolved = ckpt_mod.resolve_checkpoint("wandb:example/project/multi789")

    assert os.path.basename(resolved) == "latest_run.pth"
    assert files["latest"].download.called
    assert not files["best_adr0"].download.called
    assert not files["best_adr10"].download.called


def test_resolve_downloads_the_checkpoints_own_attachments(tmp_path, monkeypatch):
    """The selected checkpoint's attachments (``<stem>_<suffix>``, e.g. the
    ``_meta.pkl`` sidecar the logger uploads beside it) land next to the
    ``.pth`` — and only that checkpoint's, not other buckets'."""
    from dex_rl.utils import checkpoint as ckpt_mod
    from dex_rl.utils.checkpoint import checkpoint_attachment_path

    files = _setup_multi_ckpt_run(monkeypatch, run_id="multi654")
    download_order = []
    for fake in files.values():
        write_stub = fake.download.side_effect

        def _record(root, replace=True, _name=fake.name, _write=write_stub):
            download_order.append(_name)
            _write(root, replace)

        fake.download.side_effect = _record
    resolved = ckpt_mod.resolve_checkpoint("wandb:example/project/multi654")

    assert files["latest_meta"].download.called
    assert os.path.isfile(checkpoint_attachment_path(resolved, "_meta.pkl"))
    assert not files["best_adr10_meta"].download.called, "other buckets' attachments stay remote"
    # The .pth lands last: it is the idempotency-cache key, so its presence
    # must certify the attachments are already beside it.
    assert download_order.index("nn/latest_run_meta.pkl") < download_order.index("nn/latest_run.pth")


def test_cache_does_not_misserve_a_different_bucket(tmp_path, monkeypatch):
    """A cached single bucket must NOT be returned for a different bucket
    request — the strict cache check forces a fresh selective download.

    Without strictness the partial on-disk cache (one ``best_adrN``) would
    match a ``#best:adrM`` request via the generic ``best_`` fallback and
    silently hand back the wrong policy.
    """
    from dex_rl.utils import checkpoint as ckpt_mod

    files = _setup_multi_ckpt_run(monkeypatch, run_id="multi321")
    # First request seeds the cache with best_adr10.
    ckpt_mod.resolve_checkpoint("wandb:example/project/multi321#best:adr10")
    # Second request for a different bucket must fetch best_adr0, not reuse adr10.
    resolved = ckpt_mod.resolve_checkpoint("wandb:example/project/multi321#best:adr0")

    assert os.path.basename(resolved) == "best_adr0_run.pth"
    assert files["best_adr0"].download.called


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])


@pytest.fixture(autouse=True)
def isolated_checkpoint_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
