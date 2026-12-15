"""Quick test for write_wandb_run_sidecar.

Validates that ``run_sync_training`` persists a ``wandb_run.txt`` sidecar
to ``run_dir`` after wandb init, in the canonical ``wandb:entity/project/run_id``
form. The CI student phase reads this file via ``cat`` and forwards the
contents to ``--teacher_ckpt`` — keep that contract green.
"""
import sys
from types import SimpleNamespace


def _stub_wandb(monkeypatch, *, entity, project, run_id):
    """Inject a fake ``wandb`` module exposing a ``.run`` with the requested fields."""
    fake = SimpleNamespace(
        run=SimpleNamespace(entity=entity, project=project, id=run_id)
    )
    monkeypatch.setitem(sys.modules, "wandb", fake)


def test_writes_canonical_ref(tmp_path, monkeypatch):
    _stub_wandb(monkeypatch, entity="example", project="project_ci", run_id="abc123")
    from dex_rl.utils.training import write_wandb_run_sidecar

    ref = write_wandb_run_sidecar(str(tmp_path))

    assert ref == "wandb:example/project_ci/abc123"
    sidecar = tmp_path / "wandb_run.txt"
    assert sidecar.exists()
    assert sidecar.read_text().strip() == "wandb:example/project_ci/abc123"


def test_no_active_run_is_a_noop(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(run=None))
    from dex_rl.utils.training import write_wandb_run_sidecar

    assert write_wandb_run_sidecar(str(tmp_path)) is None
    assert not (tmp_path / "wandb_run.txt").exists()


def test_ref_is_resolve_checkpoint_compatible(tmp_path, monkeypatch):
    """The written ref must parse the same way ``resolve_checkpoint`` does."""
    _stub_wandb(monkeypatch, entity="nv", project="proj", run_id="xyz789")
    from dex_rl.utils.training import write_wandb_run_sidecar

    ref = write_wandb_run_sidecar(str(tmp_path))
    # Mirror the parsing in src/dex_rl/utils/checkpoint.py::resolve_checkpoint
    assert ref.startswith("wandb:")
    parts = ref[len("wandb:"):].split("/")
    assert len(parts) == 3, f"expected entity/project/run_id, got {parts!r}"
    entity, project, run_id = parts
    assert (entity, project, run_id) == ("nv", "proj", "xyz789")
