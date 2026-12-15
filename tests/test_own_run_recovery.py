"""Own-run recovery: a fresh launcher restores its run from the newest manifest's bundle on W&B.

W&B is replaced by an in-memory run-file store that keeps what the real one promises and nothing
more: a run file holds its newest upload only, an upload can be lost (a preemption between one
``wandb.save`` and the next), the public API lists a run's files with their size, md5 and storage
URL, the storage serves their current bytes, and ``Api.runs`` filtered by the run id is empty for
an absent run. The learner side is
real: a PPO trains, the real ``CheckpointManager`` saves through the real attached
``WandbLogger``, and a second PPO restores through the native ``--resume`` path.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.local import LocalCollector
from dex_rl.utils import checkpoint
from dex_rl.utils.checkpoint import REWARD_METRIC_KEY, CheckpointManager, load_run_config_for_resume
from tests.fixtures import make_policy

OBS_DIM = 8
ACT_DIM = 3
NUM_ENVS = 4
HORIZON = 4
ENTITY = "nvidia"
PROJECT = "dex-rl-recovery-test"
RUN_ID = "training-workflow-20261008-1"
SEED = 42
MANIFEST = "nn/recovery.json"


# ---------------------------------------------------------------------------
# In-memory W&B run files
# ---------------------------------------------------------------------------


class _CommError(Exception):
    """``wandb.errors.CommError``."""


class _Server:
    def __init__(self) -> None:
        self.files: dict[str, dict[str, bytes]] = {}  # run id -> run-file name -> newest upload
        self.lose: set[str] = set()  # run-file names whose next upload never lands
        self.saved: list[str] = []
        self.downloads: list[str] = []  # run-file names the storage served to the verified downloader
        self.unverified: list[str] = []  # run-file names fetched through File.download, which verifies nothing
        self.truncate: set[str] = set()  # run-file names the storage serves short
        self.api_error: BaseException | None = None
        self.viewer_error: BaseException | None = None
        self.runs_error: BaseException | None = None
        self.download_error: BaseException | None = None
        self.readable_projects = {f"{ENTITY}/{PROJECT}"}
        self.api_calls = 0
        self.busy_once: set[str] = set()  # round trips whose next call draws the service's busy answer
        self.slept: list[float] = []  # the retry backoffs the lookup slept (time.sleep is spied)

    def manifest(self, run_id: str = RUN_ID) -> dict:
        return json.loads(self.files[run_id][MANIFEST])

    def serve(self, run_id: str, name: str) -> bytes:
        """The storage's body for a run file: its current bytes, cut short while ``name`` is in ``truncate``."""
        body = self.files[run_id][name]
        return body[: len(body) // 2] if name in self.truncate else body

    def answer(self, call: str) -> None:
        """The per-process wandb service's one busy answer for ``call`` while it is in ``busy_once``."""
        if call in self.busy_once:
            self.busy_once.discard(call)
            raise Exception("Failed to execute API request: the service process is busy and did not respond in time.")


class _File:
    """``wandb.apis.public.File`` as a run's listing serves it: the ``size``, ``md5`` and signed
    storage ``direct_url`` of the upload current at listing time. ``download`` is wandb's own
    fetch, which writes whatever the storage served to ``root/<name>`` and verifies nothing."""

    def __init__(self, server: _Server, run_id: str, name: str) -> None:
        self._server, self._run_id, self.name = server, run_id, name
        data = server.files[run_id][name]
        self.size = len(data)
        self.md5 = base64.b64encode(hashlib.md5(data).digest()).decode()
        self.direct_url = f"https://storage.test/{run_id}/{name}"

    def download(self, root: str = ".", replace: bool = False, exist_ok: bool = False, api=None):
        self._server.unverified.append(self.name)
        path = Path(root) / self.name
        if path.exists() and not replace:
            raise ValueError("File already exists, pass replace=True to overwrite")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self._server.serve(self._run_id, self.name))
        return open(path)


class _StorageResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        pass

    def raise_for_status(self) -> None:
        pass

    def iter_content(self, chunk_size: int):
        for start in range(0, len(self._body), chunk_size):
            yield self._body[start:start + chunk_size]


class _Storage:
    """The storage the verified downloader streams a ``direct_url`` from (its ``_storage_session``):
    no wandb service on this path, so no busy answer; ``get`` serves the file's current bytes."""

    def __init__(self, server: _Server) -> None:
        self._server = server

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        pass

    def get(self, url: str, stream: bool, timeout) -> _StorageResponse:
        run_id, name = url.removeprefix("https://storage.test/").split("/", 1)
        self._server.downloads.append(name)
        if self._server.download_error is not None:
            raise self._server.download_error
        return _StorageResponse(self._server.serve(run_id, name))


class _PublicRun:
    def __init__(self, server: _Server, run_id: str) -> None:
        self._server, self.id = server, run_id

    def files(self, names=None, pattern=None, per_page: int = 50):
        self._server.answer("files")
        return [_File(self._server, self.id, name) for name in self._server.files[self.id]]

    def file(self, name: str) -> _File:
        """One run file's fresh metadata, as the downloader asks for after a verification failure."""
        return _File(self._server, self.id, name)


class _Api:
    def __init__(self, server: _Server) -> None:
        self._server = server
        server.api_calls += 1
        if server.api_error is not None:
            raise server.api_error
        server.answer("api")

    @property
    def viewer(self):
        if self._server.viewer_error is not None:
            raise self._server.viewer_error
        self._server.answer("viewer")
        return SimpleNamespace(entity=ENTITY, username="ci")

    def project(self, name: str, entity: str | None = None):
        """``Project.id`` raises ``ValueError`` when the server returns a null project
        (absent, or not readable by the viewer: the two are one answer)."""
        readable = f"{entity}/{name}" in self._server.readable_projects
        server = self._server

        class _Project:
            @property
            def id(self) -> str:
                if not readable:
                    raise ValueError(f"Project {name} not found")
                server.answer("project")
                return "UHJvamVjdDox"

        return _Project()

    def runs(self, path: str, filters: dict | None = None, **_):
        if self._server.runs_error is not None:
            raise self._server.runs_error
        self._server.answer("runs")
        assert path == f"{ENTITY}/{PROJECT}"
        run_id = filters["name"]
        return [_PublicRun(self._server, run_id)] if run_id in self._server.files else []


class _ActiveRun:
    """``wandb.run`` of the training process."""

    def __init__(self, run_id: str, run_dir: Path) -> None:
        self.id = run_id
        self.dir = str(run_dir)
        self.config = SimpleNamespace(update=lambda *a, **k: None)


def _install_wandb(monkeypatch: pytest.MonkeyPatch, server: _Server, run_dir: Path) -> ModuleType:
    wandb = ModuleType("wandb")
    errors = ModuleType("wandb.errors")
    errors.CommError = _CommError
    wandb.errors = errors
    wandb.Api = lambda *a, **k: _Api(server)
    wandb.run = _ActiveRun(RUN_ID, run_dir)
    wandb.define_metric = lambda *a, **k: None

    def save(path: str, base_path: str | None = None, policy: str = "live") -> None:
        name = os.path.relpath(path, base_path)
        server.saved.append(name)
        if name in server.lose:
            server.lose.discard(name)
            return
        server.files.setdefault(wandb.run.id, {})[name] = Path(path).read_bytes()

    wandb.save = save
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setitem(sys.modules, "wandb.errors", errors)
    return wandb


# ---------------------------------------------------------------------------
# Learner and launch fixtures
# ---------------------------------------------------------------------------


class _Env:
    def __init__(self) -> None:
        self._steps = torch.zeros(NUM_ENVS)

    def reset(self):
        self._steps.zero_()
        return {"obs": torch.randn(NUM_ENVS, OBS_DIM)}, {}

    def step(self, action):
        self._steps += 1
        terminated = self._steps >= 5
        self._steps[terminated] = 0
        return ({"obs": torch.randn(NUM_ENVS, OBS_DIM)}, torch.randn(NUM_ENVS), terminated,
                torch.zeros(NUM_ENVS, dtype=torch.bool), {})

    def close(self) -> None:
        pass


def _make_ppo():
    buffer = SlotBuffer(horizon=HORIZON, slots_per_round=NUM_ENVS, device="cpu")
    cfg = {
        "obs_shape": (OBS_DIM,), "action_shape": (ACT_DIM,), "num_envs": NUM_ENVS, "device": "cpu",
        "minibatch_size": NUM_ENVS * HORIZON, "num_epochs": 2,
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        "lr_scheduler": {"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler",
                         "num_updates": 100, "lr_min": 1e-6},
        "normalization": {"obs": {"enabled": True, "clip": 5.0}},
    }
    algo = PPO(make_policy(OBS_DIM, ACT_DIM, hidden_dims=[16]), buffer, cfg)
    collector = LocalCollector(_Env(), policy=algo.rollout_policy, buffer=buffer,
                               rollout_horizon=algo.buffer.T, num_envs=NUM_ENVS)
    return algo, collector


def _train(algo, collector, n_updates: int) -> None:
    for update, _ in enumerate(collector):
        algo.update()
        if update >= n_updates - 1:
            break


def _launch_args(**overrides) -> argparse.Namespace:
    values = dict(
        resume=None, resume_own_wandb_run=True, wandb_enabled=True, wandb_project=PROJECT,
        wandb_entity=ENTITY, wandb_run_id=None, wandb_run_name=None, wandb_mode=None,
        wandb_tags=None, wandb_notes=None, wandb_group=None,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _exp(seed: int = SEED, pbt=None) -> SimpleNamespace:
    return SimpleNamespace(seed=seed, pbt=pbt)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Server:
    server = _Server()
    (tmp_path / "wandb_run").mkdir()
    _install_wandb(monkeypatch, server, tmp_path / "wandb_run")
    monkeypatch.setattr(checkpoint, "_storage_session", lambda: _Storage(server))
    monkeypatch.setattr(time, "sleep", server.slept.append)  # the lookup's retry backoffs, recorded not slept
    monkeypatch.setenv("OSMO_WORKFLOW_ID", RUN_ID)
    monkeypatch.setenv("DEX_RL_RECOVERY_CACHE", str(tmp_path / "cache"))
    return server


def _identity(run_id: str = RUN_ID):
    from dex_rl.utils.logger import RunIdentity

    return RunIdentity(entity=ENTITY, project=PROJECT, run_id=run_id)


def _manager(run_dir: Path, *, seed: int = SEED, name: str = "exp", sidecar: bool = True,
             **kwargs) -> CheckpointManager:
    """A run directory with its recorded config, saving through the attached ``WandbLogger``
    the way every host does -- no recovery wiring of its own."""
    from dex_rl.utils.logger import WandbLogger

    def write_sidecar(checkpoint_path: str) -> dict[str, str]:
        path = checkpoint_path[: -len(".pth")] + "_meta.pkl"
        Path(path).write_bytes(b"adr-level-" + os.path.basename(checkpoint_path).encode())
        return {"_meta.pkl": path}

    manager = CheckpointManager(
        str(run_dir / "nn"), name, save_interval=1,
        checkpoint_attachment_writer=write_sidecar if sidecar else None, **kwargs,
    )
    manager.set_logger(WandbLogger(attach=True))
    manager.save_metadata({"algorithm": "ppo", "task": "Test-Task", "seed": seed})
    return manager


def _save(manager: CheckpointManager, algo, update: int) -> str:
    """Save the periodic checkpoint for the completed ``update`` (1-based)."""
    return manager.step(update - 1, {}, algo)


def _trained(tmp_path: Path, updates: int = 1, **manager_kwargs):
    """A PPO trained ``updates`` updates and saved once at that update."""
    algo, collector = _make_ppo()
    _train(algo, collector, updates)
    manager = _manager(tmp_path / "run", **manager_kwargs)
    _save(manager, algo, updates)
    return algo, collector, manager


def _flatten(state, prefix=""):
    if isinstance(state, dict):
        for key, value in state.items():
            yield from _flatten(value, f"{prefix}{key}.")
    elif isinstance(state, (list, tuple)):
        for index, value in enumerate(state):
            yield from _flatten(value, f"{prefix}{index}.")
    else:
        yield prefix, state


def _assert_states_equal(expected: dict, actual: dict) -> None:
    left, right = dict(_flatten(expected)), dict(_flatten(actual))
    assert left.keys() == right.keys()
    for key, value in left.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, right[key]), key
        else:
            assert value == right[key], key


# ---------------------------------------------------------------------------
# c1 — resume at the saved update with optimizer, LR and normalizers
# ---------------------------------------------------------------------------


def test_resume_own_run_restores_update_optimizer_lr_normalizers(server, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    algo, _, _ = _trained(tmp_path, updates=3)
    saved = algo.checkpoint_state()

    args = _launch_args()
    own_run = recover_own_run(args, _exp())

    assert own_run is not None and own_run.bundle is not None and own_run.bundle.update == 3
    assert args.resume == own_run.bundle.path and os.path.isfile(args.resume)
    sidecar = Path(args.resume[: -len(".pth")] + "_meta.pkl")
    assert sidecar.read_bytes() == server.files[RUN_ID]["nn/latest_exp_meta.pkl"]
    assert sidecar.read_bytes().startswith(b"adr-level-last_exp")
    assert load_run_config_for_resume(args.resume)["task"] == "Test-Task"

    fresh, _ = _make_ppo()
    assert CheckpointManager.load(args.resume, fresh) == 3
    _assert_states_equal(saved, fresh.checkpoint_state())
    assert fresh.lr_scheduler.get_last_lr() == algo.lr_scheduler.get_last_lr()


def test_own_run_manifest_binds_the_uploaded_checkpoint_sidecar_and_config(server, tmp_path):
    algo, collector, manager = _trained(tmp_path)
    _train(algo, collector, 1)
    manager.save_final(2, algo)

    manifest = server.manifest()
    assert manifest["schema"] == 1 and manifest["run_id"] == RUN_ID and manifest["update"] == 2
    # save_metadata strips the seed from the config file; the manifest records it beside the text.
    assert manifest["seed"] == SEED and "seed" not in manifest["config"]
    assert manifest["checkpoint"] == "nn/latest_exp.pth"
    assert set(manifest["files"]) == {"nn/latest_exp.pth", "nn/latest_exp_meta.pkl"}
    for name, digest in manifest["files"].items():
        assert hashlib.sha256(server.files[RUN_ID][name]).hexdigest() == digest
    assert manifest["config"] == (tmp_path / "run" / "configs" / "dex_rl_exp.yaml").read_text()
    # Queued after the files it describes, on every periodic and final save.
    assert server.saved[-3:] == ["nn/latest_exp.pth", "nn/latest_exp_meta.pkl", MANIFEST]
    assert server.saved.count(MANIFEST) == 2


def test_own_run_manifest_is_written_without_the_opt_in(server, tmp_path):
    # The writer is every host's attached WandbLogger; the launch flag only governs the reader.
    _trained(tmp_path)
    assert server.manifest()["update"] == 1


def test_own_run_best_save_never_advances_the_manifest(server, tmp_path):
    from dex_rl.utils.logger import WandbLogger

    algo, collector = _make_ppo()
    _train(algo, collector, 1)
    manager = _manager(tmp_path / "run", save_best=True, save_best_after=0)
    manager.step(0, {REWARD_METRIC_KEY: 1.0}, algo)
    manager.step(1, {REWARD_METRIC_KEY: 2.0}, algo)
    # Each step uploads the periodic bundle, then the best one; the manifest follows only the first.
    assert server.saved[-2:] == ["nn/best_exp.pth", "nn/best_exp_meta.pkl"]
    manifest = server.manifest()
    assert manifest["update"] == 2 and manifest["checkpoint"] == "nn/latest_exp.pth"

    with pytest.raises(ValueError, match="is_best=True"):
        WandbLogger(attach=True).save_checkpoint(str(tmp_path / "run" / "nn" / "best_exp.pth"), is_best=True,
                                                 update=3, config_path=manager.run_config_path)


def test_own_run_next_save_never_rewrites_a_file_an_upload_is_still_reading(server, tmp_path):
    # W&B reads a queued run file when its upload runs, which can be after the next save. A save
    # that rewrote ``nn/latest_*`` in place truncated the file under that upload: a 331 MB
    # checkpoint saved every few seconds reached the run empty, and every bundle read as torn.
    wandb = sys.modules["wandb"]
    uploads: dict[str, list] = {}

    def save(path: str, base_path: str | None = None, policy: str = "live") -> None:
        uploads.setdefault(os.path.relpath(path, base_path), []).append(open(path, "rb"))

    algo, collector = _make_ppo()
    _train(algo, collector, 1)
    manager = _manager(tmp_path / "run")
    wandb.save = save
    _save(manager, algo, 1)
    first = {name: Path(wandb.run.dir, name).read_bytes() for name in uploads}
    _train(algo, collector, 1)
    _save(manager, algo, 2)

    assert set(first) == {"nn/latest_exp.pth", "nn/latest_exp_meta.pkl", MANIFEST}
    for name, (in_flight, newest) in uploads.items():
        with in_flight, newest:
            assert in_flight.read() == first[name], name
            assert newest.read() == Path(wandb.run.dir, name).read_bytes() != first[name], name


def test_own_run_selects_by_update_not_by_checkpoint_name(server, tmp_path):
    # dex-scale names its checkpoint per relaunch: the newest save wins, whatever it is called.
    from dex_rl.utils.recovery import own_run_checkpoint

    algo, collector = _make_ppo()
    _train(algo, collector, 1)
    _save(_manager(tmp_path / "first", name="relaunch-b"), algo, 1)
    _train(algo, collector, 1)
    _save(_manager(tmp_path / "second", name="relaunch-a"), algo, 2)

    bundle = own_run_checkpoint(_identity(), seed=SEED)
    assert bundle.update == 2 and bundle.path.endswith("nn/latest_relaunch-a.pth")
    assert torch.load(bundle.path, map_location="cpu")["update"] == 2


def test_own_run_checkpoint_is_host_callable_and_names_the_manifest(server, tmp_path):
    from dex_rl.utils.recovery import RecoveredBundle, own_run_checkpoint

    _trained(tmp_path)
    bundle = own_run_checkpoint(_identity(), seed=None)
    digest = hashlib.sha256(server.files[RUN_ID][MANIFEST]).hexdigest()
    assert bundle == RecoveredBundle(path=bundle.path, update=1, digest=digest)
    assert Path(bundle.path).parent.parent.name == f"m-000000001-{digest[:12]}"


def test_own_run_manifest_upload_failure_logs_and_training_continues(server, tmp_path, caplog):
    algo, collector = _make_ppo()
    _train(algo, collector, 1)
    manager = _manager(tmp_path / "run")
    os.remove(manager.run_config_path)
    with caplog.at_level(logging.ERROR, logger="dex_rl.utils.checkpoint"):
        path = _save(manager, algo, 1)
    assert os.path.isfile(path)
    assert "failed to upload checkpoint" in caplog.text
    assert MANIFEST not in server.files[RUN_ID]


def test_resume_own_run_rank_disagreement_fails(tmp_path):
    from dex_rl.utils.checkpoint_coordinator import CheckpointCoordinator
    from tests.test_checkpoint_coordinator import _Algo, _Ctx, _mgr

    ctx = _Ctx(0)
    ctx.all_gather_object = lambda value, *, group=None: [value, {**value, "restored": "2:abcdef"}]
    with pytest.raises(RuntimeError, match="differs across ranks"):
        CheckpointCoordinator(_mgr(tmp_path), _Algo(), ctx).agree_startup(restored="1:012345")
    CheckpointCoordinator(_mgr(tmp_path), _Algo(), _Ctx(0)).agree_startup(restored="1:012345")


@pytest.mark.parametrize("peer", [None, "9:fedcba"])
def test_resume_own_run_ranks_that_recovered_different_bundles_refuse_before_resuming(server, tmp_path, peer):
    # A save landing between two ranks' lookups leaves one rank with a bundle (it enters the resume
    # phase's collectives) and another with a different one or none (it skips them). The bundles are
    # agreed before either branch, so every rank refuses instead of waiting in different collectives.
    from dex_rl.utils.checkpoint_coordinator import CheckpointCoordinator
    from dex_rl.utils.recovery import recover_own_run
    from dex_rl.utils.training import run_sync_training

    _trained(tmp_path, updates=2)
    args = _launch_args()
    own_run = recover_own_run(args, _exp())
    gathered: list[str | None] = []

    def all_gather_object(value, *, group=None):
        gathered.append(value)
        return [value, peer]

    dist_ctx = SimpleNamespace(world_size=2, is_distributed=True, all_gather_object=all_gather_object)
    resume = Mock()
    with (
        patch.object(CheckpointCoordinator, "resume", resume),
        pytest.raises(RuntimeError, match="recovered different bundles"),
    ):
        run_sync_training(env=None, algo=None, collector=None, exp=None, dist_ctx=dist_ctx, args=args,
                          own_run=own_run)
    assert gathered == [f"2:{own_run.bundle.digest}"]
    resume.assert_not_called()


def test_resume_own_run_host_wiring_agrees_the_restored_bundle(server, tmp_path):
    from dex_rl.config import EvaluationConfig, TrainingRunConfig
    from dex_rl.utils import logger, training
    from dex_rl.utils.checkpoint_coordinator import CheckpointCoordinator
    from dex_rl.utils.distributed import DistributedContext
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path, updates=2)
    args = _launch_args()
    own_run = recover_own_run(args, _exp())
    agreed: list[str | None] = []
    loop = Mock()
    exp = TrainingRunConfig(experiment_name="exp", device="cpu", num_envs=NUM_ENVS, num_updates=10,
                            save_interval=1, evaluation=EvaluationConfig(enabled=False))
    with (
        patch.object(logger, "make_loggers", Mock(return_value=(None, logger.CompositeLogger([])))),
        patch.object(training, "write_wandb_run_sidecar", Mock(return_value=None)),
        patch.object(training, "default_train_loop", loop),
        patch.object(CheckpointCoordinator, "agree_startup",
                     lambda self, *, restored=None: agreed.append(restored)),
    ):
        training.run_sync_training(
            env=SimpleNamespace(close=Mock()), algo=_make_ppo()[0], collector=SimpleNamespace(num_envs=NUM_ENVS),
            exp=exp, dist_ctx=DistributedContext(device="cpu"), args=args,
            log_dir_root=str(tmp_path / "logs"), print_arch=False, own_run=own_run,
        )
    assert agreed == [f"2:{own_run.bundle.digest}"]
    assert loop.call_args.args[4] == 2  # resumed at the bundle's update


# ---------------------------------------------------------------------------
# c2 — explicit --resume wins; other runs and seeds are never adopted; fresh says why
# ---------------------------------------------------------------------------


def test_resume_explicit_wins_over_own_run_discovery(server, capsys):
    from dex_rl.utils.recovery import OwnRunRecovery, recover_own_run

    args = _launch_args(resume="/some/explicit/last_exp.pth")
    assert recover_own_run(args, _exp()) == OwnRunRecovery(identity=_identity(), bundle=None)
    assert args.resume == "/some/explicit/last_exp.pth"
    assert server.api_calls == 0
    assert "explicit --resume" in capsys.readouterr().out


def test_resume_own_run_flag_off_is_a_no_op(server):
    from dex_rl.utils.recovery import recover_own_run

    args = _launch_args(resume_own_wandb_run=False)
    assert recover_own_run(args, _exp()) is None
    assert args.resume is None and server.api_calls == 0


def test_resume_own_run_no_run_starts_fresh_and_says_why(server, capsys):
    from dex_rl.utils.recovery import recover_own_run

    args = _launch_args()
    own_run = recover_own_run(args, _exp())
    assert own_run is not None and own_run.bundle is None and own_run.identity == _identity()
    assert args.resume is None
    out = capsys.readouterr().out
    assert "no run" in out and RUN_ID in out


def test_resume_own_run_run_without_checkpoints_starts_fresh_and_says_why(server, tmp_path, capsys):
    from dex_rl.utils.recovery import recover_own_run

    _manager(tmp_path / "run")  # the run exists and holds its config, no checkpoint yet
    assert set(server.files[RUN_ID]) == {"configs/dex_rl_exp.yaml"}
    args = _launch_args()
    assert recover_own_run(args, _exp()).bundle is None and args.resume is None
    assert "holds no checkpoint" in capsys.readouterr().out


def test_resume_own_run_never_adopts_another_runs_bundle(server, monkeypatch, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    monkeypatch.setenv("OSMO_WORKFLOW_ID", "training-workflow-20261008-2")
    args = _launch_args()
    assert recover_own_run(args, _exp()).bundle is None and args.resume is None


def test_resume_own_run_refuses_a_manifest_written_by_another_run(server, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    manifest = server.manifest()
    manifest["run_id"] = "someone-else"
    server.files[RUN_ID][MANIFEST] = json.dumps(manifest).encode()

    args = _launch_args()
    with pytest.raises(RuntimeError, match="someone-else"):
        recover_own_run(args, _exp())
    assert args.resume is None


def test_resume_own_run_never_adopts_another_seed(server, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path, seed=7)
    args = _launch_args()
    with pytest.raises(RuntimeError, match="seed 7.*seed 42"):
        recover_own_run(args, _exp(seed=SEED))
    assert args.resume is None


def test_resume_own_run_unseeded_launch_adopts_the_bundle(server, tmp_path):
    # -1 asks for no particular seed: the bundle's run continues from its checkpoint.
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path, seed=7)
    args = _launch_args()
    assert recover_own_run(args, _exp(seed=-1)).bundle.update == 1
    assert args.resume is not None


def test_resume_own_run_manifest_without_a_seed_is_refused_for_an_explicit_seed(server, tmp_path):
    # A host whose config dict carried no seed: the manifest records none, which matches no request.
    from dex_rl.utils.recovery import recover_own_run

    algo, collector = _make_ppo()
    _train(algo, collector, 1)
    manager = _manager(tmp_path / "run")
    manager.save_metadata({"algorithm": "ppo", "task": "Test-Task"})
    _save(manager, algo, 1)
    assert server.manifest()["seed"] is None

    args = _launch_args()
    with pytest.raises(RuntimeError, match="records seed None; this launch requests seed 42"):
        recover_own_run(args, _exp(seed=SEED))
    assert args.resume is None
    assert recover_own_run(_launch_args(), _exp(seed=-1)).bundle.update == 1


def test_resume_own_run_refuses_pbt(server):
    from dex_rl.utils.recovery import recover_own_run

    with pytest.raises(ValueError, match="PBT"):
        recover_own_run(_launch_args(), _exp(pbt={"enabled": True}))


def test_resume_own_run_refuses_without_a_stable_identity(server, monkeypatch):
    from dex_rl.utils.recovery import recover_own_run

    monkeypatch.delenv("OSMO_WORKFLOW_ID")
    with pytest.raises(ValueError, match="--wandb_run_id"):
        recover_own_run(_launch_args(), _exp())


def test_resume_own_run_explicit_run_id_beats_the_workflow_id(server):
    from dex_rl.utils.recovery import recover_own_run

    own_run = recover_own_run(_launch_args(wandb_run_id="chain-ppo"), _exp())
    assert own_run.identity.run_id == "chain-ppo"


@pytest.mark.parametrize("overrides, needle", [
    ({"wandb_enabled": False}, "W&B"),
    ({"wandb_mode": "offline"}, "online"),
    ({"wandb_project": None}, "project"),
])
def test_resume_own_run_refuses_without_online_wandb(server, overrides, needle):
    from dex_rl.utils.recovery import recover_own_run

    with pytest.raises(ValueError, match=needle):
        recover_own_run(_launch_args(**overrides), _exp())


def test_resume_own_run_refuses_without_an_entity(server, monkeypatch):
    from dex_rl.utils.recovery import recover_own_run

    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    with pytest.raises(ValueError, match="entity"):
        recover_own_run(_launch_args(wandb_entity=None), _exp())


def test_resume_own_run_flag_is_a_recovery_arg_not_a_run_arg():
    # A host composing only the shared groups never honours the flag, so it refuses it.
    from dex_rl.utils.launch import (
        add_distributed_args,
        add_logger_args,
        add_run_args,
        build_train_parser,
    )

    host = argparse.ArgumentParser()
    add_run_args(host)
    add_distributed_args(host)
    add_logger_args(host)
    with pytest.raises(SystemExit):
        host.parse_args(["--resume_own_wandb_run"])

    args, extra = build_train_parser().parse_known_args(["--task", "Some-Task", "--resume_own_wandb_run"])
    assert args.resume_own_wandb_run is True and extra == []
    assert build_train_parser().parse_known_args(["--task", "T"])[0].resume_own_wandb_run is False


def test_wandb_logger_and_recovery_share_one_identity(monkeypatch):
    from dex_rl.utils.logger import WandbConfig, effective_run_id

    monkeypatch.setenv("OSMO_WORKFLOW_ID", "wf")
    assert effective_run_id(WandbConfig(run_id=None)) == "wf"
    assert effective_run_id(WandbConfig(run_id="explicit")) == "explicit"
    monkeypatch.delenv("OSMO_WORKFLOW_ID")
    assert effective_run_id(WandbConfig(run_id=None)) is None


def test_resume_own_run_training_refuses_a_host_that_skipped_the_lookup(server):
    from dex_rl.utils.training import run_sync_training

    with pytest.raises(ValueError, match="recover_own_run"):
        run_sync_training(env=None, algo=None, collector=None, exp=None, dist_ctx=None,
                          args=_launch_args())


def test_resume_own_run_training_refuses_an_identity_the_logger_does_not_share(server):
    from dex_rl.utils.recovery import OwnRunRecovery
    from dex_rl.utils.training import run_sync_training

    own_run = OwnRunRecovery(identity=_identity("chain-bc"), bundle=None)
    with pytest.raises(ValueError, match="logger resolves .* own-run recovery reads the command line"):
        run_sync_training(env=None, algo=None, collector=None, exp=None, dist_ctx=None,
                          args=_launch_args(), own_run=own_run)


@pytest.mark.parametrize("declared, world_size, needle", [
    ({"writes_rank_shards": True}, "1", "rank shards stay on each node"),
    ({"supports_distributed_resume": False}, "2", "training resume is unsupported"),
])
def test_resume_own_run_algorithm_refusal_precedes_the_simulator_boot(monkeypatch, capsys, declared,
                                                                      world_size, needle):
    # Both are properties of the algorithm class, judged where --resume is: a recovery bundle carries
    # rank 0's file only, and a multi-rank launch resumes through the same distributed path either way.
    from dex_rl.algos.registry import register_algorithm
    from dex_rl.utils.launch import build_train_parser, validate_train_args

    name = f"test_own_run_refused_{'_'.join(declared)}"
    register_algorithm(name, cls=type("Refused", (), dict(declared)))
    monkeypatch.setenv("WORLD_SIZE", world_size)
    parser = build_train_parser()
    argv = ["--task", "T", "--algorithm", name, "--wandb", "--wandb_project", PROJECT,
            "--wandb_entity", ENTITY, "--wandb_run_id", RUN_ID]
    args, extra = parser.parse_known_args([*argv, "--resume_own_wandb_run"])
    with pytest.raises(SystemExit):
        validate_train_args(args, extra, parser)
    assert needle in capsys.readouterr().err
    args, extra = parser.parse_known_args(argv)
    validate_train_args(args, extra, parser)


@pytest.mark.parametrize("argv, env, needle", [
    ([], {"OSMO_WORKFLOW_ID": RUN_ID}, "W&B enabled"),
    (["--wandb", "--wandb_project", PROJECT, "--wandb_entity", ENTITY, "--wandb_mode", "offline"],
     {"OSMO_WORKFLOW_ID": RUN_ID}, "online"),
    (["--wandb", "--wandb_entity", ENTITY], {"OSMO_WORKFLOW_ID": RUN_ID}, "project"),
    (["--wandb", "--wandb_project", PROJECT], {"OSMO_WORKFLOW_ID": RUN_ID}, "entity"),
    (["--wandb", "--wandb_project", PROJECT, "--wandb_entity", ENTITY], {}, "--wandb_run_id"),
])
def test_resume_own_run_identity_refusal_precedes_the_simulator_boot(monkeypatch, capsys, argv, env, needle):
    # validate_train_args runs before AppLauncher in every train host, so an identity the
    # flag cannot use stops the launch at parse time, not after Kit starts on every rank.
    from dex_rl.utils.launch import build_train_parser, validate_train_args

    for name in ("OSMO_WORKFLOW_ID", "WANDB_ENTITY", "WANDB_MODE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    parser = build_train_parser()
    args, extra = parser.parse_known_args(["--task", "T", "--resume_own_wandb_run", *argv])
    with pytest.raises(SystemExit):
        validate_train_args(args, extra, parser)
    assert needle in capsys.readouterr().err

    args, extra = parser.parse_known_args(
        ["--task", "T", "--resume_own_wandb_run", "--wandb", "--wandb_project", PROJECT,
         "--wandb_entity", ENTITY, "--wandb_run_id", "chain-ppo"])
    validate_train_args(args, extra, parser)


# ---------------------------------------------------------------------------
# c3 — the newest remote manifest wins over any local cache; a torn bundle is refused
# ---------------------------------------------------------------------------


def test_cache_older_local_never_beats_newer_remote(server, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    algo, collector, manager = _trained(tmp_path)
    assert recover_own_run(_launch_args(), _exp()).bundle.update == 1

    _train(algo, collector, 1)
    _save(manager, algo, 2)
    args = _launch_args()
    assert recover_own_run(args, _exp()).bundle.update == 2
    assert torch.load(args.resume, map_location="cpu")["update"] == 2


def test_cache_rereads_the_manifest_and_reuses_a_verified_bundle(server, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    first_args, second_args = _launch_args(), _launch_args()
    recover_own_run(first_args, _exp())
    recover_own_run(second_args, _exp())
    assert server.downloads.count(MANIFEST) == 2  # never answered from the cache
    assert server.downloads.count("nn/latest_exp.pth") == 1
    assert first_args.resume == second_args.resume


def test_cache_a_verified_bundle_of_the_served_manifest_outlives_newer_payloads(server, tmp_path):
    # The second save's manifest upload was lost, so W&B still serves the first manifest beside the
    # second save's files. A machine that already verified the first bundle restores it from its
    # cache; it is exactly what that manifest names. Without that cache the same run is torn
    # (test_torn_bundle_is_refused_naming_the_mismatched_file).
    from dex_rl.utils.recovery import recover_own_run

    algo, collector, manager = _trained(tmp_path)
    first = recover_own_run(_launch_args(), _exp()).bundle
    _train(algo, collector, 1)
    server.lose.add(MANIFEST)
    _save(manager, algo, 2)

    args = _launch_args()
    assert recover_own_run(args, _exp()).bundle == first
    assert server.downloads.count("nn/latest_exp.pth") == 1
    assert torch.load(args.resume, map_location="cpu")["update"] == 1


@pytest.mark.parametrize("lost", ["nn/latest_exp.pth", "nn/latest_exp_meta.pkl", MANIFEST])
def test_torn_bundle_is_refused_naming_the_mismatched_file(server, tmp_path, lost):
    # The process died between the second save's uploads: one file still holds the first save.
    from dex_rl.utils.recovery import recover_own_run

    algo, collector, manager = _trained(tmp_path)
    _train(algo, collector, 1)
    server.lose.add(lost)
    _save(manager, algo, 2)

    mismatched = "nn/latest_exp.pth" if lost == MANIFEST else lost
    args = _launch_args()
    with pytest.raises(RuntimeError, match=rf"torn: {mismatched} fails its manifest checksum.*--resume"):
        recover_own_run(args, _exp())
    assert args.resume is None


def test_torn_bundle_with_a_listed_file_absent_from_the_run_is_refused(server, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    del server.files[RUN_ID]["nn/latest_exp_meta.pkl"]
    with pytest.raises(RuntimeError, match="torn: nn/latest_exp_meta.pkl is not among the run's files"):
        recover_own_run(_launch_args(), _exp())


def test_manifest_missing_while_checkpoints_exist_is_refused_naming_them(server, tmp_path):
    # An interrupted first save, a run begun before manifests, or one whose manifest upload failed.
    from dex_rl.utils.recovery import recover_own_run

    server.lose.add(MANIFEST)
    _trained(tmp_path)
    args = _launch_args()
    with pytest.raises(RuntimeError, match=r"checkpoints \['nn/latest_exp.pth'\] but no nn/recovery.json"):
        recover_own_run(args, _exp())
    assert args.resume is None


@pytest.mark.parametrize("tamper, needle", [
    (lambda m: b"{\"schema\": 1, \"run_", "not JSON"),
    (lambda m: {**m, "schema": 2}, "not a schema-1"),
    (lambda m: {**m, "update": "1"}, "malformed"),
    (lambda m: {**m, "checkpoint": "nn/elsewhere.pth"}, "malformed"),
    (lambda m: {**m, "checkpoint": ["nn/latest_exp.pth"]}, "malformed"),
    (lambda m: {**m, "files": {**m["files"], "nn/../escape.pth": "0" * 64}}, "malformed"),
    (lambda m: {**m, "files": {**m["files"], "configs/other.yaml": "0" * 64}}, "malformed"),
    (lambda m: {**m, "files": {**m["files"], MANIFEST: "0" * 64}}, "malformed"),
    (lambda m: {**m, "files": {"nn/latest_exp.pth": "not-a-digest"}}, "malformed"),
    (lambda m: {k: v for k, v in m.items() if k != "config"}, "malformed"),
    (lambda m: {**m, "seed": "42"}, "malformed"),
    (lambda m: {k: v for k, v in m.items() if k != "seed"}, "malformed"),
])
def test_manifest_malformed_is_refused(server, tmp_path, tamper, needle):
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    tampered = tamper(server.manifest())
    server.files[RUN_ID][MANIFEST] = tampered if isinstance(tampered, bytes) else json.dumps(tampered).encode()
    args = _launch_args()
    with pytest.raises(RuntimeError, match=needle):
        recover_own_run(args, _exp())
    assert args.resume is None


def test_cache_partial_bundle_directory_is_downloaded_again(server, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    args = _launch_args()
    recover_own_run(args, _exp())
    # A crash mid-download leaves no verified bundle directory behind.
    Path(args.resume).write_bytes(b"truncated")
    os.remove(Path(args.resume).parent.parent / ".verified")

    again = _launch_args()
    recover_own_run(again, _exp())
    assert server.downloads.count("nn/latest_exp.pth") == 2
    assert torch.load(again.resume, map_location="cpu")["update"] == 1


@pytest.mark.parametrize("planted", ["nn/latest_exp.pth", "configs/dex_rl_exp.yaml"])
def test_cache_rejects_a_tampered_verified_bundle_by_checksum(server, tmp_path, planted):
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    args = _launch_args()
    recover_own_run(args, _exp())
    # The marker stays: it only says the download finished, never that the files still match.
    (Path(args.resume).parent.parent / planted).write_bytes(b"planted")

    again = _launch_args()
    with pytest.raises(RuntimeError, match=f"{planted} fails its manifest checksum"):
        recover_own_run(again, _exp())
    assert again.resume is None
    assert server.downloads.count("nn/latest_exp.pth") == 1


def test_cache_default_root_is_private_to_the_user(server, monkeypatch, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    monkeypatch.delenv("DEX_RL_RECOVERY_CACHE")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    _trained(tmp_path)
    args = _launch_args()
    recover_own_run(args, _exp())
    root = tmp_path / "tmp" / f"dex_rl_recovery-{os.getuid()}"
    assert Path(args.resume).is_relative_to(root)
    for directory in (root, Path(args.resume).parent.parent.parent):
        assert directory.stat().st_mode & 0o777 == 0o700, directory


def test_cache_refuses_a_directory_another_user_owns(server, monkeypatch, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    # Another user pre-created this launcher's cache root: seen from uid + 1, the real uid is
    # that other user.
    launcher_uid = os.getuid() + 1
    (tmp_path / "cache" / f"dex_rl_recovery-{launcher_uid}").mkdir(parents=True, mode=0o700)
    monkeypatch.setattr("os.getuid", lambda: launcher_uid)

    args = _launch_args()
    with pytest.raises(RuntimeError, match="owned by uid"):
        recover_own_run(args, _exp())
    assert args.resume is None


@pytest.mark.parametrize("planted", ["run_dir", "bundle_dir"])
def test_cache_refuses_a_symlinked_directory(server, tmp_path, planted):
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    args = _launch_args()
    recover_own_run(args, _exp())
    bundle_dir = Path(args.resume).parent.parent
    target = {"run_dir": bundle_dir.parent, "bundle_dir": bundle_dir}[planted]
    elsewhere = tmp_path / "elsewhere"
    target.rename(elsewhere)
    target.symlink_to(elsewhere, target_is_directory=True)

    again = _launch_args()
    with pytest.raises(RuntimeError, match="symlink"):
        recover_own_run(again, _exp())
    assert again.resume is None


def test_cache_refuses_a_symlinked_lock_without_touching_its_target(server, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    args = _launch_args()
    recover_own_run(args, _exp())
    lock = Path(args.resume).parent.parent.parent / ".lock"
    victim = tmp_path / "victim"
    victim.write_bytes(b"keep me")
    lock.unlink()
    lock.symlink_to(victim)

    with pytest.raises(OSError):
        recover_own_run(_launch_args(), _exp())
    assert victim.read_bytes() == b"keep me"


# ---------------------------------------------------------------------------
# c4 — failures are loud, never a fresh start
# ---------------------------------------------------------------------------


def test_resume_own_run_fails_on_auth_error(server):
    from dex_rl.utils.recovery import recover_own_run

    server.api_error = _CommError("HTTP 401: user is not logged in")
    args = _launch_args()
    with pytest.raises(_CommError, match="401"):
        recover_own_run(args, _exp())
    assert args.resume is None
    assert server.api_calls == 5 and len(server.slept) == 4  # retried bounded, then raised as itself


def test_resume_own_run_fails_when_the_viewer_is_not_authenticated(server):
    from dex_rl.utils.recovery import recover_own_run

    server.viewer_error = ValueError("Unable to fetch user data from W&B")
    with pytest.raises(RuntimeError, match="authenticat") as excinfo:
        recover_own_run(_launch_args(), _exp())
    assert excinfo.value.__cause__ is server.viewer_error and len(server.slept) == 4


@pytest.mark.parametrize("error", [
    _CommError("connection reset"),
    _CommError("HTTP 403: permission denied"),
    ConnectionError("connection reset"),
])
def test_resume_own_run_fails_on_network_or_permission_error(server, error):
    from dex_rl.utils.recovery import recover_own_run

    server.runs_error = error
    args = _launch_args()
    with pytest.raises(type(error)):
        recover_own_run(args, _exp())
    assert args.resume is None


@pytest.mark.parametrize("call", ["api", "viewer", "project", "runs", "files"])
def test_resume_own_run_retries_a_busy_service_answer_at_every_round_trip(server, tmp_path, call):
    """At a multi-rank boot the per-process wandb service may answer any public-API round trip
    with "busy" instead. Each of the lookup's round trips (client construction, viewer, project,
    run and file listings) is retried with the checkpoint module's backoff: one busy answer costs
    one backoff and the bundle is still restored, instead of killing the rank or, at the viewer,
    being read as a missing login. The downloads are not among them: they stream from storage."""
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    server.busy_once.add(call)
    args = _launch_args()
    own_run = recover_own_run(args, _exp())
    assert own_run.bundle is not None and own_run.bundle.update == 1
    assert args.resume == own_run.bundle.path and os.path.isfile(args.resume)
    assert not server.busy_once, "the busy answer was never drawn: this round trip is not exercised"
    assert len(server.slept) == 1 and server.slept[0] >= 2.0


def test_resume_own_run_fails_on_download_error(server, tmp_path):
    import requests

    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    response = requests.Response()
    response.status_code = 502
    server.download_error = requests.HTTPError("502 Server Error: bad gateway", response=response)
    with pytest.raises(requests.HTTPError, match="502"):
        recover_own_run(_launch_args(), _exp())


def test_resume_own_run_fetches_every_file_through_the_verified_storage_path(server, tmp_path):
    """The manifest and the bundle's files come from their storage URLs through the checkpoint
    module's downloader, as a ``--resume`` fetches them -- verified against the listing's size and
    md5 -- never through ``File.download``, which verifies nothing."""
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    args = _launch_args()
    assert recover_own_run(args, _exp()).bundle.update == 1
    assert sorted(server.downloads) == ["nn/latest_exp.pth", "nn/latest_exp_meta.pkl", MANIFEST]
    assert server.unverified == []
    assert torch.load(args.resume, map_location="cpu")["update"] == 1


def test_resume_own_run_refuses_a_truncated_download_naming_the_size_mismatch(server, tmp_path):
    """A storage body shorter than the listing's size is refused where it lands, naming the byte
    counts, after one more fetch with refreshed metadata -- instead of being accepted and
    surfacing later as a torn bundle that sends the operator to --resume by hand."""
    from dex_rl.utils.checkpoint import DownloadIntegrityError
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    size = len(server.files[RUN_ID]["nn/latest_exp.pth"])
    server.truncate.add("nn/latest_exp.pth")
    args = _launch_args()
    with pytest.raises(DownloadIntegrityError, match=rf"is {size // 2} bytes, expected {size}"):
        recover_own_run(args, _exp())
    assert args.resume is None
    assert server.downloads.count("nn/latest_exp.pth") == 2  # the listing's metadata, then refreshed once


def test_resume_own_run_corrupt_checkpoint_fails(server, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    server.files[RUN_ID]["nn/latest_exp.pth"] = server.files[RUN_ID]["nn/latest_exp.pth"][:-16]

    args = _launch_args()
    with pytest.raises(RuntimeError, match="checksum"):
        recover_own_run(args, _exp())
    assert args.resume is None


def test_resume_own_run_missing_sidecar_fails(server, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    _trained(tmp_path)
    del server.files[RUN_ID]["nn/latest_exp_meta.pkl"]
    with pytest.raises(RuntimeError, match="_meta.pkl"):
        recover_own_run(_launch_args(), _exp())


def test_resume_own_run_save_without_its_config_fails_at_the_restart(server, tmp_path):
    from dex_rl.utils.recovery import recover_own_run

    algo, collector = _make_ppo()
    _train(algo, collector, 1)
    manager = _manager(tmp_path / "run")
    os.remove(manager.run_config_path)
    _save(manager, algo, 1)
    with pytest.raises(RuntimeError, match="no nn/recovery.json"):
        recover_own_run(_launch_args(), _exp())


def test_resume_own_run_fails_on_an_unreadable_or_absent_project(server):
    """A null project cannot tell absent from unreadable, so neither starts fresh."""
    from dex_rl.utils.recovery import recover_own_run

    server.readable_projects.clear()
    args = _launch_args()
    with pytest.raises(RuntimeError, match="project"):
        recover_own_run(args, _exp())
    assert args.resume is None


def test_resume_own_run_retries_a_busy_metadata_refresh_once(server, tmp_path, monkeypatch):
    """A listing whose size is stale sends the downloader to its one metadata refresh; that
    refresh is a service lookup like the run lookups, so one busy answer is retried with the
    same backoff and the refreshed file completes the bundle. Exactly one logical refresh."""
    from dex_rl.utils.recovery import recover_own_run
    _trained(tmp_path)
    original_files = _PublicRun.files
    lookups: list[str] = []

    def stale_listing(self, *args, **kwargs):
        files = original_files(self, *args, **kwargs)
        for item in files:
            if item.name.endswith(".pth"):
                item.size = len(server.files[RUN_ID][item.name]) + 1
        return files

    def fresh_file(self, name):
        lookups.append(name)
        if len(lookups) == 1:
            raise RuntimeError("Failed to execute API request: the service process is busy and did not respond in time.")
        return _File(self._server, self.id, name)

    monkeypatch.setattr(_PublicRun, "files", stale_listing)
    monkeypatch.setattr(_PublicRun, "file", fresh_file, raising=False)
    args = _launch_args()
    assert recover_own_run(args, _exp()).bundle.update == 1
    assert Path(args.resume).is_file()
    assert lookups == ["nn/latest_exp.pth"] * 2
    assert len(server.slept) == 1 and server.slept[0] >= 2.0
