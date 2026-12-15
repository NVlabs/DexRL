"""Own-run recovery: a fresh launcher start resumes its own run from W&B.

Every periodic and final checkpoint :class:`~dex_rl.utils.logger.WandbLogger` uploads is followed
by one more run file, ``nn/recovery.json`` (:func:`write_manifest`): the update, the run id, the
checkpoint's run-file name, the sha256 of the checkpoint and of every attachment uploaded beside it
(a host's sidecars), and the run config's text. Those uploads overwrite stable ``nn/latest_*`` names
and W&B offers no older version of a run file, so the manifest is what binds one save's files
together: a restart that finds any file differing from its manifest refuses, instead of pairing a
checkpoint with another save's sidecar.

At startup :func:`own_run_checkpoint` looks the run up under its own identity
(:func:`~dex_rl.utils.logger.effective_run_identity`, the rule the logger uses), reads the manifest
fresh, downloads the files it names into a private cache keyed by the manifest's digest, verifies
every one and returns the verified local bundle. A fresh start needs proof: the run does not exist,
or it holds neither a manifest nor any checkpoint. Anything else raises -- checkpoints without a
manifest, a torn bundle (a listed file missing or failing its digest), another run's manifest or
another seed's, no authentication, an unreadable project, any W&B failure. Nothing older is offered;
a person chooses a checkpoint by hand with ``--resume``. (A cache already holding the served
manifest's bundle, verified, answers for it even when newer payloads sit beside a manifest whose
upload was lost: it is exactly what that manifest names.) :func:`recover_own_run` is the opt-in
(``--resume_own_wandb_run``) wrapper for hosts built on dex-rl's argparse namespace.

wandb facts this module stands on (0.29.0): ``Api.runs`` filtered by ``name`` (the run id) is empty
for an absent run; ``Run.file(name)`` answers an absent name with an empty placeholder, so presence
is read from the ``Run.files()`` listing; ``Project.id`` raises ``ValueError`` for a project the
viewer cannot read (``apis/public/projects.py:289``); ``wandb.save(policy="now")`` is no upload
barrier and uploads run in parallel, so the manifest is the last file queued, not the last committed.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass
from typing import Any, Mapping

from dex_rl.utils.checkpoint import download_run_file, retry_wandb_api_call
from dex_rl.utils.logger import RunIdentity, WandbConfig, effective_run_identity

MANIFEST_SCHEMA = 1
#: The manifest's run-file name, beside the checkpoints it describes.
MANIFEST_RELPATH = "nn/recovery.json"
#: Where a recovered bundle holds the run config, as a run directory does.
CONFIG_RELPATH = "configs/dex_rl_exp.yaml"
#: Parent of the per-user bundle cache ``dex_rl_recovery-<uid>``; the system temp directory when unset.
CACHE_ENV = "DEX_RL_RECOVERY_CACHE"
_VERIFIED_MARKER = ".verified"
_BY_HAND = "Nothing older is offered: a person chooses the checkpoint to resume with --resume."


@dataclass(frozen=True)
class RecoveredBundle:
    """A verified local copy of the newest manifest's bundle.

    ``path`` is the checkpoint, with its attachments beside it and the run config at
    ``../configs/dex_rl_exp.yaml``; ``digest`` is the sha256 of the manifest's bytes, so
    ``(update, digest)`` names every file of the bundle at once.
    """
    path: str
    update: int
    digest: str


@dataclass(frozen=True)
class OwnRunRecovery:
    """What :func:`recover_own_run` decided for this launch, handed to ``run_sync_training``.

    ``bundle`` is ``None`` after an explicit ``--resume`` (no lookup) or when the lookup proved
    nothing to restore.
    """
    identity: RunIdentity
    bundle: RecoveredBundle | None

    @property
    def restored(self) -> str | None:
        """``"<update>:<manifest digest>"`` of the bundle, the value ranks agree on; ``None`` without one."""
        return None if self.bundle is None else f"{self.bundle.update}:{self.bundle.digest}"


# ── writer ───────────────────────────────────────────────────────────────


def write_manifest(run_dir: str, *, run_id: str, update: int, checkpoint: str,
                   attachments: list[str], config_path: str, seed: int | None) -> str:
    """Write ``<run_dir>/nn/recovery.json`` describing one save and return its path.

    ``checkpoint`` and ``attachments`` are run-file names under ``run_dir`` (``nn/...``), hashed
    as they stand there: the copies the logger just queued for upload. ``seed`` is the one the
    run config was built with, recorded here because ``save_metadata`` strips it from the file.
    The file is replaced atomically, so an upload never reads a half-written manifest.

    Raises:
        FileNotFoundError: the run config ``config_path`` (written by ``save_metadata``) is missing.
    """
    with open(config_path, encoding="utf-8") as f:
        config = f.read()
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "run_id": run_id,
        "update": int(update),
        "seed": seed,
        "checkpoint": checkpoint,
        "files": {name: _sha256(os.path.join(run_dir, name)) for name in [checkpoint, *attachments]},
        "config": config,
    }
    path = os.path.join(run_dir, MANIFEST_RELPATH)
    staging = f"{path}.tmp"
    with open(staging, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    os.replace(staging, path)
    return path


# ── reader ───────────────────────────────────────────────────────────────


def recover_own_run(args: Any, exp: Any) -> OwnRunRecovery | None:
    """Resolve this launch's own-run recovery; on a found bundle set ``args.resume`` to it.

    Call after the run config is built and before anything reads ``args.resume`` (the host's
    recorded-config adoption) or resolves ``exp.seed``. The identity comes from the command line
    alone, as ``validate_train_args`` judges it before the simulator boots; ``run_sync_training``
    refuses a logger that resolves another. A ``-1`` (time-drawn) seed requests no particular seed
    and is not checked against the bundle's.

    Returns:
        ``None`` when ``--resume_own_wandb_run`` is off; otherwise the identity and the restored
        bundle (``None`` after an explicit ``--resume``, or when the lookup proved nothing to restore).

    Raises:
        ValueError: PBT, or no stable online W&B identity.
        RuntimeError: see :func:`own_run_checkpoint`.
    """
    if not getattr(args, "resume_own_wandb_run", False):
        return None
    if exp.pbt and exp.pbt.get("enabled", False):
        raise ValueError(
            "--resume_own_wandb_run does not apply to PBT runs: population restarts restore "
            "through the PBT recipient protocol."
        )
    identity = effective_run_identity(WandbConfig.from_args(args))
    if getattr(args, "resume", None):
        print(f"[recovery] explicit --resume {args.resume!r} wins; no lookup for {identity.ref}.")
        return OwnRunRecovery(identity=identity, bundle=None)
    bundle = own_run_checkpoint(identity, seed=None if exp.seed == -1 else exp.seed)
    if bundle is not None:
        args.resume = bundle.path
    return OwnRunRecovery(identity=identity, bundle=bundle)


def own_run_checkpoint(identity: RunIdentity, *, seed: int | None) -> RecoveredBundle | None:
    """The verified local bundle of ``identity``'s newest manifest, or ``None`` on proven absence.

    ``seed`` must equal the manifest's ``seed`` (the one the run's config was built with); a
    manifest that records none (a host whose config carried no seed) is refused for any explicit
    ``seed``. ``None`` skips the check.

    Raises:
        RuntimeError: unauthenticated viewer, unreadable project, checkpoints without a manifest,
            a manifest of another run or seed or a malformed one, or a torn bundle.
        wandb.errors.CommError: any other W&B failure, unchanged.
    """
    try:
        bundle = _find_bundle(identity, seed)
    except BaseException as e:
        e.add_note(f"own-run recovery lookup for {identity.ref} failed; refusing a fresh start.")
        raise
    if bundle is not None:
        print(f"[recovery] resuming {identity.ref} at update {bundle.update} "
              f"(manifest {bundle.digest[:12]}): {bundle.path}")
    return bundle


def _find_bundle(identity: RunIdentity, seed: int | None) -> RecoveredBundle | None:
    """The run's newest bundle, verified, or ``None`` when the run proves there is nothing yet.

    Every W&B lookup here (client, viewer, project, run and file listings) goes through the
    per-process wandb service, which at a multi-rank boot may answer "busy" instead; each is
    retried with :func:`retry_wandb_api_call` and its answer classified only afterwards, so a
    busy service never reads as a missing login or an unreadable project, while a genuine failure
    still raises once the attempts are spent. The downloads take the storage path instead
    (:func:`~dex_rl.utils.checkpoint.download_run_file`), verified against the listing's metadata.
    """
    import wandb

    ref = identity.ref
    api = retry_wandb_api_call(wandb.Api, what=f"W&B client for {ref}")
    try:
        viewer = retry_wandb_api_call(lambda: api.viewer, what=f"W&B viewer lookup for {ref}")
    except Exception as e:
        raise RuntimeError("W&B is not authenticated (wandb login / WANDB_API_KEY).") from e
    if viewer is None:
        raise RuntimeError("W&B is not authenticated (wandb login / WANDB_API_KEY).")
    try:
        retry_wandb_api_call(lambda: api.project(identity.project, entity=identity.entity).id,
                             what=f"W&B project lookup for {ref}")
    except ValueError as e:
        raise RuntimeError(
            f"W&B project {identity.entity}/{identity.project} does not exist or is not readable "
            "by this account; create it (or fix --wandb_entity/--wandb_project) before an "
            "own-run recovery launch."
        ) from e

    runs = retry_wandb_api_call(
        lambda: list(api.runs(f"{identity.entity}/{identity.project}", filters={"name": identity.run_id})),
        what=f"W&B run lookup for {ref}")
    if not runs:
        print(f"[recovery] no run {ref} exists yet; starting at update 0.")
        return None
    if len(runs) != 1 or runs[0].id != identity.run_id:
        raise RuntimeError(f"looking up run {ref} returned {[r.id for r in runs]}.")
    files = retry_wandb_api_call(lambda: {f.name: f for f in runs[0].files()},
                                 what=f"W&B file listing for {ref}")
    if MANIFEST_RELPATH not in files:
        checkpoints = sorted(n for n in files if n.startswith("nn/") and n.endswith(".pth"))
        if checkpoints:
            raise RuntimeError(
                f"run {identity.ref} holds checkpoints {checkpoints} but no {MANIFEST_RELPATH}, so no "
                "file proves which save they belong to (a run begun before recovery manifests, or "
                f"one interrupted before its first manifest). {_BY_HAND}"
            )
        print(f"[recovery] run {identity.ref} holds no checkpoint yet; starting at update 0.")
        return None
    return _fetch_bundle(identity, runs[0], files, seed)


def _fetch_bundle(identity: RunIdentity, run: Any, files: Mapping[str, Any],
                  seed: int | None) -> RecoveredBundle:
    """Read the manifest fresh, then return its bundle verified in this user's private cache.

    Every file comes through :func:`~dex_rl.utils.checkpoint.download_run_file`, as a
    ``--resume`` fetches it: streamed from its storage URL, checked against the listing's size
    and md5 and fetched once more with fresh metadata from ``run`` when they disagree, so a
    truncated body is refused where it lands instead of surfacing as a torn bundle.

    The bundle directory is named for the manifest's digest, so a cached older bundle never
    answers for a newer manifest; one without its marker (an interrupted download) is replaced,
    and a marked one is verified again on reuse, because the marker only says the download
    finished. A symlink or another user's directory in the cache path is refused, and the lock is
    opened without following a symlink or truncating anything.
    """
    root = os.path.join(os.environ.get(CACHE_ENV) or tempfile.gettempdir(),
                        f"dex_rl_recovery-{os.getuid()}")
    run_dir = _private_dir(os.path.join(_private_dir(root),
                                        f"{identity.entity}_{identity.project}_{identity.run_id}"))
    lock = os.open(os.path.join(run_dir, ".lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    staging = os.path.join(run_dir, f".partial-{os.getpid()}")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        shutil.rmtree(staging, ignore_errors=True)
        download_run_file(files[MANIFEST_RELPATH],
                          os.path.join(staging, os.path.dirname(MANIFEST_RELPATH)), run=run)
        with open(os.path.join(staging, MANIFEST_RELPATH), "rb") as f:
            raw = f.read()
        digest = hashlib.sha256(raw).hexdigest()
        manifest = _read_manifest(raw, identity, seed)
        update = manifest["update"]
        where = f"{identity.ref}'s bundle at update {update} (manifest {digest[:12]})"
        expected = {**manifest["files"],
                    CONFIG_RELPATH: hashlib.sha256(manifest["config"].encode("utf-8")).hexdigest()}
        bundle_dir = os.path.join(run_dir, f"m-{update:09d}-{digest[:12]}")
        bundle = RecoveredBundle(path=os.path.join(bundle_dir, manifest["checkpoint"]),
                                 update=update, digest=digest)
        if os.path.lexists(bundle_dir):
            _require_own_directory(bundle_dir)
            if os.path.isfile(os.path.join(bundle_dir, _VERIFIED_MARKER)):
                _verify_files(bundle_dir, expected, f"{where}, cached at {bundle_dir},")
                return bundle
            shutil.rmtree(bundle_dir)
        for name in manifest["files"]:
            if name not in files:
                raise RuntimeError(f"{where} is torn: {name} is not among the run's files. {_BY_HAND}")
            download_run_file(files[name], os.path.join(staging, os.path.dirname(name)), run=run)
        os.makedirs(os.path.join(staging, os.path.dirname(CONFIG_RELPATH)), exist_ok=True)
        with open(os.path.join(staging, CONFIG_RELPATH), "w", encoding="utf-8") as f:
            f.write(manifest["config"])
        _verify_files(staging, expected, where)
        open(os.path.join(staging, _VERIFIED_MARKER), "w").close()
        os.rename(staging, bundle_dir)
        return bundle
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        os.close(lock)


def _read_manifest(raw: bytes, identity: RunIdentity, seed: int | None) -> dict[str, Any]:
    """Validate a manifest: schema, owner run, update, seed, file names, digests and config."""
    where = f"{identity.ref}'s {MANIFEST_RELPATH}"
    try:
        manifest = json.loads(raw)
    except ValueError as e:
        raise RuntimeError(f"{where} is not JSON (a torn upload?). {_BY_HAND}") from e
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise RuntimeError(f"{where} is not a schema-{MANIFEST_SCHEMA} recovery manifest: {manifest!r}")
    if manifest.get("run_id") != identity.run_id:
        raise RuntimeError(f"{where} was written by run {manifest.get('run_id')!r}, not "
                           f"{identity.run_id!r}; another run's bundle is never adopted.")
    files, update, checkpoint = manifest.get("files"), manifest.get("update"), manifest.get("checkpoint")
    if (not _is_int(update) or update < 0 or "seed" not in manifest
            or not (manifest["seed"] is None or _is_int(manifest["seed"]))
            or not isinstance(files, dict)
            or not all(_is_run_file(name) and _is_sha256(value) for name, value in files.items())
            or not isinstance(checkpoint, str) or checkpoint not in files or not checkpoint.endswith(".pth")
            or not isinstance(manifest.get("config"), str)):
        raise RuntimeError(f"{where} is malformed: {manifest!r}")
    if seed is not None and manifest["seed"] != seed:
        raise RuntimeError(f"{where} records seed {manifest['seed']!r}; this launch requests seed {seed}. "
                           "Another seed is another run and is never adopted.")
    return manifest


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_run_file(name: Any) -> bool:
    """A file beside the checkpoint: ``nn/<basename>``, never the manifest or a path escape."""
    if not isinstance(name, str) or name == MANIFEST_RELPATH:
        return False
    parts = name.split("/")
    return len(parts) == 2 and parts[0] == "nn" and parts[1] not in ("", ".", "..")


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _private_dir(path: str) -> str:
    """Create ``path`` with mode 0o700 unless it exists; either way it must be this user's own."""
    os.makedirs(path, mode=0o700, exist_ok=True)
    _require_own_directory(path)
    return path


def _require_own_directory(path: str) -> None:
    status = os.lstat(path)
    if not stat.S_ISDIR(status.st_mode):
        raise RuntimeError(f"recovery cache {path} is a symlink or not a directory; refusing it.")
    if status.st_uid != os.getuid():
        raise RuntimeError(f"recovery cache {path} is owned by uid {status.st_uid}, not this user's "
                           f"{os.getuid()}; refusing it.")


def _verify_files(directory: str, digests: Mapping[str, str], where: str) -> None:
    for relpath, expected in digests.items():
        path = os.path.join(directory, relpath)
        if not os.path.isfile(path):
            raise RuntimeError(f"{where} is torn: {relpath} is missing. {_BY_HAND}")
        actual = _sha256(path)
        if actual != expected:
            raise RuntimeError(f"{where} is torn: {relpath} fails its manifest checksum "
                               f"({actual} != {expected}). {_BY_HAND}")


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
