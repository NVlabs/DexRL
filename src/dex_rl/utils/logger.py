import math
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Protocol,
    TypedDict,
    runtime_checkable,
)

from dex_rl.config import TrainingRunConfig
from dex_rl.core.policy import OBS_NORMALIZER_MODULE, VALUE_NORMALIZER_MODULE
from dex_rl.utils.metrics import info_metric_name


class _WandbIdentityKwargs(TypedDict, total=False):
    """Optional ``wandb.init`` identity kwargs: an explicit ``id`` plus ``resume="allow"``.

    Typed so :class:`WandbLogger` can splat an empty dict when no run identity is
    known and wandb assigns the id itself.
    """
    id: str
    resume: Literal["allow"]


# ANSI colour helpers — disabled automatically when stdout is not a TTY
# (e.g. redirected to a file or piped through grep).
def _ansi(code: str, force: bool = False) -> str:
    """ANSI escape for ``code``; empty unless stdout is a TTY or ``force`` is set."""
    return f"\033[{code}m" if force or sys.stdout.isatty() else ""


def _build_colors(force: bool = False):
    """Build an ANSI color namespace, optionally forcing colors on."""
    class C:
        """ANSI codes as attributes; each is the empty string when colour is off."""
        RESET   = _ansi("0", force)
        BOLD    = _ansi("1", force)
        DIM     = _ansi("2", force)
        RED     = _ansi("31", force)
        GREEN   = _ansi("32", force)
        YELLOW  = _ansi("33", force)
        BLUE    = _ansi("34", force)
        MAGENTA = _ansi("35", force)
        CYAN    = _ansi("36", force)
        WHITE   = _ansi("37", force)
        BGREEN  = _ansi("1;32", force)
        BYELLOW = _ansi("1;33", force)
        BCYAN   = _ansi("1;36", force)
    return C


# Default: auto-detect TTY
_C = _build_colors()


class Logger(ABC):
    """Metric sink shared by every training loop.

    ``log`` receives the flat per-update metrics dict and the update index;
    ``close`` releases the backend. Checkpoint and file uploads default to no-ops
    so backends without a file store (print, tensorboard) need not override them.
    """

    @abstractmethod
    def log(self, metrics: Dict[str, float], step: int) -> None:
        """Record the flat ``metrics`` dict at update ``step``; backends skip ``None`` values."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Flush and release the backend; called once at the end of a run."""
        ...

    def save_checkpoint(self, path: str, name: str = "checkpoint",
                        is_best: bool = False, tag: str = "",
                        attachments: dict[str, str] | None = None, *,
                        update: int | None = None, config_path: str | None = None,
                        seed: int | None = None) -> None:
        """Upload a checkpoint; with ``update``, also its own-run recovery manifest. Default: no-op
        (only WandbLogger implements)."""

    def save_file(self, path: str, dest_subdir: str = "") -> None:
        """Upload a file to the run, optionally placed under a subdir of
        the run's file tree. Default: no-op."""


class PrintLogger(Logger):
    """
    Prints a compact training summary line on every update.

    Expected metric keys (all optional):
        Env/ep_rew_mean, Env/ep_len_mean
        Train/entropy, Train/kl, Train/lr
        Perf/fps_rollout, Perf/fps_total (sync collector), Perf/env_steps
        Loss/policy, Loss/value

    Orchestration-specific fields (e.g. an async learner's throughput /
    backlog / staleness / phase timings) are NOT known here — a caller
    appends them via ``extra_segments``.

    Args:
        num_updates: Total planned updates, used for the X/N counter.
        extra_segments: Optional ``fn(metrics) -> str`` callables whose output is
            appended to each line (may embed ``\\n`` for extra lines). Each
            segment owns its own content AND styling, so callers don't depend on
            this logger's internals. Lets an orchestration layer add console
            fields without this logger depending on those concepts.
    """

    def __init__(self, num_updates: Optional[int] = None,
                 force_color: bool = False,
                 extra_segments: Optional[List[Callable[[Dict[str, float]], str]]] = None) -> None:
        """Bind the X/N counter budget, colour mode and caller-supplied line segments.

        ``force_color`` keeps ANSI codes when stdout is not a TTY (captured CI logs).
        """
        self.num_updates = num_updates
        self._c = _build_colors(force=True) if force_color else _C
        self._extra_segments = list(extra_segments or [])

    def log(self, metrics: Dict[str, float], step: int) -> None:
        """Print one status line for ``step``: the known metric keys, then any extra segments."""
        _c = self._c
        rew    = metrics.get("Env/ep_rew_mean")
        ep_len = metrics.get("Env/ep_len_mean")
        lr     = metrics.get("Train/lr", 0.0)
        fps_rollout = metrics.get("Perf/fps_rollout", 0)
        fps_total   = metrics.get("Perf/fps_total", 0)
        steps       = metrics.get("Perf/env_steps", 0)

        def _fps(v):
            """Format a rate as ``1.23M`` / ``45k`` / plain digits."""
            return (f"{v/1e6:.2f}M" if v >= 1e6
                    else f"{v/1e3:.0f}k" if v >= 1000
                    else f"{v:.0f}")

        total   = f"/{self.num_updates}" if self.num_updates else ""
        rew_s   = f"{rew:>9.1f}" if rew  is not None else f"{'—':>9}"
        len_s   = f"{int(ep_len):>5}"  if ep_len is not None else f"{'—':>5}"
        steps_s = (f"{steps/1e6:.2f}M" if steps >= 1e6 else f"{steps/1e3:.0f}k")

        # Dynamic loss/train fields — only show what the algo provides
        extra_s = ""
        ent = metrics.get("Train/entropy")
        if ent is not None:
            extra_s += f"  {_c.DIM}ent:{_c.RESET} {_c.YELLOW}{ent:5.2f}{_c.RESET}"
        kl = metrics.get("Train/kl")
        if kl is not None:
            extra_s += f"  {_c.DIM}kl:{_c.RESET} {_c.MAGENTA}{kl:.4f}{_c.RESET}"

        # Show key losses: p (policy), v (value), plus any non-standard Loss/* keys
        _skip_loss = {"Loss/policy", "Loss/value", "Loss/actor_value",
                       "Loss/entropy_raw", "Loss/priv_critic"}
        p_loss = metrics.get("Loss/policy")
        v_loss = metrics.get("Loss/value")
        if p_loss is not None:
            extra_s += f"  {_c.DIM}p:{_c.RESET} {p_loss:+.4f}"
        if v_loss is not None:
            extra_s += f"  {_c.DIM}v:{_c.RESET} {v_loss:.4f}"
        # Label: drop the ``Loss/`` prefix but keep the rest verbatim
        # — no truncation, so ``Loss/play/sf_pred_loss`` prints as
        # ``play/sf_pred_loss``.  Verbose lines but unambiguous.
        for k, v in sorted(metrics.items()):
            if k.startswith("Loss/") and k not in _skip_loss and v is not None:
                short = k[len("Loss/"):]
                extra_s += f"  {_c.DIM}{short}:{_c.RESET} {v:.4f}"

        # Sync collector FPS (dex_rl's own rollout path). Async-orchestration
        # perf (learner_fps/idle/backlog/stale) + per-phase timings are rendered
        # by injected extra_segments, so this logger stays orchestration-agnostic.
        if fps_rollout or fps_total:
            perf_s = (f"  {_c.DIM}rollout:{_c.RESET} {_c.GREEN}{_fps(fps_rollout)}{_c.RESET}"
                      f"  {_c.DIM}total:{_c.RESET} {_c.BGREEN}{_fps(fps_total)}{_c.RESET}")
        else:
            perf_s = ""

        # Caller-supplied segments (e.g. dex_scale's async learner perf line).
        # Each owns its own styling, so callers don't touch this logger's palette.
        tail = "".join(seg(metrics) for seg in self._extra_segments)

        print(
            f"{_c.DIM}[{step:4d}{total}]{_c.RESET}"
            f"  {_c.DIM}rew:{_c.RESET} {_c.BGREEN}{rew_s}{_c.RESET}"
            f"  {_c.DIM}len:{_c.RESET} {_c.CYAN}{len_s}{_c.RESET}"
            f"{extra_s}"
            f"  {_c.DIM}lr:{_c.RESET} {_c.BLUE}{lr:.2e}{_c.RESET}"
            f"{perf_s}"
            f"  {_c.DIM}steps:{_c.RESET} {_c.DIM}{steps_s}{_c.RESET}"
            f"{tail}"
        )

    def close(self) -> None:
        """Nothing to release: stdout is not owned by this logger."""
        pass


class TensorboardLogger(Logger):
    """
    Logs scalar metrics to TensorBoard via SummaryWriter.

    Namespace prefixes in keys (e.g. "Loss/policy") map directly to
    TensorBoard's group/tag hierarchy.

    Args:
        log_dir:    Directory for TensorBoard event files.
        flush_secs: How often to flush pending events to disk.
    """

    def __init__(self, log_dir: str, flush_secs: int = 10) -> None:
        """Open a ``SummaryWriter`` on ``log_dir``; tensorboard is imported only here, on demand."""
        from torch.utils.tensorboard import SummaryWriter
        self._writer = SummaryWriter(log_dir=log_dir, flush_secs=flush_secs)

    def log(self, metrics: Dict[str, float], step: int) -> None:
        """Write each non-``None`` metric as a scalar at ``step``."""
        for k, v in metrics.items():
            if v is not None:
                self._writer.add_scalar(k, v, step)

    def close(self) -> None:
        """Flush pending events and close the writer."""
        self._writer.close()


class WandbLogger(Logger):
    """
    Logs to Weights & Biases. Requires `wandb` installed and `wandb login`.

    Two construction modes:

    - **Owns the run** (default): calls ``wandb.init(...)`` and finishes
      the run on :meth:`close`. Standalone trainers pass ``project=...``
      and the usual run-config kwargs.
    - **Attaches** (``attach=True``): the host has already called
      ``wandb.init`` (e.g. dex_scale's ``BaseLearnerAgent._setup_wandb``);
      we hook into the active ``wandb.run`` without re-initing and skip
      :meth:`close`'s finish so the host owns the lifecycle.

    Args:
        project:  W&B project name. Required unless ``attach=True``.
        name:     Run name (defaults to W&B auto-name).
        config:   Hyperparameter dict logged to the run.
        group:    Optional run group for organising sweeps / seeds.
        entity:   W&B entity (team/user).
        mode:     "online" | "offline" | "disabled".  Default ``None``
                  lets wandb pick from env / config.  Use ``"offline"``
                  on machines without internet — sync later via
                  ``wandb sync <run-dir>``.
        tags:     Optional list of tags for organising runs.
        notes:    Optional free-form description of the run — populates
                  the wandb UI's notes field. Same semantics as
                  ``wandb.init(notes=...)``. Use for what's being
                  tested, links to PRs / issues, the dex-rl branch /
                  commit being run, etc.
        run_id:   Explicit run identity, used as both the W&B run id and
                  the run name with ``resume="allow"``, so a resubmitted
                  or re-entered process re-attaches to the same run.
                  Takes precedence over ``OSMO_WORKFLOW_ID``; when both
                  are absent, wandb assigns the id and ``name`` applies.
        attach:   Attach to an already-active ``wandb.run`` instead of
                  starting a new one. Raises if no run is active.
    """

    def __init__(self, project: Optional[str] = None, name: str = None,
                 config: dict = None, group: str = None,
                 entity: str = None,
                 mode: Literal["online", "offline", "disabled"] | None = None,
                 tags: Optional[List[str]] = None,
                 notes: Optional[str] = None,
                 run_id: Optional[str] = None,
                 *, attach: bool = False) -> None:
        """Start or attach to the W&B run and pin every metric to the ``update`` step axis.

        Run identity: an explicit ``run_id``, else ``OSMO_WORKFLOW_ID``, doubles as the
        run name so a resubmitted process re-attaches to the same run; without either,
        the caller's ``name`` gets a timestamp. ``DEX_WANDB_PARAM_*`` env vars become
        config columns in both modes. Raises when ``attach`` finds no active run or
        when owning a run without a ``project``.
        """
        import os
        import re

        import wandb

        # CI (or any caller) surfaces per-repo provenance as W&B *config*
        # columns via DEX_WANDB_PARAM_<key> env vars — each becomes a
        # filterable/sortable field (e.g. ci_branch, ci_commit,
        # dep_<repo>) instead of a multi-line notes blob. No-op
        # when none are set. Mirrors dex_scale.utils.wandb_utils.setup_wandb.
        _prefix = "DEX_WANDB_PARAM_"
        _ci_params = {k[len(_prefix):]: v for k, v in os.environ.items()
                      if k.startswith(_prefix)}

        if attach:
            if wandb.run is None:
                raise RuntimeError(
                    "WandbLogger(attach=True) requires an active wandb.run; "
                    "call wandb.init() before constructing the logger."
                )
            if _ci_params:
                wandb.run.config.update(_ci_params, allow_val_change=True)
            self._owns_run = False
        else:
            if not project:
                raise ValueError(
                    "WandbLogger needs project=... unless attach=True."
                )
            from datetime import datetime

            # Explicit run id > OSMO workflow id (one rule, shared with own-run recovery).
            # Use that identity for the run name too, so they cannot drift apart.
            run_identity = _resolve_run_id(run_id) or ""
            if run_identity:
                name = run_identity
            # Outside OSMO, retain the existing caller-name behavior.
            elif name and not re.search(r"\d{8}_\d{6}", name):
                name = f"{name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"

            identity_kwargs: _WandbIdentityKwargs = {}
            if run_identity:
                identity_kwargs = {
                    "id": run_identity,
                    "resume": "allow",
                }
            wandb.init(
                project=project,
                name=name,
                entity=entity,
                config={**(config or {}), **_ci_params},
                group=group,
                mode=mode,
                tags=tags,
                notes=notes,
                **identity_kwargs,
            )
            self._owns_run = True

        # Idempotent: re-defining the same metric is a no-op, so attached
        # hosts that have already set this up don't get hurt.
        wandb.define_metric("*", step_metric="update")
        self._wandb = wandb

    def log(self, metrics: Dict[str, float], step: int) -> None:
        """Log the non-``None`` metrics with ``update=step``, the declared step metric."""
        clean = {k: v for k, v in metrics.items() if v is not None}
        self._wandb.log({"update": step, **clean})

    def save_checkpoint(self, path: str, name: str = "checkpoint",
                        is_best: bool = False, tag: str = "",
                        attachments: dict[str, str] | None = None, *,
                        update: int | None = None, config_path: str | None = None,
                        seed: int | None = None) -> None:
        """Upload checkpoint to wandb Files (immediate sync).

        ``is_best=True`` uploads as ``nn/best_{name}.pth`` (stable across
        iters — only overwritten when the selector score improves).
        ``is_best=False`` uploads as ``nn/latest_{name}.pth``. Without this
        split, long-running teachers would have their peak checkpoint
        clobbered by later periodic uploads from after the policy
        collapsed, leaving wandb with a degenerate ``latest_*.pth`` and
        downstream distillation/eval pulling a useless teacher. The
        ``resolve_checkpoint`` helper prefers ``best_*.pth`` when present.

        ``tag`` namespaces a bucketed best (e.g. one per ADR level):
        ``best_{tag}_{name}.pth``. Empty ``tag`` (the default and the
        ungrouped global best) keeps the historical ``best_{name}.pth``
        name. Fetch a bucket later with ``wandb:...#best:{tag}``.

        Files are stored under ``nn/`` to mirror the local training
        run-dir layout, so ``resolve_checkpoint`` + ``load_run_config``
        can use a single sibling-lookup convention for both local and
        wandb-fetched checkpoints.

        Calls ``wandb.save()`` with ``base_path`` to preserve the
        ``nn/`` subdir in the wandb file tree. W&B reads a queued file when
        its upload runs, which can be after the next save, so each file is
        staged beside its stable name and replaced atomically: a copy in
        place truncated the file under the previous save's upload, and a
        large checkpoint saved every few seconds reached the run empty.

        ``update`` (a periodic or final save's update, with the run config
        ``config_path`` and the ``seed`` it was built with) then uploads
        ``nn/recovery.json``, the own-run recovery manifest binding this
        checkpoint, its attachments, the config and the seed
        (:func:`dex_rl.utils.recovery.write_manifest`). A best checkpoint never
        takes one: it is not the run's newest state.
        """
        import os
        import shutil

        def stage(src: str, dst: str) -> None:
            staging = f"{dst}.tmp"
            shutil.copy2(src, staging)
            os.replace(staging, dst)

        if update is not None and (is_best or config_path is None):
            raise ValueError(
                "a recovery manifest (update=...) describes a periodic or final save and needs "
                f"its run config; got is_best={is_best}, config_path={config_path!r}."
            )
        prefix = "best" if is_best else "latest"
        fname = f"{prefix}_{tag}_{name}.pth" if tag else f"{prefix}_{name}.pth"
        nn_dir = os.path.join(self._wandb.run.dir, "nn")
        os.makedirs(nn_dir, exist_ok=True)
        dst = os.path.join(nn_dir, fname)
        stage(path, dst)
        self._wandb.save(dst, base_path=self._wandb.run.dir, policy="now")
        checkpoint_stem = os.path.splitext(dst)[0]
        attachment_dsts = []
        for suffix, attachment_path in (attachments or {}).items():
            if not suffix.startswith("_") or os.path.basename(suffix) != suffix:
                raise ValueError(
                    "Checkpoint attachment suffixes must begin with '_' and "
                    f"contain no directory components, got {suffix!r}."
                )
            attachment_dst = f"{checkpoint_stem}{suffix}"
            stage(attachment_path, attachment_dst)
            self._wandb.save(
                attachment_dst, base_path=self._wandb.run.dir, policy="now"
            )
            attachment_dsts.append(attachment_dst)
        if update is not None:
            from dex_rl.utils.recovery import write_manifest

            run_dir = self._wandb.run.dir
            manifest = write_manifest(
                run_dir,
                run_id=self._wandb.run.id,
                update=update,
                checkpoint=os.path.relpath(dst, run_dir),
                attachments=[os.path.relpath(p, run_dir) for p in attachment_dsts],
                config_path=config_path,
                seed=seed,
            )
            self._wandb.save(manifest, base_path=run_dir, policy="now")

    def save_file(self, path: str, dest_subdir: str = "") -> None:
        """Upload a file to the wandb run, optionally into a subdir.

        ``dest_subdir`` lets callers preserve the local layout — e.g.
        ``save_file(path, dest_subdir="configs")`` puts
        ``dex_rl_exp.yaml`` at ``configs/dex_rl_exp.yaml`` in the wandb
        file tree, matching how local training writes it under
        ``<run_dir>/configs/``. ``resolve_checkpoint`` looks for the
        yaml in that subdir on download.
        """
        import os
        import shutil
        dst_dir = (os.path.join(self._wandb.run.dir, dest_subdir)
                   if dest_subdir else self._wandb.run.dir)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, os.path.basename(path))
        shutil.copy2(path, dst)
        # ``base_path`` keeps the subdir prefix in the uploaded path
        # (without it wandb warns and flattens to basename).
        self._wandb.save(dst, base_path=self._wandb.run.dir, policy="now")

    def close(self) -> None:
        """Finish the run only if this logger started it; an attached host owns its lifecycle."""
        # Only finish a run we started; in attach mode the host owns the
        # lifecycle (e.g. dex_scale's BaseLearnerAgent.on_shutdown).
        if self._owns_run:
            self._wandb.finish()


class CompositeLogger(Logger):
    """
    Fans out every log() / close() call to a list of loggers.

    Example:
        logger = CompositeLogger([
            PrintLogger(num_updates=1000),
            TensorboardLogger(run_dir),
            WandbLogger(project="my_project", config=cfg),
        ])
    """

    def __init__(self, loggers: List[Logger]) -> None:
        """Bind the fan-out targets; calls reach them in list order."""
        self._loggers = loggers

    def log(self, metrics: Dict[str, float], step: int) -> None:
        """Forward ``metrics`` and ``step`` to every child logger."""
        for lg in self._loggers:
            lg.log(metrics, step)

    def save_checkpoint(self, path: str, name: str = "checkpoint",
                        is_best: bool = False, tag: str = "",
                        attachments: dict[str, str] | None = None, *,
                        update: int | None = None, config_path: str | None = None,
                        seed: int | None = None) -> None:
        """Forward the checkpoint upload to every child; no-op children ignore it."""
        for lg in self._loggers:
            lg.save_checkpoint(
                path,
                name,
                is_best,
                tag,
                attachments=attachments,
                update=update,
                config_path=config_path,
                seed=seed,
            )

    def save_file(self, path: str, dest_subdir: str = "") -> None:
        """Forward the file upload to every child; no-op children ignore it."""
        for lg in self._loggers:
            lg.save_file(path, dest_subdir=dest_subdir)

    def close(self) -> None:
        """Close every child logger in order."""
        for lg in self._loggers:
            lg.close()


# ---------------------------------------------------------------------------
# Logger configs
# ---------------------------------------------------------------------------
#
# Each backend gets a small dataclass with ``enabled`` + per-logger fields
# and a ``from_args(args, yaml_block=None)`` classmethod.  The three configs
# share an identical shape so :func:`make_loggers` can fan out uniformly
# and so YAML / CLI / programmatic construction work the same way for all
# three.  Defaults preserve historical behaviour: print + tensorboard on,
# wandb off.
#
# Tri-state CLI: when the corresponding ``--no-*`` / ``--wandb`` flag is
# absent, the dest stays ``None`` and ``from_args`` falls back to the YAML
# block (then to the dataclass default).  Explicit flags override YAML.


def _resolve_enabled(args: Any, dest: str, yaml_block: Optional[dict],
                     default: bool) -> bool:
    """Tri-state resolution for an ``enabled`` flag.

    Priority: explicit CLI ``args.<dest>`` (True/False) > YAML
    ``yaml_block['enabled']`` > *default*.
    """
    cli = getattr(args, dest, None)
    if cli is not None:
        return bool(cli)
    if yaml_block is not None and "enabled" in yaml_block:
        return bool(yaml_block["enabled"])
    return default


@runtime_checkable
class Summarizable(Protocol):
    """Marker protocol for modules that own their architecture print.

    A module matching this protocol declares ``def summary(self) -> str``;
    the architecture-summary walker delegates to it instead of generating a
    generic line.

    The runtime protocol check detects the method's presence; it does not
    validate its signature or return type.
    """
    def summary(self) -> str:
        """Return the module's own architecture description for the summary walker."""
        ...


@dataclass
class PrintConfig:
    """Settings for the per-update :class:`PrintLogger` status line.

    Disabled prints are useful for tests, CI, and headless distillation runs
    that already get their progress signal from tensorboard/wandb.
    """
    enabled:     bool = True
    force_color: bool = False

    @classmethod
    def from_args(cls, args: Any,
                  yaml_block: Optional[dict] = None) -> "PrintConfig":
        """Resolve from CLI flags over the YAML ``print`` block over the dataclass defaults.

        An absent CLI flag leaves its ``args`` dest ``None``, so the YAML block decides.
        """
        y = yaml_block or {}
        force_cli = getattr(args, "force_color", None)
        return cls(
            enabled     = _resolve_enabled(args, "print_enabled", y, default=True),
            force_color = bool(force_cli) if force_cli is not None
                          else bool(y.get("force_color", False)),
        )


@dataclass
class TensorboardConfig:
    """Settings for :class:`TensorboardLogger`.

    Disabled tensorboard skips ``SummaryWriter`` creation entirely — handy
    for short integration tests where the events file is just clutter.
    """
    enabled:    bool = True
    flush_secs: int  = 10

    @classmethod
    def from_args(cls, args: Any,
                  yaml_block: Optional[dict] = None) -> "TensorboardConfig":
        """Resolve from CLI flags over the YAML ``tensorboard`` block over the dataclass defaults.

        An absent CLI flag leaves its ``args`` dest ``None``, so the YAML block decides.
        """
        y = yaml_block or {}
        flush_cli = getattr(args, "tb_flush_secs", None)
        return cls(
            enabled    = _resolve_enabled(args, "tensorboard_enabled", y, default=True),
            flush_secs = int(flush_cli) if flush_cli is not None
                         else int(y.get("flush_secs", 10)),
        )


@dataclass
class WandbConfig:
    """Wandb logger settings, decoupled from any specific argparse layout.

    Construct this from CLI args, a YAML ``wandb:`` block, or both —
    :meth:`from_args` does the merge.  Pass to :func:`make_loggers` (or
    let :func:`loggers_from_args` build it for you) to opt into wandb;
    keep ``enabled=False`` to skip it entirely without requiring the
    wandb package to be installed.
    """
    enabled:  bool          = False
    project:  Optional[str] = None
    entity:   Optional[str] = None
    run_name: Optional[str] = None
    #: Explicit run id (also the run name). Overrides the OSMO workflow id
    #: so several runs inside one OSMO task keep distinct identities.
    #: Per-invocation: set from the CLI only, never from a shared YAML.
    run_id:   Optional[str] = None
    mode:     Optional[str] = None  # "online" | "offline" | "disabled"
    tags:     Optional[List[str]] = None
    #: Free-form run description — surfaces as the wandb UI's "notes"
    #: field. Searchable. Use for what's being tested, links to PRs /
    #: commits, branch / image hashes.
    notes:    Optional[str] = None
    #: Run group — collects related runs (e.g. multi-seed sweeps) under
    #: one expandable entry in the wandb UI.
    group:    Optional[str] = None

    @classmethod
    def from_args(cls, args: Any,
                  yaml_block: Optional[dict] = None) -> "WandbConfig":
        """Build from an argparse Namespace + optional YAML ``wandb:`` block.

        Reads tri-state ``args.wandb_enabled`` (set by ``--wandb`` /
        ``--no-wandb``).  Falls back to legacy ``args.wandb`` (bool from
        the pre-tri-state parser) and then ``yaml_block["enabled"]``.

        Per-field args (``wandb_project``, ``wandb_entity``,
        ``wandb_run_name``, ``wandb_mode``, ``wandb_notes``,
        ``wandb_group``, ``wandb_tags``) override the matching YAML values
        when set. ``wandb_run_id`` is CLI-only.

        Raises:
            ValueError: if the YAML block carries ``run_id`` (a run identity
                in a shared file would merge every launch into one W&B run),
                or if ``--wandb_run_id`` and ``--wandb_run_name`` are both
                given (the id is also the name).
        """
        y = yaml_block or {}
        if "run_id" in y:
            raise ValueError(
                "wandb.run_id is per-invocation and must not live in a shared YAML "
                "(every launch would re-attach to the same W&B run); pass --wandb_run_id."
            )
        run_id = getattr(args, "wandb_run_id", None)
        run_name = getattr(args, "wandb_run_name", None)
        if run_id and run_name:
            raise ValueError(
                f"--wandb_run_id={run_id!r} is also the run name and contradicts "
                f"--wandb_run_name={run_name!r}; pass one of the two."
            )
        cli_tags = getattr(args, "wandb_tags", None)
        # Tri-state: prefer wandb_enabled; fall back to legacy wandb bool.
        enabled = getattr(args, "wandb_enabled", None)
        if enabled is None:
            enabled = getattr(args, "wandb", None)
        if enabled is None:
            enabled = y.get("enabled", False)
        return cls(
            enabled  = bool(enabled),
            project  = getattr(args, "wandb_project",  None) or y.get("project"),
            entity   = getattr(args, "wandb_entity",   None) or y.get("entity"),
            run_name = run_name or y.get("run_name"),
            run_id   = run_id,
            mode     = getattr(args, "wandb_mode",     None) or y.get("mode"),
            notes    = getattr(args, "wandb_notes",    None) or y.get("notes"),
            group    = getattr(args, "wandb_group",    None) or y.get("group"),
            # An explicit --wandb_tags is authoritative, an empty one included:
            # it clears YAML tags rather than falling back to them.
            tags     = y.get("tags") if cli_tags is None else parse_wandb_tags(cli_tags),
        )


@dataclass(frozen=True)
class RunIdentity:
    """Where one run lives on W&B: the place its logger writes and its recovery reads."""
    entity: str
    project: str
    run_id: str

    @property
    def ref(self) -> str:
        """``entity/project/run_id``, for messages."""
        return f"{self.entity}/{self.project}/{self.run_id}"


def _resolve_run_id(run_id: Optional[str]) -> Optional[str]:
    """Explicit run id, else ``OSMO_WORKFLOW_ID``, else ``None`` (wandb assigns one)."""
    import os

    return run_id or os.environ.get("OSMO_WORKFLOW_ID") or None


def effective_run_id(wandb_cfg: "WandbConfig") -> Optional[str]:
    """The run id :class:`WandbLogger` passes to ``wandb.init``, or ``None`` when wandb picks one."""
    return _resolve_run_id(wandb_cfg.run_id)


def effective_run_identity(wandb_cfg: "WandbConfig") -> RunIdentity:
    """The stable W&B identity of this launch, for a feature that must find the run again.

    Run id as :func:`effective_run_id`; entity ``wandb_cfg.entity`` else ``WANDB_ENTITY``
    (what ``wandb.init`` itself falls back to); project ``wandb_cfg.project``.

    Raises:
        ValueError: when W&B is not enabled and online, or the run id, project or entity
            is unknown — a run whose identity is drawn at random cannot be found again.
    """
    import os

    if not wandb_cfg.enabled:
        raise ValueError("a stable run identity needs W&B enabled (--wandb).")
    mode = wandb_cfg.mode or os.environ.get("WANDB_MODE") or "online"
    if mode != "online":
        raise ValueError(f"a stable run identity needs W&B online; the mode is {mode!r}.")
    run_id = effective_run_id(wandb_cfg)
    if not run_id:
        raise ValueError(
            "a stable run identity needs a run id: pass --wandb_run_id or run under OSMO "
            "(OSMO_WORKFLOW_ID); otherwise wandb draws a random id each launch."
        )
    if not wandb_cfg.project:
        raise ValueError("a stable run identity needs a W&B project (--wandb_project or wandb.project).")
    entity = wandb_cfg.entity or os.environ.get("WANDB_ENTITY")
    if not entity:
        raise ValueError(
            "a stable run identity needs a W&B entity (--wandb_entity, wandb.entity or WANDB_ENTITY); "
            "the account default is not pinned to the launch."
        )
    return RunIdentity(entity=entity, project=wandb_cfg.project, run_id=run_id)


def parse_wandb_tags(value: Optional[str]) -> Optional[List[str]]:
    """Parse a ``--wandb_tags`` value: comma-separated, optionally bracketed.

    A recipe list renders on the command line as ``[a,b]``, so one enclosing
    bracket pair is accepted and stripped. ``None`` (flag absent) stays
    ``None``; an empty value (``""`` or ``[]``) is an explicit empty tag list.

    Raises:
        ValueError: on an empty item or an item carrying brackets or quotes —
            a tag such as ``team[a]`` or a Python-repr list cannot be read
            faithfully here, so the parser refuses rather than mangles it.
    """
    if value is None:
        return None
    text = value.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    if not text:
        return []
    tags = [tag.strip() for tag in text.split(",")]
    bad = [tag for tag in tags if not tag or any(ch in tag for ch in "[]'\"")]
    if bad:
        raise ValueError(
            f"--wandb_tags={value!r}: cannot parse {bad!r} — write comma-separated "
            "tags, optionally inside one pair of brackets, without quotes."
        )
    return tags


# ---------------------------------------------------------------------------
# Logger factory
# ---------------------------------------------------------------------------


def with_runtime_metadata(
    config: dict[str, Any], *, world_size: int, num_envs_per_process: int,
) -> dict[str, Any]:
    """Copy a config with the live synchronous training geometry.

    Args:
        config: Serializable configuration; its input fields are left intact.
        world_size: Live process count across all nodes.
        num_envs_per_process: Environment count on each process.

    Returns:
        A new dictionary with a reporting-only ``runtime`` section: the live
        counts plus the snapshot's ``runtime.resolved`` record of launch-scoped
        values. A saved summary's counts are replaced because a resumed run may
        use different geometry.

    Raises:
        ValueError: Either count is not a positive Python integer.
    """
    for name, value in (("world_size", world_size), ("num_envs_per_process", num_envs_per_process)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return {
        **config,
        "runtime": {
            **{k: v for k, v in (config.get("runtime") or {}).items() if k == "resolved"},
            "world_size": world_size,
            "num_envs_per_process": num_envs_per_process,
            "total_num_envs": world_size * num_envs_per_process,
        },
    }


def build_wandb_run_config(
    exp: TrainingRunConfig,
    config_sections: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the W&B run config while preserving legacy root fields.

    Args:
        exp: Resolved experiment configuration.
        config_sections: Resolved ``agent`` and ``env`` snapshots. The host
            supplies these because only it owns the finalized environment
            config and its serialization.

    Returns:
        Complete dictionary passed to :class:`WandbLogger`.

    Raises:
        ValueError: If the sections are incomplete or would replace a legacy
            root field.
    """
    config = {
        **exp.algo_cfg,
        "algorithm": exp.algorithm,
        "task": exp.task,
        "num_envs": exp.num_envs,
        "rollout_horizon": exp.rollout_horizon,
        "task_overrides": list(exp.task_overrides),      # which task presets the run selected
    }
    # The network sections, so the run records the configuration it actually
    # trained: without them an override on e.g. ``q_critic.optimizer.lr`` can
    # never be checked against the run afterwards — the snapshot answered for
    # every ``algo_cfg`` knob but not for the critic, the policy, or the
    # horizon.
    for section in ("policy", "q_critic", "critic"):
        value = getattr(exp, section)
        if value:
            config[section] = value
    if config_sections is None:
        return config

    expected_sections = {"agent", "env"}
    if config_sections.keys() != expected_sections:
        raise ValueError(
            "W&B config sections must be exactly "
            f"{sorted(expected_sections)}, got {sorted(config_sections)}"
        )

    conflicts = config.keys() & config_sections.keys()
    if conflicts:
        raise ValueError(
            "W&B config sections cannot replace existing root keys: "
            f"{sorted(conflicts)}"
        )
    config.update(config_sections)
    return config


def make_loggers(
    exp: TrainingRunConfig,
    run_dir: str,
    dist_ctx,
    *,
    print_cfg: Optional[PrintConfig]       = None,
    tb_cfg:    Optional[TensorboardConfig] = None,
    wandb_cfg: Optional[WandbConfig]       = None,
    wandb_config_sections: dict[str, dict[str, Any]] | None = None,
):
    """Build the rank-0 logger stack for a training run.

    Returns ``(print_logger, composite)`` where:
      - ``print_logger`` is a :class:`PrintLogger` on rank 0 when
        ``print_cfg.enabled`` is True; otherwise ``None``.  Kept separate
        from *composite* because it has different semantics (status line
        vs. metric streaming) and is invoked separately by the train loop.
      - ``composite`` is always a :class:`CompositeLogger`.  On non-rank-0
        ranks it wraps an empty list, so ``logger.log(...)`` is a safe
        no-op and the train loop doesn't need rank checks.

    Each ``*_cfg`` selects its backend by its ``enabled`` flag.  Passing
    ``None`` for any of the three uses that backend's default config:
    print + tensorboard on, wandb off. ``wandb_config_sections`` adds the
    resolved ``agent`` and ``env`` snapshots without changing legacy root keys.
    """
    if not dist_ctx.is_rank0:
        return None, CompositeLogger([])

    print_cfg = print_cfg or PrintConfig()
    tb_cfg    = tb_cfg    or TensorboardConfig()
    wandb_cfg = wandb_cfg or WandbConfig()

    print_logger = (PrintLogger(num_updates=exp.num_updates,
                                force_color=print_cfg.force_color)
                    if print_cfg.enabled else None)

    loggers: List[Logger] = []
    if tb_cfg.enabled:
        loggers.append(TensorboardLogger(run_dir, flush_secs=tb_cfg.flush_secs))
    if wandb_cfg.enabled:
        loggers.append(WandbLogger(
            project=wandb_cfg.project,
            entity=wandb_cfg.entity,
            name=wandb_cfg.run_name or exp.experiment_name,
            config=with_runtime_metadata(
                build_wandb_run_config(exp, wandb_config_sections),
                world_size=dist_ctx.world_size,
                num_envs_per_process=exp.num_envs,
            ),
            mode=wandb_cfg.mode,
            tags=wandb_cfg.tags,
            notes=wandb_cfg.notes,
            group=wandb_cfg.group,
            run_id=wandb_cfg.run_id,
        ))
    return print_logger, CompositeLogger(loggers)


def loggers_from_args(
    args: Any,
    exp: TrainingRunConfig,
    run_dir: str,
    dist_ctx,
    *,
    yaml_logging: Optional[dict] = None,
    wandb_config_sections: dict[str, dict[str, Any]] | None = None,
):
    """One-call logger construction from CLI args + an optional YAML block.

    *yaml_logging* is the value of the YAML ``logging:`` block; sub-keys
    ``print``, ``tensorboard``, ``wandb`` are forwarded to the matching
    config's :meth:`from_args`.  CLI flags layered by ``add_logger_args``
    override their YAML counterparts.

    Equivalent to::

        make_loggers(
            exp, run_dir, dist_ctx,
            print_cfg = PrintConfig.from_args(args, y.get("print")),
            tb_cfg    = TensorboardConfig.from_args(args, y.get("tensorboard")),
            wandb_cfg = WandbConfig.from_args(args, y.get("wandb")),
            wandb_config_sections = wandb_config_sections,
        )
    """
    y = yaml_logging or {}
    return make_loggers(
        exp, run_dir, dist_ctx,
        print_cfg = PrintConfig.from_args(args,       y.get("print")),
        tb_cfg    = TensorboardConfig.from_args(args, y.get("tensorboard")),
        wandb_cfg = WandbConfig.from_args(args,       y.get("wandb")),
        wandb_config_sections = wandb_config_sections,
    )


# ---------------------------------------------------------------------------
# Architecture summary
# ---------------------------------------------------------------------------


def _count_params(module) -> int:
    """Total parameter count. Counts every parameter regardless of
    ``requires_grad`` — frozen rollout-side policies and pretrained
    backbones (e.g. ResNet18 with ``freeze_backbone=True``) would
    otherwise read as 0, hiding sizes that callers actually care about
    for memory accounting. The "trainable" subtotal is reported
    separately at the bottom of :func:`architecture_summary`.
    """
    return sum(p.numel() for p in module.parameters())


def _count_trainable_params(module) -> int:
    """Count parameters with ``requires_grad`` set; the trainable subtotal of the summary."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _fmt_params(n: int) -> str:
    """Format a parameter count as ``1.234M`` / ``12.3k`` / plain digits for the summary."""
    if n >= 1e6:
        return f"{n / 1e6:.3f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}k"
    return str(n)


# Display-name rewrites for the normalizer sub-module slots; the user-facing
# names match the Policy @property accessors.
_DISPLAY_NAMES = {
    OBS_NORMALIZER_MODULE: "obs_normalizer",
    VALUE_NORMALIZER_MODULE: "value_normalizer",
}


def _module_line(name: str, child) -> str:
    """Single-line description for a module without its own ``summary()``."""
    cn = _count_params(child)
    extra = ""
    # nn.Linear and friends — surface the in→out shape inline.
    if hasattr(child, "in_features") and hasattr(child, "out_features"):
        extra = f"  shape={child.in_features}→{child.out_features}"
    return (f"{name}: {child.__class__.__name__}{extra}  "
            f"params={_fmt_params(cn)}")


def _walk_children(module, lines, depth, max_depth, seen_ids):
    """Recurse one level of ``named_children``, capped at *max_depth*.

    Modules that expose their own ``summary()`` print theirs and don't
    recurse — their summary is the contract.  Modules without
    ``summary()`` get the generic single-line description and we
    recurse into their children for one more level (so containers like
    ``nn.Sequential``, ``nn.ModuleList``, and custom containers expose
    their internal structure to the reader).

    Modules whose ``id()`` is already in *seen_ids* (e.g. because the
    policy's ``action_head`` was printed at the top level and the same
    object also lives under ``self.network.governor``) are flagged as
    such and not recursed — avoids printing the same subtree twice.
    """
    indent = "  " * depth
    for name, child in module.named_children():
        display = _DISPLAY_NAMES.get(name, name)
        if id(child) in seen_ids:
            lines.append(f"{indent}{display}: "
                         f"{child.__class__.__name__} (shown above)")
            continue
        seen_ids.add(id(child))
        if isinstance(child, Summarizable):
            lines.append(f"{indent}{display}:")
            lines.extend(f"{indent}  {ln}" for ln in child.summary().split("\n"))
            continue
        lines.append(f"{indent}{_module_line(display, child)}")
        # Recurse into containers without summaries.  Default cap
        # (max_depth=3) reaches policy → network → layers → layer_0
        # without exploding on deep nets — bump *max_depth* if you need
        # to see the per-layer block internals.
        if depth < max_depth:
            grandchildren = list(child.named_children())
            if grandchildren:
                _walk_children(child, lines, depth + 1, max_depth, seen_ids)


def policy_summary(policy, max_depth: int = 3) -> str:
    """Architecture summary for any policy-shaped ``nn.Module``.

    Walks ``named_children()`` recursively (up to *max_depth* levels).
    Modules that expose their own ``summary()`` print theirs and stop —
    their summary is the contract.
    Modules without a ``summary()`` get a generic class+params line
    *and* are recursed into so containers like :class:`nn.Sequential`,
    :class:`nn.ModuleList`, or hierarchical wrappers reveal their internal
    structure rather than showing as a single opaque line.

    Always surfaces ``policy.action_head`` (the dex-rl algo contract
    surface) at the top level even when it's exposed as a property
    delegating into a nested module — so hierarchical policies whose
    head lives under ``self.network.governor`` still get the head's
    distribution-aware summary printed up front.

    Works on any policy without requiring it to implement a special
    method — extension projects get a sensible print for free.
    """
    n_total = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    lines = [f"{policy.__class__.__name__}  params={_fmt_params(n_total)}"]

    # Always show the action head explicitly — it's the dex-rl algo
    # contract surface (distribution structure, PG action key) and
    # readers care about it whether or not it's a direct child.
    direct_child_ids = {id(c) for _, c in policy.named_children()}
    seen_ids: set = {id(policy)}
    head = getattr(policy, "action_head", None)
    if (head is not None
            and id(head) not in direct_child_ids
            and isinstance(head, Summarizable)):
        lines.append("  action_head:")
        lines.extend(f"    {ln}" for ln in head.summary().split("\n"))
        seen_ids.add(id(head))

    _walk_children(policy, lines, depth=1, max_depth=max_depth,
                   seen_ids=seen_ids)
    return "\n".join(lines)


def architecture_summary(
    policy,
    critic=None,
    aux_heads=None,
    num_envs: int = 0,
    obs_dim: int = 0,
    act_dim: int = 0,
    critic_obs_dim: int = 0,
    losses=None,
    exploration=None,
) -> str:
    """Build a plain-text architecture summary string.

    The policy section is delegated to ``policy.summary()`` — every
    policy is expected to provide one.  :class:`dex_rl.core.policy.Policy`
    ships a default that walks ``named_children()``, so subclasses get
    the contract for free; non-:class:`Policy` modules (plain
    ``nn.Module``) must define ``summary()`` themselves, typically as a
    one-line delegate to :func:`policy_summary`.
    """
    if not hasattr(policy, "summary") or not callable(policy.summary):
        raise TypeError(
            f"{policy.__class__.__name__} does not implement summary() -> str. "
            f"Inherit from dex_rl.core.policy.Policy for the default "
            f"named_children walk, or define summary() on the class — the "
            f"shortest is `def summary(self): return policy_summary(self)`."
        )
    W = 62
    lines: list = []

    def _header(text):
        """Append a ruled section header padded to the summary width ``W``."""
        pad = W - len(text) - 4
        lines.append(f"\n{'─' * 2} {text} {'─' * max(pad, 2)}")

    def _section(text):
        """Append ``text`` line by line, indented under the current header."""
        for line in text.split("\n"):
            lines.append(f"  {line}")

    def _kv(label, value):
        """Append one aligned ``label value`` line."""
        lines.append(f"  {label:<20} {value}")

    lines.append(f"\n{'═' * W}")
    lines.append("  Architecture Summary")
    lines.append(f"{'═' * W}")

    _kv("Obs dim", obs_dim)
    _kv("Action dim", act_dim)
    if critic_obs_dim > 0:
        _kv("Critic obs dim", critic_obs_dim)
    _kv("Num envs", num_envs)

    _header("Policy")
    _section(policy_summary(policy))

    if critic is not None:
        _header("Privileged Critic")
        if hasattr(critic, "summary"):
            _section(critic.summary())
        else:
            graph = getattr(critic, "graph", critic)
            _section(graph.summary() if hasattr(graph, "summary")
                     else f"{graph.__class__.__name__}  params={_fmt_params(_count_params(graph))}")

    if aux_heads is not None:
        _header("Auxiliary Heads")
        if hasattr(aux_heads, "summary"):
            _section(aux_heads.summary())
        else:
            _kv("Type", aux_heads.__class__.__name__)
            _kv("Params", _fmt_params(_count_params(aux_heads)))

    if exploration is not None:
        _header("Exploration")
        _section(exploration.summary())
        for name, net in exploration.networks().items():
            _kv(name, _fmt_params(_count_params(net)))

    if losses is not None and hasattr(losses, "summary"):
        _header("Losses")
        _section(losses.summary())

    total = _count_params(policy)
    trainable = _count_trainable_params(policy)
    if critic is not None:
        graph = getattr(critic, "graph", critic)
        total += _count_params(graph)
        trainable += _count_trainable_params(graph)
    if aux_heads is not None:
        total += _count_params(aux_heads)
        trainable += _count_trainable_params(aux_heads)
    if exploration is not None:
        for net in exploration.networks().values():
            total += _count_params(net)
            trainable += _count_trainable_params(net)

    # Show the trainable subtotal only when it differs from the total —
    # rollout-side (everything frozen, trainable==0) prints just the
    # total; pretrained-backbone runs (partial freeze) print both.
    if trainable == total:
        lines.append(f"\n  Total params: {_fmt_params(total)}")
    else:
        lines.append(
            f"\n  Total params: {_fmt_params(total)} "
            f"({_fmt_params(trainable)} trainable)"
        )
    lines.append(f"{'═' * W}\n")

    return "\n".join(lines)


def print_architecture(
    policy,
    critic=None,
    aux_heads=None,
    num_envs: int = 0,
    obs_dim: int = 0,
    act_dim: int = 0,
    critic_obs_dim: int = 0,
    losses=None,
    exploration=None,
) -> str:
    """Print a coloured architecture summary to stdout.

    Returns the plain-text version (no ANSI codes) for file saving.
    """
    text = architecture_summary(
        policy, critic, aux_heads,
        num_envs, obs_dim, act_dim, critic_obs_dim,
        losses=losses, exploration=exploration,
    )

    # Print with colours
    _c = _build_colors()
    _module_keys = ("LSTM", "MLP", "Gaussian", "ValueNet", "RunningNorm",
                    "flags:", "output_dim", "value_head", "obs_normalizer",
                    "training:")
    for line in text.split("\n"):
        stripped = line.lstrip()
        leading = line[: len(line) - len(stripped)]
        if line.startswith("══"):
            print(f"{_c.BOLD}{_c.CYAN}{line}{_c.RESET}")
        elif stripped.startswith("──"):
            print(f"{_c.BCYAN}{line}{_c.RESET}")
        elif stripped.startswith("Architecture"):
            print(f"{_c.BOLD}{_c.CYAN}{line}{_c.RESET}")
        elif stripped.startswith("Total params"):
            print(f"{_c.BOLD}{_c.BGREEN}{line}{_c.RESET}")
        elif any(stripped.startswith(k) for k in _module_keys):
            print(f"{leading}{_c.MAGENTA}{stripped}{_c.RESET}")
        else:
            print(line)

    return text


# ---------------------------------------------------------------------------
# Metric name mapping (PPO raw keys → structured dashboard keys)
# ---------------------------------------------------------------------------

_LOG_KEY_MAP = {
    "policy_loss":              "Loss/policy",
    "value_loss":               "Loss/actor_value",
    "entropy_loss":             "Loss/entropy_raw",
    "bounds_loss":              "Loss/bounds",
    "pre_tanh_abs_mean":        "Train/pre_tanh_abs_mean",
    "pre_tanh_absmax":          "Train/pre_tanh_absmax",
    "aux_loss":                 "Loss/aux",
    "critic_loss":   "Loss/priv_critic",   # dashboard key kept across the rename
    "rnd_predictor_loss":       "Loss/rnd_predictor",
    "rnd_reward_mean":          "Train/rnd_reward_mean",
    "rnd_error_mean":           "Train/rnd_error_mean",
    "rnd_return_std":           "Train/rnd_return_std",
    "rnd_return_mean":          "Train/rnd_return_mean",
    "rnd_reward_std":           "Train/rnd_reward_std",
    "kl":                       "Train/kl",
    # ``lr`` is the actor's — PPO has only one optimizer, and off-policy logs the
    # other two under their own names. Without these two entries they miss the
    # map and fall through to ``Loss/critic_lr`` / ``Loss/alpha_lr``, filing a
    # learning rate as a loss.
    "lr":                       "Train/lr",
    "critic_lr":                "Train/critic_lr",
    "alpha_lr":                 "Train/alpha_lr",
    "lr_sched_kl_input_mean":   "Train/lr_sched_kl_input_mean",
    "lr_sched_kl_input_max":    "Train/lr_sched_kl_input_max",
    "lr_sched_cuts":            "Train/lr_sched_cuts",
    "lr_sched_raises":          "Train/lr_sched_raises",
    "approx_kl":                "Train/approx_kl",
    "kl_vs_behavior":           "Train/kl_vs_behavior",
    "old_approx_kl":            "Train/old_approx_kl",
    "clip_frac":                "Train/clip_frac",
    "explained_variance":       "Train/explained_var",
    "value_mse":                "Train/value_mse",
    "actor_grad_norm":          "Train/actor_grad_norm",
    "policy_grad_norm":         "Train/policy_grad_norm",
    "critic_grad_norm":         "Train/critic_grad_norm",
    "trunk_grad_norm":          "Train/trunk_grad_norm",
    "trunk_grad_skipped":       "Train/trunk_grad_skipped",
    "actor_grad_skipped":       "Train/actor_grad_skipped",
    "policy_grad_skipped":      "Train/policy_grad_skipped",
    "critic_grad_skipped":      "Train/critic_grad_skipped",
    # Batches the normalizers skipped as non-finite (RunningNorm.skipped, summed); the
    # skip is decided on the device, so this count is its only trace in the metrics.
    "normalizer_skipped_batches": "Train/normalizer_skipped_batches",
    # Episode stats — when callers stuff these into ``logs`` (e.g.
    # dex_scale's learner copies them from rollout-side scalar
    # aggregates), they need to land under ``Env/*``. Without this
    # mapping the unknown-key fallthrough below tagged them as
    # ``Loss/episode_reward`` / ``Loss/episode_length`` in wandb —
    # the kwarg path still wrote the correct ``Env/*`` keys too, so
    # the values were right, but the namespace was duplicated and
    # the "Loss/" version was nonsense.
    "episode_reward":           "Env/ep_rew_mean",
    "episode_length":           "Env/ep_len_mean",
}

# Caller-supplied keys that already carry one of these prefixes are passed
# through unchanged; everything else falls through to ``Loss/<key>``. Without
# this, the learner's ``Perf/t_*`` instrumentation ended up double-prefixed
# as ``Loss/Perf/t_*`` in wandb.
_STRUCTURED_PREFIXES = ("Loss/", "Train/", "Env/", "Perf/", "Info/")

# Metric names the logger owns whatever the algorithm: the episode / throughput kwargs.
# Reserved on every call, whether or not this call built them -- ``Env/ep_rew_mean`` drives
# best-checkpoint selection and is absent on any update without a completed episode. The
# ``_LOG_KEY_MAP`` targets are algorithm vocabulary (``Train/kl`` is PPO's, TD3 never builds
# it) and are reserved only when THIS call renamed them from ``logs``.
_LOGGER_OWNED_KEYS = frozenset({
    "Env/ep_rew_mean", "Env/ep_len_mean", "Perf/fps_rollout", "Perf/fps_total", "Perf/env_steps"})


def merge_controller_metrics(
    metrics: dict[str, float],
    controller_metrics: dict[str, float],
    *,
    controller_name: str,
) -> None:
    """Merge controller output, raising ValueError for framework-owned keys.

    Episode metrics stay reserved on rollouts without completed episodes. The
    evaluation namespace and terminal flag belong to later phases of the loop,
    so a controller must not supply them even when those phases emit no value.
    """
    collisions = sorted(
        key
        for key in controller_metrics
        if key in metrics
        or key in _LOGGER_OWNED_KEYS
        or key.startswith("Eval/")
        or key == "Train/early_stopped"
    )
    if collisions:
        raise ValueError(
            f"training controller {controller_name} metrics collide with framework keys: {collisions}"
        )
    metrics.update(controller_metrics)


def build_metrics(
    logs: Dict[str, float],
    episode_reward: float = None,
    episode_length: float = None,
    fps_rollout: float = None,
    fps_total: float = None,
    env_steps: int = 0,
    info_extras: Dict[str, float] = None,
) -> Dict[str, float]:
    """Map raw PPO logs to structured metric names for loggers/wandb.

    Args:
        logs:           Raw dict from ``PPO.update()``.
        episode_reward: Mean episode reward (None if no episodes completed).
        episode_length: Mean episode length.
        fps_rollout:    Rollout throughput (samples/s).
        fps_total:      Total throughput including training.
        env_steps:      Cumulative environment steps.
        info_extras:    Optional ``{key: value}`` from info tensor aggregates.

    Returns:
        Structured metrics dict with ``Loss/``, ``Train/``, ``Env/``, ``Perf/``, ``Info/``
        prefixes. An ``info_extras`` key that carries a ``/`` keeps its section, a bare key
        lands under ``Info/``, and a key already present as ``Info/<key>`` (dex-scale's
        round trip) is left as it arrived through ``logs``.

    Raises:
        ValueError: an ``info_extras`` key resolves to a metric this call built from
            ``logs`` or one the logger owns (``Env/ep_*``, ``Perf/*``) -- env info must not
            overwrite a training metric.
    """
    # Map known keys to structured names; pass through unknown keys as Loss/<key>
    metrics = {}
    built: set[str] = set()     # names this call built from ``logs`` -- reserved against info keys
    for k, v in logs.items():
        if v is None:
            continue
        if k in _LOG_KEY_MAP:
            metrics[_LOG_KEY_MAP[k]] = v
            built.add(_LOG_KEY_MAP[k])
        elif k.startswith(_STRUCTURED_PREFIXES):
            metrics[k] = v
        else:
            metrics[f"Loss/{k}"] = v

    # Derived metrics for PrintLogger display
    ent = logs.get("entropy_loss")
    if ent is not None:
        metrics["Train/entropy"] = -ent
        built.add("Train/entropy")
    pc = logs.get("critic_loss")
    if pc is not None:
        metrics["Loss/value"] = pc
        built.add("Loss/value")
    elif "value_loss" in logs:
        metrics["Loss/value"] = logs["value_loss"]
        built.add("Loss/value")

    # Sync collector reports classic FPS; async learners report Perf/learner_fps
    # (already passed through logs) instead.
    if fps_rollout is not None:
        metrics["Perf/fps_rollout"] = fps_rollout
    if fps_total is not None:
        metrics["Perf/fps_total"] = fps_total
    metrics["Perf/env_steps"] = env_steps

    if episode_reward is not None:
        metrics["Env/ep_rew_mean"] = episode_reward
    if episode_length is not None:
        metrics["Env/ep_len_mean"] = episode_length

    if info_extras:
        for k, v in info_extras.items():
            # An env info key that already names its dashboard section (``Datasets/episodes``)
            # keeps it; the env's plain scalars land under Info/. A key may not take a metric
            # this call built from ``logs`` or one the logger owns on every call.
            key = info_metric_name(k)
            if key in built or key in _LOGGER_OWNED_KEYS:
                raise ValueError(
                    f"info key {k!r} collides with the metric {key!r} the logger builds; "
                    f"env info must not overwrite training metrics.")
            # dex-scale's ``Info/`` round trip: a key already present as
            # ``Info/<k>`` arrived through ``logs`` and stays, flat or nested. Keyed on the name,
            # never the value -- per-rank extras differ under DDP.
            if f"Info/{k}" in metrics:
                continue
            if key in metrics:
                raise ValueError(
                    f"info key {k!r} collides with the metric {key!r} that ``logs`` already "
                    f"carries; env info must not overwrite training metrics.")
            metrics[key] = v

    return metrics


def build_metrics_from_collector(logs, collector, update_time, world_size=1):
    """Convenience: build metrics from collector state after a rollout+update.

    Args:
        logs:         Raw dict from ``algo.update()``.
        collector:    Collector with rollout stats.
        update_time:  Seconds spent in ``algo.update()``.
        world_size:   Number of distributed ranks.
    """
    ep_rew = collector.mean_episode_reward
    ep_len = collector.mean_episode_length
    has_completed_episodes = collector.completed_episode_count > 0
    samples = collector.rollout_horizon * collector.num_envs * world_size
    return build_metrics(
        logs=logs,
        # A completed episode can report NaN; an empty rollout can retain an older mean.
        episode_reward=ep_rew if has_completed_episodes else None,
        episode_length=ep_len if has_completed_episodes and not math.isnan(ep_len) else None,
        fps_rollout=collector.rollout_fps * world_size,
        fps_total=samples / max(collector.rollout_time + update_time, 1e-9),
        env_steps=0,  # caller tracks cumulative steps
        info_extras=getattr(collector, "mean_episode_extras", None),
    )
