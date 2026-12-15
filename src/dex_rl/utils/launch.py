"""Pre-launch utilities for Isaac Sim training scripts.

Everything here runs BEFORE AppLauncher and MUST NOT import torch
(AppLauncher sets up the Omniverse Kit runtime and CUDA context first).

Three pieces:

- :func:`build_train_parser` / :func:`validate_train_args` — the standard
  CLI surface used by ``scripts/train.py``.
  Returned parser can have extra args appended before ``parse_known_args``.
- :func:`register_task` — Isaac Lab task-module discovery (slug → import).
- :func:`setup_multi_gpu_args` — multi-GPU device + Kit renderer wiring.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys


def add_run_args(p: argparse.ArgumentParser) -> None:
    """Run-shape args: --num_envs, --seed, --experiment_name, --resume.

    Common to training scripts. No
    algorithm or task semantics — those live in :func:`add_algo_args`.
    """
    p.add_argument("--num_envs",        type=int, default=4096)
    p.add_argument("--seed",            type=int, default=42)
    p.add_argument("--experiment_name", type=str, default=None)
    p.add_argument("--resume",          type=str, default=None,
                   help=("Continue THIS run from one of its own checkpoints "
                         "(local path or wandb: URI): restores the full training "
                         "state — policy, optimizer, LR schedule, critics and "
                         "update counter — and picks up where it stopped. "
                         "Wins over --resume_own_wandb_run's lookup."))


def add_recovery_args(p: argparse.ArgumentParser) -> None:
    """Own-run recovery: ``--resume_own_wandb_run``, honoured by hosts that call
    :func:`dex_rl.utils.recovery.recover_own_run` and pass its result to
    :func:`dex_rl.utils.training.run_sync_training`.

    Separate from :func:`add_run_args` so a host that composes only the shared groups
    never accepts a flag it does not honour.
    """
    p.add_argument("--resume_own_wandb_run", action="store_true",
                   help=("At startup resume from this run's newest complete save on W&B (the "
                         "checkpoint, sidecars and config its nn/recovery.json manifest names); a "
                         "torn save is refused. Needs online W&B, an existing readable project, an "
                         "entity and a stable run id (--wandb_run_id or OSMO_WORKFLOW_ID). An "
                         "explicit --resume skips the lookup; PBT runs are refused."))


def add_distributed_args(p: argparse.ArgumentParser) -> None:
    """Multi-GPU / per-rank flags, consumed by :func:`setup_multi_gpu_args`."""
    p.add_argument("--gpu",       type=int, default=None)
    p.add_argument("--multi_gpu", action="store_true")


def add_logger_args(p: argparse.ArgumentParser) -> None:
    """Logger CLI flags. Each logger is tri-state via a dedicated dest:

    - ``print_enabled``: ``--no-print`` flips it False; default None inherits
      the YAML/builtin default (True).
    - ``tensorboard_enabled``: ``--no-tensorboard`` flips it False; default
      None inherits the YAML/builtin default (True).
    - ``wandb_enabled``: ``--wandb`` flips it True, ``--no-wandb`` flips it
      False; default None inherits the YAML/builtin default (False).

    Per-logger options (project, flush_secs, run_name, …) default to None
    so :class:`PrintConfig` / :class:`TensorboardConfig` / :class:`WandbConfig`
    can layer CLI on top of YAML cleanly.
    """
    g = p.add_argument_group("logging")
    g.add_argument("--no-print",       dest="print_enabled",       action="store_false", default=None)
    g.add_argument("--force-color",    action="store_true",        default=None)
    g.add_argument("--no-tensorboard", dest="tensorboard_enabled", action="store_false", default=None)
    g.add_argument("--tb_flush_secs",  type=int, default=None)
    g.add_argument("--wandb",          dest="wandb_enabled",       action="store_true",  default=None)
    g.add_argument("--no-wandb",       dest="wandb_enabled",       action="store_false")
    g.add_argument("--wandb_project",  type=str, default=None)
    g.add_argument("--wandb_entity",   type=str, default=None)
    g.add_argument("--wandb_run_name", type=str, default=None)
    g.add_argument("--wandb_run_id",   type=str, default=None,
                   help="Explicit W&B run id; also becomes the run name (so it "
                        "cannot be combined with --wandb_run_name). Takes "
                        "precedence over OSMO_WORKFLOW_ID, so several runs in one "
                        "OSMO task (e.g. the stages of a launcher chain) get "
                        "distinct, predictable identities. CLI only, never YAML.")
    g.add_argument("--wandb_mode",     type=str, default=None,
                   choices=["online", "offline", "disabled"])
    # Run description / group / tags — same vocabulary as dex_scale's
    # WandbConfig. --wandb_run_id and --wandb_tags reach standalone
    # (run_sync_training) runs only: a dex_scale-driven learner attaches to
    # dex_scale's own wandb.init, which owns identity and tags there.
    g.add_argument("--wandb_tags",     type=str, default=None,
                   help="Comma-separated W&B tags; one enclosing bracket pair "
                        "([a,b], as a YAML recipe list renders) is accepted; "
                        "quotes and nested brackets are rejected.")
    g.add_argument("--wandb_notes",    type=str, default=None,
                   help="Free-form run description (notes field).")
    g.add_argument("--wandb_group",    type=str, default=None,
                   help="W&B run group for multi-seed / multi-rank grouping.")


def add_algo_args(p: argparse.ArgumentParser) -> None:
    """dex-rl-specific algorithm/task args.

    Extension projects that drive task selection
    from a YAML config rather than ``--task`` should compose
    :func:`add_run_args` / :func:`add_distributed_args` / :func:`add_logger_args`
    and supply their own task/algo flags instead of calling this.

    ``--task`` is intentionally not ``required=True``: Isaac Lab's
    :meth:`AppLauncher.add_app_launcher_args` runs its own
    ``parser.parse_known_args()`` internally (after temporarily disabling
    the ``-h/--help`` action), and a missing required arg there errors
    out before our outer parse can show help.  :func:`validate_train_args`
    enforces presence after AppLauncher is done.
    """
    # External algorithms register after task-module import, necessarily later
    # than this pre-AppLauncher parser construction. Keep the value open-ended;
    # the registry/assembler validates it after simulation startup.
    p.add_argument("--algorithm",        type=str, default="ppo")
    p.add_argument("--task",             type=str, default=None)
    p.add_argument("--task_module",      type=str, default=None)
    p.add_argument("--config_path",      type=str, default=None,
                   help=("Direct path to a dex-rl YAML config.  When set, "
                         "the gym-spec entry-point lookup is skipped.  "
                         "Useful for ad-hoc experiments; for registered "
                         "tasks just pass --task and the matching "
                         "configs/<task>/ package is resolved automatically."))
    p.add_argument("--teacher_ckpt",     type=str, default=None)
    p.add_argument("--init_policy_perturb", type=json.loads, default=None,
                   help="JSON perturbation mapping for a warm start or explicit PPO resume.")
    p.add_argument("--init_policy_ckpt", type=str, default=None,
                   help=("Start a NEW run whose policy is warm-started from "
                         "ANOTHER run's checkpoint (local path or wandb: URI): "
                         "loads policy weights and observation statistics, "
                         "and snaps a lagged target actor to them. The critic and "
                         "value normalizer remain fresh unless "
                         "init_components=[policy,critic,value_normalizer] explicitly restores them "
                         "from a compatible native parent. "
                         "Optimizers, LR schedules and update counters stay fresh. "
                         "When --resume is also given, the "

                         "full-state restore runs after the warm start and "
                         "wins, so the run continues from its own checkpoint: "
                         "cluster retries re-run the launch command, which "
                         "still carries --init_policy_ckpt, with --resume "
                         "added."))
    p.add_argument("--distill_modality", type=str, default="vision",
                   choices=["state", "vision"],
                   help=("For --algorithm dagger: which student observation "
                         "modality to use.  Picks between the task's "
                         "dex_rl_dagger_cfg.yaml (vision, default) and "
                         "dex_rl_dagger_state_cfg.yaml (state-based)."))
    p.add_argument("--amp",              action="store_true")
    p.add_argument("--amp_dtype",        type=str, default=None,
                   choices=["fp16", "float16", "bf16", "bfloat16"])


def add_camera_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--enable_cameras``. Must run AFTER ``add_app_launcher_args(parser)``.

    Isaac Lab 3 no longer offers this flag, but ``add_app_launcher_args`` still
    rejects a parser that already defines the name, so it cannot be declared
    alongside the rest of dex-rl's arguments. Registering it afterwards keeps
    the flag every osmo/CI invocation already passes, and ``AppLauncher`` reads
    the resulting attribute.
    """
    parser.add_argument(
        "--enable_cameras", action="store_true",
        help=("Render camera sensors. Also set automatically when the resolved "
              "env config carries Kit camera sensors, or when the policy config "
              "declares ``requires_cameras``."))


def build_train_parser(description: str = "Train with a registered dex-rl algorithm"
                        ) -> argparse.ArgumentParser:
    """Build the standard dex-rl train-script argument parser.

    Composed from :func:`add_algo_args`, :func:`add_run_args`, :func:`add_recovery_args`,
    :func:`add_distributed_args`, :func:`add_logger_args`.  Callers can add
    extra arguments before ``parse_known_args``::

        parser = build_train_parser()
        parser.add_argument("--my_extra", type=str)
        AppLauncher.add_app_launcher_args(parser)
        args, extra = parser.parse_known_args()
    """
    p = argparse.ArgumentParser(description=description)
    add_algo_args(p)
    add_run_args(p)
    add_recovery_args(p)
    add_distributed_args(p)
    add_logger_args(p)
    return p


def validate_train_args(
    args: argparse.Namespace,
    extra_args: list[str],
    parser: argparse.ArgumentParser,
) -> None:
    """Validate parsed CLI args.  Calls ``parser.error()`` on any problem.

    Enforces:
    - ``--task`` is present (deferred from argparse-level ``required=True``
      because AppLauncher's internal parse_known_args breaks ``--help``
      under that flag — see :func:`add_algo_args` docstring).
    - the Hydra-style ``prefix.key=value`` convention for unknown args: every
      dash-prefixed leftover is an unknown flag. ``apply_dex_rl_overrides``
      skips dash tokens, so a misspelled ``--flag=value`` would otherwise
      vanish silently and the run would train without it.
    - the ``--teacher_ckpt`` requirement for DAgger.
    - the stable online W&B identity ``--resume_own_wandb_run`` needs, resolved from the
      command line and environment as the train hosts' logger resolves it, so an
      incomplete recovery launch fails before the simulator boots on every rank.
    - resume support: a multi-rank ``--resume`` or ``--resume_own_wandb_run`` needs an
      algorithm with distributed resume, and ``--resume_own_wandb_run`` an algorithm
      without rank-shard checkpoints.
    """
    if not args.task:
        parser.error("--task is required")
    bad_args = [a for a in extra_args if a.startswith("-")]
    if bad_args:
        parser.error(f"Unrecognized arguments: {' '.join(bad_args)}")
    if getattr(args, "resume_own_wandb_run", False):
        from dex_rl.utils.logger import WandbConfig, effective_run_identity

        try:
            effective_run_identity(WandbConfig.from_args(args))
        except ValueError as e:
            parser.error(f"--resume_own_wandb_run: {e}")
    from dex_rl.algos.registry import algorithm_requires_teacher, get_algorithm_class

    own_run = getattr(args, "resume_own_wandb_run", False)
    if (args.resume or own_run) and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        cls = get_algorithm_class(args.algorithm)
        if not getattr(cls, "supports_distributed_resume", True):
            parser.error(f"Distributed {args.algorithm} training resume is unsupported; "
                         "drop --resume / --resume_own_wandb_run or start a new run with --init_policy_ckpt <ckpt>.")
    if own_run and getattr(get_algorithm_class(args.algorithm), "writes_rank_shards", False):
        # A local --resume finds the rank shards on each node; a recovery bundle carries rank 0's file only.
        parser.error(f"--resume_own_wandb_run cannot recover {args.algorithm}: its rank shards stay on each "
                     "node, while a recovery bundle carries rank 0's file only.")
    if algorithm_requires_teacher(args.algorithm) and not args.teacher_ckpt:
        parser.error(
            f"--teacher_ckpt is required for --algorithm {args.algorithm}"
        )


def assert_usd_not_preloaded() -> None:
    """Raise if USD (``pxr``) is already imported, before AppLauncher boots Kit.

    Kit loads its own USD. A second copy imported earlier in the same process
    leaves ``TfRegistryManager`` freeing a pointer it does not own, which aborts
    during startup with ``free(): invalid pointer`` and a backtrace entirely
    inside ``libusd_tf.so`` — naming neither the module that pulled USD in nor
    the fix. Task modules that reach Isaac Lab at import time pull it in
    transitively, so say so here instead of letting the heap corruption speak.
    """
    if not any(m.split(".")[0] == "pxr" for m in sys.modules):
        return
    raise RuntimeError(
        "USD (pxr) was imported before Isaac Sim started, so Kit would load a "
        "second copy and abort with 'free(): invalid pointer'. Isaac Lab 3 "
        "resolves the environment config before launching, which means the task "
        "module is imported first — so that module must not reach Isaac Lab (and "
        "through it USD) at import time. Move those imports inside the functions "
        "that need them in the module named by --task_module."
    )


def restore_fatal_signal_traceback() -> None:
    """Take SIGSEGV/SIGABRT back from Isaac Sim so a real fault reports where it hit.

    ``AppLauncher`` installs ``_abort_signal_handle_callback`` for SIGSEGV and
    SIGABRT, and that handler calls ``app.close()``. Running Python after a
    segfault is unsound: the close path faults again, re-enters the handler, and
    recurses until the stack is exhausted, so the process dies reporting the
    recursion rather than the original fault. ``faulthandler`` instead dumps every
    thread and chains to the default action, which is what makes the first fault
    legible. SIGTERM is deliberately left with Isaac Sim — that one is a graceful
    shutdown request (torchrun sends it to peers) and is safe to handle.

    Call once, immediately after the simulation launches: AppLauncher registers
    its handlers during startup, so an earlier call would just be overwritten.
    """
    import faulthandler
    import signal

    # Drop Isaac Sim's handlers BEFORE enabling faulthandler. faulthandler
    # restores whatever handler it displaced once it has dumped, so if that were
    # still the Python callback the re-raise would run it, return, and re-execute
    # the faulting instruction — spinning instead of dying. Displacing SIG_DFL
    # instead makes the re-raise terminate the process.
    signal.signal(signal.SIGSEGV, signal.SIG_DFL)
    signal.signal(signal.SIGABRT, signal.SIG_DFL)
    faulthandler.enable(all_threads=True)


def model_requires_cameras(run_cfg: dict) -> bool:
    """Return whether the selected policy model requires camera rendering."""
    policy_cfg = run_cfg.get("policy")
    if not isinstance(policy_cfg, dict):
        raise ValueError("Dex-rl config must contain a policy mapping")
    requires_cameras = policy_cfg.get("requires_cameras", False)
    if not isinstance(requires_cameras, bool):
        raise TypeError(
            "policy.requires_cameras must be a boolean, got "
            f"{type(requires_cameras).__name__}"
        )
    return requires_cameras


def evaluation_requires_viewport(run_cfg: dict) -> bool:
    """Return whether enabled evaluation records the simulator viewport.

    ``run_cfg`` may be ``None``: for a task whose module imports Isaac Lab,
    :func:`configure_training_cameras` cannot resolve the config before the
    app launches and returns ``None`` by design (cameras off). No config means
    no viewport recording, not a crash.
    """
    from dex_rl.config import EvaluationConfig

    if not run_cfg or "evaluation" not in run_cfg:
        return False
    evaluation = EvaluationConfig.from_dict(run_cfg["evaluation"])
    return (
        evaluation.enabled
        and evaluation.video.enabled
        and evaluation.video.type == "viewport"
    )


def configure_training_cameras(
    args: argparse.Namespace,
    extra_args: list[str],
) -> dict:
    """Load the selected model config and configure cameras before AppLauncher."""
    from dex_rl.algos.registry import get_algorithm_config_family
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

    config_family = get_algorithm_config_family(args.algorithm)
    run_cfg = load_dex_rl_cfg(
        task_id=args.task,
        algorithm=config_family,
        extra_args=extra_args,
        config_path=args.config_path,
        modality=args.distill_modality,
    )
    if run_cfg is None:
        # Resolving the config through the gym registry means importing the task
        # module, which for tasks that reach Isaac Lab at import time would pull
        # USD in before Kit loads its own copy and abort startup. Those tasks
        # therefore arrive here unresolved, and the caller's --enable_cameras
        # decides. Say so loudly: a vision run launched without it renders
        # nothing, and the resulting blank observations are hard to trace back.
        args.enable_cameras = bool(getattr(args, "enable_cameras", False))
        if not args.enable_cameras:
            if config_family == "dagger" and args.distill_modality == "vision":
                # A vision run whose cameras never turned on does not fail: Kit
                # starts without the render extensions and the policy trains on
                # blank images, or dies much later somewhere unrelated. Refuse
                # instead of guessing, since the caller has already said the
                # modality is vision.
                raise ValueError(
                    f"Could not resolve the policy config for {args.task!r} "
                    f"before launch, so camera rendering cannot be enabled "
                    f"automatically — but --distill_modality=vision needs it. "
                    f"Pass --enable_cameras, or --config_path "
                    f"<dex_rl_*_cfg.yaml> to restore automatic detection."
                )
            print(
                f"[cameras] Could not resolve the policy config for "
                f"{args.task!r} before launch, so camera rendering stays OFF. "
                f"Pass --enable_cameras for a vision policy, or --config_path "
                f"<dex_rl_*_cfg.yaml> to restore automatic detection."
            )
    else:
        args.enable_cameras = (bool(getattr(args, "enable_cameras", False))
                               or model_requires_cameras(run_cfg)
                               or evaluation_requires_viewport(run_cfg))
    if getattr(args, "enable_cameras", False):
        os.environ["ENABLE_CAMERAS"] = "1"
    return run_cfg


def build_play_parser(description: str = "Play a trained dex_rl policy"
                       ) -> argparse.ArgumentParser:
    """Build the standard play-script argument parser.

    Same extension pattern as :func:`build_train_parser` — append extra
    args before ``parse_known_args`` and AppLauncher.

    ``--task`` and ``--checkpoint`` are not ``required=True`` for the
    same reason as :func:`add_algo_args`: AppLauncher's internal
    parse_known_args would error before ``-h/--help`` could trigger.
    :func:`prepare_play_args` enforces presence after AppLauncher runs.
    """
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--task",         type=str, default=None)
    p.add_argument("--checkpoint",   type=str, default=None)
    p.add_argument("--task_module",  type=str, default=None)
    p.add_argument("--num_envs",     type=int, default=4)
    p.add_argument("--num_episodes", type=int, default=100)
    p.add_argument("--max_steps",    type=int, default=0)
    p.add_argument("--track",        type=str, nargs="*", default=None,
                   help="Info keys to track (e.g. --track in_success_region)")
    p.add_argument("--gpu",          type=int, default=None)
    p.add_argument("--best",         action="store_true",
                   help="For ``wandb:`` checkpoints, prefer ``best_*.pth`` "
                        "instead of the default ``latest_*.pth``. Equivalent "
                        "to appending ``#best`` to the wandb URI. Has no "
                        "effect on local-path checkpoints.")
    return p


def _display_available() -> bool:
    """Mirror Newton's rule: a window needs DISPLAY on Linux; other platforms always have one."""
    return sys.platform in ("win32", "darwin") or bool(os.environ.get("DISPLAY"))


def validate_play_limits(args: argparse.Namespace) -> None:
    """Reject unlimited play that cannot open a window, before checkpoint or simulator setup.

    ``headless`` is not a parser option: AppLauncher resolves it from ``HEADLESS``,
    livestreaming and the visualizer selection, so this reads the same sources. Kit
    needs a GUI (not headless, or livestreamed); Newton viewers need a display, which
    they otherwise replace with offscreen EGL rendering. Unknown visualizer names are
    left to the runtime check after environment construction, which stays authoritative.
    """
    if args.num_episodes != 0 or args.max_steps != 0:
        return
    headless = bool(int(os.environ.get("HEADLESS", "0")))
    livestream = args.livestream
    if livestream == -1:
        livestream = int(os.environ.get("LIVESTREAM", "0"))
    kit_window = not headless or livestream > 0 or bool(getattr(args, "xr", False))
    names = args.visualizer or []
    if not names:
        can_open_window = kit_window
    else:
        can_open_window = any(
            kit_window if name == "kit"
            else _display_available() if name.startswith("newton")
            else True
            for name in names
        )
    if not can_open_window:
        raise ValueError(
            "Unbounded playback requires an interactive viewer. Set --num_episodes or "
            "--max_steps, or use --viz kit without headless mode / --viz newton_gl with a display."
        )


def prepare_play_args(args: argparse.Namespace) -> dict:
    """Pre-AppLauncher setup for play scripts.  Mutates *args* in place.

    Loads the saved ``dex_rl_exp.yaml`` from the checkpoint and stashes the
    parsed dict on ``args._run_cfg`` plus the detected algorithm name on
    ``args._algorithm``. Enables Isaac Sim cameras when the saved policy model
    requires them. Derives ``args.device`` from ``--gpu``.

    Also enforces ``--task`` / ``--checkpoint`` presence — they're
    declared optional in :func:`build_play_parser` so AppLauncher's
    internal parse doesn't pre-empt ``--help``; the actual requirement
    is checked here after AppLauncher's setup is complete.

    Returns the loaded ``run_cfg`` dict for callers that prefer it as a
    return value rather than reading it off *args*.
    """
    from dex_rl.utils.checkpoint import load_run_config, resolve_checkpoint

    if not args.task:
        raise SystemExit("--task is required")
    if not args.checkpoint:
        raise SystemExit("--checkpoint is required")
    # Resolve wandb refs BEFORE downstream consumers see ``args.checkpoint``.
    # ``resolve_checkpoint`` downloads the .pth (and sibling yaml, post-
    # symmetry fix) and returns a real local path. Without this, the
    # wandb URI flows straight into ``PolicyPlayer`` → ``torch.load``
    # which fails on the ``wandb:...`` string.
    #
    # ``load_run_config`` also handles wandb refs internally, but the
    # .pth load path doesn't — so we resolve once here and reuse the
    # local path for both the yaml lookup (sibling-based) and the
    # state-dict load.
    #
    # ``--best`` is the play-side opt-in for ``best_*.pth``. Append
    # ``#best`` to the wandb URI before resolving so the downloader
    # picks the right flavor. The default (``latest_*.pth``) is the
    # trained-out policy and is what most use cases want — see
    # ``resolve_checkpoint``'s docstring for the ADR-curriculum
    # rationale. No-op for local paths or wandb URIs that already
    # carry a ``#`` suffix.
    if (getattr(args, "best", False)
            and args.checkpoint.startswith("wandb:")
            and "#" not in args.checkpoint):
        args.checkpoint = f"{args.checkpoint}#best"
    args.checkpoint = resolve_checkpoint(args.checkpoint)
    run_cfg = load_run_config(args.checkpoint)
    if not isinstance(run_cfg.get("policy"), dict):
        raise ValueError(
            f"No saved policy config found for {args.checkpoint!r}. "
            "Restore configs/dex_rl_exp.yaml before running play."
        )
    args._run_cfg = run_cfg
    args._algorithm = run_cfg.get("algorithm", "ppo")
    # Older PPO run configs may omit the algorithm. Propagate the default so
    # downstream consumers that read ``cfg.get("algorithm")`` see it.
    run_cfg.setdefault("algorithm", args._algorithm)

    if model_requires_cameras(run_cfg):
        args.enable_cameras = True
        os.environ["ENABLE_CAMERAS"] = "1"
    if getattr(args, "gpu", None) is not None:
        args.device = f"cuda:{args.gpu}"

    return run_cfg


def register_task(task_id: str, task_module: str | None = None) -> None:
    """Import a task module so its gym registration runs.

    If *task_module* is omitted, derives an ``isaaclab_tasks.direct.<slug>``
    fallback from the task ID.  When the user provided ``task_module``
    explicitly, import failures re-raise; otherwise they're logged but
    swallowed (the task may already be registered via another mechanism).

    Then registers bundled configs through ``dex_rl.task_configs``.
    Registration runs on every call, so earlier imports cannot leave newly
    registered tasks without entries. The generic top-level ``configs``
    module may belong to another package and is never imported here.
    """
    user_specified = task_module is not None
    if task_module is None:
        slug = (task_id.lower().replace("isaac-", "")
                .replace("-direct-v0", "").replace("-v0", "").replace("-", "_"))
        task_module = f"isaaclab_tasks.direct.{slug}"
    try:
        importlib.import_module(task_module)
    except Exception:
        # Auto-derived fallback path: most tasks don't live under
        # isaaclab_tasks.direct.*, so this miss is
        # routine — the task may already be registered externally. Only
        # surface the traceback when the caller explicitly
        # asked for this module (and re-raise, since they meant it).
        if user_specified:
            import traceback
            print(f"[config] Could not import '{task_module}':")
            traceback.print_exc()
            raise
        # Auto-derive missed — leave a one-line hint so anyone tracing a
        # later "no entry point" failure can see which path actually
        # registered the task.
        print(f"[register_task] no '{task_module}'; "
              f"checking bundled task config entries for registered tasks")

    from dex_rl.task_configs import register_task_configs

    register_task_configs()


def setup_multi_gpu_args(args: argparse.Namespace) -> None:
    """Mark a multi-GPU run as distributed so Isaac Lab configures each rank.

    Call before the simulation launches, and read ``args.multi_gpu`` beforehand
    if the caller needs it — ``AppLauncher`` clears it during startup.

    ``multi_gpu`` is a SimulationApp config key, so leaving it set asks Kit to
    render across every GPU *in each rank* while that rank is already pinned to
    one. Nothing goes wrong until a camera actually drives the renderer, at
    which point both processes fault. Isaac Lab clears the key, derives
    ``active_gpu`` / ``physics_gpu`` from ``LOCAL_RANK`` and caps CPU threads per
    process — but only under ``distributed``, so setting that flag is what opts
    into the whole per-rank setup instead of reproducing pieces of it here.
    """
    if not getattr(args, "multi_gpu", False):
        # Single GPU: ``--device`` alone fixes the render and physics GPU.
        if getattr(args, "gpu", None) is not None:
            args.device = f"cuda:{args.gpu}"
        return

    rank = int(os.environ.get("LOCAL_RANK", 0))
    gpu = getattr(args, "gpu", None)
    args.device = f"cuda:{gpu}" if gpu is not None else f"cuda:{rank}"
    args.distributed = True
