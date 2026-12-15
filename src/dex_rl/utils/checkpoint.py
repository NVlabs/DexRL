from __future__ import annotations

import logging
import math
import os
import shutil
import time
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Dict, Hashable, Mapping, Optional, Tuple, TypeVar

import torch
import yaml

from dex_rl.core.types import is_int_at_least

if TYPE_CHECKING:
    from dex_rl.core.algorithm import Algorithm
    from dex_rl.core.policy import Policy
    from dex_rl.models.critics.critic import Critic
    from dex_rl.utils.distributed import DistributedContext

_log = logging.getLogger(__name__)

T = TypeVar("T")

# Public-API lookups go through the per-process wandb service, which at a
# multi-rank boot is still busy with run setup; a busy service answers
# "service process is busy and did not respond in time" and one such answer
# used to kill the rank (and with it the gang). The service is busy, not
# broken, so the lookup is retried with backoff before giving up.
_API_RUN_ATTEMPTS = 5
_API_RUN_BASE_DELAY_S = 2.0


def retry_wandb_api_call(call: Callable[[], T], *, what: str, attempts: int = _API_RUN_ATTEMPTS,
                         base_delay_s: float = _API_RUN_BASE_DELAY_S,
                         sleep: Callable[[float], None] | None = None) -> T:
    """``call()`` with exponential backoff (2, 4, 8, 16 s + jitter) over ``attempts`` tries.

    Every W&B public-API round trip (client construction, viewer, project, run, file and
    artifact lookups and listings) goes through the service and can draw its busy answer, so
    any exception is retried, bounded, and the last one is raised unchanged once the attempts
    are spent: a genuine authentication or permission failure still propagates as itself, after
    the backoff. A lazy listing is drained inside the call so the whole round trip sits under
    the retry. Byte transfers are not round trips of this kind and are not retried here:
    :func:`download_run_file` verifies a direct-URL download against the listing's size and md5
    and refreshes the file's metadata once, and an artifact download is the SDK's own transfer.
    ``what`` names the call in the retry warning; ``sleep`` is :func:`time.sleep` unless a
    caller injects its own.
    """
    import random
    if sleep is None:
        sleep = time.sleep
    last: Optional[BaseException] = None
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Exception as e:  # noqa: BLE001 - the service raises a plain Exception
            last = e
            if attempt == attempts:
                break
            delay = base_delay_s * (2 ** (attempt - 1)) * (1.0 + 0.25 * random.random())
            _log.warning("[checkpoint] %s failed (attempt %d/%d: %s); retrying in %.1f s",
                         what, attempt, attempts, e, delay)
            sleep(delay)
    assert last is not None
    raise last


def _api_run_with_retry(api, run_path: str, attempts: int = _API_RUN_ATTEMPTS,
                        base_delay_s: float = _API_RUN_BASE_DELAY_S, sleep=time.sleep):
    """``api.run(run_path)`` with exponential backoff (2, 4, 8, 16 s + jitter)."""
    return retry_wandb_api_call(lambda: api.run(run_path), what=f"run lookup {run_path}",
                                attempts=attempts, base_delay_s=base_delay_s, sleep=sleep)

# Default reward metric — matches ``build_metrics`` in ``logger.py``.
REWARD_METRIC_KEY = "Env/ep_rew_mean"

CheckpointAttachmentWriter = Callable[[str], dict[str, str]]
CheckpointExtraStateProvider = Callable[[], dict[str, Any] | None]
CheckpointExtraStateRestorer = Callable[[dict[str, Any] | None], None]

EXTRA_STATE_KEY = "extra_state"


class TrackedCheckpoint(dict):
    """A checkpoint mapping that records which keys a restore actually read.

    ``key in state`` is a presence test and is not recorded; ``state[key]``, ``state.get(key)``
    and ``state.pop(key)`` are recorded when the key is present. The algorithms guard every
    checkpoint key with a presence test, so a checkpoint in an unknown layout reads as "nothing
    present" and would otherwise restore nothing while the run reports a resume.
    """

    def __init__(self, state: Mapping[str, Any]) -> None:
        super().__init__(state)
        self.read_keys: set[str] = set()

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.read_keys.add(key)
        return value

    def get(self, key, default=None):
        if key in self:
            self.read_keys.add(key)
        return super().get(key, default)

    def pop(self, key, *default):
        if key in self:
            self.read_keys.add(key)
        return super().pop(key, *default)


def build_checkpoint_state(
    algo,
    update: int,
    *,
    extra_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the canonical full learner checkpoint payload.

    ``extra_state`` is deliberately namespaced so hosts can add environment or
    orchestration state without colliding with algorithm-owned keys; the training
    loop's state (:data:`TRAIN_LOOP_STATE_KEY`, written by :class:`CheckpointManager`
    beside this payload) is reserved the same way. The same helper is public for
    checkpoint publishers outside :class:`CheckpointManager` (for example a
    filesystem PBT coordinator).
    """
    algo_state = algo.checkpoint_state()
    if not isinstance(algo_state, dict):
        raise TypeError(
            f"algo.checkpoint_state() must return a dict, got {type(algo_state).__name__}."
        )
    state = dict(algo_state)
    for host_key in (EXTRA_STATE_KEY, TRAIN_LOOP_STATE_KEY):
        if host_key in state:
            raise KeyError(f"{host_key!r} is reserved for host-owned checkpoint state")
    state["update"] = int(update)
    if extra_state is not None:
        if not isinstance(extra_state, dict):
            raise TypeError(
                f"checkpoint extra_state must be a dict or None, got {type(extra_state).__name__}."
            )
        state[EXTRA_STATE_KEY] = extra_state
    return state


def checkpoint_update(state: Mapping[str, Any]) -> int:
    """The completed update count a loaded checkpoint resumes at."""
    return int(state.get("update", 0))


def restore_checkpoint_state(
    state: dict[str, Any],
    algo: Algorithm,
    *,
    extra_state_restorer: CheckpointExtraStateRestorer | None = None,
) -> int:
    """Restore local learner state, then an optional host callback.

    Returns the completed update count. Hosts with collective callbacks must
    coordinate local restoration before calling those callbacks separately.
    The two host-owned keys, ``extra_state`` and the loop state under
    :data:`TRAIN_LOOP_STATE_KEY` (read back by
    :meth:`CheckpointManager.load_train_loop_state`), never reach the algorithm,
    whose restore would otherwise report them as keys nobody read.
    Checkpoints predating the namespaced host state remain valid.
    """
    extra_state = state.get(EXTRA_STATE_KEY)
    if EXTRA_STATE_KEY in state and not isinstance(extra_state, dict):
        raise TypeError(
            f"checkpoint {EXTRA_STATE_KEY!r} must be a dict, got {type(extra_state).__name__}."
        )
    start_update = checkpoint_update(state)
    algo_state = dict(state)
    algo_state.pop(EXTRA_STATE_KEY, None)
    algo_state.pop(TRAIN_LOOP_STATE_KEY, None)
    algo.restore_checkpoint(algo_state)
    algo.apply_startup_modifications()
    if extra_state_restorer is not None:
        extra_state_restorer(extra_state)
    return start_update


def checkpoint_attachment_path(checkpoint_path: str, suffix: str) -> str:
    """Return the canonical path for an attachment paired with a checkpoint.

    Args:
        checkpoint_path: Path to the ``.pth`` checkpoint.
        suffix: Attachment suffix beginning with ``_``, such as
            ``_meta.pkl``.

    Returns:
        The attachment path next to the checkpoint.

    Raises:
        ValueError: If the checkpoint or suffix does not follow the pairing
            contract.
    """
    stem, extension = os.path.splitext(checkpoint_path)
    if extension != ".pth":
        raise ValueError(
            f"Checkpoint attachments require a .pth checkpoint, got {checkpoint_path!r}."
        )
    if not suffix.startswith("_") or os.path.basename(suffix) != suffix:
        raise ValueError(
            "Checkpoint attachment suffixes must begin with '_' and contain "
            f"no directory components, got {suffix!r}."
        )
    return f"{stem}{suffix}"


def _default_suffix(group: Hashable) -> str:
    """Default ``BestCheckpointPolicy.suffix``: the bucket key spelled with ``str``."""
    return str(group)


@dataclass
class BestCheckpointPolicy:
    """Best-rollout selector. ``group_by`` keeps per-bucket bests (ADR-style curricula)."""

    score: Callable[[Dict[str, float]], float]
    group_by: Optional[Callable[[Dict[str, float]], Hashable]] = None
    smoothing: float = 0.0
    min_score: Optional[float] = None
    required_keys: Tuple[str, ...] = ()
    suffix: Callable[[Hashable], str] = _default_suffix

    def tag(self, group: Hashable) -> str:
        """Bucket filename tag: empty for the ungrouped global best, else ``suffix(group)``."""
        return "" if group is None else self.suffix(group)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BestCheckpointPolicy":
        """Build from yaml spec: {score, group_by, smoothing, min_score, suffix}."""
        score_key = d["score"]
        group_key = d.get("group_by")
        suffix_fmt = d.get("suffix", "{g}")
        required = tuple(d.get("required_keys",
                                [score_key] + ([group_key] if group_key else [])))
        return cls(
            score=lambda m, k=score_key: m[k],
            group_by=(lambda m, k=group_key: round(m[k])) if group_key else None,
            smoothing=float(d.get("smoothing", 0.0)),
            min_score=d.get("min_score"),
            required_keys=required,
            suffix=(lambda g, f=suffix_fmt: f.format(g=g)),
        )


# Name → factory, so YAML runs can reference a selector (lambdas can't live
# in YAML). Programmatic callers pass a BestCheckpointPolicy directly.
_BEST_SELECTORS: Dict[str, Callable[[], BestCheckpointPolicy]] = {}


def register_best_selector(name: str):
    """Decorator registering a ``() -> BestCheckpointPolicy`` factory by name."""

    def deco(factory: Callable[[], BestCheckpointPolicy]):
        """Record ``factory`` under ``name`` and return it unchanged."""
        _BEST_SELECTORS[name] = factory
        return factory

    return deco


def get_best_selector(name: str) -> BestCheckpointPolicy:
    """Build the registered best-checkpoint selector ``name`` (YAML ``best_selector: <name>``).

    Raises ``KeyError`` listing the registered names when ``name`` is unknown.
    """
    if name not in _BEST_SELECTORS:
        raise KeyError(
            f"No best-checkpoint selector registered as {name!r}. "
            f"Registered: {sorted(_BEST_SELECTORS)}.")
    return _BEST_SELECTORS[name]()


@register_best_selector("reward")
def reward_best_policy() -> BestCheckpointPolicy:
    """The default: highest mean episode reward, single global bucket."""
    return BestCheckpointPolicy(
        score=lambda m: m[REWARD_METRIC_KEY],
        required_keys=(REWARD_METRIC_KEY,),
    )


#: Leads every ``dex_rl_exp.yaml`` :meth:`CheckpointManager.save_metadata` writes: what the
#: snapshot is, and what editing it does (nothing).
SNAPSHOT_HEADER = (
    "# Resolved snapshot of this run, written at launch: a record, not a knob. Every ${name}\n"
    "# interpolation was resolved before it was written, so the root constants (num_tasks,\n"
    "# cnn_out_dim, ...) only record what the resolved sizes were derived from, and editing one\n"
    "# here changes nothing. --resume adopts task_overrides and env from this file (the launch's\n"
    "# own tokens and keys win per key) and resolves everything else from the launch's recipe;\n"
    "# playback rebuilds the policy and critic from the policy / critic blocks as written.\n"
)

#: Written beside the checkpoints by :meth:`CheckpointManager.mark_complete`;
#: holds the terminal checkpoint's basename. Absent when a run never
#: reached normal completion (an interrupted run also exits 0).
FINAL_CHECKPOINT_MARKER = "final_checkpoint.txt"

#: Checkpoint key for training-loop state the algorithm does not own (e.g. the
#: early-stop monitor); written by :meth:`CheckpointManager.step` /
#: :meth:`CheckpointManager.save_final`, read back by
#: :meth:`CheckpointManager.load_train_loop_state` on resume.
TRAIN_LOOP_STATE_KEY = "train_loop"
CKPT_SCHEDULE_KEY = "ckpt_schedule"  # inside TRAIN_LOOP_STATE: {"interval", "last_completed_k", "T"} (transition-threshold cadence)
TRAINING_TRANSITIONS_KEY = "training_transitions"  # inside TRAIN_LOOP_STATE: the loop-owned global count of collected transitions


class TrainingTransitionCounter:
    """The persisted global count ``T`` of COLLECTED training transitions for ``save_interval_transitions`` when the
    algorithm's ``global_transitions()`` returns ``None`` (an algorithm whose ``global_transitions()`` returns an int
    owns ``T``).

    The training loop owns it: each completed update advances it by the transitions that update collected
    (``rollout_horizon x num_envs x world_size``; evaluation segments excluded). For an on-policy algorithm that is
    the number of transitions trained on; an off-policy algorithm trains on gradient steps x batch size, which this
    count does not measure. It rides in every checkpoint's training-loop state under :data:`TRAINING_TRANSITIONS_KEY`
    and is restored before the checkpoint-cadence cursor is validated against it. It never reads replay
    occupancy, so saturation, a cold replay after resume or a different world size cannot move it backwards.
    Called with no arguments it returns ``T`` (the ``transitions_provider`` contract)."""

    def __init__(self) -> None:
        self.value = 0

    def __call__(self) -> int:
        return self.value

    def advance(self, transitions: int) -> None:
        """Add one update's collected transitions."""
        if not is_int_at_least(transitions, 0):
            raise ValueError(f"training transitions must advance by a non-negative int, got {transitions!r}")
        self.value += transitions

    def restore(self, train_loop_state: Optional[Mapping[str, Any]], *, start_update: int) -> None:
        """Adopt the saved count. A checkpoint past update 0 without it is refused: the cadence cursor it carries
        could not be checked against a count that restarted at 0."""
        state = train_loop_state or {}
        if TRAINING_TRANSITIONS_KEY not in state:
            if start_update > 0:
                raise ValueError(f"save_interval_transitions is set but the checkpoint (update {start_update}) carries no "
                                 f"{TRAINING_TRANSITIONS_KEY!r} count; an opt-in run cannot resume without it")
            self.value = 0
            return
        t = state[TRAINING_TRANSITIONS_KEY]
        if not is_int_at_least(t, 0):
            raise ValueError(f"checkpoint {TRAINING_TRANSITIONS_KEY!r} must be a non-negative int, got {t!r}")
        self.value = t


def _validate_interval(value: int | None) -> int | None:
    if value is None:
        return None
    if not is_int_at_least(value, 1):
        raise ValueError(f"save_interval_transitions must be a positive non-bool int or None, got {value!r}")
    return value


def _atomic_torch_save(state: Mapping[str, Any], path: str) -> None:
    """Write to a sibling temp file, fsync, then rename: a crash never leaves a truncated checkpoint at ``path``."""
    import torch
    tmp = f"{path}.tmp-{os.getpid()}"
    try:
        with open(tmp, "wb") as fh:
            torch.save(state, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


class CheckpointManager:
    """Handles periodic and "best" checkpoint saving, and resume.

    State serialization is delegated to ``algo.checkpoint_state()`` /
    ``algo.restore_checkpoint()``. "Best" selection is governed by a
    :class:`BestCheckpointPolicy` (default: highest mean reward, single
    global best); a policy with ``group_by`` writes one
    ``best_<tag>_<name>.pth`` per bucket (e.g. per ADR level).

        ckpt = CheckpointManager("logs/nn", "cartpole", save_interval=25)
        ckpt.step(update, metrics, algo)   # metrics: the per-update dict
        path = ckpt.save_final(num_updates, algo)
        ckpt.mark_complete(path)             # normal completion only
        start_update = ckpt.load("path/to/checkpoint.pth", algo)

    ``step`` also accepts a bare float (legacy ``ep_rew`` positional) so
    callers with their own train loop (e.g. dex_scale) keep working.
    ``extra_state_provider`` supplies serializable state outside the algorithm,
    stored under :data:`EXTRA_STATE_KEY`. A local restore callback can be passed
    directly to :meth:`load`; collective restoration belongs to the host.
    """

    def __init__(self, log_dir: str, name: str,
                 save_interval: int = 25,
                 save_interval_transitions: Optional[int] = None,
                 transitions_provider: Optional[Callable[[], int]] = None,
                 save_best_after: int = 100,
                 save_best: bool = False,
                 keep_last: int = 1,
                 logger=None,
                 best_policy: Optional[BestCheckpointPolicy] = None,
                 checkpoint_attachment_writer: CheckpointAttachmentWriter | None = None,
                 extra_state_provider: CheckpointExtraStateProvider | None = None,
                 prune_on_save: bool = True,
                 pruning_guard: Callable[[], AbstractContextManager[bool]] | None = None,
                 ) -> None:
        """Bind the run directory, file stem and save cadence; create ``log_dir``.

        ``best_policy`` defaults to the reward selector; ``checkpoint_attachment_writer``
        (``path -> {suffix: file}``) runs after every save and must return the same
        suffix set each time. ``keep_last=0`` retains every periodic checkpoint.
        ``prune_on_save=False`` leaves retention to the host, which calls
        :meth:`prune_periodic` once the new generation is complete (rank shards committed).
        ``pruning_guard`` optionally serializes retention with host lifecycle changes.
        Its context covers the directory scan and deletion; yielding ``False`` keeps
        every periodic file and reports all surviving updates to shard retention.
        """
        self.log_dir         = log_dir
        self.name            = name
        self.save_interval   = save_interval
        # Transition-threshold cadence: when set, periodic saves fire when the
        # persisted global training-transition count T crosses k * save_interval_transitions for a k above the
        # completion cursor; the cursor is adopted in memory only after the checkpoint file is atomically in place.
        self.save_interval_transitions = _validate_interval(save_interval_transitions)
        self._transitions_provider = transitions_provider
        if self.save_interval_transitions is not None and transitions_provider is None:
            raise ValueError("save_interval_transitions needs a transitions_provider (the persisted global transition count)")
        self._ckpt_schedule_last_completed_k = 0
        self.save_best_after = save_best_after
        self.save_best       = save_best
        self.keep_last       = keep_last  # newest periodic .pth to retain; 0 = all
        self.prune_on_save   = prune_on_save
        self._pruning_guard = pruning_guard
        # The shared ``last_*`` file the latest ``step`` / ``save_final`` wrote (periodic, the
        # source of a best-only save, or the terminal file); None when that call wrote none.
        self.written_path: str | None = None
        self.best_policy     = best_policy or reward_best_policy()
        # Per-bucket high-water mark + running EMA of the score; ``None``
        # key is the ungrouped global best.
        self._best_score: Dict[Hashable, float] = {}
        self._best_ema:   Dict[Hashable, float] = {}
        self._last_reward: float = float("nan")
        self._selection_revision = 0
        self._warned: set = set()
        # Last periodic save as (update, path), so save_final can skip a
        # duplicate at the same iteration and still record it as the terminal
        # checkpoint.
        self._last_periodic: tuple[int, str | None] | None = None
        self._logger         = logger
        self._checkpoint_attachment_writer = checkpoint_attachment_writer
        self._extra_state_provider = extra_state_provider
        self._checkpoint_attachments: dict[str, dict[str, str]] = {}
        self._run_seed: int | None = None  # set by save_metadata, which strips it from the file
        self._attachment_suffixes: tuple[str, ...] | None = None
        os.makedirs(log_dir, exist_ok=True)
        print(f"Logging to: {log_dir}")

    @property
    def best_reward(self) -> float:
        """Best score of the global bucket (back-compat for reward policy)."""
        return self._best_score.get(None, -float("inf"))

    @property
    def best_scores(self) -> Dict[str, float]:
        """``{tag_str: score}`` snapshot of every recorded best, where the
        ungrouped global best is reported under the empty-string key.
        Lets callers (dex_scale dashboards, library promotion) surface
        per-bucket bests without poking at private state."""
        return {self.best_policy.tag(g): s for g, s in self._best_score.items()}

    @property
    def selection_revision(self) -> int:
        """In-memory change token for :meth:`selection_state`.

        Actual best, periodic and final saves advance it. Reward and EMA changes
        ride along with the next saved state without triggering I/O of their own.
        Restoring state always advances it, invalidating earlier comparisons.
        The token is local to this manager and is not serialized.
        """
        return self._selection_revision

    def selection_state(self) -> dict[str, Any]:
        """Return selection history independently of the learner's weights.

        Hosts can retain best-score high-water marks and smoothing history
        when restoring a different learner, protecting existing best artifacts.
        """
        return {
            "version": 1,
            "best_score": dict(self._best_score),
            "best_ema": dict(self._best_ema),
            "last_reward": self._last_reward,
            "last_periodic_update": self._last_periodic[0] if self._last_periodic else -1,
        }

    def restore_selection_state(self, state: dict[str, Any]) -> None:
        """Restore state produced by :meth:`selection_state`."""
        if not isinstance(state, dict):
            raise TypeError(
                "checkpoint-manager selection state must be a mapping, got "
                f"{type(state).__name__}"
            )
        if state.get("version") != 1:
            raise ValueError(
                "unsupported checkpoint-manager selection-state version: "
                f"{state.get('version')!r}"
            )

        best_score = state.get("best_score")
        best_ema = state.get("best_ema")
        if not isinstance(best_score, dict) or not isinstance(best_ema, dict):
            raise TypeError("checkpoint-manager best_score and best_ema must be mappings")
        for field, values in (("best_score", best_score), ("best_ema", best_ema)):
            for group, value in values.items():
                try:
                    hash(group)
                    numeric = float(value)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"checkpoint-manager {field} contains invalid entry "
                        f"{group!r}: {value!r}"
                    ) from error
                if not math.isfinite(numeric):
                    raise ValueError(
                        f"checkpoint-manager {field} contains non-finite score "
                        f"for {group!r}: {value!r}"
                    )

        last_reward = float(state.get("last_reward", float("nan")))
        if not (math.isfinite(last_reward) or math.isnan(last_reward)):
            raise ValueError(
                "checkpoint-manager last_reward must be finite or NaN, got "
                f"{last_reward}"
            )
        last_periodic_update = state.get("last_periodic_update", -1)
        if isinstance(last_periodic_update, bool) or not isinstance(
            last_periodic_update, int
        ):
            raise TypeError(
                "checkpoint-manager last_periodic_update must be an integer, got "
                f"{last_periodic_update!r}"
            )

        self._best_score = {group: float(value) for group, value in best_score.items()}
        self._best_ema = {group: float(value) for group, value in best_ema.items()}
        self._last_reward = last_reward
        # Selection state can cross run directories; it carries no reusable file path.
        self._last_periodic = (last_periodic_update, None) if last_periodic_update >= 0 else None
        self._selection_revision += 1

    @property
    def run_config_path(self) -> str:
        """``<run_dir>/configs/dex_rl_exp.yaml``, where :meth:`save_metadata` writes the run config."""
        return os.path.join(os.path.dirname(self.log_dir), "configs", "dex_rl_exp.yaml")

    def save_metadata(self, exp_cfg: dict) -> None:
        """Save experiment config as ``dex_rl_exp.yaml`` and mirror it
        through the attached logger (no-op if no logger / a logger that
        doesn't support ``save_file``).

        The YAML is what :class:`PolicyPlayer` and
        :func:`load_run_config` consume at eval time — both local
        playback and ``wandb:`` ref playback rely on this file being
        present, so the wandb upload happens automatically here rather
        than at each caller. Strips allocation fields to produce a reusable
        config; the reporting-only ``runtime`` summary stays in the snapshot.
        The file opens with :data:`SNAPSHOT_HEADER`: the snapshot is a record,
        not a knob -- every interpolation is resolved, so an edited root
        constant (``num_tasks``) is read by nothing, and ``--resume`` adopts
        ``task_overrides`` and ``env`` alone (``TrainingRunConfig.adopt_recorded``).
        """
        import yaml as _yaml

        path = self.run_config_path
        os.makedirs(os.path.dirname(path), exist_ok=True)

        cfg = dict(exp_cfg)
        self._run_seed = cfg.get("seed")
        # The deploy resolver reconstructs checkpoint filenames as
        # ``latest_<experiment_name>.pth`` from THIS yaml, and checkpoint
        # files are named from the RESOLVED run name (self.name, which
        # carries dex-scale's timestamp suffix) — so the yaml must record
        # the resolved name, not the config-time base. Deploy-gate finding
        # (a deploy dry run): the mismatch hard-fails resolution.
        cfg["experiment_name"] = self.name
        # Remove internal/runtime fields
        for k in ("embedding", "teacher_ckpt", "device", "seed"):
            cfg.pop(k, None)
        # Clean algo_cfg: strip runtime fields
        acfg = cfg.get("algo_cfg")
        if acfg and isinstance(acfg, dict):
            for k in ("obs_shape", "action_shape", "critic_obs_shape",
                       "num_envs", "device", "obs_keys_shapes",
                       "env_obs_shapes"):
                acfg.pop(k, None)
        yaml_text = _yaml.safe_dump(cfg, default_flow_style=False, sort_keys=False)
        with open(path, "w") as f:
            f.write(SNAPSHOT_HEADER)
            f.write(yaml_text)

        # Mirror to logger (e.g. wandb) so ``wandb:<entity>/<project>/<run>``
        # refs can recover the YAML via :func:`load_run_config`. The
        # ``dest_subdir="configs"`` hint puts the file at
        # ``configs/dex_rl_exp.yaml`` in the wandb run tree, matching the
        # local ``<run_dir>/configs/dex_rl_exp.yaml`` layout — so
        # ``resolve_checkpoint`` can fetch and place under the same
        # canonical subdir on the download side. Composite loggers fan
        # out; loggers without save_file silently no-op.
        if self._logger is not None:
            try:
                self._logger.save_file(path, dest_subdir="configs")
            except Exception:
                _log.exception("could not upload %s", path)

    def set_logger(self, logger) -> None:
        """Attach a logger for checkpoint uploads (e.g. wandb)."""
        self._logger = logger

    def prepare_step(self, update: int, metrics: dict[str, float]) -> bool:
        """Record filename reward and report whether this update may write files.

        Preparation performs no I/O. The decision depends only on shared save
        configuration and the update, so ranks can schedule completion agreement
        independently of rank-zero best-score history.

        Args:
            update: Zero-based update index.
            metrics: Per-update metrics, optionally including filename reward.

        Returns:
            Whether the save cadence or best-checkpoint gate permits a save.
        """
        if REWARD_METRIC_KEY in metrics:
            self._last_reward = metrics[REWARD_METRIC_KEY]
        return self.periodic_due(update) or (self.save_best and update >= self.save_best_after)

    def periodic_due(self, update: int) -> bool:
        """ONE cadence predicate shared by :meth:`prepare_step` and :meth:`step`.

        Legacy: ``(update + 1) % save_interval == 0``. Threshold mode (``save_interval_transitions`` set): the persisted
        global transition count ``T`` from ``transitions_provider`` has crossed a threshold ``k * I`` with
        ``k > last_completed_k`` -- i.e. ``T // I > last_completed_k``. No I/O.
        """
        if self.save_interval_transitions is None:
            return (update + 1) % self.save_interval == 0
        t = self._transitions_provider()
        if not is_int_at_least(t, 0):
            raise ValueError(f"transitions_provider must return a non-negative int, got {t!r}")
        k_now = t // self.save_interval_transitions
        if self._ckpt_schedule_last_completed_k > k_now:
            raise ValueError(
                f"checkpoint schedule cursor {self._ckpt_schedule_last_completed_k} exceeds floor(T/I)={k_now}: state/T mismatch")
        return k_now > self._ckpt_schedule_last_completed_k

    def schedule_state(self, *, prospective: bool = True) -> dict[str, Any] | None:
        """The checkpoint-cadence cursor to store INSIDE a checkpoint. ``prospective`` (a periodic threshold save): the cursor this save
        completes, adopted in memory only once the file is in place. Otherwise (best / final / any other save path) the COMMITTED cursor,
        so every file written in threshold mode carries the schedule."""
        if self.save_interval_transitions is None:
            return None
        t = self._transitions_provider()
        k = t // self.save_interval_transitions if prospective else self._ckpt_schedule_last_completed_k
        return {"interval": self.save_interval_transitions, "last_completed_k": k, "T": t}

    def restore_schedule_state(self, train_loop_state: Mapping[str, Any] | None) -> bool:
        """Adopt the cursor a resumed checkpoint carries, strictly validated against the LIVE mode and the restored transition count:
        the interval must match, the saved T must equal the restored algorithm T (the provider) and the cursor must not exceed
        floor(T/I). A saved schedule under a disabled live interval (the opt-in removed on resume) is ignored: the learner state does
        not depend on the cadence, only the next save time does, and the run continues on the update cadence. Legacy checkpoints (no
        schedule state) under a disabled interval restore as before; under an ENABLED interval they are refused unless the provider's
        T is 0 (a fresh run), because an opt-in run without its cursor cannot tell what it already saved.

        Returns:
            True when a saved schedule was ignored because the live run disabled the cadence (the caller reports it once).
        """
        sched = (train_loop_state or {}).get(CKPT_SCHEDULE_KEY)
        if self.save_interval_transitions is None:
            return sched is not None
        t_live = self._transitions_provider() if self._transitions_provider is not None else None
        if sched is None:
            if t_live:
                raise ValueError(f"save_interval_transitions is set but the checkpoint carries no checkpoint schedule state at T={t_live}; "
                                 "an opt-in run cannot resume without its cursor")
            return False
        for key in ("interval", "last_completed_k", "T"):
            v = sched.get(key)
            if not is_int_at_least(v, 0):
                raise ValueError(f"checkpoint schedule state {key} must be a non-negative int, got {v!r}")
        if sched["interval"] != self.save_interval_transitions:
            raise ValueError(f"checkpoint schedule interval {sched['interval']} differs from the configured {self.save_interval_transitions}")
        if t_live is not None and sched["T"] != t_live:
            raise ValueError(f"checkpoint schedule T={sched['T']} differs from the restored algorithm T={t_live}; counters disagree")
        if sched["last_completed_k"] > sched["T"] // self.save_interval_transitions:
            raise ValueError(f"checkpoint schedule cursor {sched['last_completed_k']} exceeds floor(T/I)={sched['T'] // self.save_interval_transitions}")
        self._ckpt_schedule_last_completed_k = sched["last_completed_k"]
        return False

    @property
    def committed_cursor(self) -> int:
        """The last threshold ``k`` whose periodic file is in place (0 before the first, and outside threshold mode)."""
        return self._ckpt_schedule_last_completed_k

    def adopt_committed_cursor(self, k: int) -> None:
        """Take rank 0's committed cursor on a rank that did not write. ``prepare_step`` runs on every rank while only rank 0
        saves and adopts at its rename, so a peer adopts the value rank 0 reports after each periodic threshold save."""
        if not is_int_at_least(k, 0):
            raise ValueError(f"checkpoint schedule cursor must be a non-negative int, got {k!r}")
        self._ckpt_schedule_last_completed_k = k

    def schedule_digest(self) -> dict[str, Any]:
        """What every rank must agree on at startup/resume (compared by the caller across ranks): the save
        configuration behind the :meth:`prepare_step` gate (both cadences and the best-save gate) and the committed
        cursor, so ranks configured differently refuse instead of entering different collectives. Live agreement only;
        the schedule state stored in a checkpoint is :meth:`schedule_state`."""
        return {
            "save_interval": self.save_interval,
            "interval": self.save_interval_transitions,
            "last_completed_k": self._ckpt_schedule_last_completed_k,
            "save_best": self.save_best,
            "save_best_after": self.save_best_after,
        }

    def step(self, update: int, metrics, algo,
             train_loop_state: Optional[Mapping[str, Any]] = None) -> str | None:
        """Call once per update with the per-update metrics dict.

        Saves the periodic ``latest`` on the :attr:`save_interval` cadence,
        and (when :attr:`save_best`) the ``best`` checkpoint(s) chosen by
        :attr:`best_policy`. A bare float is accepted for ``metrics``
        (legacy ``ep_rew``) and treated as ``{REWARD_METRIC_KEY: value}``.
        ``train_loop_state`` is stored beside the algorithm state under
        :data:`TRAIN_LOOP_STATE_KEY` so a resume can restore what the loop,
        not the algorithm, was tracking.
        """
        if not isinstance(metrics, dict):
            metrics = {REWARD_METRIC_KEY: float(metrics)}
        self.written_path = None

        if not self.prepare_step(update, metrics):
            return None
        # A horizon can finish without a completed episode. Filename reward is
        # the latest observation, including explicit NaN; best selection stays fresh-only.
        reward = self._last_reward

        periodic_path = None
        if self.periodic_due(update):
            prospective = self.schedule_state(prospective=True)
            if prospective is not None:
                train_loop_state = dict(train_loop_state or {})
                train_loop_state[CKPT_SCHEDULE_KEY] = prospective
            periodic_path = self._save(update + 1, reward, algo, train_loop_state, adopt_schedule=prospective)
            self._upload(periodic_path, update=update + 1)
            if self._last_periodic is None or self._last_periodic[0] != update + 1:
                self._selection_revision += 1
            self._last_periodic = (update + 1, periodic_path)
            print(f"saving checkpoint '{periodic_path}'")

        best_source = None
        if self.save_best and update >= self.save_best_after:
            best_source = self._maybe_save_best(update, metrics, algo, periodic_path, train_loop_state)
        self.written_path = periodic_path or best_source
        return periodic_path

    def _maybe_save_best(self, update: int, metrics: dict, algo,
                         periodic_path: Optional[str],
                         train_loop_state: Optional[Mapping[str, Any]] = None) -> str | None:
        """Save a ``best`` copy when ``best_policy`` scores this update above its bucket's record.

        Skips silently when a required key is missing or the score is NaN, warns once
        per selector failure, and reuses ``periodic_path`` when this update already
        saved so best and latest are one file plus attachments.

        Returns:
            The ``last_*`` file the best copy was made from when this call wrote it
            (no periodic save this update), else None.
        """
        p = self.best_policy

        # Required signal absent this update (e.g. no episode finished) →
        # skip the best check; latest was already saved.
        if any(k not in metrics for k in p.required_keys):
            return None

        try:
            raw = float(p.score(metrics))
            group = p.group_by(metrics) if p.group_by is not None else None
        except (KeyError, TypeError, ValueError) as e:
            self._warn_once(
                f"best selector failed ({e!r}); skipping best save. "
                f"Available keys: {sorted(metrics)}.")
            return None
        if math.isnan(raw):
            return None

        if 0.0 < p.smoothing < 1.0:
            prev = self._best_ema.get(group)
            score = raw if prev is None else (p.smoothing * raw
                                              + (1.0 - p.smoothing) * prev)
            if score != prev:
                self._best_ema[group] = score
        else:
            score = raw

        if p.min_score is not None and score < p.min_score:
            return None
        if score <= self._best_score.get(group, -float("inf")):
            return None

        self._best_score[group] = score
        self._selection_revision += 1
        tag = p.tag(group)
        written = None if periodic_path else self._save(update + 1, self._last_reward, algo, train_loop_state)
        src = periodic_path or written
        best_name = f"best_{tag}_{self.name}.pth" if tag else f"best_{self.name}.pth"
        best_path = os.path.join(self.log_dir, best_name)
        shutil.copy2(src, best_path)
        self._copy_attachments(src, best_path)
        self._upload(best_path, is_best=True, tag=tag)
        print(f"saving best{f' [{tag}]' if tag else ''}: score={score:.4f}")
        return written

    def _warn_once(self, msg: str) -> None:
        """Print ``msg`` the first time it is seen; repeats of the same warning stay quiet."""
        if msg not in self._warned:
            self._warned.add(msg)
            print(f"[checkpoint] Warning: {msg}")

    def save_final(self, update: int, algo,
                   train_loop_state: Optional[Mapping[str, Any]] = None) -> str:
        """Save the terminal checkpoint.

        When the training loop's last ``step`` already wrote a checkpoint at
        this iteration, that file is the terminal one (a second save would
        differ only in its reward suffix). Safe to call from a ``finally``:
        it writes no completion marker — that is :meth:`mark_complete`.

        Returns:
            The terminal checkpoint path.
        """
        self.written_path = None
        if (self._last_periodic is not None and self._last_periodic[0] == update
                and self._last_periodic[1] is not None):
            return self._last_periodic[1]
        path = self._save(update, self._last_reward, algo, train_loop_state)
        self.written_path = path
        self._upload(path, update=update)
        self._selection_revision += 1
        print(f"saving checkpoint '{path}'")
        return path

    def mark_complete(self, path: str) -> None:
        """Record *path* as the terminal checkpoint in ``final_checkpoint.txt``.

        Call it only when the run reached normal completion: the marker's
        absence is what tells a downstream consumer the run did not, so a
        ``finally`` that saves a last checkpoint must not write it. The file
        is written whole via a temporary name and ``os.replace``, so a crash
        mid-write cannot leave an empty marker behind.

        Raises:
            FileNotFoundError: if *path* is not an existing checkpoint file.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"terminal checkpoint to mark does not exist: {path}")
        marker = os.path.join(self.log_dir, FINAL_CHECKPOINT_MARKER)
        tmp = marker + ".tmp"
        with open(tmp, "w", encoding="utf-8") as stream:
            stream.write(os.path.basename(path) + "\n")
        os.replace(tmp, marker)

    @staticmethod
    def load(
        path: str,
        algo: Algorithm,
        *,
        extra_state_restorer: CheckpointExtraStateRestorer | None = None,
    ) -> int:
        """Restore local learner/host state; callable on the class or an instance.

        Pass a local host callback explicitly when needed. Distributed
        orchestration belongs to the training host.
        """
        device = getattr(algo, "device", "cpu")
        state = torch.load(path, map_location=device)
        start_update = restore_checkpoint_state(
            state, algo, extra_state_restorer=extra_state_restorer
        )
        print(f"Resumed from '{path}' (update {start_update})")
        return start_update

    @staticmethod
    def load_train_loop_state(path: str) -> dict[str, Any]:
        """The loop-level state stored beside the algorithm's, ``{}`` if none was.

        A second read of the file; resume pays it once, and it keeps
        :meth:`load` returning the update number alone.
        """
        import torch
        state = torch.load(path, map_location="cpu")
        if TRAIN_LOOP_STATE_KEY not in state:
            return {}
        return dict(state[TRAIN_LOOP_STATE_KEY])

    def _save(self, update: int, ep_rew: float, algo,
              train_loop_state: Optional[Mapping[str, Any]] = None, *, adopt_schedule: Optional[dict] = None) -> str:
        """Write a periodic ``last_*`` checkpoint and return its path.

        The state is ``algo.checkpoint_state()`` plus ``update`` and any
        ``train_loop_state``; attachments are written beside it and older periodic
        files pruned afterwards. In threshold mode EVERY file carries the checkpoint
        schedule: the prospective cursor passed by a periodic save (adopted in memory
        right after the atomic rename, before attachments or pruning) or else the
        committed cursor (best / final saves).
        """
        state = self.build_state(update, algo)
        loop_state = dict(train_loop_state or {})
        if self.save_interval_transitions is not None and CKPT_SCHEDULE_KEY not in loop_state:
            loop_state[CKPT_SCHEDULE_KEY] = self.schedule_state(prospective=False)
        if loop_state:
            state[TRAIN_LOOP_STATE_KEY] = loop_state
        path = os.path.join(
            self.log_dir,
            f"last_{self.name}_ep_{update}_rew_{ep_rew:.4f}.pth",
        )
        _atomic_torch_save(state, path)
        if adopt_schedule is not None:
            self._ckpt_schedule_last_completed_k = adopt_schedule["last_completed_k"]  # the commit point IS the rename
        del state  # free state_dict copies immediately
        self._checkpoint_attachments[path] = self._write_attachments(path)
        if self.prune_on_save:
            self.prune_periodic()
        return path

    def build_state(self, update: int, algo) -> dict[str, Any]:
        """Build the same full state used by periodic/final checkpoints."""
        extra_state = (
            self._extra_state_provider() if self._extra_state_provider is not None else None
        )
        return build_checkpoint_state(algo, update, extra_state=extra_state)

    def _write_attachments(self, checkpoint_path: str) -> dict[str, str]:
        """Run the attachment writer for ``checkpoint_path`` and validate its result.

        Every call must return the same suffix set, each file at
        :func:`checkpoint_attachment_path` and already on disk, so pruning and best
        copies can rely on the pairing.
        """
        if self._checkpoint_attachment_writer is None:
            return {}

        attachments = self._checkpoint_attachment_writer(checkpoint_path)
        if not isinstance(attachments, dict):
            raise TypeError(
                "checkpoint_attachment_writer must return dict[str, str], got "
                f"{type(attachments).__name__}."
            )

        suffixes = tuple(sorted(attachments))
        if self._attachment_suffixes is None:
            self._attachment_suffixes = suffixes
        elif suffixes != self._attachment_suffixes:
            raise ValueError(
                "checkpoint_attachment_writer returned inconsistent suffixes: "
                f"expected {self._attachment_suffixes}, got {suffixes}."
            )

        for suffix, path in attachments.items():
            expected_path = checkpoint_attachment_path(checkpoint_path, suffix)
            if os.path.abspath(path) != os.path.abspath(expected_path):
                raise ValueError(
                    f"Checkpoint attachment {suffix!r} must be written to "
                    f"{expected_path!r}, got {path!r}."
                )
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"Checkpoint attachment writer did not create {path!r}."
                )
        return dict(attachments)

    def _copy_attachments(self, source: str, destination: str) -> None:
        """Copy ``source``'s recorded attachments beside ``destination`` and record the copies."""
        copied: dict[str, str] = {}
        for suffix, source_path in self._checkpoint_attachments[source].items():
            destination_path = checkpoint_attachment_path(destination, suffix)
            shutil.copy2(source_path, destination_path)
            copied[suffix] = destination_path
        self._checkpoint_attachments[destination] = copied

    def prune_periodic(self) -> list[int]:
        """Delete all but the ``keep_last`` newest periodic ``last_*``
        checkpoints this manager wrote (``last_<name>_ep_<update>_rew_<reward>.pth``,
        parsed after the exact prefix; any other file is left alone). ``best_*`` files
        never match, so they're always preserved. Best-effort — a failed unlink logs and continues
        rather than killing training. Runs after every save unless
        ``prune_on_save=False`` hands it to the host.

        Returns:
            The updates (``ep_<n>``) of the periodic files present after pruning, ascending, read
            back from the directory so a file whose unlink failed is still listed.
        """
        import glob

        def own() -> list[tuple[str, int]]:
            # (path, update) of the files this manager's naming produced; another name sharing the prefix is never touched
            parsed = []
            for path in glob.glob(self._periodic_glob()):
                update = self._periodic_update(path)
                if update is not None:
                    parsed.append((path, update))
            return parsed

        def surviving() -> list[int]:
            return sorted({update for _, update in own()})   # read back after pruning

        guard = nullcontext(True) if self._pruning_guard is None else self._pruning_guard()
        with guard as allow_pruning:
            found = own()
            if not allow_pruning or self.keep_last <= 0 or len(found) <= self.keep_last:
                return surviving()
            # Rank by the embedded ``ep_<update>`` number, not mtime. The update
            # number is monotonic and unique per save; mtime is not safe here because
            # coarse-resolution filesystems (CI ephemeral / overlayfs often have 1s
            # mtime granularity) make rapid saves tie, and an unstable sort can then
            # prune the just-saved checkpoint that ``_maybe_save_best`` is about to
            # copy -> FileNotFoundError. mtime only breaks ties.
            found.sort(key=lambda entry: (entry[1], os.path.getmtime(entry[0])), reverse=True)
            files = [path for path, _ in found]
            for stale in files[self.keep_last:]:
                try:
                    for suffix in self._attachment_suffixes or ():
                        attachment = checkpoint_attachment_path(stale, suffix)
                        if os.path.exists(attachment):
                            os.remove(attachment)
                    os.remove(stale)
                    self._checkpoint_attachments.pop(stale, None)
                except OSError as e:
                    _log.warning("could not prune old checkpoint %s: %s", stale, e)
            return surviving()

    def _periodic_glob(self) -> str:
        """Glob for this manager's periodic files; the directory and the file prefix are literal (escaped)."""
        import glob

        return os.path.join(glob.escape(self.log_dir), glob.escape(f"last_{self.name}_ep_") + "*.pth")

    def _periodic_update(self, path: str) -> int | None:
        """The update of a periodic file this manager wrote (``last_<name>_ep_<update>_rew_<reward>.pth``),
        parsed after the exact ``last_<name>_ep_`` prefix; ``None`` for any other name."""
        import re

        prefix = f"last_{self.name}_ep_"
        base = os.path.basename(path)
        if not base.startswith(prefix):
            return None
        m = re.fullmatch(r"(\d+)_rew_(-?(?:\d+\.\d{4}|nan|inf))\.pth", base[len(prefix):])
        return int(m.group(1)) if m else None

    def _upload(self, path: str, is_best: bool = False, tag: str = "", update: int | None = None) -> None:
        """Upload ``path`` plus attachments via the logger, if any; an upload failure only logs.

        A periodic or final save passes its ``update``, so the logger also uploads the own-run
        recovery manifest binding the checkpoint, its attachments, :attr:`run_config_path` and
        the seed :meth:`save_metadata` was given.
        """
        if self._logger is not None:
            try:
                attachments = self._checkpoint_attachments[path]
                manifest = update is not None
                self._logger.save_checkpoint(
                    path,
                    name=self.name,
                    is_best=is_best,
                    tag=tag,
                    attachments=attachments,
                    update=update,
                    config_path=self.run_config_path if manifest else None,
                    seed=self._run_seed if manifest else None,
                )
            except Exception:
                _log.exception("failed to upload checkpoint to wandb")


def _resolve_checkpoint_distributed(path: str, dist_ctx) -> str:
    """Each rank resolves the checkpoint locally; same-node ranks share via flock.

    Previous implementation had rank 0 download to a random ``tempfile.
    mkdtemp(prefix="wandb_ckpt_")`` and broadcast the local path to all
    other ranks. That works on single-machine DDP (shared filesystem)
    but breaks on multi-node OSMO where each container has its own
    ``/tmp``: the broadcast path arrives at a host where the file
    doesn't exist, ``torch.load`` raises ``FileNotFoundError``, NCCL
    collectives in the subsequent DDP wrap deadlock, and both ranks die
    inside ``ProcessGroupWrapper: Monitored Barrier`` errors that are
    nearly impossible to diagnose from the stack trace.

    The new model:

    - Each rank calls :func:`resolve_checkpoint` (single-rank path).
    - That function writes to a **deterministic per-node directory**
      (``/tmp/dex_rl_ckpt_<safe_ref>/``) under an ``fcntl.flock`` so
      same-node ranks queue, the first downloads, the rest see the
      already-on-disk file and skip re-downloading.
    - On multi-node, each node downloads independently to its own
      ``/tmp/...`` — no cross-node assumption.

    No NCCL broadcast needed. Idempotent on re-runs (the lock-then-
    check pattern means a second invocation is ~milliseconds).
    """
    print(f"[checkpoint] Rank {dist_ctx.global_rank} resolving (per-rank "
          f"download, flock-guarded for same-node dedup)")
    return resolve_checkpoint(path, dist_ctx=None)


def _migrate_snapshot_blocks(cfg: dict) -> dict:
    """Rewrite a stored policy snapshot so it builds on the current block library.

    Fills block fields that became required after the snapshot was written and
    renames / re-wires renamed blocks.

    Stored ``dex_rl_exp.yaml`` files are fully-resolved snapshots — they never
    pass through the block presets, so preset-sourced required fields added
    later are absent and ``BlockConfig.from_dict`` fails. Inject the values
    that reproduce the behavior current at snapshot time:

    - ``GaussianActionHeadBlock``: ``sigma_mode``/``log_std_bounds`` became
      required kw-only; earlier heads were free-sigma with no clamp.
      ``sampling_mode`` became required kw-only, preset-sourced; earlier
      heads drew through the renormalized inverse CDF (``icdf``).
    - ``MLPEncoderBlock``: ``interlayer_norm``/``first_activation`` became
      required kw-only, preset-sourced; earlier snapshots built plain
      Linear+activation stacks (no LayerNorm, one activation throughout).
    - ``ResNetStereoEncoderBlock`` / ``StereoFusionBlock``: renamed to the N-view
      ``ImageEncoderBlock`` / ``MultiviewFusionBlock``, which take list
      wiring (one bus key per view). The stereo dict wiring is translated by role
      name and the encoder's preset-sourced ``model`` / ``bn_running_stats`` are
      filled with the values the stereo block had (ResNet18, train-mode
      BatchNorm); the fusion's ``tokens_per_img`` becomes ``tokens_per_view``.
      The parameter layout is unchanged, so the checkpoint tensors load as they
      are. A recorded ``dispatch: batched`` (an interim field whose value became
      the block's only behavior) is dropped; ``dispatch: per_view`` raises — the
      mode was removed before release and those runs cannot be rebuilt.
    """
    from dex_rl.nn.blocks.encoders.image_encoder import legacy_two_view_wiring

    def walk(node):
        """Apply the block renames and defaults to every typed mapping, descending into
        dicts, lists and tuples."""
        if isinstance(node, dict):
            if node.get("type") == "MultiviewImageEncoderBlock":
                # Interim name the block carried before the ImageEncoderBlock rename.
                node["type"] = "ImageEncoderBlock"
            if node.get("type") == "ResNetStereoEncoderBlock":
                node["type"] = "ImageEncoderBlock"
                for key, names in (
                    ("inputs", ("left", "right")),
                    ("outputs", ("left_tokens", "right_tokens")),
                    ("predict_inputs", ("left", "right")),
                    ("predict_outputs", ("left_tokens", "right_tokens")),
                ):
                    if node.get(key) is not None:
                        node[key] = legacy_two_view_wiring(node[key], names, key)
                node.setdefault("model", "resnet18")
                node.setdefault("bn_running_stats", "update")
            if node.get("type") == "ImageEncoderBlock" and "dispatch" in node:
                # Interim field: 'batched' became the block's only behavior; 'per_view'
                # (one backbone call per view) was removed before release.
                if node["dispatch"] == "batched":
                    del node["dispatch"]
                else:
                    raise ValueError(
                        f"snapshot records dispatch {node['dispatch']!r} on an "
                        "ImageEncoderBlock; that interim mode was removed and the run "
                        "cannot be rebuilt — wire one encoder node per view instead"
                    )
            if node.get("type") == "StereoFusionBlock":
                node["type"] = "MultiviewFusionBlock"
                for key in ("inputs", "predict_inputs"):
                    if node.get(key) is not None:
                        node[key] = legacy_two_view_wiring(
                            node[key], ("left_tokens", "right_tokens"), key
                        )
                if "tokens_per_img" in node:
                    node["tokens_per_view"] = node.pop("tokens_per_img")
            if node.get("type") == "GaussianActionHeadBlock":
                node.setdefault("sigma_mode", "free")
                node.setdefault("log_std_bounds", [float("-inf"), float("inf")])
                node.setdefault("sampling_mode", "icdf")
            if node.get("type") == "MLPEncoderBlock":
                node.setdefault("interlayer_norm", False)
                node.setdefault("first_activation", None)
            for v in node.values():
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)
    walk(cfg)
    return cfg






def _read_run_config_snapshot(path: str) -> dict:
    """Read plain-YAML checkpoint metadata, naming malformed snapshots."""
    try:
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if not isinstance(cfg, dict):
            raise yaml.YAMLError(f"Expected a mapping, got {type(cfg).__name__}")
        return _migrate_snapshot_blocks(cfg)
    except yaml.YAMLError as exc:
        raise yaml.YAMLError(
            f"Cannot parse checkpoint config {path!r}: {exc}\n"
            "Re-save the metadata as plain YAML with the current CheckpointManager; "
            "existing snapshots are not rewritten automatically."
        ) from exc


def load_run_config(ckpt_path: str) -> dict:
    """Load ``dex_rl_exp.yaml`` for a checkpoint (local or wandb ref).

    For local paths, reads from ``configs/`` sibling of the checkpoint's
    ``nn/`` directory. For wandb refs, downloads from the run's files.

    Returns the parsed config dict (snapshot-migrated, see
    :func:`_migrate_snapshot_blocks`), or ``{}`` if not found.
    Malformed YAML in an existing local or downloaded file raises
    :class:`yaml.YAMLError`; it is never treated as a missing config.
    """
    if not ckpt_path.startswith("wandb:"):
        nn_dir = os.path.dirname(os.path.abspath(ckpt_path))
        exp_path = os.path.join(os.path.dirname(nn_dir), "configs", "dex_rl_exp.yaml")
        if os.path.isfile(exp_path):
            return _read_run_config_snapshot(exp_path)
        return {}

    import tempfile

    import wandb
    ref = ckpt_path[len("wandb:"):].rsplit("#", 1)[0]
    if len(ref.split("/")) != 3:
        raise ValueError(f"Malformed W&B run reference {ckpt_path!r}; expected wandb:entity/project/run")
    if ":" in ref.rsplit("/", 1)[-1]:
        raise ValueError("W&B artifact references have no run config; resolve the artifact to a local checkpoint first")
    api = retry_wandb_api_call(lambda: wandb.Api(timeout=120), what=f"W&B client for {ref}")
    run = _api_run_with_retry(api, ref)
    candidates = ("configs/dex_rl_exp.yaml", "dex_rl_exp.yaml")
    files = retry_wandb_api_call(lambda: {f.name: f for f in run.files(names=list(candidates))},
                                 what=f"W&B file listing for {ref}")
    for name in candidates:
        if name in files:
            with tempfile.TemporaryDirectory(prefix="wandb_cfg_") as directory:
                return _read_run_config_snapshot(download_run_file(files[name], directory, run=run))
    return {}


def load_run_config_for_resume(ckpt_path: str, dist_ctx=None) -> dict:
    """The recorded ``dex_rl_exp.yaml`` a ``--resume`` adopts; loud when there is none.

    Rank 0 loads (one wandb download) and the dict is broadcast when a process group is
    up. A dex-rl checkpoint always records the file beside its ``nn/`` directory, so an
    empty result is a relocated checkpoint or a failed download, and resuming would take
    the task presets and env block from this launch alone.
    """
    distributed = dist_ctx is not None and dist_ctx.is_distributed
    if not distributed:
        cfg = load_run_config(ckpt_path)
    else:
        result = None
        interrupted = None
        if dist_ctx.global_rank == 0:
            try:
                result = (load_run_config(ckpt_path), None)
            except BaseException as error:
                result = (None, f"{type(error).__name__}: {error}")
                if not isinstance(error, Exception):
                    interrupted = error
        cfg, error = dist_ctx.broadcast_object(result)
        if interrupted is not None:
            raise interrupted
        if error:
            raise RuntimeError(f"Cannot load resume config {ckpt_path!r}: {error}")
    if not cfg:
        raise RuntimeError(
            f"--resume {ckpt_path!r} has no recorded run config (configs/dex_rl_exp.yaml beside "
            "its nn/ directory, or the run's wandb files). A dex-rl checkpoint always records "
            "one; restore it rather than resume on this launch's task presets alone.")
    return cfg


def _storage_session():
    """HTTP session for W&B storage URLs: W&B's own retry policy and extra headers.

    Mirrors ``wandb.sdk.artifacts.storage_policies._factories.make_http_session`` without
    importing that private module: 401/403 are not retried (expired presigned URL)."""
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    from wandb.sdk import wandb_setup

    session = requests.Session()
    adapter = HTTPAdapter(max_retries=Retry(
        total=16, backoff_factor=1, status_forcelist=(308, 408, 409, 429, 500, 502, 503, 504)))
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    extra = wandb_setup.singleton().settings.x_extra_http_headers
    if extra:
        session.headers.update(extra)
    return session


def download_verified(url: str, destination: str, *, expected_size: int | None = None,
                      expected_md5: str | None = None, timeout: tuple[float, float] = (15.0, 600.0)) -> str:
    """Retry interrupted response bodies from byte zero; publish only verified files."""
    import requests

    for attempt in range(3):
        try:
            return _download_verified_once(url, destination, expected_size=expected_size,
                                           expected_md5=expected_md5, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError,
                ConnectionError):
            if attempt == 2:
                raise
    raise AssertionError("unreachable")


class DownloadIntegrityError(OSError):
    """Downloaded bytes disagree with the file metadata."""


def _download_verified_once(url: str, destination: str, *, expected_size: int | None = None,
                      expected_md5: str | None = None, timeout: tuple[float, float] = (15.0, 600.0)) -> str:
    """Stream ``url`` to ``destination`` through a temporary file, checking size and W&B's
    base64 MD5 when known; any failure removes the temporary file instead of leaving a
    truncated one behind."""
    import base64
    import hashlib

    tmp = destination + ".part"
    digest = hashlib.md5()
    written = 0
    try:
        with _storage_session() as session, session.get(url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            with open(tmp, "wb") as out:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    if chunk:
                        out.write(chunk)
                        digest.update(chunk)
                        written += len(chunk)
        if expected_size is not None and int(expected_size) != written:
            raise DownloadIntegrityError(f"download of {url} is {written} bytes, expected {expected_size}")
        if expected_md5:
            got = base64.b64encode(digest.digest()).decode()
            if got != expected_md5:
                raise DownloadIntegrityError(f"download of {url} has md5 {got}, expected {expected_md5}")
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    os.replace(tmp, destination)
    return destination


def download_run_file(f, target_dir, *, run=None):
    """Download run file ``f`` flat into ``target_dir``; returns the final path.

    ``f`` is a ``wandb.apis.public.File`` as a run's listing serves it: ``name``, the storage
    ``direct_url``, and the ``size`` and ``md5`` the bytes are verified against. ``run`` is the
    file's run, asked once for fresh metadata when the stored bytes or the signed URL have moved
    on. A nested landing path is moved up and the emptied directories removed."""
    import requests

    final = os.path.join(target_dir, os.path.basename(f.name))
    direct_url = getattr(f, "direct_url", None)
    if isinstance(direct_url, str) and direct_url.startswith("http"):
        # The storage URL needs no wandb service round-trip (which fails with
        # "service process is busy" on loaded hosts) and lets us verify the bytes;
        # ``File.download`` has also returned truncated multi-hundred-MB files.
        os.makedirs(target_dir, exist_ok=True)
        try:
            download_verified(direct_url, final, expected_size=getattr(f, "size", None) or None,
                              expected_md5=getattr(f, "md5", None))
        except (DownloadIntegrityError, requests.HTTPError) as error:
            if isinstance(error, requests.HTTPError) and (
                error.response is None or error.response.status_code not in (401, 403)
            ):
                raise
            if run is None:
                raise
            # Mutable files and expiring storage URLs need fresh metadata.
            # Refresh once; repeated failures remain loud.
            # the refresh is a service lookup like the run lookups: a busy answer is retried,
            # and the refreshed file is downloaded once more without a run (one refresh)
            fresh = retry_wandb_api_call(lambda: run.file(f.name), what=f"W&B file lookup {f.name}")
            return download_run_file(fresh, target_dir)
        return final
    import shutil

    f.download(root=target_dir, replace=True)
    landed = os.path.join(target_dir, f.name)
    if landed != final and os.path.exists(landed):
        shutil.move(landed, final)
        parent = os.path.dirname(landed)
        while (parent and parent != target_dir
               and os.path.isdir(parent)
               and not os.listdir(parent)):
            os.rmdir(parent)
            parent = os.path.dirname(parent)
    return final


def resolve_checkpoint(path: str, dist_ctx=None) -> str:
    """Resolve a checkpoint path — local file or wandb run/artifact.

    Accepts:
    - Local path: ``logs/.../best.pth``
    - Wandb run: ``wandb:entity/project/run_id`` (defaults to ``latest_*.pth``)
    - Wandb run, explicit best: ``wandb:entity/project/run_id#best``
    - Wandb artifact: ``wandb:entity/project/artifact_name:alias``

    ``best_*.pth`` is opt-in via ``#best`` because it tracks peak rolling
    training reward, which on ADR-curriculum runs occurs in the trivial
    opening difficulty (e.g. ADR=5) and is the wrong policy to evaluate
    or distill from at full difficulty. ``latest_*.pth`` is the
    trained-out policy and is the default.

    When *dist_ctx* is provided and world_size > 1, only rank 0 downloads
    from wandb.  The resolved path is broadcast to all other ranks via
    ``torch.distributed``, avoiding redundant API calls.

    Examples::

        resolve_checkpoint("logs/.../best.pth")
        resolve_checkpoint("wandb:example/project/abc123")            # latest
        resolve_checkpoint("wandb:example/project/abc123#best")       # opt-in best
    """
    if not path.startswith("wandb:"):
        return path

    # Multi-GPU: rank 0 downloads, broadcasts path to others
    if dist_ctx is not None and dist_ctx.world_size > 1:
        return _resolve_checkpoint_distributed(path, dist_ctx)

    import glob
    import tempfile

    import wandb
    ref = path[len("wandb:"):]
    # Default to ``latest_*.pth``: ``best_*.pth`` is saved at the peak
    # of training rolling-mean reward, which on ADR-curriculum runs
    # (FMB, classic Kuka-Allegro, the unified graph variants) lands in
    # the trivial-difficulty opening phase — playing it back at the
    # full-difficulty target underestimates by 2-3× and looks like a
    # bug. The trained-out policy is in ``latest_*.pth``.
    #
    # Opt into ``best_*.pth`` explicitly with a trailing ``#best`` on
    # the wandb URI; this is the right choice for distillation
    # teachers and non-curriculum runs where peak reward = peak
    # competence.
    prefer = "latest"
    group_tag: Optional[str] = None
    explicit_selector = "#" in ref
    if "#" in ref:
        ref, suffix = ref.rsplit("#", 1)
        # ``#best`` / ``#latest`` or a bucketed ``#best:adr8`` (select the
        # best checkpoint for a specific group, e.g. ADR level).
        prefer, _, group_tag = suffix.partition(":")
        if prefer not in ("best", "latest"):
            raise ValueError(
                f"wandb checkpoint suffix '#{prefer}' not recognised "
                f"(expected '#best', '#latest', or '#best:<group>')")
        if group_tag and prefer != "best":
            raise ValueError(
                f"wandb checkpoint group suffix '#{prefer}:{group_tag}' is "
                f"only valid with '#best' (got '#{prefer}')")
        group_tag = group_tag or None
    api = retry_wandb_api_call(lambda: wandb.Api(timeout=120), what=f"W&B client for {ref}")

    # Try as run path first (entity/project/run_id)
    parts = ref.split("/")
    if len(parts) == 3 and ":" not in parts[-1]:
        entity, project, run_id = parts
        _log.info("[checkpoint] Fetching from run: %s", run_id)
        try:
            run = _api_run_with_retry(api, f"{entity}/{project}/{run_id}")

            # Layout the download to mirror the training-time run dir
            # (``<run_dir>/nn/<ckpt>.pth`` + ``<run_dir>/configs/dex_rl_exp.yaml``)
            # so :func:`load_run_config` finds the sibling config via the
            # same ``dirname(nn_dir)/configs/dex_rl_exp.yaml`` lookup it
            # uses for local checkpoints. Without this, a wandb-fetched
            # checkpoint lands in a flat temp dir, the config sibling
            # lookup misses, and downstream play / eval code crashes on
            # the empty ``run_cfg`` (no ``algorithm``, no ``clip_*``).
            #
            # **Deterministic per-node path + flock for multi-rank
            # safety.** Previous version used ``tempfile.mkdtemp(prefix=
            # "wandb_ckpt_")`` which gave each process its own random
            # dir — that's fine for single-rank but the previous
            # ``_resolve_checkpoint_distributed`` broadcast pattern (rank
            # 0 downloads, broadcasts the path to other ranks) only
            # worked on shared-fs DDP. On multi-node OSMO each
            # container has its own ``/tmp``, the broadcast path didn't
            # exist on other nodes, and NCCL collectives in the
            # downstream DDP wrap deadlocked.
            #
            # New layout:
            # - Path keyed on ``<entity>_<project>_<run_id>`` so every
            #   rank on the same node converges on the same directory.
            # - ``fcntl.flock`` on a sibling ``.lock`` file → only one
            #   process per node downloads; siblings wait, then see the
            #   already-on-disk files and skip re-downloading.
            # - On multi-node, each node downloads independently (no
            #   filesystem assumption between nodes).
            # - Idempotent: re-running this resolve is milliseconds
            #   when the files are already there.
            safe_ref = f"{entity}_{project}_{run_id}".replace("/", "_")
            download_dir = os.path.join(tempfile.gettempdir(), f"dex_rl_ckpt_{safe_ref}")
            nn_dir = os.path.join(download_dir, "nn")
            cfg_dir = os.path.join(download_dir, "configs")
            lock_path = download_dir + ".lock"
            os.makedirs(nn_dir, exist_ok=True)
            os.makedirs(cfg_dir, exist_ok=True)

            import fcntl
            lock_fd = open(lock_path, "w")
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                # We're now the only process on this node touching
                # this directory. Inner code (the download / picker /
                # artifact fallback) runs to completion under the lock
                # so concurrent same-node ranks see a consistent state
                # when they get their turn. Lock is released by the
                # ``finally`` below regardless of how we exit.
                return _resolve_run_under_lock(
                    run=run,
                    run_id=run_id,
                    nn_dir=nn_dir,
                    cfg_dir=cfg_dir,
                    prefer=prefer,
                    group_tag=group_tag,
                    # An explicit ``#best[:group]`` / ``#latest`` selector
                    # names a file wandb OVERWRITES as training progresses
                    # (best_lvl50 improves, latest advances). Serving the
                    # first download for the life of /tmp handed a
                    # distillation a stale teacher; re-verify against the
                    # remote for explicit selectors (content-hash
                    # short-circuit keeps the fresh case cheap).
                    verify_remote=explicit_selector,
                )
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                lock_fd.close()
        except Exception:
            _log.exception("run lookup failed")
            raise

    # Try as artifact reference (entity/project/name:alias)
    _log.info("[checkpoint] Fetching artifact: %s", ref)
    artifact = retry_wandb_api_call(lambda: api.artifact(ref, type="model"),
                                    what=f"W&B artifact lookup {ref}")
    art_dir = artifact.download()
    pth_files = glob.glob(os.path.join(art_dir, "*.pth"))
    if not pth_files:
        raise FileNotFoundError(f"No .pth in artifact: {art_dir}")
    return pth_files[0]


def _resolve_run_under_lock(*, run, run_id, nn_dir, cfg_dir, prefer,
                            group_tag=None, verify_remote=False):
    """Idempotent inner step of run-path resolution. Runs under flock.

    Checks the deterministic ``nn_dir`` for an already-downloaded file
    matching the ``prefer`` preference first; only hits the wandb API
    when there's nothing usable on disk. That makes same-node sibling
    ranks (and re-runs of the same training) cheap — typically
    sub-millisecond once the first download landed.

    ``verify_remote=True`` skips that on-disk shortcut and goes through
    the remote listing + ``download(replace=True)`` (content-hash
    short-circuit), so a cached file wandb has since overwritten
    (``best_<tag>`` / ``latest``) is refreshed instead of served stale.
    """
    import glob

    # 1. Idempotency check: a matching ``.pth`` already on disk → skip
    # the wandb-API call entirely. Same picker logic as the post-
    # download branch below, so the in-cache and freshly-downloaded
    # paths return the same answer for the same inputs.
    existing = glob.glob(os.path.join(nn_dir, "*.pth"))
    chosen = None
    if existing and verify_remote:
        _log.info("[checkpoint] cache %s has %d file(s); explicit selector → re-verifying "
                  "against the remote run", nn_dir, len(existing))
    elif existing:
        # strict: the cache now holds only previously-selected files, so a
        # hit must be an exact match (else a different-bucket request could be
        # mis-served the cached file via the generic fallback).
        chosen = _pick_pth(existing, prefer, group_tag, source="cached", strict=True)
        if chosen is not None and os.path.isfile(os.path.join(cfg_dir, "dex_rl_exp.yaml")):
            return chosen

    # 2. Download anything missing. wandb's ``f.download(replace=True)``
    # is itself idempotent over the wire (content-hash short-circuits
    # when the local file already matches the remote), so this is
    # cheap even when files are partially present.
    # Pick the target by NAME, then download ONLY that file (+ the config).
    # Downloading every .pth first — one per ADR bucket plus latest, 20+ files
    # on a curriculum run — then keeping one was the resolve stall.
    run_files = retry_wandb_api_call(lambda: list(run.files()),
                                     what=f"W&B file listing for run {run_id}")
    pth_names = [f.name for f in run_files if f.name.endswith(".pth")]

    cfg_downloaded = os.path.isfile(os.path.join(cfg_dir, "dex_rl_exp.yaml"))
    if not cfg_downloaded:
        for f in run_files:
            if os.path.basename(f.name) == "dex_rl_exp.yaml":
                print(f"[checkpoint] Downloading sibling config: {f.name}")
                download_run_file(f, cfg_dir, run=run)
                cfg_downloaded = True
                break
    if not cfg_downloaded:
        print(f"[checkpoint] WARN: no dex_rl_exp.yaml in run {run_id}; "
              f"downstream load_run_config will see an empty config "
              f"and downstream eval / play may rely on hard-coded "
              f"defaults.")

    if chosen is not None:
        return chosen

    chosen_name = select_checkpoint_file(pth_names, prefer + (":" + group_tag if group_tag else ""))
    if chosen_name is not None:
        # The checkpoint's attachments (``<stem>_<suffix>``, e.g. the
        # ``_meta.pkl`` sidecar) travel with it: consumers pair them by stem
        # (checkpoint_attachment_path), so they must land beside the .pth.
        # Attachments first, the .pth last: the idempotency check above keys
        # on the .pth alone, so its presence must certify the attachments
        # are already on disk — a crash mid-download leaves a cache miss,
        # never a .pth without its sidecars.
        attachment_prefix = os.path.splitext(chosen_name)[0] + "_"
        for f in run_files:
            if f.name.startswith(attachment_prefix) and not f.name.endswith(".pth"):
                print(f"[checkpoint] Downloading checkpoint attachment: {f.name}")
                download_run_file(f, nn_dir, run=run)
        target = next(f for f in run_files if f.name == chosen_name)
        print(f"[checkpoint] Downloading run file: {target.name}")
        path = download_run_file(target, nn_dir, run=run)
        return path

    # 3. Fallback: try logged artifacts.
    best, latest = None, None
    for art in retry_wandb_api_call(lambda: list(run.logged_artifacts()),
                                    what=f"W&B artifact listing for run {run_id}"):
        if art.type == "model":
            latest = art
            if "best" in art.aliases:
                best = art
    artifact = (best or latest) if prefer == "best" else (latest or best)
    if artifact is None:
        raise FileNotFoundError(
            f"No checkpoints found in run {run_id} (files or artifacts)")
    print(f"[checkpoint] Using {prefer} artifact: {artifact.name}")
    # Keep run config and attachments beside the resolved checkpoint, as for run files.
    art_dir = artifact.download(root=nn_dir)
    pth_files = glob.glob(os.path.join(art_dir, "*.pth"))
    if not pth_files:
        raise FileNotFoundError(f"No .pth in artifact: {art_dir}")
    print(f"[checkpoint] Downloaded: {pth_files[0]}")
    return pth_files[0]


def select_checkpoint_file(pth_files: Sequence[str], selector: str = "latest") -> str | None:
    """Select a run file without downloading its weights, using the resolver's exact rules.

    ``selector`` is ``latest``, ``best`` or ``best:<group>``, as in a W&B run reference.
    Returns None when no checkpoint matches; callers decide whether to try artifacts.
    """
    prefer, _, group = selector.partition(":")
    if prefer not in ("latest", "best") or (group and prefer != "best"):
        raise ValueError(
            f"invalid checkpoint selector {selector!r}; expected latest, best or best:<group>"
        )
    return _pick_pth(pth_files, prefer, group or None, source="remote")


def _pick_pth(pth_files, prefer, group_tag=None, *, source, strict=False):
    """Pick the ``best_`` or ``latest_`` file from a list per *prefer*.

    When *group_tag* is given (e.g. ``"adr8"`` from ``#best:adr8``), prefer
    the bucketed ``best_<tag>_*.pth`` file; fall back to the generic
    best/latest tiers if that exact bucket isn't present.

    *strict* (used for the on-disk cache, which may now hold only a subset
    of the run's checkpoints): require an exact match — the exact bucket for
    a ``group_tag`` request, else the primary tier — and never cross over to
    the secondary tier or a different bucket. A non-match returns ``None`` so
    the caller downloads the specific file it needs.

    Returns ``None`` when no candidate matches (caller decides whether to
    download or fall through to artifacts).
    """
    import os

    if prefer == "best" and group_tag:
        needle = f"best_{group_tag}_"
        for p in pth_files:
            if os.path.basename(p).startswith(needle):
                print(f"[checkpoint] Using best:{group_tag} checkpoint "
                      f"({source}): {p}")
                return p
        # Exact bucket not found.
        if strict:
            return None
        # Non-strict (full remote list): fall through to the generic tiers.

    first, second = (("best_", "latest")
                      if prefer == "best"
                      else ("latest", "best_"))
    for p in pth_files:
        name = os.path.basename(p)
        if name.startswith(first) or first in name:
            print(f"[checkpoint] Using {prefer} checkpoint ({source}): {p}")
            return p
    if strict:
        return None
    for p in pth_files:
        name = os.path.basename(p)
        if name.startswith(second) or second in name:
            print(f"[checkpoint] Using fallback checkpoint ({source}): {p}")
            return p
    return None


def make_log_dir(base: str, experiment_name: str):
    """Create a timestamped run directory. Returns (run_dir, nn_dir).

    Directory: ``base/experiment_name_YYYY-MM-DD_HH-MM-SS/nn/``.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(base, f"{experiment_name}_{timestamp}")
    nn_dir  = os.path.join(run_dir, "nn")
    os.makedirs(nn_dir, exist_ok=True)
    return run_dir, nn_dir




def validate_warm_start_components(components: Sequence[str]) -> tuple[str, ...]:
    """Validate the explicit, nonempty model-component selection."""
    if isinstance(components, str) or not isinstance(components, Sequence) or not components:
        raise ValueError("warm-start components must be a nonempty sequence")
    selected: set[str] = set()
    for component in components:
        if (
            not isinstance(component, str)
            or component not in {"policy", "critic", "value_normalizer"}
            or component in selected
        ):
            raise ValueError(f"Invalid or duplicate warm-start components: {components!r}")
        selected.add(component)
    return tuple(components)


def warm_start_from_checkpoint(
    algo: Algorithm,
    checkpoint: str,
    dist_ctx: DistributedContext,
    *,
    components: Sequence[str] = ("policy",),
    perturb: dict | None = None,
) -> None:
    """Initialize selected model components without restoring training state.

    Args:
        algo: Newly assembled algorithm to initialize.
        checkpoint: Local checkpoint path or W&B checkpoint URI.
        dist_ctx: Device and distributed download context.
        components: ``policy`` includes policy weights and observation statistics,
            but not value statistics. ``critic`` includes the whole state-value critic:
            its weights and its observation statistics. ``value_normalizer`` selects the
            policy's value statistics (the pooled value normalizer's keys, under the
            checkpoint's policy section, as ``Policy.value_statistics_keys`` names them);
            a run without a value normalizer refuses it.

    Raises:
        ValueError: If components are invalid, absent, or incompatible.
        RuntimeError: If policy keys or tensor shapes are incompatible.
    """
    from dex_rl.core.policy import VALUE_NORMALIZER_MODULE
    from dex_rl.utils.distributed import unwrap_ddp

    components = validate_warm_start_components(components)
    if perturb is not None:
        validate_policy_perturb(perturb)
        if "policy" not in components:
            raise ValueError("init_policy_perturb requires the policy component")
    init_path = resolve_checkpoint(checkpoint, dist_ctx=dist_ctx)
    state = torch.load(init_path, map_location=dist_ctx.device, weights_only=True)
    if not isinstance(state, Mapping):
        raise ValueError(f"Warm-start checkpoint {init_path!r} is not a state mapping")
    policy = unwrap_ddp(algo.policy)
    critic: Critic | None = algo.critic

    def critic_state() -> Mapping[str, Any]:
        if "priv_critic" not in state or not isinstance(state["priv_critic"], Mapping):
            raise ValueError(
                f"Warm-start critic checkpoint {init_path!r} has no 'priv_critic' state"
            )
        return state["priv_critic"]

    Scope = Callable[[Mapping[str, Any]], dict[str, torch.Tensor]]

    def statistics_of(owner: Policy) -> Scope:
        return lambda owner_state: {
            key: owner_state[key] for key in owner.value_statistics_keys(owner_state)}

    # (component, module, donor state, the component's scope: the keys it carries of a state dict)
    bindings: list[tuple[str, torch.nn.Module, Mapping[str, Any], Scope]] = []
    if "critic" in components:
        if critic is None:
            raise ValueError("Warm-start critic requires a configured state-value critic")
        bindings.append(("critic", critic.graph, critic_state(), dict))
    if "policy" in components or "value_normalizer" in components:
        policy_state = state["policy"] if "policy" in state else state
        if not isinstance(policy_state, Mapping):
            raise ValueError(f"Warm-start checkpoint {init_path!r} has no policy state")
        if "policy" in components:
            bindings.append(("policy", policy, policy_state,
                             lambda weights: policy_weight_scope(policy, weights)))
        if "value_normalizer" in components:
            if not policy.value_statistics_keys(policy.state_dict()):
                raise ValueError(
                    "Warm-start component 'value_normalizer': the policy has no value statistics "
                    f"(a pooled value normalizer, {VALUE_NORMALIZER_MODULE}), so there is nothing "
                    "to initialize"
                )
            bindings.append(("value_normalizer", policy, policy_state, statistics_of(policy)))
    selected: list[tuple[str, torch.nn.Module, dict[str, torch.Tensor]]] = []
    for component, module, donor, scope in bindings:
        weights = scope(donor)
        expected = scope(module.state_dict())
        for key in weights.keys() & expected.keys():
            value = weights[key]
            if not isinstance(value, torch.Tensor) or value.shape != expected[key].shape:
                message = f"Warm-start checkpoint {init_path!r} {component} size mismatch for {key}"
                if component == "policy":
                    raise RuntimeError(message)
                raise ValueError(message)
        missing, unexpected = _state_key_difference(expected, weights)
        if missing or unexpected:
            message = (
                f"Warm-start checkpoint {init_path!r} does not match the {component}: "
                f"missing {missing}, unexpected {unexpected}"
            )
            if component == "policy":
                raise RuntimeError(message)
            raise ValueError(message)
        selected.append((component, module, weights))
    for component, module, weights in selected:
        # The policy loads are partial (the weights without the value statistics, or the
        # statistics alone); the keys were compared against the scope above.
        module.load_state_dict(weights, strict=component == "critic")
    if perturb:
        perturb_policy(policy, perturb, verbose=dist_ctx.is_rank0)
    # Target-anchored surrogates deep-copied the target actor at
    # construction, before this load — hard-snap it so the surrogate anchors
    # to the warm-started policy, not the random init.
    if algo.target_policy is not None:
        if "policy" in components:
            algo.target_policy.load_state_dict(policy.state_dict())
        elif "value_normalizer" in components:
            policy_state = policy.state_dict()
            value_stats = {key: policy_state[key] for key in value_statistics_keys(policy, policy_state)}
            target_state = algo.target_policy.state_dict()
            if set(value_statistics_keys(algo.target_policy, target_state)) != set(value_stats):
                raise ValueError("Target policy has no matching value statistics")
            algo.target_policy.load_state_dict(value_stats, strict=False)
    if dist_ctx.is_rank0:
        print(
            f"[warm_start] Initialized {', '.join(components)} from {init_path}; training state left fresh"
        )


PERTURB_KEYS = frozenset({"shrink", "noise_std", "unpin_log_std", "seed", "modules"})
PERTURB_UNPIN_MARGIN = 0.05  # bounded log-sigma units inside the bound, so the (tanh or clamp) gradient returns


def validate_policy_perturb(spec: dict) -> None:
    """Validate a perturbation before constructing or modifying an algorithm."""
    if not isinstance(spec, dict):
        raise ValueError("init_policy_perturb must be a mapping")
    unknown = set(spec) - PERTURB_KEYS
    if unknown:
        raise ValueError(f"init_policy_perturb has unknown key(s) {sorted(unknown)}")
    if not 0.0 < float(spec.get("shrink", 1.0)) <= 1.0:
        raise ValueError("init_policy_perturb.shrink must be in (0, 1]")
    noise = float(spec.get("noise_std", 0.0))
    if not math.isfinite(noise) or noise < 0:
        raise ValueError("init_policy_perturb.noise_std must be finite and >= 0")
    if not isinstance(spec.get("unpin_log_std", False), bool):
        raise ValueError("init_policy_perturb.unpin_log_std must be a boolean")
    if not isinstance(spec.get("seed", 0), int):
        raise ValueError("init_policy_perturb.seed must be an integer")
    if float(spec.get("shrink", 1.0)) == 1.0 and noise == 0 and not spec.get("unpin_log_std", False):
        raise ValueError("init_policy_perturb must request a non-neutral operation")
    modules = spec.get("modules")
    if modules is not None and (not isinstance(modules, (list, tuple)) or not all(isinstance(m, str) for m in modules)):
        raise ValueError("init_policy_perturb.modules must be a list of name substrings")


def canonical_policy_perturb(spec: dict) -> dict:
    """The validated spec with defaults filled and ``modules`` sorted, so respellings compare equal."""
    validate_policy_perturb(spec)
    modules = spec.get("modules")
    return {"shrink": float(spec.get("shrink", 1.0)), "noise_std": float(spec.get("noise_std", 0.0)),
            "unpin_log_std": bool(spec.get("unpin_log_std", False)), "seed": int(spec.get("seed", 0)),
            "modules": None if modules is None else sorted(modules)}


def perturb_policy(policy: torch.nn.Module, spec: dict, *, verbose: bool = False) -> dict:
    """Shrink-and-perturb a warm-started policy in place (Ash & Adams 2020).

    ``theta <- shrink * theta + noise_std * eps`` for every parameter outside
    the obs/value normalizers and the free ``log_std`` vectors; ``eps`` comes
    from one ``torch.Generator`` seeded with ``spec["seed"]`` so every DDP rank
    applies the identical perturbation. ``unpin_log_std`` moves each free
    log-sigma entry that sits on or beyond its head's ``log_std_bounds`` to
    ``PERTURB_UNPIN_MARGIN`` inside the bound so a saturated entry regains
    a usable gradient. Returns counts for
    the log line and tests.
    """
    from dex_rl.core.policy import OBS_NORMALIZER_MODULE, VALUE_NORMALIZER_MODULE
    from dex_rl.nn.blocks.action_heads.gaussian import GaussianActionHeadBlock

    validate_policy_perturb(spec)
    for name, module in policy.named_modules():
        if isinstance(module, GaussianActionHeadBlock) and module.cfg.sigma_mode == "external_diagonal":
            raise ValueError(
                f"init_policy_perturb does not support external_diagonal sigma (head {name!r}); "
                "its upstream scale-producing parameters cannot be safely separated from the mean path"
            )
    shrink = float(spec.get("shrink", 1.0))
    noise_std = float(spec.get("noise_std", 0.0))
    unpin = spec.get("unpin_log_std", False)
    modules = spec.get("modules")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(spec.get("seed", 0)))
    skip = (f"{OBS_NORMALIZER_MODULE}.", f"{VALUE_NORMALIZER_MODULE}.")
    stats = {"perturbed": 0, "skipped": 0, "unpinned": 0}
    if unpin:
        from dex_rl.nn.blocks.action_heads.gaussian import GaussianActionHeadBlock

        eligible = [mod for mod in policy.modules()
                    if isinstance(mod, GaussianActionHeadBlock)
                    and mod.cfg.sigma_mode == "free"
                    and all(math.isfinite(x) for x in mod.cfg.log_std_bounds)]
        if not eligible:
            raise ValueError("unpin_log_std requires a free Gaussian head with finite bounds")
    if modules is not None and (shrink != 1.0 or noise_std > 0.0):
        if not any(any(m in name for m in modules)
                   and not any(tok in name for tok in skip)
                   and not name.endswith("log_std") and "sigma_layer." not in name
                   for name, _ in policy.named_parameters()):
            raise ValueError("init_policy_perturb.modules matches no perturbable parameters")
    with torch.no_grad():
        for name, param in policy.named_parameters():
            if any(tok in name for tok in skip) or name.endswith("log_std") or "sigma_layer." in name:
                stats["skipped"] += 1
                continue
            if modules is not None and not any(m in name for m in modules):
                stats["skipped"] += 1
                continue
            if shrink != 1.0 or noise_std > 0.0:
                eps = torch.randn(param.shape, generator=gen, dtype=torch.float32).to(param.device, param.dtype)
                param.mul_(shrink).add_(eps, alpha=noise_std)
                stats["perturbed"] += 1
        if unpin:
            from dex_rl.nn.blocks.action_heads.gaussian import GaussianActionHeadBlock

            for mod in policy.modules():
                if isinstance(mod, GaussianActionHeadBlock):
                    stats["unpinned"] += mod.unpin_log_std(PERTURB_UNPIN_MARGIN)
    if verbose:
        print(f"[init_policy_perturb] shrink {shrink} noise_std {noise_std} seed {spec.get('seed', 0)}: "
              f"{stats['perturbed']} parameter tensors perturbed, {stats['skipped']} skipped"
              + (f", {stats['unpinned']} log-sigma entries unpinned" if unpin else ""))
    return stats


def value_statistics_keys(policy: Policy, state: Mapping[str, Any]) -> list[str]:
    """The keys of ``state`` (``policy``'s own state dict or a checkpoint's) that hold value
    statistics, as the policy declares them (:meth:`Policy.value_statistics_keys`: the pooled
    value normalizer's keys). A policy warm start (:func:`policy_weight_scope`) leaves these
    fresh; the ``value_normalizer`` warm-start component is what carries them.
    """
    return policy.value_statistics_keys(state)


def policy_weight_scope(policy: Policy, state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Policy initialization carries the graph weights and observation statistics and excludes
    the value statistics (:func:`value_statistics_keys`). A value head's output rows load with
    the weights while the statistics they are read through start fresh, so the warm-started
    value function begins in its own run's unit space."""
    statistics = set(value_statistics_keys(policy, state))
    return {key: value for key, value in state.items() if key not in statistics}


def _state_key_difference(expected: dict, actual: dict) -> tuple[list[str], list[str]]:
    # Gaussian loaders supply these metadata fields for older checkpoints.
    missing = sorted(key for key in expected.keys() - actual.keys()
                     if not key.endswith(("._free_log_std_space", "._free_log_std_bounds")))
    return missing, sorted(actual.keys() - expected.keys())


def validate_policy_weights(policy: Policy, state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Select initialization state and reject missing or unexpected policy keys."""
    selected = policy_weight_scope(policy, state)
    current = policy_weight_scope(policy, policy.state_dict())
    # Gaussian heads add this marker when loading older plain-log-sigma checkpoints.
    missing, unexpected = _state_key_difference(current, selected)
    if missing or unexpected:
        raise ValueError(f"checkpoint policy weights or observation-normalizer statistics differ: "
                         f"missing {sorted(missing)}, unexpected {sorted(unexpected)}")
    return selected


def load_policy_weights(policy: Policy, state: Mapping[str, torch.Tensor]) -> None:
    """Use module loaders so normalizer merge baselines and checkpoint migrations run."""
    selected = validate_policy_weights(policy, state)
    policy.load_state_dict(selected, strict=False)


def snap_target_policy(algo: Algorithm) -> None:
    """Anchor the lagged actor to the initialized policy, including its module state."""
    from dex_rl.utils.distributed import unwrap_ddp

    if algo.target_policy is not None:
        algo.target_policy.load_state_dict(unwrap_ddp(algo.policy).state_dict())
