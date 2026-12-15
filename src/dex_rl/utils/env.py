"""Environment wrapper and Isaac Lab utilities.

``TrainingEnv`` normalizes obs to dict, optionally clips, filters to policy
keys, and exposes ``get_env_info()`` for dex_scale compatibility.

Standalone helpers (``detect_dims``, ``build_obs_keys_shapes``,
``load_obs_groups``) are used by both ``train.py`` and the
dex_scale rollout/learner agents — single source of truth.

:class:`EnvInfo` is the typed contract for env-derived data that
``TrainingRunConfig.resolve_env_info`` consumes.  Build it from a live
env via :meth:`EnvInfo.from_env`, or construct it directly when you
want to inject dims without a real env (tests, deserialized configs).
"""
import importlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

from dex_rl.utils.obs_config import flatten_role_obs, role_key_error
from dex_rl.core.vec_env import (
    CameraObservationCadence,
    PolicyObservationCadence,
    SelectiveObservationCadence,
)

try:
    import gymnasium
    from gymnasium import spaces as gym_spaces
except ImportError:
    gymnasium = None
    gym_spaces = None


# ---------------------------------------------------------------------------
# Space helpers
# ---------------------------------------------------------------------------

def _strip_batch_space(space):
    """Return a per-env space by stripping the leading batch dimension."""
    if gym_spaces is None:
        return space

    if isinstance(space, gym_spaces.Dict):
        stripped = {}
        for k, v in space.spaces.items():
            s = _strip_batch_space(v)
            if hasattr(s, 'shape') and s.shape is not None:
                stripped[k] = s
        return gym_spaces.Dict(stripped)

    if isinstance(space, gym_spaces.Box) and len(space.shape) > 1:
        per_env_shape = space.shape[1:]
        low = np.broadcast_to(space.low.flat[0], per_env_shape)
        high = np.broadcast_to(space.high.flat[0], per_env_shape)
        return gym_spaces.Box(low=low, high=high, dtype=space.dtype)

    if hasattr(space, 'shape') and space.shape is not None and len(space.shape) > 1:
        per_env_shape = space.shape[1:]
        return gym_spaces.Box(low=-np.inf, high=np.inf, shape=per_env_shape,
                              dtype=getattr(space, 'dtype', np.float32))

    return space


def _per_env_shape(space_shape):
    """Strip batch dim: ``(N, D)`` → ``(D,)``."""
    return space_shape[1:] if len(space_shape) > 1 else space_shape


# ---------------------------------------------------------------------------
# Role-keyed observation spaces
# ---------------------------------------------------------------------------

class ObsChannels(NamedTuple):
    """A role-keyed observation Dict flattened into one channel namespace.

    ``shapes`` maps every channel to the shape its leaf declares (callers strip the
    batch dim where their source is batched); ``roles`` maps every top-level role to
    its channel names, in declaration order.
    """

    shapes: dict[str, tuple[int, ...]]
    roles: dict[str, list[str]]


def flatten_role_space(space) -> ObsChannels:
    """Flatten a role-keyed observation Dict (any object with ``.spaces``) by the role rule.

    Every top-level entry is a role. A role that is itself a Dict contributes its
    children as channels; a leaf role contributes one channel named after itself, so
    a flat Dict is its own flattening. A leaf whose ``shape`` is ``None`` still names
    its channel in ``roles`` but declares no entry in ``shapes``: the groups and the
    by-name split see it, and sizing it raises (:func:`_sum_space_dims`).
    The runtime twin for a live obs dict is
    :func:`~dex_rl.utils.obs_config.flatten_role_obs`.

    Raises:
        ValueError: a role nests a mapping below its channels (dex-rl flattens exactly
            one level and never guesses a deeper tree), or one channel name is bound
            to two different shapes in two roles -- dex-rl addresses channels by bare
            name, so roles sharing a name must agree on it.
    """
    shapes: dict[str, tuple[int, ...]] = {}
    owner: dict[str, str] = {}
    roles: dict[str, list[str]] = {}
    for role, sub in space.spaces.items():
        leaves = sub.spaces.items() if hasattr(sub, "spaces") else [(role, sub)]
        channels: list[str] = []
        for name, leaf in leaves:
            if hasattr(leaf, "spaces"):
                raise ValueError(
                    f"observation role {role!r} nests a mapping at channel {name!r}; dex-rl "
                    "flattens exactly one level (role -> channel) and does not guess a "
                    "deeper tree")
            shape = getattr(leaf, "shape", None)
            if shape is not None:
                shape = tuple(shape)
                if name not in shapes:
                    shapes[name] = shape
                    owner[name] = role
                elif shapes[name] != shape:
                    raise ValueError(
                        f"observation channel {name!r} has shape {shapes[name]} in role "
                        f"{owner[name]!r} and shape {shape} in role {role!r}; roles sharing "
                        "a channel name must agree on it because dex-rl addresses channels "
                        "by bare name")
            channels.append(name)
        roles[role] = channels
    return ObsChannels(shapes, roles)


# ---------------------------------------------------------------------------
# Obs groups detection (from env structure or YAML fallback)
# ---------------------------------------------------------------------------

def _declared_role_space(env) -> Tuple[Optional[Any], bool]:
    """The Dict observation space an env declares and whether it is already per-env.

    The per-env ``single_observation_space`` when that is a Dict (Isaac Lab convention),
    else the batched ``observation_space`` (Gymnasium convention): a non-Dict single space
    (such as ``observation_space: int = 0``) yields to a batched role tree.
    ``(None, False)`` when neither is a Dict. The one source selection behind the shape
    probe (:meth:`EnvInfo._probe_space_channels`) and the passthrough declaration read
    (:func:`_declared_obs_channels`), so ``obs_space_shapes`` and the wrapper's decision
    describe the same declaration.
    """
    uw = getattr(env, "unwrapped", env)
    space = getattr(uw, "single_observation_space", None)
    if space is not None and hasattr(space, "spaces"):
        return space, True
    space = getattr(env, "observation_space", None)
    if space is None or not hasattr(space, "spaces"):
        return None, False
    return space, False


def _declared_obs_channels(env) -> set:
    """The channel names the env's declared observation space carries, every role
    flattened by the role rule (:func:`flatten_role_space`); empty without a Dict space.
    Reads the space the shape probe reads (:func:`_declared_role_space`), so a request the
    wrapper keeps names a channel ``EnvInfo.obs_space_shapes`` reports from the declaration
    (``detect_obs_groups`` keeps its narrower read: a non-Dict single space yields no groups
    there). Names only, from the per-role channel lists: a leaf that declares no shape still
    names its channel, and a batched space needs no stripping. The declaration is all the
    constructor reads -- a channel only ``reset()`` would reveal is not declared."""
    space, _ = _declared_role_space(env)
    if space is None:
        return set()
    return {name for channels in flatten_role_space(space).roles.values() for name in channels}


def detect_obs_groups(env) -> Optional[dict]:
    """Detect obs_groups from the environment's observation space.

    Reads the per-env ``single_observation_space`` (else the vectorized
    ``observation_space``) as a role-keyed Dict (:func:`flatten_role_space`) and maps
    the roles dex-rl has a group for: ``policy`` -> ``obs``, ``critic`` -> ``states``,
    ``teacher`` -> ``teacher``. A leaf role is its own one channel, so
    ``{"policy": Box(P), "critic": Box(C)}`` yields ``obs=["policy"]`` and
    ``states=["critic"]``: the top-level names themselves are the keys every layer
    (the buffer, env_info IPC, ``ObsConfig.extract``, the yaml-side obs keys) agrees
    on, with no runtime ``policy -> obs`` rename other layers cannot see. Any other
    role is not a group; its channels are still in the flat namespace. Returns
    ``None`` without a Dict space or a ``policy`` role (caller should use the YAML
    fallback).
    """
    uw = getattr(env, 'unwrapped', env)

    # Try single_observation_space first (per-env, no batch dim)
    obs_space = getattr(uw, 'single_observation_space', None)
    if obs_space is None:
        obs_space = env.observation_space

    if not hasattr(obs_space, 'spaces'):
        return None

    roles = flatten_role_space(obs_space).roles
    if "policy" not in roles:
        return None
    groups: dict = {"obs": roles["policy"]}
    for role, group in (("critic", "states"), ("teacher", "teacher")):
        if role in roles:
            groups[group] = roles[role]
    return groups


def load_obs_groups(task_id: str) -> Optional[dict]:
    """Load obs_groups from a task's dex-rl YAML (fallback path).

    Returns ``None`` if the task isn't migrated or its YAML doesn't
    carry an ``obs_groups`` block — caller falls back to env-space
    introspection.  The preferred path is for ``TrainingRunConfig``
    to already carry ``obs_groups`` (populated by ``from_dex_rl_cfg``
    from the same YAML); this helper is for code paths that don't
    have an ``exp`` object handy (e.g. ``create_isaac_env``).
    """
    try:
        import yaml
        spec = gymnasium.spec(task_id)
        kwargs = spec.kwargs or {}
        ep = kwargs.get("dex_rl_entry_point_cfg")
        if not ep:
            return None
        mod_name, fname = ep.rsplit(":", 1)
        mod = importlib.import_module(mod_name)
        cfg_path = os.path.join(os.path.dirname(mod.__file__), fname)
        if not os.path.isfile(cfg_path):
            return None
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f) or {}
        return cfg.get("obs_groups")
    except Exception as e:
        print(f"[load_obs_groups] WARN: failed to load obs_groups for "
              f"task '{task_id}': {e}.  Caller will fall back to env "
              f"introspection; if that also fails the policy will see "
              f"all obs keys, which is rarely correct.")
        return None


# ---------------------------------------------------------------------------
# Dimension detection
# ---------------------------------------------------------------------------

def _flat_size(shape) -> int:
    """Per-env element count of a declared (possibly batched) shape."""
    return int(np.prod(_per_env_shape(tuple(shape))))


def _space_dim(space, env=None, exclude_role=None):
    """Flat dimensionality of a space, stripping batch dim.

    A Dict space sums every channel of every role other than ``exclude_role``, once
    each (:func:`flatten_role_space`); a channel the excluded role also names stays,
    since the other role declares it as its own input.
    """
    if hasattr(space, "spaces"):
        channels = flatten_role_space(space)
        keys: list[str] = []
        for role, names in channels.roles.items():
            if role == exclude_role:
                continue
            keys.extend(k for k in names if k not in keys)
        return _sum_space_dims(channels, keys)
    if space is None or (hasattr(space, "shape") and space.shape is None):
        uw = getattr(env, "unwrapped", env)
        return int(getattr(uw, "num_observations", 0))
    return _flat_size(space.shape)


def _action_dim(env):
    """Per-env action size from ``action_space``; ``num_actions`` when the space has no shape."""
    sp = env.action_space
    if sp is None or (hasattr(sp, "shape") and sp.shape is None):
        return int(getattr(env, "unwrapped", env).num_actions)
    return int(np.prod(_per_env_shape(sp.shape)))


def _critic_obs_dim(env):
    """Per-env critic observation size when no ``obs_groups`` are given.

    Reads the ``critic`` role's channels, else ``num_states`` / ``num_privileged_obs`` /
    ``state_space`` on the unwrapped env, else 0 meaning no critic input.
    """
    obs_space = env.observation_space
    if hasattr(obs_space, "spaces"):
        channels = flatten_role_space(obs_space)
        if "critic" in channels.roles:
            return _sum_space_dims(channels, channels.roles["critic"])
    uw = getattr(env, "unwrapped", env)
    for attr in ("num_states", "num_privileged_obs"):
        v = getattr(uw, attr, None)
        if v is not None:
            return int(v)
    if hasattr(uw, "state_space") and uw.state_space is not None:
        return _flat_size(uw.state_space.shape)
    return 0


def _check_sizable(channels: ObsChannels, name: str) -> None:
    """Raise when ``name`` cannot be sized: a channel a role names whose leaf declares
    no shape, or a role named where a channel is expected.

    A name the space carries nowhere is not an error here: the readers below let it
    add 0, as they always have for a group key the space does not carry.
    """
    for role, names in channels.roles.items():
        if name in names:
            raise ValueError(
                f"observation channel {name!r} of role {role!r} declares no shape, so it "
                "cannot be sized; give its leaf a shape or leave it out of the role")
    if name in channels.roles:
        raise role_key_error(name, channels.roles[name])


def _sum_space_dims(channels: ObsChannels, keys) -> int:
    """Sum the per-env flat sizes of the channels ``keys`` names; a name the space
    carries nowhere adds 0, a named channel without a shape or a role's name raises."""
    total = 0
    for k in keys:
        if k in channels.shapes:
            total += _flat_size(channels.shapes[k])
        else:
            _check_sizable(channels, k)
    return total


def detect_dims(env, obs_groups=None) -> Tuple[int, int, int]:
    """Detect obs, action, and critic obs dimensions from an Isaac Lab env.

    Returns ``(obs_dim, action_dim, critic_obs_dim)``. ``obs_groups`` name channels of
    the flattened ``observation_space`` (:func:`flatten_role_space`).
    """
    obs_space = env.observation_space
    act = _action_dim(env)
    if obs_groups is not None and hasattr(obs_space, "spaces"):
        channels = flatten_role_space(obs_space)
        obs = _sum_space_dims(channels, obs_groups.get("obs", []))
        critic = _sum_space_dims(channels, obs_groups.get("states", []))
    else:
        obs = _space_dim(obs_space, env, exclude_role="critic")
        critic = _critic_obs_dim(env)
    return obs, act, critic


def build_obs_keys_shapes(env, obs_groups) -> Optional[Dict[str, tuple]]:
    """Return per-key obs shapes for dict obs, or None for flat obs."""
    if obs_groups is None or not hasattr(env.observation_space, "spaces"):
        return None
    channels = flatten_role_space(env.observation_space)
    key_shapes: Dict[str, tuple] = {}
    for k in obs_groups.get("obs", []):
        if k in channels.shapes:
            key_shapes[k] = tuple(_per_env_shape(channels.shapes[k]))
        else:
            _check_sizable(channels, k)
    return key_shapes


def setup_dict_obs(cfg: dict, env, obs_groups, ignore_keys=None):
    """Add per-key obs shapes to a PPO config dict."""
    shapes = build_obs_keys_shapes(env, obs_groups)
    if shapes:
        cfg["obs_keys_shapes"] = shapes
        if "normalization" not in cfg:
            cfg["normalization"] = {}
        if "obs" not in cfg["normalization"]:
            cfg["normalization"]["obs"] = {}
        cfg["normalization"]["obs"]["ignore_keys"] = ignore_keys or []


# ---------------------------------------------------------------------------
# EnvInfo — typed contract for env-derived metadata
# ---------------------------------------------------------------------------

# ``EnvInfo.extras`` key under which :meth:`EnvInfo.from_env` records an env's letterbox
# geometry: image key -> ``[start, stop]`` rows a letterboxed policy image's frame occupies
# on its black canvas (``env.image_letterbox_rows()``). The vision augmentation confines
# itself to those rows.
IMAGE_LETTERBOX_ROWS = "image_letterbox_rows"

# ``EnvInfo.extras`` key under which :meth:`EnvInfo.from_env` records the task slots the env's
# samples occupy (``env.task_slots()``), for hosts that read them from the env extras.
TASK_SLOTS = "task_slots"

# ``EnvInfo.extras`` key under which :meth:`EnvInfo.from_env` records, for a student whose
# teacher normalizes one packed input, each student obs channel's columns of that pack:
# channel -> ``[teacher role, start, stop]``, or ``None`` for a channel whose values the pack
# does not hold (``env.teacher_obs_slices()``). DAgger surgery copies those columns'
# normalizer statistics into the channel's own normalizer.
TEACHER_OBS_SLICES = "teacher_obs_slices"

# The ``EnvInfo.extras`` keys :func:`reconcile_extras` merges as the sorted union of the
# sources' lists; every other key, :data:`TEACHER_OBS_SLICES` included, merges by agreement.
# A caller checking a late source against already reconciled extras accepts a change only
# under these keys.
UNION_EXTRAS_KEYS: frozenset[str] = frozenset({TASK_SLOTS})

# The per-channel choices :func:`reconcile_extras` accepts for a ``teacher_obs_slices`` channel
# its sources disagree on: ``"teacher"`` seeds from the one span the sources that report a span
# agree on; ``"own"`` keeps the student channel's own statistics (recorded as ``None``).
TEACHER_OBS_STAT_CHOICES: tuple[str, ...] = ("teacher", "own")


def reconcile_extras(
    sources: Sequence[Tuple[str, Mapping[str, Any]]],
    teacher_obs_stats: Mapping[str, str],
) -> Dict[str, Any]:
    """The one ``EnvInfo.extras`` a learner trains from, merged from several envs' extras.

    ``sources`` pairs an opaque label (it only names the source in a refusal) with that
    source's extras; ``teacher_obs_stats`` declares, per student channel, ``"teacher"`` or
    ``"own"`` (:data:`TEACHER_OBS_STAT_CHOICES`) for a channel whose spans the sources may
    report differently; ``{}`` declares none. Values are compared as JSON, so a tuple and a
    list of the same items agree. The rules, by key:

    - :data:`UNION_EXTRAS_KEYS` (:data:`TASK_SLOTS`): the sorted union of every source's list.
    - :data:`TEACHER_OBS_SLICES`: every source names the same channels; per channel, ``None``
      when declared ``"own"``; the one span the sources that report a span agree on when
      declared ``"teacher"``; otherwise the value every source agrees on.
    - Any other key: the value every source agrees on.

    Every source must report the same keys, and a declaration needs a reported
    :data:`TEACHER_OBS_SLICES` naming each declared channel. Every refusal is a
    ``ValueError`` naming the key and the labels involved.
    """
    if not sources:
        raise ValueError("No extras to reconcile: no source given")
    labels = ", ".join(label for label, _ in sources)
    for channel, choice in teacher_obs_stats.items():
        if choice not in TEACHER_OBS_STAT_CHOICES:
            raise ValueError(
                f"teacher_obs_stats[{channel!r}] must be one of {TEACHER_OBS_STAT_CHOICES}, "
                f"got {choice!r} (sources {labels})"
            )
    plain = [(label, json.loads(json.dumps(dict(extras)))) for label, extras in sources]
    reconciled: Dict[str, Any] = {}
    for key in sorted({key for _, extras in plain for key in extras}):
        holders = [label for label, extras in plain if key in extras]
        if len(holders) != len(plain):
            missing = [label for label, extras in plain if key not in extras]
            raise ValueError(
                f"Sources disagree on whether they report {key!r}: "
                f"{', '.join(holders)} do, {', '.join(missing)} do not"
            )
        if key in UNION_EXTRAS_KEYS:
            reconciled[key] = sorted({item for _, extras in plain for item in extras[key]})
        elif key == TEACHER_OBS_SLICES:
            reconciled[key] = _reconcile_teacher_obs_slices(
                [(label, extras[key]) for label, extras in plain], teacher_obs_stats
            )
        else:
            reconciled[key] = _agreed(key, [(label, extras[key]) for label, extras in plain])
    if teacher_obs_stats and TEACHER_OBS_SLICES not in reconciled:
        raise ValueError(
            f"teacher_obs_stats declares {sorted(teacher_obs_stats)}, but no source "
            f"({labels}) reports {TEACHER_OBS_SLICES!r}"
        )
    return reconciled


def _reconcile_teacher_obs_slices(
    sources: List[Tuple[str, Dict[str, Any]]], teacher_obs_stats: Mapping[str, str]
) -> Dict[str, Any]:
    """:data:`TEACHER_OBS_SLICES` of every source (label, channel -> span), merged per channel."""
    _agreed(
        f"{TEACHER_OBS_SLICES} channels", [(label, sorted(slices)) for label, slices in sources]
    )
    channels = list(sources[0][1])
    unknown = sorted(set(teacher_obs_stats) - set(channels))
    if unknown:
        raise ValueError(
            f"teacher_obs_stats declares {unknown}, which no source's {TEACHER_OBS_SLICES} "
            f"names (sources {', '.join(label for label, _ in sources)}; channels {sorted(channels)})"
        )
    reconciled: Dict[str, Any] = {}
    for channel in channels:
        name = f"{TEACHER_OBS_SLICES}[{channel!r}]"
        spans = [(label, slices[channel]) for label, slices in sources]
        choice = teacher_obs_stats.get(channel)
        if choice == "own":
            reconciled[channel] = None
        elif choice == "teacher":
            spanning = [(label, span) for label, span in spans if span is not None]
            if not spanning:
                raise ValueError(
                    f"teacher_obs_stats declares {channel!r} 'teacher', but no source "
                    f"({', '.join(label for label, _ in spans)}) reports a teacher span for it"
                )
            reconciled[channel] = _agreed(name, spanning)
        else:
            reconciled[channel] = _agreed(
                name, spans, hint=f"; declare teacher_obs_stats[{channel!r}] as 'teacher' or 'own'"
            )
    return reconciled


def _agreed(name: str, values: List[Tuple[str, Any]], hint: str = "") -> Any:
    """The value every (label, value) pair holds, or a ``ValueError`` grouping the labels by value."""
    groups: Dict[str, List[str]] = {}
    for label, value in values:
        groups.setdefault(json.dumps(value, sort_keys=True), []).append(label)
    if len(groups) > 1:
        detail = "; ".join(f"{', '.join(labels)}: {encoded}" for encoded, labels in groups.items())
        raise ValueError(f"Sources disagree on {name}: {detail}{hint}")
    return values[0][1]


@dataclass
class EnvInfo:
    """Env-derived dims and structure consumed by config classes'
    ``resolve_env_info`` methods.

    Build from a live env via :meth:`from_env`, or construct directly
    when you want to inject dims without standing one up (tests,
    config-validation, resume-from-checkpoint paths, custom envs
    with a nested ``"policy"`` obs Dict).
    """

    # obs_dim defaults to 0 because some consumers key off
    # obs_space_shapes per-key instead of a flat dim.
    obs_dim: int = 0
    action_dim: int = 0
    critic_obs_dim: int = 0
    obs_groups: Optional[Dict[str, List[str]]] = None
    # Per-key shapes for the observation_space (excluding batch dim).
    # Used for the vision backbone's ``state_dim`` (sums shapes for
    # ``state_keys``), for ``setup_dict_obs`` (picks the policy obs
    # keys out of this map), and for per-key proprio/camera
    # probing.  ``None`` for flat obs envs.
    obs_space_shapes: Optional[Dict[str, Tuple[int, ...]]] = None
    # Episode timing used to resolve evaluation schedules. Optional because
    # inference-only and non-Isaac consumers do not require it.
    episode_length_steps: int | None = None
    # Overflow channel for algorithm-specific env metadata that
    # doesn't fit the typed fields above. Senders fill keys their
    # algorithm understands; consumers read what they need and ignore
    # the rest. JSON-serialisable values only — the dex_scale wire
    # round-trips this dict through :class:`EnvInfoSharing`.
    extras: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(
        cls,
        env: "gymnasium.Env",
        obs_groups: Optional[Dict[str, List[str]]] = None,
    ) -> "EnvInfo":
        """Build by inspecting a live env (gymnasium API).

        Reads the observation space as a role-keyed Dict (:func:`flatten_role_space`):
        a flat Dict of per-key Boxes is its own flattening, and a Dict of role Dicts
        (``{"policy": Dict, "critic": Dict, ...}``) contributes every role's channels
        to the one namespace. Falls back to a one-shot ``env.reset()`` for envs that
        don't expose structured spaces.
        """
        if obs_groups is None:
            obs_groups = detect_obs_groups(env)
        obs_dim, action_dim, critic_obs_dim = detect_dims(env, obs_groups)
        # action_dim may be 0 for envs whose action_space is an int rather
        # than a Box; fall back to env_cfg.action_dim.
        if action_dim == 0:
            uw_cfg = getattr(getattr(env, "unwrapped", env), "cfg", None)
            if uw_cfg is not None and hasattr(uw_cfg, "action_dim"):
                action_dim = int(uw_cfg.action_dim)

        obs_space_shapes = cls._probe_obs_space_shapes(env)
        unwrapped = getattr(env, "unwrapped", env)
        episode_length_steps = cls._optional_episode_length_steps(unwrapped)
        extras: dict[str, Any] = {}
        letterbox_rows = cls._optional_image_letterbox_rows(unwrapped)
        if letterbox_rows is not None:
            extras[IMAGE_LETTERBOX_ROWS] = letterbox_rows
        task_slots = cls._optional_task_slots(unwrapped)
        if task_slots is not None:
            extras[TASK_SLOTS] = task_slots
        teacher_obs_slices = cls._optional_teacher_obs_slices(unwrapped)
        if teacher_obs_slices is not None:
            extras[TEACHER_OBS_SLICES] = teacher_obs_slices

        return cls(
            obs_dim=obs_dim,
            action_dim=action_dim,
            critic_obs_dim=critic_obs_dim,
            obs_groups=obs_groups,
            obs_space_shapes=obs_space_shapes,
            episode_length_steps=episode_length_steps,
            extras=extras,
        )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EnvInfo":
        """Build from a serialized dict (e.g. cross-process IPC payload).

        Symmetric with :meth:`from_env`: callers without a live env (e.g.
        dex_scale's learner, which receives shapes over shared memory)
        construct :class:`EnvInfo` from a dict carrying the same fields.

        Derives the flat scalar dims when the caller didn't supply them:

        - ``obs_dim`` ← sum over ``obs_space_shapes[k]`` for k in
          ``obs_groups['obs']`` (same arithmetic as :func:`_sum_space_dims`
          on the live-env path, so both construction routes converge).
        - ``critic_obs_dim`` ← same, over ``obs_groups['states']``.
        - ``action_dim`` ← control width, the last axis of ``(A,)`` or ``(K, A)``.

        This keeps the wire format minimal — senders only need to ship
        ``obs_groups + obs_space_shapes + action_shape`` and the receiver
        recomputes the dims. ``obs_groups`` / ``obs_space_shapes`` may be
        absent for flat-obs envs; in that case ``obs_dim`` falls back to
        ``prod(obs_shape)`` if supplied. List shapes (JSON round-trip)
        are coerced back to tuples.
        """
        shapes = d.get("obs_space_shapes")
        if shapes is not None:
            shapes = {k: tuple(s) for k, s in shapes.items()}
        obs_groups = d.get("obs_groups")

        def _sum_for(group: str) -> int:
            """Flat per-env size of obs group ``group`` from ``shapes``; 0 without either."""
            if not (shapes and obs_groups):
                return 0
            keys = obs_groups.get(group, []) or []
            return sum(int(np.prod(shapes[k])) for k in keys if k in shapes)

        obs_dim = d.get("obs_dim")
        if obs_dim is None:
            if obs_groups and shapes:
                obs_dim = _sum_for("obs")
            else:
                obs_shape = d.get("obs_shape")
                obs_dim = int(np.prod(obs_shape)) if obs_shape else 0

        critic_obs_dim = d.get("critic_obs_dim")
        if critic_obs_dim is None:
            critic_obs_dim = _sum_for("states")

        action_dim = d.get("action_dim")
        if action_dim is None:
            action_shape = d.get("action_shape")
            action_dim = int(action_shape[-1]) if action_shape else 0

        return cls(
            obs_dim=int(obs_dim),
            action_dim=int(action_dim),
            critic_obs_dim=int(critic_obs_dim),
            obs_groups=obs_groups,
            obs_space_shapes=shapes,
            episode_length_steps=d.get("episode_length_steps"),
            extras=dict(d.get("extras") or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict suitable for IPC / JSON.

        Inverse of :meth:`from_dict`. Tuples in ``obs_space_shapes``
        are kept as-is; JSON encoders convert them to lists and
        :meth:`from_dict` accepts either.
        """
        return {
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "critic_obs_dim": self.critic_obs_dim,
            "obs_groups": self.obs_groups,
            "obs_space_shapes": self.obs_space_shapes,
            "episode_length_steps": self.episode_length_steps,
            "extras": dict(self.extras),
        }

    @staticmethod
    def _optional_episode_length_steps(env: Any) -> int | None:
        """``env.max_episode_length`` as a positive int; ``None`` when the env declares none.

        A declared value must be a non-bool integer > 0; anything else raises rather
        than silently disabling the episode-aligned evaluation schedule.
        """
        if not hasattr(env, "max_episode_length"):
            return None
        value = env.max_episode_length
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"env.max_episode_length must be an integer, got {value!r}")
        if value <= 0:
            raise ValueError(f"env.max_episode_length must be positive, got {value}")
        return value

    @staticmethod
    def _optional_image_letterbox_rows(env: Any) -> dict[str, list[int]] | None:
        """``env.image_letterbox_rows()`` as ``{key: [start, stop]}``, or ``None`` when undeclared.

        A letterboxed policy image is a shorter render centred on a taller black canvas; the
        env reports the rows the frame occupies so the vision augmentation can confine itself
        to them. The declared value is checked here, once, on the process that owns the env
        (a dex-scale rollout worker included): string keys mapping to ``(start, stop)`` int
        pairs with ``0 <= start < stop``. Anything else raises rather than silently
        augmenting the bands. Whether a span fits its image's canvas is checked where the
        augmentation is built (:func:`~dex_rl.utils.image_augmentation.frame_rows_from_letterbox`),
        which knows the student's vision keys and their observation shapes.
        """
        if not hasattr(env, "image_letterbox_rows"):
            return None
        declared = env.image_letterbox_rows()
        if not isinstance(declared, dict):
            raise TypeError(f"env.image_letterbox_rows() must return a dict, got {declared!r}")
        rows: dict[str, list[int]] = {}
        for key, span in declared.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"image_letterbox_rows keys must be image key strings, got {key!r}"
                )
            if not isinstance(span, (tuple, list)) or len(span) != 2:
                raise TypeError(
                    f"image_letterbox_rows[{key!r}] must be (start, stop), got {span!r}"
                )
            start, stop = span
            for bound in (start, stop):
                if isinstance(bound, bool) or not isinstance(bound, int):
                    raise TypeError(
                        f"image_letterbox_rows[{key!r}] must be two ints, got {span!r}"
                    )
            if not 0 <= start < stop:
                raise ValueError(
                    f"image_letterbox_rows[{key!r}] must satisfy 0 <= start < stop, got {span!r}"
                )
            rows[key] = [start, stop]
        return rows

    @staticmethod
    def _optional_task_slots(env: Any) -> list[int] | None:
        """``env.task_slots()`` as a list of slots, or ``None`` when undeclared or ``None``.

        The contract, checked here once on the process that owns the env: ``env.task_slots()``
        returns ``None`` or a non-empty tuple or list of non-negative ints
        (``tuple[int, ...] | list[int] | None``); the extras record it as a list.
        """
        if not hasattr(env, "task_slots"):
            return None
        declared = env.task_slots()
        if declared is None:
            return None
        if not isinstance(declared, (tuple, list)) or not declared:
            raise TypeError(f"env.task_slots() must return a non-empty tuple or list of ints, got {declared!r}")
        for slot in declared:
            if isinstance(slot, bool) or not isinstance(slot, int):
                raise TypeError(f"env.task_slots() entries must be ints, got {declared!r}")
            if slot < 0:
                raise ValueError(f"env.task_slots() entries must be non-negative, got {declared!r}")
        return list(declared)

    @staticmethod
    def _optional_teacher_obs_slices(env: Any) -> dict[str, list[str | int] | None] | None:
        """``env.teacher_obs_slices()`` as ``{channel: [role, start, stop] | None}``, or ``None``
        when undeclared or ``None``.

        Each student obs channel's columns of the teacher's packed input (the env role
        ``role``); ``None`` declares a channel whose values the pack does not hold. Checked
        here, once, on the process that owns the env: a non-empty dict of channel names to
        ``(role, start, stop)`` with ``0 <= start < stop``, or ``None``. Whether the spans
        fit the teacher's normalizer and the student's channels is checked by the surgery that
        reads them (:func:`~dex_rl.algos.dagger.surgery.perform_surgery`).
        """
        if not hasattr(env, "teacher_obs_slices"):
            return None
        declared = env.teacher_obs_slices()
        if declared is None:
            return None
        if not isinstance(declared, dict) or not declared:
            raise TypeError(f"env.teacher_obs_slices() must return a non-empty dict, got {declared!r}")
        slices: dict[str, list[str | int] | None] = {}
        for key, span in declared.items():
            if not isinstance(key, str):
                raise TypeError(f"teacher_obs_slices keys must be channel names, got {key!r}")
            if span is None:
                slices[key] = None
                continue
            if (not isinstance(span, (tuple, list)) or len(span) != 3 or not isinstance(span[0], str)
                    or any(isinstance(b, bool) or not isinstance(b, int) for b in span[1:])):
                raise TypeError(
                    f"teacher_obs_slices[{key!r}] must be (role, start, stop) with int bounds "
                    f"or None, got {span!r}")
            role, start, stop = span
            if not 0 <= start < stop:
                raise ValueError(
                    f"teacher_obs_slices[{key!r}] must satisfy 0 <= start < stop, got {span!r}")
            slices[key] = [role, start, stop]
        return slices

    @staticmethod
    def _probe_obs_space_shapes(
        env: "gymnasium.Env",
    ) -> Optional[Dict[str, Tuple[int, ...]]]:
        """Return per-key shapes from the env's observation space.

        Tries three sources in order:

        1. ``env.unwrapped.single_observation_space`` (per-env Dict —
           Isaac Lab convention).
        2. ``env.observation_space`` (Dict — Gymnasium convention).
        3. ``env.reset()`` runtime dict — fallback when (1)/(2) yield a
           degenerate shape (e.g. an env declares
           ``observation_space: int = 0``; Isaac Lab synthesizes
           ``Dict({"policy": Box((0,))})``, which structurally looks
           valid but carries no real obs metadata).

        Every source is flattened by the role rule (one level, every role;
        :func:`flatten_role_space`).  Returns ``None`` only if all three
        sources fail.

        Degeneracy is judged on the ``policy`` role's channels of the space
        the probe read (the whole namespace when that space has no ``policy``
        role): a zero-width channel another role declares says nothing about
        the policy declaration, and the runtime fallback is a real ``reset()``.
        """
        channels = EnvInfo._probe_space_channels(env)
        space_shapes = channels.shapes if channels is not None else None
        if channels is not None:
            if "policy" in channels.roles:
                judged = [k for k in channels.roles["policy"] if k in channels.shapes]
            else:
                judged = list(channels.shapes)
            if not EnvInfo._is_degenerate({k: channels.shapes[k] for k in judged}):
                return channels.shapes

        # Runtime probe — works around envs whose declared space lies
        # about what ``_get_observations`` actually returns.
        runtime_shapes = EnvInfo._probe_from_reset(env)
        return runtime_shapes if runtime_shapes else space_shapes

    @staticmethod
    def _probe_from_space(
        env: "gymnasium.Env",
    ) -> Optional[Dict[str, Tuple[int, ...]]]:
        """Per-key shapes from the declared observation space, or ``None`` without a Dict space
        (:meth:`_probe_space_channels` without the roles)."""
        channels = EnvInfo._probe_space_channels(env)
        return None if channels is None else channels.shapes

    @staticmethod
    def _probe_space_channels(env) -> Optional[ObsChannels]:
        """Per-env channel shapes and per-role channel lists from the declared observation
        space, or ``None`` without a Dict space.

        Prefers the per-env ``single_observation_space`` and strips the batch dim only
        from the batched ``observation_space`` fallback; every role of the Dict is
        flattened into the one namespace (:func:`flatten_role_space`), and the roles
        come from the same space as the shapes. Does not judge degeneracy — see
        :meth:`_is_degenerate`.
        """
        # ``single_observation_space`` (Isaac Lab convention) is already
        # per-env — shapes are reported without a batch dim. The fallback
        # ``observation_space`` is batched. ``_per_env_shape`` blindly
        # strips the first dim of multi-D shapes; applying it to an
        # already-per-env source corrupts image-like shapes (e.g.
        # ``Box((3, 120, 160))`` collapses to ``(120, 160)``, losing the
        # channel axis), which silently breaks downstream buffer sizing.
        space, per_env_already = _declared_role_space(env)
        if space is None:
            return None

        def _shape_of(shape: Tuple[int, ...]) -> Tuple[int, ...]:
            """Per-env shape of a channel; the batch dim is stripped unless the space is
            already per-env."""
            return shape if per_env_already else tuple(_per_env_shape(shape))

        channels = flatten_role_space(space)
        return ObsChannels({k: _shape_of(s) for k, s in channels.shapes.items()}, channels.roles)

    @staticmethod
    def _is_degenerate(shapes: Dict[str, Tuple[int, ...]]) -> bool:
        """A space probe is degenerate when any leaf has zero size or
        an empty shape — Isaac Lab synthesizes such shapes from
        ``observation_space: int = 0``, signalling that the env
        declares nothing useful and we should probe at runtime.
        """
        if not shapes:
            return True
        return any((not s) or (0 in s) for s in shapes.values())

    @staticmethod
    def _probe_from_reset(
        env: "gymnasium.Env",
    ) -> Optional[Dict[str, Tuple[int, ...]]]:
        """Per-key shapes observed from one ``env.reset()``, or ``None`` if that yields no dict.

        Runtime fallback for envs whose declared space is degenerate; the dict is
        flattened by the role rule like the space probe
        (:func:`~dex_rl.utils.obs_config.flatten_role_obs`) and batch dims are stripped.
        """
        try:
            obs, _ = env.reset()
        except Exception:
            return None
        if not isinstance(obs, dict):
            return None
        shapes: Dict[str, Tuple[int, ...]] = {}
        for k, v in flatten_role_obs(obs).items():
            shape = getattr(v, "shape", None)
            if shape is None:
                continue
            shapes[k] = tuple(_per_env_shape(tuple(shape)))
        return shapes or None


# ---------------------------------------------------------------------------
# Isaac Lab env creation (shared by train.py and dex_scale rollout)
# ---------------------------------------------------------------------------

def parse_isaac_env_cfg(task_id: str, device: str, num_envs: int, *,
                        task_overrides: Optional[Sequence[str]] = (),
                        use_fabric: bool | None = None) -> Any:
    """Load a task's env cfg from the gym registry through Isaac Lab's ``parse_env_cfg``.

    ``task_overrides`` are the task's own Hydra selectors, passed to Isaac Lab unchanged
    as ``overrides=``: Isaac Lab validates them and raises listing the task's presets on
    an unknown name. dex-rl records the tokens (``TrainingRunConfig.task_overrides``)
    and interprets none of them.

    Raises:
        RuntimeError: tokens were given but this Isaac Lab build's ``parse_env_cfg``
            takes no ``overrides`` parameter.
    """
    import inspect

    from isaaclab_tasks.utils import parse_env_cfg

    kwargs: Dict[str, Any] = {"device": device, "num_envs": num_envs}
    if use_fabric is not None:
        kwargs["use_fabric"] = use_fabric
    overrides = list(task_overrides or [])
    if overrides:
        if "overrides" not in inspect.signature(parse_env_cfg).parameters:
            raise RuntimeError(
                f"task overrides {overrides} (Isaac Lab preset selectors, or bare keys dex-rl "
                "does not spell -- a misspelled dex-rl key lands here too) need Isaac Lab's "
                "parse_env_cfg(overrides=); this Isaac Lab build has no such parameter.")
        print(f"[env] task overrides -> Isaac Lab: {overrides}")
        kwargs["overrides"] = overrides
    return parse_env_cfg(task_id, **kwargs)


def _print_engine(env: Any) -> None:
    """One log line naming the physics cfg the simulation resolved (the pin's default when
    nothing was selected); dex-rl records nothing derived from it."""
    print(f"[env] physics engine: {type(env.unwrapped.cfg.sim.physics).__name__}")


def apply_env_block(env_cfg: Any, block: Optional[Dict[str, Any]]) -> None:
    """Apply a YAML or recorded ``env:`` block to the env cfg, nested keys as dotted paths.

    See :func:`dex_rl.utils.dex_rl_cfg.flatten_env_block` for why a nested block must
    not be set wholesale.
    """
    from dex_rl.utils.dex_rl_cfg import _set_nested, flatten_env_block

    for key, val in flatten_env_block(block).items():
        _set_nested(env_cfg, key, val, f"env.{key}")


def make_isaac_env(
    exp,
    extra_args: Optional[list] = None,
    *,
    on_env_cfg_finalized: Optional[Callable[[Any], None]] = None,
    render_mode: str | None = None,
):
    """Create an Isaac Lab env for the training-script flow.

    Returns ``(raw_env, obs_groups)`` — caller wraps in :class:`TrainingEnv`
    after :meth:`TrainingRunConfig.resolve_env_info` runs (resolve needs
    the raw env's ``observation_space``).  ``on_env_cfg_finalized``, when
    provided, runs after all overrides/finalization and immediately before
    ``gym.make``; this is the stable point for capturing the declarative env
    config before Isaac Lab replaces config fields with runtime Gym spaces. An env
    config exposing ``finalize()`` is finalized with the run's ``obs_groups`` first
    and raises when none are known, so the callback never captures a partially
    initialized config. ``render_mode`` is forwarded to ``gym.make`` when a host integration needs
    the simulator viewport as an RGB array.
    This is distinct from :func:`create_isaac_env`, which is the runtime/eval
    flow used by dex-scale (returns a fully-wrapped ``TrainingEnv``).

    Pipeline:
    1. :func:`parse_isaac_env_cfg` from the gym registry, with the run's recorded
       ``task_overrides`` (Isaac Lab's own ``physics=`` / ``renderer=`` selectors).
    2. Forward agent-config keys onto ``env_cfg`` attributes (e.g.
       ``start_at_max_adr``, ``distillation``) — dextrah envs read these
       from the agent YAML.
    3. Apply ``env.*=value`` CLI overrides.
    4. Finalize graph-based envs with ``obs_groups``.
    5. ``gym.make(task_id, cfg=env_cfg)``.
    """
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401 — registers tasks

    from dex_rl.utils.dex_rl_cfg import apply_overrides

    env_cfg = parse_isaac_env_cfg(exp.task, exp.device, exp.num_envs,
                                  task_overrides=exp.task_overrides)
    env_cfg.seed = exp.seed

    # YAML ``env:`` block first (per-task defaults), then CLI ``env.*=`` overrides
    # last so command-line wins.  Both write through to env_cfg attributes
    # under the same ``env.*`` namespace.
    apply_env_block(env_cfg, exp.env)
    if extra_args:
        apply_overrides(env_cfg, extra_args, "env")

    obs_groups = exp.obs_groups or load_obs_groups(exp.task)
    if hasattr(env_cfg, "finalize"):
        if not obs_groups:
            raise RuntimeError(
                "env_cfg.finalize() requires non-empty obs_groups: neither the run "
                "config nor the task YAML names any (the env would build with no "
                "observation groups)"
            )
        print(f"[env] Finalizing with obs_groups: {list(obs_groups.keys())} "
              f"obs={obs_groups.get('obs', [])[:3]}...")
        env_cfg.finalize(obs_groups)

    if on_env_cfg_finalized is not None:
        on_env_cfg_finalized(env_cfg)

    if render_mode is None:
        env = gym.make(exp.task, cfg=env_cfg)
    else:
        env = gym.make(exp.task, cfg=env_cfg, render_mode=render_mode)
    _print_engine(env)
    # Post-finalize, the env owns obs_groups — read from there so any
    # modifications finalize() made are reflected.
    obs_groups = getattr(getattr(env, "unwrapped", env).cfg, "obs_groups",
                         None) or obs_groups
    return env, obs_groups


def create_isaac_env(
    task_id: str,
    device: str,
    num_envs: int,
    seed: int = 42,
    env_overrides: Optional[list] = None,
    env_yaml_block: Optional[dict] = None,
    obs_groups: Optional[dict] = None,
    clip_obs: Optional[float] = None,
    clip_actions: Optional[float] = None,
    task_overrides: Optional[list] = None,
    pack_policy_obs: bool = False,
    passthrough_keys: Optional[list] = None,
    on_env_cfg_finalized: Optional[Callable[[Any], None]] = None,
) -> "TrainingEnv":
    """Create an Isaac Lab env with graph finalization and TrainingEnv.

    Handles the full creation pipeline:
    1. Parse env config from task registry, forwarding the task's own
       ``key=value`` selectors (``physics=``, ``renderer=``) to Isaac Lab.
    2. Apply YAML ``env:`` block, then CLI ``env.*=value`` overrides.
    3. Finalize graph-based envs with obs_groups (if applicable).
    4. Notify ``on_env_cfg_finalized``, then ``gym.make`` the environment.
    5. Wrap in ``TrainingEnv`` (obs filtering, clipping, ``get_env_info``).

    Args:
        task_id:        Gymnasium task ID (e.g. ``"Isaac-Ant-Direct"``).
        device:         Torch device string (e.g. ``"cuda:0"``).
        num_envs:       Number of parallel environments.
        seed:           Random seed for the environment.
        env_overrides:  CLI ``"env.key=value"`` tokens (applied last); other
                        tokens in the list are ignored here.
        env_yaml_block: Dex-rl YAML ``env:`` block (applied first).
        task_overrides: The task parser's own ``key=value`` selectors, e.g.
                        ``["physics=newton_mjwarp", "renderer=isaacsim_rtx"]``,
                        forwarded to Isaac Lab unchanged. A host takes them from the
                        YAML dict it loaded through ``load_dex_rl_cfg(extra_args=)``
                        (``cfg["task_overrides"]``), where the routing happened.
        obs_groups:     Optional ``{"obs": [...], "states": [...]}``.
                        Falls back to :func:`load_obs_groups` if None.
        clip_obs:       Raw observation clip used by :class:`TrainingEnv`. Pass
                        ``algo.obs_clip`` for collection or
                        ``PolicyRuntime.clip_observations`` for playback;
                        this is separate from normalized-observation clipping.
        clip_actions:   Action-clip used by :class:`TrainingEnv`.
                        Typically ``TrainingRunConfig.clip_actions``.
        pack_policy_obs: Concatenate ordered actor observations into the obs input. This factory has no policy/run config and
                        does not infer these keys from ``env_yaml_block``.
        passthrough_keys: Non-policy env obs keys forwarded per-key by the
                        wrapper (exploration curiosity roles). Derived from
                        ``exploration.obs_specs`` by
                        :func:`dex_rl.algos.exploration.exploration_passthrough_keys`
                        (``Algorithm.collection_passthrough_keys`` on the learner);
                        train scripts and hosts hand the list to :class:`TrainingEnv`,
                        which decides against its resolved obs config which keys
                        need forwarding. A key the module reads but nobody forwards
                        leaves RND scoring constant rows.
        on_env_cfg_finalized: Called with the final environment config after
                        overrides and, when obs groups resolve, finalization,
                        immediately before ``gym.make``. Hosts can capture the
                        config or prepare construction from its resolved values;
                        callback errors propagate.

    Returns:
        ``TrainingEnv``-wrapped gymnasium environment.
    """
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401 — registers tasks

    from dex_rl.utils.dex_rl_cfg import apply_overrides

    env_cfg = parse_isaac_env_cfg(task_id, device, num_envs, use_fabric=True,
                                  task_overrides=task_overrides)
    env_cfg.seed = seed

    # YAML ``env:`` block first; CLI ``env.*=`` overrides last so CLI wins. Bare tokens
    # in ``env_overrides`` are not judged here: the host routes them through
    # ``apply_dex_rl_overrides`` and passes the task's share as ``task_overrides``.
    apply_env_block(env_cfg, env_yaml_block)
    if env_overrides:
        apply_overrides(env_cfg, env_overrides, "env")

    # Finalize graph-based envs
    if hasattr(env_cfg, "finalize"):
        obs_groups = obs_groups or load_obs_groups(task_id)
        if obs_groups is not None:
            env_cfg.finalize(obs_groups)

    if on_env_cfg_finalized is not None:
        on_env_cfg_finalized(env_cfg)

    env = gym.make(task_id, cfg=env_cfg)
    _print_engine(env)
    return TrainingEnv(env, obs_groups=obs_groups, task_id=task_id,
                      clip_obs=clip_obs, clip_actions=clip_actions,
                      pack_policy_obs=pack_policy_obs,
                      passthrough_keys=passthrough_keys)


class TrainingEnv:
    """Wraps an env to normalize obs to a dict and optionally clip.

    Uses :class:`ObsConfig` (from ``obs_config.py``) as the single source
    of truth for how raw env observations map to policy and critic tensors.

    The wrapper's ``reset()`` and ``step()`` return a tuple
    ``(obs_dict, critic_obs | None, ...)`` where ``obs_dict`` contains
    only policy-relevant keys and ``critic_obs`` is a flat concatenated
    tensor (or None if no critic).

    Args:
        env:          Vectorized environment.
        obs_config:   ObsConfig instance (preferred).
        obs_groups:   Legacy: explicit obs_groups dict (creates ObsConfig internally).
        task_id:      Optional task ID for YAML fallback when obs_groups is None.
        clip_obs:     Symmetric observation clipping value.
        clip_actions: Symmetric action clipping value.
        passthrough_keys: Non-policy env keys a learner-side consumer reads (see below).
        pack_policy_obs: Concatenate ordered actor observations into the obs input.
        final_keys:   Policy obs keys whose ``final_<key>`` the algorithm declared
                      (``truncation_bootstrap: terminal_obs``): ``step()`` emits
                      ``info["fields"]["final_<key>"]``, the observation each transition led
                      to -- the env's ``info["final_obs"]`` report on every finished env's
                      row, the step's own successor elsewhere. Empty ⇒ no work at all.
                      Derive it from the declarations with
                      :func:`final_keys_from_declarations`; a host that learns the
                      declarations only after building the wrapper hands them over once
                      with :meth:`set_final_keys` before the first step.
    """

    def __init__(self, env, obs_config=None, obs_groups=None, task_id: str = None,
                 clip_obs: float | None = None, clip_actions: float | None = None,
                 passthrough_keys=None, final_keys=None, pack_policy_obs: bool = False):
        """Bind the env, clipping bounds, the resolved :class:`ObsConfig` and the declared
        ``final_keys``.

        ``obs_config`` wins over ``obs_groups`` over auto-detection by ``task_id``.
        ``passthrough_keys`` are forwarded unless they are policy keys (forwarded too under
        ``pack_policy_obs``, which packs the policy keys away under ``obs``); a requested
        ``obs`` names the env's declared channel of that name when there is one and is
        otherwise the flat-obs alias (``ObsConfig.emits_obs_alias``), decided here from the
        declared channels; ``obs_groups`` is re-derived from the resolved config
        (``obs``, ``states`` and ``teacher``) for legacy readers.
        ``final_keys`` may instead arrive through :meth:`set_final_keys` before the first
        step.
        """
        from dex_rl.utils.obs_config import resolve_obs_config

        self.env = env
        self._clip_obs = clip_obs
        self._clip_actions = clip_actions
        # ``truncation_bootstrap: terminal_obs``: the keys whose ``final_<key>`` this wrapper
        # emits, whether the env has ever reported ``final_obs`` (words the failure), and
        # whether a truncation happened on a step whose info lacked it -- a device flag, read
        # once per rollout by ``check_final_obs_reported`` (any True is a row the ring holds
        # post-reset, i.e. a target that would bootstrap into the next episode).
        self._final_keys: list = []
        self._final_obs_seen = False
        self._trunc_without_final: Optional[torch.Tensor] = None
        self._stepped = False
        if final_keys:
            self.set_final_keys(final_keys)
        # Latest split critic obs (None until the first reset/step, or when
        # there is no critic). Exposed via the ``critic_obs`` property.
        self._critic_obs = None

        # Resolve the optional capability on the raw env; keep stepping wrappers.
        raw_env = getattr(env, "unwrapped", env)
        self._request_policy_observation = (
            raw_env.request_policy_observation
            if isinstance(raw_env, PolicyObservationCadence)
            else None
        )
        self._request_camera_observation = (
            raw_env.request_camera_observation
            if isinstance(raw_env, CameraObservationCadence)
            else None
        )
        self._request_observation_keys = (
            raw_env.request_observation_keys
            if isinstance(raw_env, SelectiveObservationCadence)
            else None
        )

        # Resolve ObsConfig: explicit → from obs_groups → auto-detect
        if obs_config is not None:
            self.obs_config = obs_config
        else:
            self.obs_config = resolve_obs_config(env, obs_groups=obs_groups,
                                                  task_id=task_id)
        # Non-policy env keys a learner-side consumer reads (exploration
        # curiosity keys). The forwarding decision uses the RESOLVED config:
        # the caller's obs_groups may be None while resolve_obs_config
        # auto-detects groups and filters anyway. Keys the policy already
        # reads are dropped, except under ``pack_policy_obs``, whose packed
        # "obs" no longer carries them by name. A requested "obs" is judged
        # against what the env DECLARES: a channel of that name in any role of the declared space
        # (a critic channel, a leaf beside the policy role, a role no group
        # names), or a critic / teacher key naming it, keeps the request --
        # ``extract`` forwards that channel and the legacy alias yields to
        # it, and a declared channel missing at runtime raises there like any
        # passthrough key. Where nothing declares one and the config emits
        # the alias (``ObsConfig.emits_obs_alias``: policy_keys == ["policy"]
        # and no teacher key named "obs") the alias is the "obs" asked for and
        # the request is dropped: the env never emits it per-key, so forwarding
        # would raise. Deciding this from the config's key lists alone once
        # handed an exploration block the policy tensor in place of the critic
        # channel it named, silently where the widths agreed. With no policy
        # keys the request is copied as given: a flat dict carries every leaf
        # anyway, and a role-keyed one keeps the other roles' channels out of
        # the policy observation unless they are asked for by name here.
        if passthrough_keys:
            policy_keys = self.obs_config.policy_keys or []
            kept = [k for k in passthrough_keys if pack_policy_obs or k not in policy_keys]
            if "obs" in kept and self.obs_config.emits_obs_alias:
                declared = _declared_obs_channels(env)
                declared.update(self.obs_config.critic_keys or ())
                declared.update(self.obs_config.teacher_keys or ())
                if "obs" not in declared:
                    kept.remove("obs")
            self.obs_config.passthrough_keys = kept

        # Packing writes the policy observation under "obs"; a kept "obs" request asks for an
        # env channel of that name, and forwarding it there would replace the policy's input.
        if pack_policy_obs and "obs" in (self.obs_config.passthrough_keys or ()):
            raise ValueError(
                "pack_policy_obs writes the packed policy observation under 'obs', and "
                "passthrough key 'obs' asks for an env channel of that name: one name cannot "
                "carry both. A consumer of the packed input needs no passthrough key; a "
                "consumer of an env channel named 'obs' needs that channel renamed")
        self.obs_config.pack_policy_obs = pack_policy_obs

        # Expose obs_groups for backward compatibility (used by detect_dims, etc.).
        # Re-derived, they carry every group the resolved config holds -- obs, states
        # and teacher -- so the wrapper reports the groups the raw probe reports and a
        # host that hands ``wrapper.obs_groups`` to ``EnvInfo.from_env`` sees the same
        # teacher channels ``detect_obs_groups(env)`` does.
        if obs_groups is not None:
            self.obs_groups = obs_groups
        elif self.obs_config.policy_keys:
            self.obs_groups = {"obs": self.obs_config.policy_keys}
            for group, keys in (
                ("states", self.obs_config.critic_keys),
                ("teacher", self.obs_config.teacher_keys),
            ):
                if keys:
                    self.obs_groups[group] = keys
        else:
            self.obs_groups = None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self):
        """Reset and return ``(obs, info)``; the critic split lands on :attr:`critic_obs`."""
        raw_obs, info = self.env.reset()
        obs = self._extract(raw_obs)
        return obs, info

    def set_final_keys(self, final_keys) -> None:
        """Hand over the declared ``final_<key>`` keys once, before the first step -- for a
        host that builds the wrapper before it attaches to storage and learns the declared
        field names from it (dex-scale), so the list is derived from the declarations rather
        than re-derived from the algorithm config. A second, different list or a call after
        the first step is refused: the emitted fields are part of what the ring was declared
        with, not something to change mid-run."""
        keys = list(final_keys)
        if self._stepped:
            raise RuntimeError(
                f"TrainingEnv.set_final_keys({keys}) after the first step; the declared "
                f"final_<key> fields must be known before any transition is written.")
        if self._final_keys and keys != self._final_keys:
            raise ValueError(
                f"TrainingEnv.set_final_keys({keys}) would change the list already set "
                f"({self._final_keys}); the declaration is fixed for the run.")
        self._final_keys = keys

    def request_policy_observation(self, required: bool) -> None:
        """Request fresh observations on the next control step, if supported.

        A full reset must override a false request: evaluation discards its
        cached chunk and immediately infers from the reset observations.
        Rewards, privileged state and auxiliary targets must remain live.
        """
        if self._request_policy_observation is not None:
            self._request_policy_observation(required)

    def request_camera_observation(self, required: bool) -> None:
        """Request camera capture for the next step without refreshing policy features."""
        if self._request_camera_observation is None:
            raise ValueError("Environment does not support camera-only observation requests.")
        self._request_camera_observation(required)

    def request_observation_keys(self, keys: tuple[str, ...], *, camera: bool) -> None:
        """Request fresh teacher inputs while student packing remains deferred.

        Environments without selective access refresh the full observation;
        ordinary environments that always compute observations need no hook.
        """
        if self._request_observation_keys is not None:
            self._request_observation_keys(keys, camera=camera)
        elif keys and self._request_policy_observation is not None:
            self._request_policy_observation(True)

    def step(self, actions):
        """Step the env and return ``(obs, reward, terminated, truncated, info)``.

        Actions are clamped when ``clip_actions`` is set; ``obs`` is the split, clipped
        policy dict and the critic split lands on :attr:`critic_obs`. A reported
        ``info["final_obs"]`` takes the same split and clip, and with ``final_keys`` set
        the declared ``info["fields"]["final_<key>"]`` are emitted.
        """
        self._stepped = True
        if self._clip_actions is not None:
            actions = actions.clamp(-self._clip_actions, self._clip_actions)
        raw_obs, reward, terminated, truncated, info = self.env.step(actions)
        obs = self._extract(raw_obs)
        if isinstance(info, dict) and "final_obs" in info:
            # An auto-resetting env reports the observation a finished episode ended
            # on in its raw layout. The replay ring stores it next to ``obs``
            # (``truncation_bootstrap: terminal_obs``), so it takes the same split and
            # clip as every stored observation — policy keys, float, ±clip_obs — here,
            # where that contract lives, rather than in each consumer.
            info = {**info, "final_obs": self._extract_final_obs(info["final_obs"])}
        if self._final_keys:
            info = self._emit_final_fields(obs, terminated, truncated, info)
        return obs, reward, terminated, truncated, info

    def _emit_final_fields(self, obs, terminated, truncated, info):
        """``info["fields"]["final_<key>"]`` for every key in ``final_keys``: the observation
        the transition led to. ``info["fields"]`` is the namespace for declared per-step fields
        an env emits (mirroring ``info["aux_info"]`` for ``aux_<k>``), so a collector forwards
        by declared name from it alone and a stray top-level info tensor named like a ring
        column (``obs``, ``reward``) can never reach the ring. Isaac Lab 3 (and dex on it) report ``final_obs`` only
        under ``cfg.compute_final_obs=True``, compute it on steps where some env finished and
        never clear ``extras`` -- so the key is absent until the first reset, then present and
        stale between resets. Absent: no env has finished yet and the successor is the step's
        own observation; a truncation on such a step is recorded on the device for
        ``check_final_obs_reported`` (no ``.any()`` sync here). Present: the report replaces
        the successor on every finished env's row (the env defines ``final_obs`` for
        ``terminated | truncated``, so the field has one meaning; a stale value is harmless
        because only finished rows take it). The report has been through
        ``_extract_final_obs``, so it is keyed like ``obs`` and in the same range."""
        info = dict(info) if isinstance(info, dict) else {}
        fields = dict(info.get("fields") or {})
        info["fields"] = fields
        ended = (truncated if terminated is None else terminated | truncated).to(torch.bool)
        report = info.get("final_obs")
        missing = [k for k in self._final_keys if k not in obs]
        if missing:
            raise KeyError(
                f"TrainingEnv: final_keys names {missing} but the policy observation has keys "
                f"{sorted(obs)}; final_<key> exists only for policy obs keys.")
        if report is None:
            any_truncated = truncated.to(torch.bool).any()
            self._trunc_without_final = (any_truncated if self._trunc_without_final is None
                                         else self._trunc_without_final | any_truncated)
            for k in self._final_keys:
                fields[f"final_{k}"] = obs[k]
            return info
        self._final_obs_seen = True
        for k in self._final_keys:
            v = obs[k]
            if k not in report:
                raise KeyError(
                    f"TrainingEnv: the step info carries final_obs but no final_obs['{k}']; "
                    f"the env must report the observation a finished episode ended on under "
                    f"the policy's own keys ({sorted(obs)}).")
            f = report[k].to(device=v.device, dtype=v.dtype)
            # ``.to()`` says nothing about shape, and ``where`` would broadcast a report that
            # lost its env dim into every finished row; at one env the unbatched form is
            # that case's one valid twin.
            if f.shape != v.shape and not (v.shape[0] == 1 and f.shape == v.shape[1:]):
                raise ValueError(
                    f"TrainingEnv: info['final_obs']['{k}'] has shape {tuple(f.shape)} but the "
                    f"observation has {tuple(v.shape)} -- one terminal observation per env is "
                    f"required; a mis-batched one would be broadcast into every finished row.")
            mask = ended.reshape(-1, *([1] * (v.dim() - 1)))
            fields[f"final_{k}"] = torch.where(mask, f.reshape(v.shape), v)
        return info

    def check_final_obs_reported(self) -> None:
        """Once per rollout (the collector calls it at the rollout's end): a truncation
        recorded on a step whose info lacked ``final_obs`` means that row was stored with the
        post-reset observation and its target would bootstrap into the next episode --
        whether the env never reports the key (an Isaac Lab 3 task without
        ``cfg.compute_final_obs=True``) or reports it on termination steps only. One host read
        per rollout instead of a ``truncated.any()`` sync per step; no-op without
        ``final_keys``."""
        if not self._final_keys or self._trunc_without_final is None:
            return
        if bool(self._trunc_without_final):
            how = ("a truncated step's info lacked final_obs" if self._final_obs_seen
                   else "the env's step info never carried final_obs")
            raise RuntimeError(
                f"TrainingEnv: final_keys={self._final_keys} (truncation_bootstrap: terminal_obs) "
                f"and episodes were truncated, but {how}. The env must report the observation a "
                f"finished episode ended on in info['final_obs'] on every step where an episode "
                f"ended -- an Isaac Lab 3 task needs cfg.compute_final_obs=True (default False; "
                f"neither dextrah nor dex-scale sets it); otherwise use truncation_bootstrap: "
                f"pre_timeout.")

    @property
    def critic_obs(self):
        """Flat critic obs from the latest reset/step split (None if no
        critic). The public env-wrapper protocol accessor —
        collectors / rollout workers read this to reuse the split the wrapper
        already computed instead of re-concatenating or reaching into a
        private attribute."""
        return self._critic_obs

    def _extract(self, raw_obs) -> Dict[str, torch.Tensor]:
        """Extract policy obs (+ teacher keys for BC), store critic obs."""
        # ``extract`` reads the roles (with no policy keys resolved it forwards
        # the policy role's channels alone); the teacher lookup reads the
        # flattened channels, because a teacher channel lives outside that role.
        policy_obs, self._critic_obs = self.obs_config.extract(raw_obs)
        # Include teacher keys for BC (they're from the env's channels,
        # not in the filtered policy obs). A teacher key named "obs" finds
        # the name free: ``extract`` withholds the legacy alias for it
        # (``ObsConfig.emits_obs_alias``), so the teacher channel, never the
        # policy tensor, lands under it.
        if self.obs_config.teacher_keys and isinstance(raw_obs, dict):
            channels = self.obs_config.flatten(raw_obs)
            for k in self.obs_config.teacher_keys:
                if k in channels and k not in policy_obs:
                    policy_obs[k] = channels[k].float()
        return self._clip(policy_obs)

    def _extract_final_obs(self, raw_final) -> Dict[str, torch.Tensor]:
        """``info["final_obs"]`` through the same policy split and clip as ``_extract``,
        without touching the cached critic split: the terminal observation has no critic
        counterpart on the ring, and ``critic_obs`` must keep describing the step's
        observation. The report may carry the policy channels alone, so its critic keys
        are not judged (:meth:`ObsConfig.extract_policy`)."""
        return self._clip(self.obs_config.extract_policy(raw_final))

    def get_env_info(self):
        """Return env metadata with batch dimensions stripped.

        When ``obs_groups`` is set, only policy-relevant keys are
        included in the observation metadata.
        """
        obs_dim, act_dim, crit_dim = detect_dims(self.env, self.obs_groups)
        obs_keys_shapes = build_obs_keys_shapes(self.env, self.obs_groups)

        if obs_keys_shapes:
            largest_key = max(obs_keys_shapes, key=lambda k: int(np.prod(obs_keys_shapes[k])))
            obs_shape = obs_keys_shapes[largest_key]
            obs_shape_metadata = {
                'is_dict': True,
                'keys': {k: {'shape': v, 'dtype': 'float32'} for k, v in obs_keys_shapes.items()},
                'first_key': largest_key,
            }
        else:
            obs_shape = (obs_dim,)
            obs_shape_metadata = {'is_dict': False}

        action_shape = (act_dim,)
        state_shape = (crit_dim,) if crit_dim > 0 else None

        uw = getattr(self.env, 'unwrapped', self.env)
        if hasattr(uw, 'single_observation_space'):
            raw_obs_space = uw.single_observation_space
        else:
            raw_obs_space = _strip_batch_space(self.env.observation_space)
        if hasattr(uw, 'single_action_space'):
            raw_act_space = uw.single_action_space
        else:
            raw_act_space = _strip_batch_space(self.env.action_space)

        return {
            'observation_space': raw_obs_space,
            'action_space': raw_act_space,
            'state_space': getattr(uw, 'state_space', None),
            'obs_shape': obs_shape,
            'action_shape': action_shape,
            'state_shape': state_shape,
            'obs_shape_metadata': obs_shape_metadata,
        }

    def _clip(self, obs: dict) -> dict:
        """Clip observation values.

        Passthrough curiosity keys are clamped like every other key. That is
        arguably wrong for them — the exploration module runs its own
        whiten-then-clip, so a raw pre-whitening clamp flattens the
        out-of-distribution tails, and the critic_obs curiosity route is
        unclamped — but every passthrough-path result was measured under the
        clamp, so exempting them needs its own paired measurement first.
        """
        if self._clip_obs is None:
            return obs
        return {k: v.clamp(-self._clip_obs, self._clip_obs)
                if isinstance(v, torch.Tensor) and v.is_floating_point() else v
                for k, v in obs.items()}


def final_keys_from_declarations(declared_keys) -> List[str]:
    """The policy obs keys whose ``final_<key>`` an algorithm declared (its per-step
    ``TensorSpec`` names, e.g. ``buffer.timestep_keys``) -- the ``final_keys`` a
    :class:`TrainingEnv` needs to emit them. Derived from the declarations, so the wrapper
    knows nothing about which algorithm or mode asked."""
    return sorted(k[len("final_"):] for k in declared_keys if k.startswith("final_"))
