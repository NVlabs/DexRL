"""Core data types — TensorSpec, RolloutRecord, LearnerRecord."""
from dataclasses import dataclass, field
from typing import Dict, Literal, Optional, cast

import torch
from torch import Tensor

WindowMode = Literal["default", "logical", "trailing"]


def validate_window_mode(value: str) -> WindowMode:
    """Narrow a config string to ``WindowMode``, raising on anything but ``default``,
    ``logical`` or ``trailing``."""
    if not isinstance(value, str) or value not in ("default", "logical", "trailing"):
        raise ValueError(f"window_mode={value!r}: expected 'default', 'logical' or 'trailing'")
    return cast(WindowMode, value)


def is_int_at_least(value: object, minimum: int) -> bool:
    """True when ``value`` is an ``int`` (``bool`` excluded) no smaller than ``minimum``."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


#: Buffer-key prefix for per-window recurrent (BPTT) state tensors. Private to
#: this module — callers use :func:`rnn_state_key` / :func:`is_rnn_state_key`
#: rather than the literal so the key format lives in exactly one place.
_RNN_STATE_PREFIX = "_rnn_"


def rnn_state_key(component: str, i: int) -> str:
    """Buffer key for the ``i``-th recurrent-state tensor of ``component``.

    ``rnn_state_key("actor", 0) == "_rnn_actor_0"``. The single source of truth
    for the recurrent-state key format, shared by the collector, buffer, policy
    recurrent-state loader, and any external data plane (dex_scale) that
    snapshots RNN state — call this instead of formatting the string by hand.
    """
    return f"{_RNN_STATE_PREFIX}{component}_{i}"


def is_rnn_state_key(key: str) -> bool:
    """True if ``key`` is a recurrent-state buffer key (see :func:`rnn_state_key`)."""
    return key.startswith(_RNN_STATE_PREFIX)


#: Buffer/extras key for the flat critic (a.k.a. central-value)
#: observation tensor. The env split, the rollout record, and the buffer all key
#: it here — the single source of truth for the name.
CRITIC_OBS_KEY = "critic_obs"

#: Bus key the in-graph value-head encoder reads its critic obs from (the
#: underscore-prefixed, in-graph-only counterpart of :data:`CRITIC_OBS_KEY`).
CRITIC_OBS_BUS_KEY = "_critic_obs"

#: Bus key a value head writes its estimate to and every value consumer reads it from (PPO's
#: value loss, the critic's ``estimate``, the Q ensemble). Writing it is what makes a block
#: the graph's value head (:func:`dex_rl.core.roles.one_block`).
VALUE_KEY = "value"

@dataclass(frozen=True)
class TensorSpec:
    """Specification for a single buffer tensor.

    Args:
        name:          Tensor name (e.g. ``"obs"``, ``"action"``, ``"reward"``).
        shape:         Per-sample shape (e.g. ``(obs_dim,)``, ``()`` for scalar).
        dtype:         Data type string (default: ``"float32"``).
        per_timestep:  If True, tensor is ``(T, N, *shape)``.
                       If False, tensor is ``(N, *shape)`` — batch-level.
        time_steps:    Custom time dimension. 0 = use buffer's T (default).
                       >0 = allocate ``(time_steps, N, *shape)`` instead of ``(T, N, *shape)``.
                       Used for data that doesn't align with the per-step timeline
                       (e.g. RNN initial states stored at BPTT window boundaries).
        trailing_steps: Extra per-step rows after the collection horizon. The
                        collector writes them before publishing the slot.
    """
    name: str
    shape: tuple
    dtype: str = "float32"
    per_timestep: bool = True
    time_steps: int = 0
    # Extra rows collected after the H anchor rows. Only these fields grow;
    # the slot is not published until every declared trailing row is written.
    trailing_steps: int = 0

    def __post_init__(self) -> None:
        if type(self.trailing_steps) is not int or self.trailing_steps < 0:
            raise ValueError("TensorSpec.trailing_steps must be a nonnegative integer")
        if self.trailing_steps and (not self.per_timestep or self.time_steps):
            raise ValueError("trailing_steps applies only to ordinary per-step tensors")


#: The dtype names a :class:`TensorSpec` may carry and the torch dtypes they stand for -- the one
#: table every reader of ``TensorSpec.dtype`` resolves through, in either direction.
_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float64": torch.float64,
    "float16": torch.float16,
    "int32": torch.int32,
    "int64": torch.int64,
    "bool": torch.bool,
}
_NAME_BY_DTYPE: dict[torch.dtype, str] = {dtype: name for name, dtype in _DTYPE_BY_NAME.items()}


def spec_dtype(spec: TensorSpec) -> torch.dtype:
    """The torch dtype a :class:`TensorSpec` names -- the one place the string is resolved, for
    buffer allocation and bus probes alike. A spec built without a dtype carries
    :class:`TensorSpec`'s ``"float32"`` default; a name outside the table is refused naming the
    spec and the legal names, so a ``uint8`` or ``float`` spelling never resolves to float32."""
    try:
        return _DTYPE_BY_NAME[spec.dtype]
    except KeyError:
        raise ValueError(
            f"TensorSpec {spec.name!r} names dtype {spec.dtype!r}; the legal names are "
            f"{sorted(_DTYPE_BY_NAME)}") from None


def spec_dtype_name(name: str, dtype: torch.dtype) -> str:
    """The dtype string a :class:`TensorSpec` for tensor ``name`` carries for ``dtype`` -- the
    inverse of :func:`spec_dtype`, for specs inferred from live tensors. A torch dtype outside the
    table is refused naming the tensor, so an output no spec can name never gets a float32 spec."""
    try:
        return _NAME_BY_DTYPE[dtype]
    except KeyError:
        raise ValueError(
            f"tensor {name!r} has dtype {dtype}, which no TensorSpec names; the legal dtypes are "
            f"{sorted(_DTYPE_BY_NAME)}") from None


@dataclass
class RolloutRecord:
    """All outputs from one policy inference step.

    Core fields (always present):
        action:   Action to send to the env.
        log_prob: Log-probability of the action under the current policy.
        value:    Value estimate (denormalized if value normalization is on).
        extras:   Per-step named tensors to store, including the
                  policy's distribution params keyed by
                  ``policy.action_head.dist_param_specs`` (e.g. ``loc``
                  / ``scale`` for Gaussian, ``logits`` for Categorical),
                  RNN snapshots, critic obs, etc.
                  Multi-action diagonal predictions also carry their declared
                  per-control log probabilities until the executor consumes them.
                  These transient values are not written to rollout storage.

    Distribution params land here through
    :meth:`RolloutPolicy.act` reading
    ``policy.get_dist_params()`` and merging the dict into ``extras``.
    The buffer-side spec for those slots comes from
    ``ActionHead.dist_param_specs`` so old/new distributions can round-
    trip via ``ActionHead.distribution_from_params`` for analytical KL.
    """
    action: Tensor
    log_prob: Tensor
    value: Tensor
    extras: Dict[str, Tensor] = field(default_factory=dict)


@dataclass
class LearnerRecord:
    """Whole-rollout ``(T, N, *)`` tensors computed by the learner during ``update()``.

    Mirrors :class:`RolloutRecord` on the learner side: ``RolloutRecord``
    captures one policy inference step (per-step writes accumulated by
    the collector into the buffer); ``LearnerRecord`` captures the learner's
    pass over a whole rollout (computed once after ``compute_returns``,
    merged into the per-minibatch batch alongside the buffer fields by
    the flatten/window slicing).

    Args:
        advantage:    GAE advantage estimate, ``(T, N)``.
        returns:      GAE returns / value targets, ``(T, N)``.
        norm_value:   Value normalized into unit space when value
                      normalization is enabled, else ``None``.  ``(T, N)``.
        norm_returns: Returns normalized into unit space, else ``None``.
        extras:       Subclass-specific ``(T, N, *)`` tensors (e.g. auxiliary
                      supervision targets). Keys land directly
                      in the batch dict.
    """
    advantage:    Tensor
    returns:      Tensor
    norm_value:   Optional[Tensor]      = None
    norm_returns: Optional[Tensor]      = None
    extras:       Dict[str, Tensor]     = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Tensor]:
        """Flatten into the dict ``flatten_rollout`` / ``window_rollout`` expect.

        Translates dataclass field names into their canonical batch keys
        (``returns`` → ``"return"``, ``norm_value`` → ``"_norm_value"``,
        ``norm_returns`` → ``"_norm_return"``) and merges ``extras``.
        """
        d: Dict[str, Tensor] = {
            "advantage": self.advantage,
            "return":    self.returns,
        }
        if self.norm_value is not None:
            d["_norm_value"]  = self.norm_value
            d["_norm_return"] = self.norm_returns
        d.update(self.extras)
        return d
