"""Config-driven learning-rate schedulers for policy-gradient algorithms.

Two families:

* ``AdaptiveLRScheduler`` — KL-adaptive; fed ``kl`` mid-update.
* per-update schedulers — parameterless ``step()`` called once per update.
  Covers ``LinearLRScheduler`` and any stock torch per-iteration scheduler
  (``cosine`` → :class:`torch.optim.lr_scheduler.CosineAnnealingLR`).

All custom classes follow the torch scheduler surface (``optimizer`` in the
ctor, ``step()``, ``get_last_lr()``, ``state_dict``/``load_state_dict``).
"""
import math

import torch

from dex_rl.utils.imports import import_class
from dex_rl.utils.optim import current_lr, set_lr


class _BaseLRScheduler:
    """Owns LR application + the multi-GPU broadcast."""

    def __init__(self, optimizer: torch.optim.Optimizer, *, dist_ctx=None) -> None:
        self.optimizer = optimizer
        self._dist = dist_ctx
        # A host float whatever the optimizer holds: a capturable optimizer's lr is a device
        # tensor, and the schedulers' arithmetic, state_dict and get_last_lr stay float-only.
        self._last_lr = current_lr(optimizer)

    def _set_lr(self, new_lr: float) -> None:
        if self._dist is not None:
            new_lr = self._dist.broadcast_lr(new_lr)
        self._last_lr = new_lr
        # In place for a capturable optimizer's tensor lr (a rebind to a float would be a value no
        # captured step ever reads), a plain rebind for a float group.
        set_lr(self.optimizer, new_lr)

    def get_last_lr(self) -> float:
        return self._last_lr

    def set_current_lr(self, lr: float) -> None:
        """Set the runtime LR without advancing the scheduler.

        PBT constructs a learner from mutated config and then restores a donor
        optimizer checkpoint. Optimizer restoration carries the donor LR, so
        this explicit seam reapplies the recipient's configured value while
        keeping the restored schedule position.
        """
        self._set_lr(float(lr))

    def state_dict(self) -> dict:
        return {"last_lr": self._last_lr}

    def load_state_dict(self, state: dict) -> None:
        # No broadcast: restore runs identically on every rank from an
        # identical checkpoint, so writing param groups directly stays in lockstep.
        self._last_lr = state["last_lr"]
        set_lr(self.optimizer, self._last_lr)


class AdaptiveLRScheduler(_BaseLRScheduler):
    """KL-adaptive LR (rl_games-style ×``factor`` up/down bands).

    ``step`` always calls ``_set_lr`` (even in the no-change band) so the
    underlying ``broadcast_lr`` NCCL collective runs on every rank every call.
    Under DDP, per-rank ``kl`` differs, so a conditional broadcast would fire on
    some ranks but not others — a collective mismatch that deadlocks the next
    allreduce. The broadcast takes rank 0's decision, so all ranks converge.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        kl_threshold: float,
        lr_min: float = 1e-6,
        lr_max: float = 1e-2,
        schedule_type: str = "legacy",
        factor: float = 1.5,
        dist_ctx=None,
    ) -> None:
        super().__init__(optimizer, dist_ctx=dist_ctx)
        # Normalize here (not in a factory) so behaviour is identical however the
        # scheduler is constructed — the algo compares ``schedule_type`` against
        # lowercase literals, and the bands need numeric thresholds.
        self.kl_threshold = float(kl_threshold)
        self.lr_min = float(lr_min)
        self.lr_max = float(lr_max)
        self.schedule_type = str(schedule_type).lower()
        self.factor = float(factor)

    def step(self, kl: float) -> None:
        lr = self._last_lr
        if kl > 2.0 * self.kl_threshold:
            lr = max(lr / self.factor, self.lr_min)
        elif kl < 0.5 * self.kl_threshold:
            lr = min(lr * self.factor, self.lr_max)
        self._set_lr(lr)


class LinearLRScheduler(_BaseLRScheduler):
    """Linear decay from the initial LR to ``lr_min`` over ``num_updates`` updates.

    Stepped at end-of-update: update 0 trains at the initial LR, then each
    ``step`` advances the ramp so update ``k`` trains at progress ``k/num_updates``.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        num_updates: int,
        lr_min: float = 0.0,
        dist_ctx=None,
    ) -> None:
        super().__init__(optimizer, dist_ctx=dist_ctx)
        self.num_updates = int(num_updates)
        self.lr_min = float(lr_min)
        self.lr_initial = self._last_lr
        self._step_count = 0

    def step(self) -> None:
        self._step_count += 1
        progress = min(self._step_count / self.num_updates, 1.0)
        self._set_lr(self.lr_min + (self.lr_initial - self.lr_min) * (1.0 - progress))

    def state_dict(self) -> dict:
        return {"last_lr": self._last_lr, "_step_count": self._step_count}

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self._step_count = state.get("_step_count", 0)


# torch per-update schedulers whose cycle/horizon kwarg is fed from
# ``num_updates`` when the config omits it.
_HORIZON_KWARG = {
    "CosineAnnealingLR": "T_max",
}


def has_update_horizon(scheduler) -> bool:
    """Whether ``scheduler`` ramps over ``num_updates`` and so must follow a live change to it."""
    return isinstance(scheduler, LinearLRScheduler) or type(scheduler).__name__ in _HORIZON_KWARG


def set_update_horizon(scheduler, num_updates: int, *, cfg: dict | None) -> None:
    """Move a per-update ramp to a new horizon; constant/adaptive schedulers have none.

    ``cfg`` is the current authored scheduler block, not checkpoint metadata.
    Callers reject live budgets at or below completed updates. Progress is
    re-read on the next step, so an
    extended budget lifts a finished linear ramp back off ``lr_min``.
    """
    if scheduler is None or not has_update_horizon(scheduler):
        return
    horizon = "num_updates" if isinstance(scheduler, LinearLRScheduler) else _HORIZON_KWARG[type(scheduler).__name__]
    if horizon in (cfg or {}):
        return
    if isinstance(scheduler, LinearLRScheduler):
        scheduler.num_updates = int(num_updates)
    else:
        scheduler.T_max = int(num_updates)
        # Torch's recursive cosine update cannot lift a ramp already at eta_min.
        # Re-anchor at the current epoch on the new closed-form curve before stepping.
        factor = (1 + math.cos(math.pi * min(scheduler.last_epoch / scheduler.T_max, 1.0))) / 2
        rates = [scheduler.eta_min + (base - scheduler.eta_min) * factor for base in scheduler.base_lrs]
        for group, lr in zip(scheduler.optimizer.param_groups, rates):
            if isinstance(group["lr"], torch.Tensor):
                group["lr"].fill_(lr)
            else:
                group["lr"] = lr
        scheduler._last_lr = rates


def build_lr_scheduler(optimizer, cfg, *, dist_ctx=None, num_updates: int = 0):
    """Build an LR scheduler from a config block, or ``None`` for constant LR.

    ``type`` is a dotted path to the scheduler class, verified to be a subclass
    of either dex-rl's ``_BaseLRScheduler`` (``AdaptiveLRScheduler`` /
    ``LinearLRScheduler``) or torch's ``LRScheduler`` (e.g.
    ``torch.optim.lr_scheduler.CosineAnnealingLR``) before instantiation.
    ``None`` / absent cfg, or ``type: null`` ⇒ constant LR. dex-rl's own
    schedulers receive ``dist_ctx`` for the multi-GPU LR broadcast; torch
    schedulers are deterministic per-update and need none. ``num_updates`` fills
    the horizon for ``LinearLRScheduler`` / ``CosineAnnealingLR`` when omitted.
    """
    if not cfg:
        return None
    raw = cfg.get("type")
    if raw in (None, "null"):
        return None
    type_ = str(raw)
    cls = import_class(
        type_, expected_base=(_BaseLRScheduler, torch.optim.lr_scheduler.LRScheduler))
    kwargs = {k: v for k, v in cfg.items() if k != "type"}
    if issubclass(cls, _BaseLRScheduler):
        kwargs["dist_ctx"] = dist_ctx
        if issubclass(cls, LinearLRScheduler):
            n = int(kwargs.setdefault("num_updates", num_updates))
            if n <= 0:
                raise ValueError(
                    f"{type_} requires num_updates > 0 (set it in the lr_scheduler "
                    "block or pass a positive algo num_updates)")
    else:
        horizon = _HORIZON_KWARG.get(cls.__name__)
        if horizon:
            kwargs.setdefault(horizon, num_updates)
            if int(kwargs.get(horizon, 0)) <= 0:
                raise ValueError(
                    f"{type_} requires {horizon} > 0 (or a positive num_updates)")
    try:
        scheduler = cls(optimizer, **kwargs)
        return scheduler
    except TypeError as e:
        raise ValueError(f"bad kwargs for {type_} lr_scheduler: {e}") from e


def validate_configured_optimizer_lr(
    scheduler: _BaseLRScheduler | torch.optim.lr_scheduler.LRScheduler | None,
    lr: float,
) -> float:
    """Validate scheduler support and a finite, nonnegative LR without mutation."""
    if scheduler is not None and not isinstance(scheduler, _BaseLRScheduler):
        raise TypeError(
            f"PBT LR reapplication does not support {type(scheduler).__name__}; "
            "use dex-rl AdaptiveLRScheduler, LinearLRScheduler, or constant LR"
        )
    lr = float(lr)
    if not math.isfinite(lr) or lr < 0:
        raise ValueError(f"Configured optimizer LR must be finite and nonnegative; got {lr!r}")
    return lr


def reapply_configured_optimizer_lr(
    optimizer: torch.optim.Optimizer,
    scheduler: _BaseLRScheduler | torch.optim.lr_scheduler.LRScheduler | None,
    lr: float,
) -> float:
    """Reapply one configured LR after loading optimizer/scheduler state.

    Supported with constant LR and dex-rl's custom schedulers, which expose
    :meth:`set_current_lr`. Stock torch schedulers have no public setter that
    preserves schedule position, so PBT mutations reject them before changing
    any state. Their ordinary checkpoint restore remains supported.
    """
    lr = validate_configured_optimizer_lr(scheduler, lr)
    if scheduler is None:
        set_lr(optimizer, lr)
    else:
        scheduler.set_current_lr(lr)
    return lr
