"""Config-driven optimizer construction and target-network updates."""
import inspect
import math
from collections.abc import Callable, Iterable

import torch
import torch.nn as nn

from dex_rl.utils.imports import import_class


def build_param_groups(module, cfg: dict):
    """Split ``module``'s parameters into optimizer param groups per ``cfg["block_lr_scales"]``.

    ``block_lr_scales`` (optional) maps a block name of a
    dex-rl graph policy (``module.blocks``) to a multiplier on the optimizer ``lr``:
    ``{stereo_resnet: 0.2}`` trains that block at a fifth of the actor lr. Returns
    ``(param_groups, cfg_without_the_key)``. Group 0 is every parameter not named
    (scale 1, the group ``Train/lr`` reports); one group per named block follows, each
    carrying ``lr_scale`` so the lr schedulers keep the ratio when they move the lr
    (:meth:`dex_rl.utils.lr_scheduler._BaseLRScheduler._set_lr`). Without the key the
    plain parameter iterator is returned and nothing changes. NOTE: a checkpoint written
    by a one-group optimizer is not a drop-in resume into the scaled groups (param-group
    count differs); start such a run fresh or restore weights only.
    """
    cfg = dict(cfg)
    scales = cfg.pop("block_lr_scales", None)
    if not scales:
        return module.parameters(), cfg
    blocks = getattr(module, "blocks", None)
    if blocks is None:
        raise ValueError("optimizer.block_lr_scales needs a graph policy with named blocks")
    unknown = set(scales) - set(blocks)
    if unknown:
        raise KeyError(f"optimizer.block_lr_scales references unknown blocks {sorted(unknown)}. "
                       f"Known blocks: {sorted(blocks)}.")
    base_lr = float(cfg["lr"])
    for name, scale in scales.items():
        try:
            f = float(scale)
        except (TypeError, ValueError):
            raise ValueError(f"optimizer.block_lr_scales[{name!r}] must be a number, got {scale!r}")
        if not math.isfinite(f) or f < 0.0:
            raise ValueError(f"optimizer.block_lr_scales[{name!r}] must be finite and >= 0, got {scale!r}")
    named = {}
    for name, scale in scales.items():
        for p in blocks[name].parameters():
            if id(p) in named:
                raise ValueError(f"optimizer.block_lr_scales: parameter shared between blocks "
                                 f"{named[id(p)][0]!r} and {name!r}")
            named[id(p)] = (name, float(scale))
    groups = [{"params": [p for p in module.parameters() if id(p) not in named], "lr_scale": 1.0}]
    for name, scale in scales.items():
        params = [p for p in blocks[name].parameters()]
        if not params:
            raise ValueError(f"optimizer.block_lr_scales: block {name!r} has no parameters")
        groups.append({"params": params, "lr": base_lr * float(scale), "lr_scale": float(scale)})
    return groups, cfg


def build_optimizer(params, cfg: dict) -> torch.optim.Optimizer:
    """Build a torch optimizer from a config block.

    ``cfg`` declares ``type`` and ``lr``; every other key is forwarded to the
    torch optimizer (``weight_decay``, ``eps``, ``betas``, ``alpha``,
    ``momentum``, ...). ``type`` is a dotted path to any
    ``torch.optim.Optimizer`` subclass (``torch.optim.Adam``,
    ``torch.optim.SGD``). The class is verified to be an ``Optimizer`` subclass
    before instantiation. Misconfiguration raises ``ValueError``.
    """
    if not cfg or "type" not in cfg:
        raise ValueError(
            "optimizer config must declare 'type' (a dotted path like 'torch.optim.Adam')")
    kwargs = dict(cfg)
    type_ = str(kwargs.pop("type"))
    cls = import_class(type_, expected_base=torch.optim.Optimizer)
    if "lr" not in kwargs:
        raise ValueError(f"optimizer {type_!r} requires 'lr'")
    if kwargs.get("fused") and "fused" not in inspect.signature(cls).parameters:
        # Named separately from the generic TypeError below: `fused` is asked for
        # to make the step skip non-finite gradients on device (see
        # DistributedContext.backward_step), so silently landing on an optimizer
        # that cannot do it would put a host synchronization back per step with
        # nothing saying why.
        raise ValueError(
            f"optimizer.fused is set but {type_!r} does not support it. Use an "
            f"optimizer with a fused implementation (torch.optim.Adam, AdamW), "
            f"or drop the field.")
    try:
        optimizer = cls(params, **kwargs)
    except TypeError as e:
        raise ValueError(f"bad kwargs for optimizer {type_!r}: {e}") from e
    return optimizer


#: Attribute kept on a tensor lr beside the device value: the same float, on the host, so
#: ``current_lr`` never reads the device. Written by the three functions that write a tensor lr.
_HOST_VALUE = "host_value"


def tensorize_lr(optimizer: torch.optim.Optimizer) -> None:
    """Give every param group of a capturable optimizer a 0-dim tensor lr on its parameters'
    device, with the float kept beside it (``host_value``) so ``current_lr`` never reads the
    device. A no-op for a non-capturable optimizer.

    Called by ``StepRunner.register`` for every optimizer step under ``algo_cfg.cuda_graph``,
    on every rank. A recorded step replays the kernel launch it recorded, and a Python-float lr
    is baked into that launch: values a scheduler writes into the param group later are never
    read and the schedule is silently frozen. A fused Adam takes a tensor lr the kernel reads at
    replay, which torch's ``LRScheduler`` and dex-rl's schedulers (through ``set_lr``) update in
    place. Every other optimizer keeps its float: without a recording a tensor lr would buy
    nothing and cost a device-to-host read per metric. A tensor lr found on another device (a
    checkpoint mapped elsewhere) is moved.
    """
    for group in optimizer.param_groups:
        if not group.get("capturable", False) or not group["params"]:
            continue    # eager path keeps its float; no parameters, nothing a capture would read
        device = group["params"][0].device
        lr = group["lr"]
        if isinstance(lr, torch.Tensor):
            if lr.device != device:
                lr = lr.to(device)
                group["lr"] = lr
            if getattr(lr, _HOST_VALUE, None) is None:
                setattr(lr, _HOST_VALUE, float(lr))    # one host read, off the step path
            continue
        tensor = torch.tensor(float(lr), device=device)
        setattr(tensor, _HOST_VALUE, float(lr))
        group["lr"] = tensor


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Write ``lr`` into every param group the way the group holds it: in place (``fill_``, host
    copy refreshed) for a tensor lr, a rebind for a float.

    Rebinding a capturable optimizer's tensor lr to a float would undo ``tensorize_lr``: a captured
    step keeps reading the tensor it recorded, so the new value would never reach it. dex-rl's own
    schedulers and the pre-scheduler checkpoint restore in PPO / DAgger write through here; torch's
    ``LRScheduler.step`` writes a tensor lr in place itself (``current_lr`` reads its host copy).
    Per-block lr scales (:func:`build_param_groups`): a group carrying ``lr_scale`` receives
    ``lr * lr_scale``, so the ratio to group 0 (the actor, scale 1.0, which ``current_lr``
    reads) survives every scheduler write and restore.
    """
    lr = float(lr)
    for group in optimizer.param_groups:
        group_lr = lr * float(group.get("lr_scale", 1.0))
        if isinstance(group["lr"], torch.Tensor):
            group["lr"].fill_(group_lr)
            setattr(group["lr"], _HOST_VALUE, group_lr)
        else:
            group["lr"] = group_lr


def restore_optimizer_state(optimizer: torch.optim.Optimizer, state: dict) -> None:
    """``optimizer.load_state_dict(state)`` keeping the group's live lr tensor.

    torch takes every hyperparameter, lr included, from the saved dict as is and deep-copies
    it: a tensor lr comes back as a NEW tensor object, and a checkpoint written with a float lr
    rebinds a tensor group to a float. A captured graph keeps reading the tensor it recorded, so
    either would silently detach the schedule from the step. Where the group held a tensor, the
    saved value is written into that tensor in place (one host read, at restore time) and the
    group keeps it; float groups stay float -- whether a group holds a tensor is decided by
    ``tensorize_lr``, not by what a checkpoint happens to carry.
    """
    live = [g["lr"] if isinstance(g["lr"], torch.Tensor) else None for g in optimizer.param_groups]
    optimizer.load_state_dict(state)
    for group, tensor in zip(optimizer.param_groups, live):
        if tensor is None:
            continue
        value = float(group["lr"])          # the saved lr, tensor or float; restore-time read
        tensor.fill_(value)
        setattr(tensor, _HOST_VALUE, value)
        group["lr"] = tensor


#: Clones of an optimizer's state tensors, keyed by parameter (:func:`snapshot_state`);
#: torch keys ``Optimizer.state`` by ``Tensor``, so the alias does too.
OptimizerState = dict[torch.Tensor, dict[str, torch.Tensor]]


def snapshot_state(optimizer: torch.optim.Optimizer) -> OptimizerState:
    """Clones of every state tensor the optimizer holds, keyed by parameter -- what a
    CUDA-graph capture's warm-up has to put back (:func:`rewind_state`): the warm-up steps
    are real ones, and the state a checkpoint restored is not the zero start a fresh run has."""
    return {p: {k: v.clone() for k, v in st.items() if isinstance(v, torch.Tensor)}
            for p, st in optimizer.state.items()}


@torch.no_grad()
def rewind_state(optimizer: torch.optim.Optimizer, snapshot: OptimizerState) -> None:
    """Put the optimizer's state tensors back to ``snapshot`` -- in place, because a
    captured graph reads the tensors it recorded. A parameter the snapshot lacks had no
    state before the warm-up built it lazily; its tensors go back to the zero start Adam
    gives a fresh parameter (not cleared: a capture that recorded the construction would
    redo it on every replay)."""
    for p, st in optimizer.state.items():
        saved = snapshot.get(p)
        for k, v in st.items():
            if not isinstance(v, torch.Tensor):
                continue
            if saved is not None and k in saved:
                v.copy_(saved[k])
            else:
                v.zero_()


def skips_nonfinite_on_device(optimizer: torch.optim.Optimizer) -> bool:
    """Whether *optimizer* can be handed the non-finite verdict as a tensor -- the step
    protocol ``OptimizerStep`` and ``DistributedContext.backward_step`` select on.

    ``_step_supports_amp_scaling`` is torch's own flag for it — set by the fused
    implementations, which take ``found_inf`` and skip the update inside the
    kernel. It is private API, so the tests assert the path actually skips rather
    than merely that it runs: were the protocol to move, the host-read fallback must
    take over instead of gradients silently stepping through.
    """
    return getattr(optimizer, "_step_supports_amp_scaling", False)


def require_capturable_fused(optimizer: torch.optim.Optimizer, where: str) -> None:
    """The optimizer contract a recorded step imposes, checked at construction so a run fails
    before the simulator boots: ``capturable`` (Adam's step counter on the device) and
    ``fused`` (the step consumes the ``found_inf`` verdict tensor the recorded body writes).
    ``where`` names the optimizer in the message (``OffPolicy.q_critic.optimizer``); the
    setting goes in the config block that builds it."""
    group = optimizer.param_groups[0]
    if not group.get("capturable", False):
        raise ValueError(
            f"algo_cfg.cuda_graph requires {where} to set capturable: true — "
            f"torch cannot record Adam's step otherwise, because its "
            f"step counter lives on the host. Set it in the config block that builds "
            f"this optimizer, and fused: true with it so the non-finite skip resolves on device."
        )
    if not group.get("fused", False):
        raise ValueError(
            f"algo_cfg.cuda_graph requires {where} to set fused: true — the "
            f"recorded step hands the optimizer its non-finite verdict as a "
            f"found_inf tensor, a protocol only the fused "
            f"implementations consume. An unfused step receives it and "
            f"dies on a bare torch assert at the first gradient step, "
            f"after the simulator has booted."
        )


def arm_found_inf(optimizer: torch.optim.Optimizer, device: torch.device | str) -> torch.Tensor:
    """The non-finite verdict a captured step writes and the fused optimizer reads on every
    replay: one 0-dim tensor, bound as the optimizer's ``found_inf`` with ``grad_scale``
    ``None`` -- GradScaler's own protocol, which makes the skip a device-side decision."""
    found_inf = torch.zeros((), device=device)
    # GradScaler's protocol attributes on the optimizer instance (not declared on the class).
    setattr(optimizer, "grad_scale", None)
    setattr(optimizer, "found_inf", found_inf)
    return found_inf


def graph_safe_step(
    loss: torch.Tensor | None,
    params: Iterable[torch.Tensor],
    optimizer: torch.optim.Optimizer,
    found_inf: torch.Tensor,
    max_grad_norm: float,
    allreduce: Callable[[], None] | None = None,
    *,
    set_to_none: bool,
) -> torch.Tensor:
    """The device-side protocol: the gradients zeroed and the backward run when ``loss`` is given
    (``None``: the gradient is already accumulated), the non-finite verdict written into
    ``found_inf`` rather than read on the host, one optimizer step. ``set_to_none`` is the mode's
    word on the zeroing: in place under a recording (the graph accumulates into the addresses it
    recorded), released everywhere else (under the cudagraph-tree compile modes a kept gradient
    is the tree's replay output, dead after the gradient-step boundary). ``allreduce`` runs
    between the backward and the clip, for parameters no DDP-wrapped module owns. Returns the
    pre-clip total norm."""
    if loss is not None:
        optimizer.zero_grad(set_to_none=set_to_none)
        loss.backward()
    if allreduce is not None:
        allreduce()
    total_norm = torch.nn.utils.clip_grad_norm_(list(params), max_grad_norm)
    found_inf.copy_((~torch.isfinite(total_norm)).float())
    optimizer.step()
    return total_norm


def current_lr(optimizer: torch.optim.Optimizer, scheduler=None) -> float:
    """The first param group's lr as a host float, without a device read.

    A scheduler that drives the lr keeps the value on the host (torch's ``get_last_lr`` and
    dex-rl's alike) and is the source when given; otherwise the float the group holds, or the
    ``host_value`` kept beside a tensor lr by ``tensorize_lr`` / ``set_lr`` /
    ``restore_optimizer_state``. A tensor lr without one was written behind those three; that is
    raised rather than read from the device, which would put a synchronization into every update.
    """
    if scheduler is not None:
        last = scheduler.get_last_lr()
        return float(last[0] if isinstance(last, (list, tuple)) else last)
    lr = optimizer.param_groups[0]["lr"]
    if isinstance(lr, torch.Tensor):
        host = getattr(lr, _HOST_VALUE, None)
        if host is None:
            raise RuntimeError(
                "tensor lr carries no host copy: it was written outside tensorize_lr / set_lr / "
                "restore_optimizer_state. Reading it here would synchronize the device on every "
                "update; write it through those functions or pass the scheduler that drives it.")
        return host
    return float(lr)


@torch.no_grad()
def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """Move ``target`` toward ``source``: ``θ' ← (1 − τ)·θ' + τ·θ``.

    Parameters are Polyak-averaged; non-parameter buffers (normalizer running
    stats, index tables) are copied outright — a running mean has no meaningful
    EMA of its own, and a target that normalizes with different statistics than
    the network it tracks is comparing values in two different spaces.

    ``tau=1`` needs no separate path: the interpolation already leaves the
    target equal to the source.

    The two ``_foreach_`` calls are the reference per-parameter loop's
    arithmetic, issued as two kernels rather than two per tensor — a twin
    critic of four hidden layers costs 32 launches a step otherwise, and at
    ``target.update_freq: 1`` that is every step.

    Both loops fail loud on a length mismatch, where a bare ``zip`` would
    update the shorter prefix and leave the rest of the target frozen — a
    target that quietly stops tracking, which nothing downstream would notice.
    Buffers need
    ``strict=True`` to get what ``_foreach_`` gives the parameters for free, and
    they are the likelier mismatch of the two: adding a normalizer or a
    BatchNorm to one side changes the buffer count without touching a parameter.
    """
    if not 0.0 < tau <= 1.0:
        raise ValueError(f"tau must be in (0, 1], got {tau}")
    target_params = list(target.parameters())
    source_params = [param.detach() for param in source.parameters()]
    torch._foreach_mul_(target_params, 1.0 - tau)
    torch._foreach_add_(target_params, source_params, alpha=tau)
    for target_buffer, buffer in zip(target.buffers(), source.buffers(), strict=True):
        target_buffer.copy_(buffer)
