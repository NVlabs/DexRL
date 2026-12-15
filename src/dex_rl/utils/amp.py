"""Mixed-precision resolution shared by every algorithm that autocasts.

``amp`` switches mixed precision on; ``amp_dtype`` picks which one. They are two
fields because they answer different questions and every caller sets the first
far more often than the second — the default reproduces the fp16 behaviour that
predates this module.

The two dtypes are not interchangeable. fp16 has a narrow exponent range, so
gradients underflow and a :class:`~torch.amp.GradScaler` is required to keep them
representable. bf16 has fp32's exponent range and needs no scaler at all.

Dropping the scaler does not on its own drop a host synchronization. With no
scaler enabled, ``backward_step`` takes its unscaled branch, and that branch's
non-finite guard reads ``total_norm`` on the host — one read, where
``GradScaler.step`` did one of its own in ``_maybe_opt_step``. That read goes away
once the optimizer is ``fused``: ``backward_step`` hands the verdict over as a
``found_inf`` tensor and the skip happens inside the kernel. So bf16 is the dtype
to pick under ``torch.compile``, and ``optimizer.fused: true`` is the half of that
pair which actually removes the synchronization — neither does it alone.
"""
import warnings
from typing import Dict

import torch

#: Config spelling -> torch dtype.
AMP_DTYPES: Dict[str, torch.dtype] = {
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def resolve_amp_dtype(name: str, *, enabled: bool, where: str) -> torch.dtype:
    """Resolve ``amp_dtype`` to a torch dtype.

    Args:
        name:    Config value — a key of :data:`AMP_DTYPES`.
        enabled: Whether AMP is on. bf16 hardware support is only checked when
                 it is, so a config naming bf16 still loads on a box that cannot
                 run it as long as AMP is off.
        where:   Config path quoted in the error message.

    Returns:
        The torch dtype autocast should use.

    Raises:
        ValueError: If *name* is not a known dtype, or bf16 is requested and
            enabled on hardware without support for it.
    """
    if name not in AMP_DTYPES:
        raise ValueError(
            f"{where}.amp_dtype={name!r} is not a mixed-precision dtype; "
            f"expected one of {sorted(AMP_DTYPES)}.")
    dtype = AMP_DTYPES[name]
    require_amp_dtype_support(dtype, enabled=enabled, where=f"{where}.amp")
    return dtype


def require_amp_dtype_support(dtype: torch.dtype, *, enabled: bool, where: str) -> None:
    """Refuse a bf16 autocast on hardware without bfloat16.

    Every owner of an autocast switch asks for its own: the algorithm when it resolves
    ``algo_cfg.amp_dtype`` under ``algo_cfg.amp``, and the asymmetric critic for ``critic.amp``,
    which may be on while the algorithm's switch is off.

    Args:
        dtype:   The autocast dtype.
        enabled: Whether the owner's autocast is on; an off switch asks nothing of the hardware.
        where:   The owner's switch, quoted in the error message (``algo_cfg.amp``, ``critic.amp``).

    Raises:
        ValueError: If *dtype* is bf16, *enabled*, and the device cannot run it.
    """
    if enabled and dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError(
            f"{where} is on with amp_dtype bfloat16, but this device does not support "
            f"bfloat16. Use 'fp16', or turn {where} off.")


def needs_grad_scaler(dtype: torch.dtype) -> bool:
    """Whether *dtype* needs loss scaling to keep gradients representable.

    fp16 does: its exponent range is narrow enough that small gradients flush to
    zero without it. bf16 does not — it trades mantissa bits for fp32's range,
    so gradients stay representable and a scaler would only add a host
    synchronization per step.
    """
    return dtype is torch.float16


def restore_grad_scaler_state(
    scaler: torch.amp.GradScaler,
    state: dict[str, float | int],
    *,
    checkpoint_key: str,
) -> None:
    """Restore loss scaling, reporting a deliberate resume without an active scaler.

    A CPU or bf16 resume can use an fp16 learner's weights and optimizer, but
    cannot continue its loss-scaling history. Missing legacy keys are handled
    by the caller; an enabled scaler still validates its saved state in torch.
    """
    if state and not scaler.is_enabled():
        warnings.warn(
            f"Checkpoint {checkpoint_key} is not restored because gradient scaling "
            "is disabled in the resumed learner (CPU, AMP off, or bf16).",
            stacklevel=2,
        )
        return
    scaler.load_state_dict(state)
