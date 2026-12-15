"""GAE via `torch._higher_order_ops.associative_scan` — affine composition.

GAE is affine in ``A``::

    A[t] = δ[t] + c[t] · A[t+1],   c[t] = γ·λ·(1 - dones_next[t])

Affine maps ``f(x) = a·x + b`` compose as ``(a, b) ∘ (a', b') = (a·a', a·b' + b)``
(read "apply ``(a', b')`` first, then ``(a, b)``"), which is associative. So
the per-timestep pair ``(c[t], δ[t])`` can be combined right-to-left under
that operator via an inclusive ``associative_scan(..., reverse=True)`` to
produce ``A[t]`` in O(log T) parallel depth — the legitimate ``torch.compile``
recipe that the unrolled ``for t in reversed(range(T))`` Python loop was
hiding.

The HOP is prototype API in torch 2.5 and requires CUDA codegen. Import is
lazy; non-CUDA tensors raise. See ``docs/notes/gae_warp_feasibility.md``
Round 2.2 for the bench comparison.
"""
from typing import Optional

import torch
import torch._dynamo
from torch import Tensor


_SCAN_AVAILABLE: Optional[bool] = None
_associative_scan = None


def _ensure_scan():
    global _SCAN_AVAILABLE, _associative_scan
    if _SCAN_AVAILABLE is False:
        raise ImportError(
            "torch._higher_order_ops.associative_scan is not available in "
            "this torch build"
        )
    if _associative_scan is not None:
        return
    try:
        from torch._higher_order_ops.associative_scan import associative_scan
    except ImportError as exc:
        _SCAN_AVAILABLE = False
        raise ImportError(
            "torch._higher_order_ops.associative_scan is not available in "
            f"this torch build ({torch.__version__})"
        ) from exc
    _associative_scan = associative_scan
    _SCAN_AVAILABLE = True


def _gae_combine(left, right):
    """Affine composition over (a, b) pairs.

    ``associative_scan`` follows the standard convention "left is the
    accumulator, right is the per-step input" in both forward and
    reverse modes (the only effect of ``reverse=True`` is the iteration
    direction along ``dim``). So with ``reverse=True``:

        left  = H_{k+1} = (a_{k+1}, b_{k+1})   # accumulated suffix
        right = input[k] = (c[k], δ[k])

    and we want ``H_k = g_k ∘ H_{k+1}`` where ``g_k(x) = c[k]·x + δ[k]``
    is applied LAST (outermost), giving::

        new_a = c[k] · a_{k+1}                  = right.a · left.a
        new_b = c[k] · b_{k+1} + δ[k]           = right.a · left.b + right.b

    so that ``A[k] = result[k].b``.

    Argument-order convention probed empirically against a non-commutative
    associative op; ``torch._higher_order_ops.associative_scan``'s docs
    don't specify the semantics explicitly.
    """
    a_L, b_L = left
    a_R, b_R = right
    return (a_R * a_L, a_R * b_L + b_R)


def compute_gae_scan(
    values: Tensor,
    rewards: Tensor,
    dones: Tensor,
    terminal_value: Tensor,
    terminal_done: Tensor,
    gamma: float,
    lam: float,
    truncated: Optional[Tensor] = None,
) -> tuple:
    """GAE-Lambda via a Blelloch ``associative_scan`` (parallel, O(log T) depth).

    Inputs match ``dex_rl.utils.returns.compute_gae``. Shapes are ``(T, N)``
    for time-major tensors and ``(N,)`` for the bootstrap tensors. The
    1-D ``(T,)`` single-env case is supported by adding a unit env axis.

    Requires CUDA tensors — torch's pointwise associative_scan only
    codegens for CUDA.
    """
    _ensure_scan()
    if not values.is_cuda:
        raise RuntimeError(
            "compute_gae_scan requires CUDA tensors (associative_scan "
            "only codegens for CUDA in pointwise mode)"
        )

    squeeze = False
    if values.dim() == 1:
        values = values.unsqueeze(1)
        rewards = rewards.unsqueeze(1)
        dones = dones.unsqueeze(1)
        if truncated is not None:
            truncated = truncated.unsqueeze(1)
        if terminal_value.dim() == 0:
            terminal_value = terminal_value.reshape(1)
            terminal_done = terminal_done.reshape(1)
        squeeze = True

    # Build the "next" tensors: values shifted by one with the bootstrap
    # in the last slot. Matches the per-step semantics inside the Triton
    # kernel exactly so the scan path is comparable.
    values_next = torch.empty_like(values)
    values_next[:-1] = values[1:]
    values_next[-1] = terminal_value

    dones_next = torch.empty_like(dones)
    dones_next[:-1] = dones[1:]
    dones_next[-1] = terminal_done

    nonterm = 1.0 - dones_next

    if truncated is not None:
        rewards_eff = rewards + gamma * values * truncated
    else:
        rewards_eff = rewards

    delta = rewards_eff + gamma * values_next * nonterm - values
    c = gamma * lam * nonterm

    c = c.contiguous()
    delta = delta.contiguous()

    # Pin both dims static. torch's automatic dynamic shapes recompiles the
    # combine_fn with symbolic int sizes after a couple of distinct (T, N)
    # shapes, which trips a tracing bug in the prototype associative_scan HOP
    # ("forward() missing 1 required positional argument: 's0'"). GAE is always
    # called with concrete shapes, so per-shape static recompiles (as the
    # Triton/Warp kernels already do) are correct and cheap.
    torch._dynamo.mark_static(c, 0)
    torch._dynamo.mark_static(c, 1)
    torch._dynamo.mark_static(delta, 0)
    torch._dynamo.mark_static(delta, 1)

    a, b = _associative_scan(_gae_combine, (c, delta), dim=0, reverse=True)
    advs = b
    returns = advs + values
    if squeeze:
        advs = advs.squeeze(1)
        returns = returns.squeeze(1)
    return advs, returns
