"""Triton-accelerated GAE — tiled and scalar variants.

Two one-worker-per-env reverse-scan kernels share this module:

- :func:`compute_gae_triton` (**tiled**) — each Triton program processes
  ``BLOCK_N`` envs at once via ``tl.arange`` vectorized loads/stores. Adjacent
  envs land in adjacent SIMT lanes, so each warp's cache-line request returns
  ``BLOCK_N * dtype_size`` useful bytes. This is the production-grade variant.

- :func:`compute_gae_triton_scalar` (**scalar**) — one program per env (grid
  ``(N,)``) with scalar ``tl.load`` / ``tl.store``. All lanes of a warp
  broadcast-read the same address, so HBM transactions return only one useful
  element per request. Kept as the frozen scalar reference so the bench can
  show scalar-vs-tiled side by side. **Do not alter the scalar load pattern**
  — change the tiled variant instead.

Both kernels handle truncation in-kernel via a ``USE_TRUNC: tl.constexpr``
flag (the JIT produces trunc / no-trunc specializations from one body), and
share the host-side input-prep / finalize machinery below.

Triton is an optional dependency; import is deferred until first call.
"""
from typing import Optional

import torch
from torch import Tensor


_TRITON_AVAILABLE: Optional[bool] = None
_tiled_kernel = None
_scalar_kernel = None
_scan_kernel = None

DEFAULT_BLOCK_N = 256


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _ensure_triton():
    """Compile every kernel on first call; raise if Triton is missing."""
    global _TRITON_AVAILABLE, _tiled_kernel, _scalar_kernel, _scan_kernel
    if _TRITON_AVAILABLE is False:
        raise ImportError(
            "triton is not installed; install with `pip install triton` "
            "or `pip install -e .[bench]`"
        )
    if _tiled_kernel is not None:
        return

    try:
        import triton
        import triton.language as tl
    except ImportError as exc:
        _TRITON_AVAILABLE = False
        raise ImportError(
            "triton is not installed; install with `pip install triton` "
            "or `pip install -e .[bench]`"
        ) from exc

    # @triton.jit resolves names (e.g. `tl.constexpr` in annotations) via
    # the decorated function's __globals__, not its closure cells. Inject
    # the lazy-imported modules into module globals so the AST walker
    # finds them.
    globals()["triton"] = triton
    globals()["tl"] = tl

    @triton.jit
    def _gae_kernel_tiled(
        rewards_ptr,
        values_ptr,
        dones_ptr,
        truncated_ptr,
        terminal_value_ptr,
        terminal_done_ptr,
        advs_ptr,
        gamma,
        lam,
        horizon: tl.constexpr,
        num_envs: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_TRUNC: tl.constexpr,
    ):
        pid = tl.program_id(0)
        env_offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = env_offs < num_envs

        last_val = tl.load(terminal_value_ptr + env_offs, mask=mask, other=0.0)
        last_done = tl.load(terminal_done_ptr + env_offs, mask=mask, other=0.0)
        lastgaelam = tl.zeros([BLOCK_N], dtype=tl.float32)

        for t_fwd in range(horizon):
            t = horizon - 1 - t_fwd
            rv_offset = t * num_envs + env_offs

            reward_t = tl.load(rewards_ptr + rv_offset, mask=mask, other=0.0)
            value_t = tl.load(values_ptr + rv_offset, mask=mask, other=0.0)

            if USE_TRUNC:
                trunc_t = tl.load(truncated_ptr + rv_offset, mask=mask, other=0.0)
                reward_t = reward_t + gamma * value_t * trunc_t

            if t == horizon - 1:
                nextvalue = last_val
                nextnonterminal = 1.0 - last_done
            else:
                next_offset = (t + 1) * num_envs + env_offs
                nextvalue = tl.load(values_ptr + next_offset, mask=mask, other=0.0)
                nextnonterminal = 1.0 - tl.load(
                    dones_ptr + next_offset, mask=mask, other=0.0
                )

            delta = reward_t + gamma * nextvalue * nextnonterminal - value_t
            lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
            tl.store(advs_ptr + rv_offset, lastgaelam, mask=mask)

    @triton.jit
    def _gae_kernel_scalar(
        rewards_ptr,
        values_ptr,
        dones_ptr,
        truncated_ptr,
        terminal_value_ptr,
        terminal_done_ptr,
        advs_ptr,
        gamma,
        lam,
        horizon: tl.constexpr,
        num_envs: tl.constexpr,
        USE_TRUNC: tl.constexpr,
    ):
        env_idx = tl.program_id(0)
        if env_idx >= num_envs:
            return

        last_val = tl.load(terminal_value_ptr + env_idx)
        last_done = tl.load(terminal_done_ptr + env_idx)
        lastgaelam = 0.0

        for t_fwd in range(horizon):
            t = horizon - 1 - t_fwd
            rv_offset = t * num_envs + env_idx

            reward_t = tl.load(rewards_ptr + rv_offset)
            value_t = tl.load(values_ptr + rv_offset)

            if USE_TRUNC:
                trunc_t = tl.load(truncated_ptr + rv_offset)
                reward_t = reward_t + gamma * value_t * trunc_t

            if t == horizon - 1:
                nextvalue = last_val
                nextnonterminal = 1.0 - last_done
            else:
                next_offset = (t + 1) * num_envs + env_idx
                nextvalue = tl.load(values_ptr + next_offset)
                nextnonterminal = 1.0 - tl.load(dones_ptr + next_offset)

            delta = reward_t + gamma * nextvalue * nextnonterminal - value_t
            lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
            tl.store(advs_ptr + rv_offset, lastgaelam)

    @triton.jit
    def _affine_compose(l_a, l_b, r_a, r_b):
        # Affine composition (a,b)∘(a',b') = (a·a', a·b' + b), "apply the
        # left-hand map first, then the right-hand one". Matching the
        # torch_scan convention: the RIGHT operand is the lower-index input
        # element e[i]=(c[i],δ[i]) (applied last / outermost), the LEFT operand
        # is the accumulated suffix H_{i+1}, so:
        #   out_a = c[i]·a_suffix          = r_a · l_a
        #   out_b = c[i]·b_suffix + δ[i]   = r_a · l_b + r_b
        # giving A[i] = out_b. (Operand order verified against the eager
        # baseline by the correctness gate.)
        return r_a * l_a, r_a * l_b + r_b

    # @triton.jit resolves the combine_fn passed to tl.associative_scan via the
    # scan kernel's __globals__ (not its closure), same as tl/triton above.
    globals()["_affine_compose"] = _affine_compose

    @triton.jit
    def _gae_kernel_scan(
        rewards_ptr,
        values_ptr,
        dones_ptr,
        truncated_ptr,
        terminal_value_ptr,
        terminal_done_ptr,
        advs_ptr,
        gamma,
        lam,
        horizon: tl.constexpr,
        num_envs: tl.constexpr,
        BLOCK_T: tl.constexpr,
        USE_TRUNC: tl.constexpr,
    ):
        # One program per env (scalar in the env axis — not tiled across envs);
        # the whole (T,) column is loaded as a [BLOCK_T] vector and the reverse
        # recurrence is evaluated with an in-kernel parallel scan over time.
        env = tl.program_id(0)
        if env >= num_envs:
            return

        t = tl.arange(0, BLOCK_T)
        live = t < horizon
        offs = t * num_envs + env

        value_t = tl.load(values_ptr + offs, mask=live, other=0.0)
        reward_t = tl.load(rewards_ptr + offs, mask=live, other=0.0)
        if USE_TRUNC:
            trunc_t = tl.load(truncated_ptr + offs, mask=live, other=0.0)
            reward_t = reward_t + gamma * value_t * trunc_t

        # next value / next-nonterminal, with the bootstrap in the last live slot
        is_last = t == (horizon - 1)
        next_offs = (t + 1) * num_envs + env
        next_live = t < (horizon - 1)
        nv_loaded = tl.load(values_ptr + next_offs, mask=next_live, other=0.0)
        nd_loaded = tl.load(dones_ptr + next_offs, mask=next_live, other=0.0)
        term_v = tl.load(terminal_value_ptr + env)
        term_d = tl.load(terminal_done_ptr + env)
        nextvalue = tl.where(is_last, term_v, nv_loaded)
        next_done = tl.where(is_last, term_d, nd_loaded)
        nextnonterminal = 1.0 - next_done

        delta = reward_t + gamma * nextvalue * nextnonterminal - value_t
        c = gamma * lam * nextnonterminal

        # Pad the [horizon, BLOCK_T) tail with the affine identity (a=1, b=0)
        # so it is a no-op under composition; scan needs a power-of-two length.
        c = tl.where(live, c, 1.0)
        delta = tl.where(live, delta, 0.0)

        _, adv = tl.associative_scan((c, delta), 0, _affine_compose, reverse=True)
        tl.store(advs_ptr + offs, adv, mask=live)

    _tiled_kernel = _gae_kernel_tiled
    _scalar_kernel = _gae_kernel_scalar
    _scan_kernel = _gae_kernel_scan
    _TRITON_AVAILABLE = True


def _as_contig_float(x: Tensor, ref_dtype: torch.dtype) -> Tensor:
    """Ensure 1-D-style contiguous layout and a float dtype the kernel can load."""
    if x.dtype != ref_dtype:
        x = x.to(ref_dtype)
    return x.contiguous()


def _prepare(name, values, rewards, dones, terminal_value, terminal_done, truncated):
    """Shared host-side prep for both Triton variants.

    Validates the device, adds a unit env axis for the 1-D ``(T,)`` case,
    makes every input contiguous in the value dtype, allocates the output,
    and resolves the truncation placeholder. Returns the contiguous tensors
    plus the launch parameters the wrappers need.

    When ``truncated`` is ``None`` the ``USE_TRUNC=False`` specialization
    compiles the trunc branch out, so we pass ``values_c`` as a placeholder
    pointer that is never dereferenced.
    """
    if not values.is_cuda:
        raise RuntimeError(f"{name} requires CUDA tensors")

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

    T, N = values.shape
    dtype = values.dtype

    values_c = _as_contig_float(values, dtype)
    rewards_c = _as_contig_float(rewards, dtype)
    dones_c = _as_contig_float(dones, dtype)
    term_v_c = _as_contig_float(terminal_value, dtype)
    term_d_c = _as_contig_float(terminal_done, dtype)
    advs = torch.empty_like(values_c)

    use_trunc = truncated is not None
    trunc_ptr = _as_contig_float(truncated, dtype) if use_trunc else values_c

    return (values_c, rewards_c, dones_c, term_v_c, term_d_c,
            advs, trunc_ptr, use_trunc, squeeze, T, N)


def _finalize(advs: Tensor, values_c: Tensor, squeeze: bool) -> tuple:
    """Add values back to get returns and drop the unit env axis if added."""
    returns = advs + values_c
    if squeeze:
        advs = advs.squeeze(1)
        returns = returns.squeeze(1)
    return advs, returns


def compute_gae_triton(
    values: Tensor,
    rewards: Tensor,
    dones: Tensor,
    terminal_value: Tensor,
    terminal_done: Tensor,
    gamma: float,
    lam: float,
    truncated: Optional[Tensor] = None,
    block_n: int = DEFAULT_BLOCK_N,
) -> tuple:
    """GAE-Lambda via a single tiled Triton kernel launch.

    Inputs match ``dex_rl.utils.returns.compute_gae``. Shapes are ``(T, N)``
    for time-major tensors and ``(N,)`` for the bootstrap tensors. The
    1-D ``(T,)`` single-env case is supported by adding a unit env axis.

    Each Triton program covers ``block_n`` envs; pick a power of 2 that
    keeps register pressure reasonable for the target SM.
    """
    _ensure_triton()
    (values_c, rewards_c, dones_c, term_v_c, term_d_c,
     advs, trunc_ptr, use_trunc, squeeze, T, N) = _prepare(
        "compute_gae_triton", values, rewards, dones,
        terminal_value, terminal_done, truncated,
    )

    # triton requires a power-of-two BLOCK_N for tl.arange.
    block_n = max(1, int(block_n))
    if block_n & (block_n - 1):
        raise ValueError(f"block_n must be a power of 2, got {block_n}")

    grid = (triton.cdiv(N, block_n),)
    _tiled_kernel[grid](
        rewards_c,
        values_c,
        dones_c,
        trunc_ptr,
        term_v_c,
        term_d_c,
        advs,
        float(gamma),
        float(lam),
        T,
        N,
        block_n,
        use_trunc,
    )

    return _finalize(advs, values_c, squeeze)


def compute_gae_triton_scalar(
    values: Tensor,
    rewards: Tensor,
    dones: Tensor,
    terminal_value: Tensor,
    terminal_done: Tensor,
    gamma: float,
    lam: float,
    truncated: Optional[Tensor] = None,
) -> tuple:
    """GAE-Lambda via a single Triton kernel launch (scalar, one program per env).

    Inputs match ``dex_rl.utils.returns.compute_gae``. Shapes are ``(T, N)``
    for time-major tensors and ``(N,)`` for the bootstrap tensors. The
    1-D ``(T,)`` single-env case is supported by adding a unit env axis.
    """
    _ensure_triton()
    (values_c, rewards_c, dones_c, term_v_c, term_d_c,
     advs, trunc_ptr, use_trunc, squeeze, T, N) = _prepare(
        "compute_gae_triton_scalar", values, rewards, dones,
        terminal_value, terminal_done, truncated,
    )

    grid = (N,)
    _scalar_kernel[grid](
        rewards_c,
        values_c,
        dones_c,
        trunc_ptr,
        term_v_c,
        term_d_c,
        advs,
        float(gamma),
        float(lam),
        T,
        N,
        use_trunc,
    )

    return _finalize(advs, values_c, squeeze)


def compute_gae_triton_scan(
    values: Tensor,
    rewards: Tensor,
    dones: Tensor,
    terminal_value: Tensor,
    terminal_done: Tensor,
    gamma: float,
    lam: float,
    truncated: Optional[Tensor] = None,
) -> tuple:
    """GAE-Lambda via an in-kernel parallel scan over time (Triton).

    One program per env (scalar in the env axis); each program loads its
    ``(T,)`` column and runs ``tl.associative_scan`` over the affine
    ``(c, δ)`` recurrence with ``reverse=True`` — the kernel-resident analog of
    the ``torch._higher_order_ops.associative_scan`` ``scan`` impl, without the
    per-level HBM round-trips. Inputs match ``compute_gae``; the time axis is
    padded to a power of two with the affine identity.
    """
    _ensure_triton()
    (values_c, rewards_c, dones_c, term_v_c, term_d_c,
     advs, trunc_ptr, use_trunc, squeeze, T, N) = _prepare(
        "compute_gae_triton_scan", values, rewards, dones,
        terminal_value, terminal_done, truncated,
    )

    block_t = _next_pow2(T)
    grid = (N,)
    _scan_kernel[grid](
        rewards_c,
        values_c,
        dones_c,
        trunc_ptr,
        term_v_c,
        term_d_c,
        advs,
        float(gamma),
        float(lam),
        T,
        N,
        block_t,
        use_trunc,
    )

    return _finalize(advs, values_c, squeeze)
