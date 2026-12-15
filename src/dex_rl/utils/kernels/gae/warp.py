"""NVIDIA Warp GAE kernels — fp32 + fp16, per-env and tiled variants.

Two one-worker-per-reverse-scan kernels share this module, mirroring the
tiled/scalar split in ``triton.py``:

- :func:`compute_gae_warp` (**per-env**) — ``wp.launch(dim=N)``: one Warp
  thread per env. Adjacent ``wp.tid()`` values land in adjacent SIMT lanes,
  so the per-env access is already coalesced (this is why Warp never had the
  scalar-Triton broadcast-read problem). One ``lastgaelam`` scalar per thread.

- :func:`compute_gae_warp_tiled` (**tiled**) — ``wp.launch(dim=ceil(N/TILE_N))``:
  each worker processes ``TILE_N`` envs, carrying a ``wp.vec(length=TILE_N)``
  register accumulator — the direct analog of the tiled Triton kernel's
  ``lastgaelam = tl.zeros([BLOCK_N])``. Slot ``s`` of worker ``w`` maps to env
  ``s * num_workers + w`` so that, at every step, the warp's active lanes still
  touch a contiguous run of envs (coalescing preserved).

  **Empirical result (RTX 6000 Ada, 2026-06-08): tiling does NOT help Warp — it
  hurts, monotonically with ``tile_n``** (per-env 1.00× → tile_n=2 0.92× →
  tile_n=4 0.53× → tile_n=8 0.32× → tile_n=16 0.10× at T=128,N=65536). This is
  the mirror image of Triton, where tiling won ~7.5×. The reason: Triton's
  *scalar* kernel was slow because all 32 lanes broadcast-read the same address
  (uncoalesced), and tiling fixed that. Warp's per-env ``wp.launch(dim=N)`` was
  already coalesced (adjacent ``tid`` → adjacent envs), so there is no coalescing
  deficit to recover; coarsening only shrinks the launch grid (lower occupancy)
  and inflates per-thread register pressure (the ``TILE_N``-wide ``lastgaelam``
  vector), which spills past ~tile_n=8. The kernel is kept as a documented A/B
  negative result — the per-env :func:`compute_gae_warp` is the one to use.

Truncation is handled in-kernel via a runtime ``use_truncated`` int32 flag; the
caller passes a placeholder array when no correction applies, so a single launch
covers both branches.

Warp supports ``wp.float32`` and ``wp.float16`` but not ``wp.bfloat16`` — bf16
inputs are not handled by this module; callers should pick tiled Triton for bf16.

Warp is an optional dependency; import is deferred until first call.
"""
from typing import Optional

import torch
from torch import Tensor


_WARP_READY: Optional[bool] = None
_KERNELS: dict = {}  # torch.dtype -> @wp.kernel callable (per-env)
_TILED_KERNELS: dict = {}  # (torch.dtype, tile_n) -> @wp.kernel callable
_SCAN_KERNELS: dict = {}  # (torch.dtype, block_t) -> @wp.kernel callable


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p

# Default envs-per-worker for the tiled kernel. Unlike Triton's BLOCK_N this
# need not be a power of two (no ``tl.arange``); a small value keeps the
# unrolled inner loop and the register accumulator vector cheap.
DEFAULT_TILE_N = 8


# ----------------------------------------------------------------------
# Public dtype map. fp16 is supported because Warp 1.6.1 ships wp.float16.
# bf16 is *not* supported — Warp 1.6.1 does not expose wp.bfloat16.
# ----------------------------------------------------------------------
_SUPPORTED_DTYPES = (torch.float32, torch.float16)


def _ensure_warp():
    """Compile Warp kernels for every supported dtype on first call."""
    global _WARP_READY, _KERNELS
    if _WARP_READY is False:
        raise ImportError(
            "nvidia-warp is not installed; install with `pip install warp-lang`"
        )
    if _KERNELS:
        return

    try:
        import warp as wp
    except ImportError as exc:
        _WARP_READY = False
        raise ImportError(
            "nvidia-warp is not installed; install with `pip install warp-lang`"
        ) from exc

    wp.init()

    @wp.kernel
    def gae_kernel_fp32(
        values: wp.array2d(dtype=wp.float32),
        rewards: wp.array2d(dtype=wp.float32),
        dones: wp.array2d(dtype=wp.float32),
        truncated: wp.array2d(dtype=wp.float32),
        terminal_value: wp.array(dtype=wp.float32),
        terminal_done: wp.array(dtype=wp.float32),
        gamma: wp.float32,
        lam: wp.float32,
        horizon: wp.int32,
        use_truncated: wp.int32,
        advs: wp.array2d(dtype=wp.float32),
    ):
        env = wp.tid()
        last_val = terminal_value[env]
        last_done = terminal_done[env]
        lastgaelam = wp.float32(0.0)

        for t_fwd in range(horizon):
            t = horizon - 1 - t_fwd
            value_t = values[t, env]
            reward_t = rewards[t, env]

            if use_truncated == 1:
                reward_t = reward_t + gamma * value_t * truncated[t, env]

            if t == horizon - 1:
                nextvalue = last_val
                nextnonterminal = wp.float32(1.0) - last_done
            else:
                nextvalue = values[t + 1, env]
                nextnonterminal = wp.float32(1.0) - dones[t + 1, env]

            delta = reward_t + gamma * nextvalue * nextnonterminal - value_t
            lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
            advs[t, env] = lastgaelam

    @wp.kernel
    def gae_kernel_fp16(
        values: wp.array2d(dtype=wp.float16),
        rewards: wp.array2d(dtype=wp.float16),
        dones: wp.array2d(dtype=wp.float16),
        truncated: wp.array2d(dtype=wp.float16),
        terminal_value: wp.array(dtype=wp.float16),
        terminal_done: wp.array(dtype=wp.float16),
        gamma: wp.float32,
        lam: wp.float32,
        horizon: wp.int32,
        use_truncated: wp.int32,
        advs: wp.array2d(dtype=wp.float16),
    ):
        # Math is done in fp32 (reverse-cumulative reductions are
        # mantissa-sensitive); loads are upcast on read, the final
        # advantage is downcast back to fp16 on store.
        env = wp.tid()
        last_val = wp.float32(terminal_value[env])
        last_done = wp.float32(terminal_done[env])
        lastgaelam = wp.float32(0.0)

        for t_fwd in range(horizon):
            t = horizon - 1 - t_fwd
            value_t = wp.float32(values[t, env])
            reward_t = wp.float32(rewards[t, env])

            if use_truncated == 1:
                trunc_t = wp.float32(truncated[t, env])
                reward_t = reward_t + gamma * value_t * trunc_t

            if t == horizon - 1:
                nextvalue = last_val
                nextnonterminal = wp.float32(1.0) - last_done
            else:
                nextvalue = wp.float32(values[t + 1, env])
                nextnonterminal = wp.float32(1.0) - wp.float32(dones[t + 1, env])

            delta = reward_t + gamma * nextvalue * nextnonterminal - value_t
            lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
            advs[t, env] = wp.float16(lastgaelam)

    _KERNELS = {
        torch.float32: gae_kernel_fp32,
        torch.float16: gae_kernel_fp16,
    }
    _WARP_READY = True


def _ensure_warp_tiled(tile_n: int):
    """Compile the tiled kernels for ``tile_n`` (both dtypes) on first use.

    Kernels are cached per ``(dtype, tile_n)`` because ``tile_n`` is baked into
    the kernel: it sets the length of the ``lastgaelam`` accumulator vector and
    the (compile-time-unrolled) inner slot loop.
    """
    _ensure_warp()  # imports warp, builds per-env kernels, sets _WARP_READY
    import warp as wp

    if all((dt, tile_n) in _TILED_KERNELS for dt in _SUPPORTED_DTYPES):
        return

    # Accumulators are always fp32 (reverse-cumulative reductions are
    # mantissa-sensitive); fp16 loads upcast on read, stores downcast.
    vecT = wp.types.vector(length=tile_n, dtype=wp.float32)

    def _build(wp_dtype):
        @wp.kernel
        def gae_kernel_tiled(
            values: wp.array2d(dtype=wp_dtype),
            rewards: wp.array2d(dtype=wp_dtype),
            dones: wp.array2d(dtype=wp_dtype),
            truncated: wp.array2d(dtype=wp_dtype),
            terminal_value: wp.array(dtype=wp_dtype),
            terminal_done: wp.array(dtype=wp_dtype),
            gamma: wp.float32,
            lam: wp.float32,
            horizon: wp.int32,
            num_envs: wp.int32,
            num_workers: wp.int32,
            use_truncated: wp.int32,
            advs: wp.array2d(dtype=wp_dtype),
        ):
            w = wp.tid()
            lastgaelam = vecT()
            # Slot s of worker w owns env (s * num_workers + w); this strided
            # layout keeps the warp's lanes contiguous in env at every step.
            for s in range(tile_n):
                lastgaelam[s] = wp.float32(0.0)

            for t_fwd in range(horizon):
                t = horizon - 1 - t_fwd
                for s in range(tile_n):
                    env = s * num_workers + w
                    if env < num_envs:
                        value_t = wp.float32(values[t, env])
                        reward_t = wp.float32(rewards[t, env])

                        if use_truncated == 1:
                            reward_t = reward_t + gamma * value_t * wp.float32(
                                truncated[t, env]
                            )

                        if t == horizon - 1:
                            nextvalue = wp.float32(terminal_value[env])
                            nextnonterminal = wp.float32(1.0) - wp.float32(
                                terminal_done[env]
                            )
                        else:
                            nextvalue = wp.float32(values[t + 1, env])
                            nextnonterminal = wp.float32(1.0) - wp.float32(
                                dones[t + 1, env]
                            )

                        delta = reward_t + gamma * nextvalue * nextnonterminal - value_t
                        lastgaelam[s] = delta + gamma * lam * nextnonterminal * lastgaelam[s]
                        advs[t, env] = wp_dtype(lastgaelam[s])

        return gae_kernel_tiled

    _TILED_KERNELS[(torch.float32, tile_n)] = _build(wp.float32)
    _TILED_KERNELS[(torch.float16, tile_n)] = _build(wp.float16)


def _ensure_warp_scan(block_t: int):
    """Compile the per-env parallel-scan kernels for ``block_t`` (both dtypes).

    Warp 1.14 exposes no cooperative scan primitive, so the parallel-scan
    *algorithm* (Hillis-Steele doubling) is run by a single thread per env over
    its ``block_t``-wide ``(c, δ)`` register vectors — a faithful kernel analog
    of the ``scan`` impl, kept scalar (one worker per env, not tiled). ``block_t``
    is baked in because it sizes the accumulator vectors and the pass count.
    """
    _ensure_warp()
    import warp as wp

    if all((dt, block_t) in _SCAN_KERNELS for dt in _SUPPORTED_DTYPES):
        return

    num_passes = max(0, _next_pow2(block_t).bit_length() - 1)  # log2(block_t)
    vecT = wp.types.vector(length=block_t, dtype=wp.float32)

    def _build(wp_dtype):
        @wp.kernel
        def gae_kernel_scan(
            values: wp.array2d(dtype=wp_dtype),
            rewards: wp.array2d(dtype=wp_dtype),
            dones: wp.array2d(dtype=wp_dtype),
            truncated: wp.array2d(dtype=wp_dtype),
            terminal_value: wp.array(dtype=wp_dtype),
            terminal_done: wp.array(dtype=wp_dtype),
            gamma: wp.float32,
            lam: wp.float32,
            horizon: wp.int32,
            num_envs: wp.int32,
            use_truncated: wp.int32,
            advs: wp.array2d(dtype=wp_dtype),
        ):
            w = wp.tid()
            if w < num_envs:
                cc = vecT()
                dd = vecT()
                # Build affine pairs (c[t], δ[t]); pad the [horizon, block_t)
                # tail with the identity (1, 0) so it is a scan no-op.
                for t in range(block_t):
                    if t < horizon:
                        value_t = wp.float32(values[t, w])
                        reward_t = wp.float32(rewards[t, w])
                        if use_truncated == 1:
                            reward_t = reward_t + gamma * value_t * wp.float32(
                                truncated[t, w]
                            )
                        if t == horizon - 1:
                            nextvalue = wp.float32(terminal_value[w])
                            nnt = wp.float32(1.0) - wp.float32(terminal_done[w])
                        else:
                            nextvalue = wp.float32(values[t + 1, w])
                            nnt = wp.float32(1.0) - wp.float32(dones[t + 1, w])
                        cc[t] = gamma * lam * nnt
                        dd[t] = reward_t + gamma * nextvalue * nnt - value_t
                    else:
                        cc[t] = wp.float32(1.0)
                        dd[t] = wp.float32(0.0)

                # Hillis-Steele reverse inclusive scan over the affine monoid:
                # result[i] = e[i] ∘ e[i+1] ∘ … with e[i] applied outermost, so
                # A[i] = result[i].b. Snapshot each pass (double-buffer) so a
                # write doesn't clobber a neighbor still to be read this pass.
                tc = vecT()
                td = vecT()
                offset = wp.int32(1)
                for _p in range(num_passes):
                    for i in range(block_t):
                        tc[i] = cc[i]
                        td[i] = dd[i]
                    for i in range(block_t):
                        j = i + offset
                        if j < block_t:
                            # compose(left=e[i] outer, right=suffix[j])
                            cc[i] = tc[i] * tc[j]
                            dd[i] = tc[i] * td[j] + td[i]
                    offset = offset * wp.int32(2)

                for t in range(block_t):
                    if t < horizon:
                        advs[t, w] = wp_dtype(dd[t])

        return gae_kernel_scan

    _SCAN_KERNELS[(torch.float32, block_t)] = _build(wp.float32)
    _SCAN_KERNELS[(torch.float16, block_t)] = _build(wp.float16)


def _to_wp(x: Tensor):
    """Wrap a contiguous CUDA tensor as a Warp array preserving dtype."""
    import warp as wp

    if not x.is_contiguous():
        x = x.contiguous()
    return wp.from_torch(x)


def compute_gae_warp(
    values: Tensor,
    rewards: Tensor,
    dones: Tensor,
    terminal_value: Tensor,
    terminal_done: Tensor,
    gamma: float,
    lam: float,
    truncated: Optional[Tensor] = None,
) -> tuple:
    """GAE-Lambda via a single Warp kernel launch.

    Supported dtypes: ``torch.float32``, ``torch.float16``. Other dtypes
    raise ``RuntimeError`` — pick a different impl (tiled Triton handles
    bf16 natively).
    """
    _ensure_warp()
    import warp as wp

    if not values.is_cuda:
        raise RuntimeError("compute_gae_warp requires CUDA tensors")
    if values.dtype not in _SUPPORTED_DTYPES:
        raise RuntimeError(
            f"compute_gae_warp does not support {values.dtype}; "
            f"supported dtypes are {_SUPPORTED_DTYPES}"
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

    T, N = values.shape
    dtype = values.dtype
    advs_t = torch.empty_like(values)

    values_w = _to_wp(values)
    rewards_w = _to_wp(rewards)
    dones_w = _to_wp(dones)
    term_v_w = _to_wp(terminal_value)
    term_d_w = _to_wp(terminal_done)
    advs_w = wp.from_torch(advs_t)

    # When truncation isn't provided, the kernel's ``use_truncated == 1``
    # branch never executes — so the truncated array is unused. We pass
    # ``values_w`` again as a placeholder (any same-dtype Warp array works)
    # to avoid allocating + initializing a redundant (T, N) zero tensor.
    if truncated is None:
        trunc_w = values_w
        use_trunc_flag = 0
    else:
        trunc_t = truncated.to(dtype) if truncated.dtype != dtype else truncated
        trunc_w = _to_wp(trunc_t)
        use_trunc_flag = 1

    wp.launch(
        kernel=_KERNELS[dtype],
        dim=N,
        inputs=[
            values_w,
            rewards_w,
            dones_w,
            trunc_w,
            term_v_w,
            term_d_w,
            float(gamma),
            float(lam),
            int(T),
            int(use_trunc_flag),
        ],
        outputs=[advs_w],
        device=values_w.device,
    )

    advs = advs_t
    returns = advs + values
    if squeeze:
        advs = advs.squeeze(1)
        returns = returns.squeeze(1)
    return advs, returns


def compute_gae_warp_tiled(
    values: Tensor,
    rewards: Tensor,
    dones: Tensor,
    terminal_value: Tensor,
    terminal_done: Tensor,
    gamma: float,
    lam: float,
    truncated: Optional[Tensor] = None,
    tile_n: int = DEFAULT_TILE_N,
) -> tuple:
    """GAE-Lambda via a single tiled (thread-coarsened) Warp kernel launch.

    Inputs match ``dex_rl.utils.returns.compute_gae``. Each worker processes
    ``tile_n`` envs, so the launch grid is ``ceil(N / tile_n)`` workers instead
    of ``N`` threads. Supported dtypes: ``torch.float32``, ``torch.float16``
    (bf16 raises — use tiled Triton). ``tile_n`` may be any positive int.
    """
    if not values.is_cuda:
        raise RuntimeError("compute_gae_warp_tiled requires CUDA tensors")
    if values.dtype not in _SUPPORTED_DTYPES:
        raise RuntimeError(
            f"compute_gae_warp_tiled does not support {values.dtype}; "
            f"supported dtypes are {_SUPPORTED_DTYPES}"
        )

    tile_n = max(1, int(tile_n))
    _ensure_warp_tiled(tile_n)
    import warp as wp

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
    advs_t = torch.empty_like(values)
    num_workers = (N + tile_n - 1) // tile_n

    values_w = _to_wp(values)
    rewards_w = _to_wp(rewards)
    dones_w = _to_wp(dones)
    term_v_w = _to_wp(terminal_value)
    term_d_w = _to_wp(terminal_done)
    advs_w = wp.from_torch(advs_t)

    # Same placeholder trick as the per-env kernel: when no truncation applies
    # the ``use_truncated == 1`` branch is never taken, so any same-dtype array
    # is a safe never-dereferenced pointer.
    if truncated is None:
        trunc_w = values_w
        use_trunc_flag = 0
    else:
        trunc_t = truncated.to(dtype) if truncated.dtype != dtype else truncated
        trunc_w = _to_wp(trunc_t)
        use_trunc_flag = 1

    wp.launch(
        kernel=_TILED_KERNELS[(dtype, tile_n)],
        dim=num_workers,
        inputs=[
            values_w,
            rewards_w,
            dones_w,
            trunc_w,
            term_v_w,
            term_d_w,
            float(gamma),
            float(lam),
            int(T),
            int(N),
            int(num_workers),
            int(use_trunc_flag),
        ],
        outputs=[advs_w],
        device=values_w.device,
    )

    advs = advs_t
    returns = advs + values
    if squeeze:
        advs = advs.squeeze(1)
        returns = returns.squeeze(1)
    return advs, returns


def compute_gae_warp_scan(
    values: Tensor,
    rewards: Tensor,
    dones: Tensor,
    terminal_value: Tensor,
    terminal_done: Tensor,
    gamma: float,
    lam: float,
    truncated: Optional[Tensor] = None,
) -> tuple:
    """GAE-Lambda via a per-env parallel scan over time (Warp).

    One thread per env (scalar in the env axis, not tiled); each thread runs a
    Hillis-Steele reverse scan over the affine ``(c, δ)`` recurrence in
    ``block_t = next_pow2(T)``-wide register vectors. Warp has no cooperative
    scan primitive, so the parallel-scan algorithm is executed single-threaded
    per env — see :func:`_ensure_warp_scan`. Supported dtypes: fp32, fp16.
    """
    if not values.is_cuda:
        raise RuntimeError("compute_gae_warp_scan requires CUDA tensors")
    if values.dtype not in _SUPPORTED_DTYPES:
        raise RuntimeError(
            f"compute_gae_warp_scan does not support {values.dtype}; "
            f"supported dtypes are {_SUPPORTED_DTYPES}"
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

    T, N = values.shape
    dtype = values.dtype
    block_t = _next_pow2(T)
    _ensure_warp_scan(block_t)
    import warp as wp

    advs_t = torch.empty_like(values)

    values_w = _to_wp(values)
    rewards_w = _to_wp(rewards)
    dones_w = _to_wp(dones)
    term_v_w = _to_wp(terminal_value)
    term_d_w = _to_wp(terminal_done)
    advs_w = wp.from_torch(advs_t)

    if truncated is None:
        trunc_w = values_w
        use_trunc_flag = 0
    else:
        trunc_t = truncated.to(dtype) if truncated.dtype != dtype else truncated
        trunc_w = _to_wp(trunc_t)
        use_trunc_flag = 1

    wp.launch(
        kernel=_SCAN_KERNELS[(dtype, block_t)],
        dim=N,
        inputs=[
            values_w,
            rewards_w,
            dones_w,
            trunc_w,
            term_v_w,
            term_d_w,
            float(gamma),
            float(lam),
            int(T),
            int(N),
            int(use_trunc_flag),
        ],
        outputs=[advs_w],
        device=values_w.device,
    )

    advs = advs_t
    returns = advs + values
    if squeeze:
        advs = advs.squeeze(1)
        returns = returns.squeeze(1)
    return advs, returns
