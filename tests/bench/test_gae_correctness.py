"""Correctness gate for the GAE benchmark harness.

The perf sweep at ``tests/bench/test_gae_perf.py`` reports numbers but
never asserts — performance depends on the device. This file is
where numerical agreement with the baseline ``compute_gae`` is
asserted, so that any kernel implementation (Triton, Warp, torch.compile)
caught misbehaving fails CI.

Triton and Warp cases automatically skip when CUDA, the package, or
the supported dtype isn't available — the file therefore passes
cleanly on CPU-only machines too.
"""
from __future__ import annotations

import pytest
import torch

from dex_rl.utils.returns import compute_gae


GAMMA = 0.99
LAM = 0.95
ATOL = 1e-5
RTOL = 1e-4


def _make_batch(T: int, N: int, dtype: torch.dtype, device: torch.device, seed: int = 0):
    g = torch.Generator(device=device).manual_seed(seed)
    values = torch.randn(T, N, dtype=dtype, device=device, generator=g)
    rewards = torch.randn(T, N, dtype=dtype, device=device, generator=g)
    dones = (torch.rand(T, N, device=device, generator=g) < 1.0 / T).to(dtype)
    truncated = (torch.rand(T, N, device=device, generator=g) < 0.5 / T).to(dtype)
    terminal_value = torch.randn(N, dtype=dtype, device=device, generator=g)
    terminal_done = (torch.rand(N, device=device, generator=g) < 1.0 / T).to(dtype)
    return values, rewards, dones, truncated, terminal_value, terminal_done


def _baseline(values, rewards, dones, terminal_value, terminal_done, truncated):
    return compute_gae(
        values=values,
        rewards=rewards,
        dones=dones,
        terminal_value=terminal_value,
        terminal_done=terminal_done,
        gamma=GAMMA,
        lam=LAM,
        truncated=truncated,
    )


@pytest.mark.parametrize("use_truncated", [False, True])
def test_baseline_self_consistent(use_truncated):
    """Sanity check: baseline produces finite outputs of the right shape."""
    T, N = 16, 8
    values, rewards, dones, truncated, term_v, term_d = _make_batch(
        T, N, torch.float32, torch.device("cpu")
    )
    trunc = truncated if use_truncated else None
    adv, ret = _baseline(values, rewards, dones, term_v, term_d, trunc)
    assert adv.shape == (T, N)
    assert ret.shape == (T, N)
    assert torch.isfinite(adv).all()
    assert torch.isfinite(ret).all()
    torch.testing.assert_close(ret, adv + values, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("use_truncated", [False, True])
@pytest.mark.parametrize("mode", ["default", "reduce-overhead", "max-autotune"])
def test_torch_compile_matches_baseline(mode, use_truncated):
    """Compiled GAE matches the eager baseline within tolerance."""
    if mode in ("reduce-overhead", "max-autotune") and not torch.cuda.is_available():
        pytest.skip(f"torch.compile mode {mode!r} requires CUDA")

    T, N = 16, 8
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    values, rewards, dones, truncated, term_v, term_d = _make_batch(
        T, N, torch.float32, device
    )
    trunc = truncated if use_truncated else None

    adv_ref, ret_ref = _baseline(values, rewards, dones, term_v, term_d, trunc)

    compiled = torch.compile(compute_gae, mode=mode, dynamic=False, fullgraph=False)
    adv, ret = compiled(
        values=values,
        rewards=rewards,
        dones=dones,
        terminal_value=term_v,
        terminal_done=term_d,
        gamma=GAMMA,
        lam=LAM,
        truncated=trunc,
    )
    torch.testing.assert_close(adv, adv_ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(ret, ret_ref, atol=ATOL, rtol=RTOL)


@pytest.mark.gpu
@pytest.mark.parametrize("use_truncated", [False, True])
@pytest.mark.parametrize(
    "T,N",
    [
        (16, 8),       # single under-filled block (BLOCK_N=256, 248 lanes masked)
        (16, 512),     # two full blocks, no masking
        (16, 300),     # one full + one partial last block (44 valid / 212 masked)
    ],
)
def test_triton_matches_baseline(T, N, use_truncated):
    """Tiled Triton kernel matches the eager baseline within tolerance.

    Parametrized over N to cover the three masking regimes: fully-masked
    single block, no-mask full blocks, and partial-last-block — the
    classes where a tile-boundary bug would slip past a single shape.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    try:
        from dex_rl.utils.kernels.gae import compute_gae_triton
    except ImportError as exc:
        pytest.skip(f"triton unavailable: {exc}")

    device = torch.device("cuda")
    values, rewards, dones, truncated, term_v, term_d = _make_batch(
        T, N, torch.float32, device
    )
    trunc = truncated if use_truncated else None

    adv_ref, ret_ref = _baseline(values, rewards, dones, term_v, term_d, trunc)

    try:
        adv, ret = compute_gae_triton(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )
    except ImportError as exc:
        pytest.skip(f"triton unavailable: {exc}")

    torch.testing.assert_close(adv, adv_ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(ret, ret_ref, atol=ATOL, rtol=RTOL)


@pytest.mark.gpu
@pytest.mark.parametrize("use_truncated", [False, True])
def test_triton_scalar_matches_baseline(use_truncated):
    """Scalar (one-program-per-env) Triton kernel matches the eager baseline.

    Preserved alongside the tiled kernel for A/B comparison; see
    ``compute_gae_triton_scalar`` in ``src/dex_rl/utils/kernels/gae/triton.py``.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    try:
        from dex_rl.utils.kernels.gae import compute_gae_triton_scalar
    except ImportError as exc:
        pytest.skip(f"triton unavailable: {exc}")

    T, N = 16, 8
    device = torch.device("cuda")
    values, rewards, dones, truncated, term_v, term_d = _make_batch(
        T, N, torch.float32, device
    )
    trunc = truncated if use_truncated else None

    adv_ref, ret_ref = _baseline(values, rewards, dones, term_v, term_d, trunc)

    try:
        adv, ret = compute_gae_triton_scalar(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )
    except ImportError as exc:
        pytest.skip(f"triton unavailable: {exc}")

    torch.testing.assert_close(adv, adv_ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(ret, ret_ref, atol=ATOL, rtol=RTOL)


@pytest.mark.gpu
@pytest.mark.parametrize("use_truncated", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_scan_matches_baseline(dtype, use_truncated):
    """`associative_scan` GAE matches the eager baseline within tolerance.

    Affine composition over (c, δ) — see ``src/dex_rl/utils/kernels/gae/scan.py``.
    Requires CUDA (the HOP's pointwise mode only codegens for CUDA). Half
    precision is exercised opportunistically: if the prototype HOP rejects
    fp16/bf16 inputs on this torch build, the test skips cleanly.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    try:
        from dex_rl.utils.kernels.gae import compute_gae_scan
    except ImportError as exc:
        pytest.skip(f"associative_scan unavailable: {exc}")

    T, N = 16, 8
    device = torch.device("cuda")
    values, rewards, dones, truncated, term_v, term_d = _make_batch(
        T, N, dtype, device
    )
    trunc = truncated if use_truncated else None

    adv_ref, ret_ref = _baseline(values, rewards, dones, term_v, term_d, trunc)

    try:
        adv, ret = compute_gae_scan(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )
    except ImportError as exc:
        pytest.skip(f"associative_scan unavailable: {exc}")
    except (RuntimeError, NotImplementedError) as exc:
        # Half-precision is prototype-territory for associative_scan; the
        # HOP may reject fp16/bf16 inputs on this torch build.
        if dtype != torch.float32:
            pytest.skip(f"associative_scan does not support {dtype}: {exc}")
        raise

    # Half precision loses mantissa to the reordered affine composition vs the
    # sequential baseline. fp16 (10-bit mantissa) stays within 2e-2; bf16
    # (7-bit) is ~8x coarser and drifts up to ~4e-2 abs over the scan, so it
    # gets a wider band. (The sibling warp tests sidestep this by not exercising
    # bf16 at all; here we keep the coverage with a realistic bound.)
    if dtype == torch.float32:
        atol, rtol = ATOL, RTOL
    elif dtype == torch.float16:
        atol = rtol = 2e-2
    else:  # bfloat16
        atol = rtol = 6e-2
    torch.testing.assert_close(adv, adv_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ret, ret_ref, atol=atol, rtol=rtol)


@pytest.mark.gpu
@pytest.mark.parametrize("use_truncated", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_warp_matches_baseline(dtype, use_truncated):
    """Warp kernel matches the eager baseline (fp32 + fp16).

    bf16 is intentionally absent — Warp 1.6.1 does not ship
    ``wp.bfloat16``. Callers that need bf16 should use tiled Triton.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    try:
        from dex_rl.utils.kernels.gae import compute_gae_warp
    except ImportError as exc:
        pytest.skip(f"warp unavailable: {exc}")

    T, N = 16, 8
    device = torch.device("cuda")
    values, rewards, dones, truncated, term_v, term_d = _make_batch(
        T, N, dtype, device
    )
    trunc = truncated if use_truncated else None

    adv_ref, ret_ref = _baseline(values, rewards, dones, term_v, term_d, trunc)

    try:
        adv, ret = compute_gae_warp(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )
    except ImportError as exc:
        pytest.skip(f"warp unavailable: {exc}")

    # fp16 reverse-cumulative accumulates mantissa loss; loosen tolerances.
    atol = ATOL if dtype == torch.float32 else 2e-2
    rtol = RTOL if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(adv, adv_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ret, ret_ref, atol=atol, rtol=rtol)


@pytest.mark.gpu
@pytest.mark.parametrize("use_truncated", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize(
    "T,N",
    [
        (16, 8),       # one worker, partially-filled tile (8 < TILE_N? exercises slot mask)
        (16, 512),     # exact multiple of TILE_N — full tiles
        (16, 300),     # ragged last tile — odd env count not divisible by TILE_N
    ],
)
def test_warp_tiled_matches_baseline(T, N, dtype, use_truncated):
    """Tiled (thread-coarsened) Warp kernel matches the eager baseline.

    Parametrized over N to cover the tile-coverage regimes: a single worker,
    an exact multiple of ``TILE_N``, and a ragged last tile — the cases where a
    strided env-mapping or slot-masking bug would slip past one shape.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    try:
        from dex_rl.utils.kernels.gae import compute_gae_warp_tiled
    except ImportError as exc:
        pytest.skip(f"warp unavailable: {exc}")

    device = torch.device("cuda")
    values, rewards, dones, truncated, term_v, term_d = _make_batch(
        T, N, dtype, device
    )
    trunc = truncated if use_truncated else None

    adv_ref, ret_ref = _baseline(values, rewards, dones, term_v, term_d, trunc)

    try:
        adv, ret = compute_gae_warp_tiled(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )
    except ImportError as exc:
        pytest.skip(f"warp unavailable: {exc}")

    # fp16 reverse-cumulative accumulates mantissa loss; loosen tolerances.
    atol = ATOL if dtype == torch.float32 else 2e-2
    rtol = RTOL if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(adv, adv_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ret, ret_ref, atol=atol, rtol=rtol)


@pytest.mark.gpu
@pytest.mark.parametrize("use_truncated", [False, True])
@pytest.mark.parametrize(
    "impl_fn,name",
    [
        ("compute_gae_triton_scan", "triton_scan"),
        ("compute_gae_warp_scan", "warp_scan"),
    ],
)
@pytest.mark.parametrize("T,N", [(16, 8), (24, 4096), (128, 257)])
def test_kernel_scan_matches_baseline(impl_fn, name, T, N, use_truncated):
    """In-kernel parallel-scan GAE (Triton & Warp) matches the eager baseline.

    These run the affine ``associative_scan`` recurrence *inside* a kernel —
    Triton via ``tl.associative_scan``, Warp via a per-env Hillis-Steele scan —
    rather than torch's HOP. One worker per env (scalar, not tiled). The time
    axis is padded to a power of two with the affine identity, so non-pow2 ``T``
    (24) is exercised.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    try:
        import dex_rl.utils.kernels.gae as gae
        fn = getattr(gae, impl_fn)
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"{name} unavailable: {exc}")

    device = torch.device("cuda")
    values, rewards, dones, truncated, term_v, term_d = _make_batch(
        T, N, torch.float32, device
    )
    trunc = truncated if use_truncated else None

    adv_ref, ret_ref = _baseline(values, rewards, dones, term_v, term_d, trunc)

    try:
        adv, ret = fn(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )
    except ImportError as exc:
        pytest.skip(f"{name} unavailable: {exc}")

    torch.testing.assert_close(adv, adv_ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(ret, ret_ref, atol=ATOL, rtol=RTOL)


# Edge-shape parametrize across all GPU impls — covers degenerate horizons
# (T=1), single-env (N=1), and odd-prime N that triggers partial-last-block
# masking on tiled Triton (BLOCK_N=256) and unusual launch grids on Warp.
EDGE_SHAPES = [
    (1, 1),
    (1, 16384),
    (128, 1),
    (128, 257),
    (128, 65537),
]


@pytest.mark.gpu
@pytest.mark.parametrize("T,N", EDGE_SHAPES)
@pytest.mark.parametrize(
    "impl",
    ["triton", "triton_scalar", "triton_scan", "warp", "warp_tiled", "warp_scan", "scan"],
)
def test_edge_shapes(impl, T, N):
    """All GPU impls agree with baseline on degenerate + odd-prime shapes."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    device = torch.device("cuda")
    values, rewards, dones, truncated, term_v, term_d = _make_batch(
        T, N, torch.float32, device
    )
    # use truncated=True so the trunc branch is also exercised at these shapes
    trunc = truncated

    adv_ref, ret_ref = _baseline(values, rewards, dones, term_v, term_d, trunc)

    try:
        if impl == "triton":
            from dex_rl.utils.kernels.gae import compute_gae_triton as fn
        elif impl == "triton_scalar":
            from dex_rl.utils.kernels.gae import compute_gae_triton_scalar as fn
        elif impl == "triton_scan":
            from dex_rl.utils.kernels.gae import compute_gae_triton_scan as fn
        elif impl == "warp":
            from dex_rl.utils.kernels.gae import compute_gae_warp as fn
        elif impl == "warp_tiled":
            from dex_rl.utils.kernels.gae import compute_gae_warp_tiled as fn
        elif impl == "warp_scan":
            from dex_rl.utils.kernels.gae import compute_gae_warp_scan as fn
        elif impl == "scan":
            from dex_rl.utils.kernels.gae import compute_gae_scan as fn
        else:
            raise AssertionError(impl)
    except ImportError as exc:
        pytest.skip(f"{impl} unavailable: {exc}")

    try:
        adv, ret = fn(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )
    except ImportError as exc:
        pytest.skip(f"{impl} unavailable: {exc}")

    torch.testing.assert_close(adv, adv_ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(ret, ret_ref, atol=ATOL, rtol=RTOL)
