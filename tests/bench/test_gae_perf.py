"""GAE performance sweep.

Not collected by pytest (see ``tests/conftest.py``). Run directly:

    python tests/bench/test_gae_perf.py --out tests/bench/results/run1.json

Sweeps ``(horizon, num_envs, dtype, with_truncated, impl)`` and reports
median / p95 wall-clock and effective bandwidth. Saves a JSON of all
rows and a matplotlib throughput plot.

The Triton and Warp impls skip gracefully when the package is missing
or CUDA is unavailable, and an impl is skipped for dtypes it doesn't
support. Numbers are never asserted.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import socket
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import torch

from dex_rl.utils.returns import compute_gae


# ----- shape / dtype defaults --------------------------------------------------

DEFAULT_HORIZONS = [16, 32, 64, 128, 256]
DEFAULT_NUM_ENVS = [1024, 4096, 16384, 65536]
DEFAULT_DTYPES = ["fp32", "fp16", "bf16"]
DEFAULT_IMPLS = [
    "torch",
    "compile-default",
    "compile-reduce-overhead",
    "compile-max-autotune",
    "triton-scalar",
    "triton",
    "triton-scan",
    "warp",
    "warp-tiled",
    "warp-scan",
    "scan",
    "compile-scan",
]

DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

GAMMA = 0.99
LAM = 0.95


# ----- environment tagging -----------------------------------------------------


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _env_tag() -> dict:
    device = _select_device()
    info = {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": (
            getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        ),
        "device_kind": device.type,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }
    if device.type == "cuda":
        info["device_name"] = torch.cuda.get_device_name(0)
        info["device_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
        info["sm_count"] = torch.cuda.get_device_properties(0).multi_processor_count
    elif device.type == "mps":
        info["device_name"] = f"Apple {platform.processor() or 'Silicon'} (MPS)"
    try:
        import triton

        info["triton"] = triton.__version__
    except ImportError:
        info["triton"] = None
    try:
        import warp as wp

        info["warp"] = wp.__version__
    except ImportError:
        info["warp"] = None
    return info


# ----- tensor generation -------------------------------------------------------


def _make_batch(T: int, N: int, dtype: torch.dtype, device: torch.device, seed: int = 0):
    g = torch.Generator(device=device).manual_seed(seed)
    values = torch.randn(T, N, dtype=dtype, device=device, generator=g)
    rewards = torch.randn(T, N, dtype=dtype, device=device, generator=g)
    dones = (torch.rand(T, N, device=device, generator=g) < 1.0 / T).to(dtype)
    truncated = (torch.rand(T, N, device=device, generator=g) < 0.5 / T).to(dtype)
    terminal_value = torch.randn(N, dtype=dtype, device=device, generator=g)
    terminal_done = (torch.rand(N, device=device, generator=g) < 1.0 / T).to(dtype)
    return values, rewards, dones, truncated, terminal_value, terminal_done


# ----- impl factories ----------------------------------------------------------


def _impl_torch():
    def fn(values, rewards, dones, term_v, term_d, trunc):
        return compute_gae(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )

    return fn


def _impl_compile(mode: str):
    # One compile per (mode, shape, dtype, truncated) is enforced by the
    # outer caller — torch.compile caches on the function id and dynamic
    # mode is False so a shape change retraces.
    compiled = torch.compile(compute_gae, mode=mode, dynamic=False, fullgraph=False)

    def fn(values, rewards, dones, term_v, term_d, trunc):
        return compiled(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )

    return fn


def _impl_triton():
    from dex_rl.utils.kernels.gae import compute_gae_triton

    def fn(values, rewards, dones, term_v, term_d, trunc):
        return compute_gae_triton(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )

    return fn


def _impl_triton_scalar():
    from dex_rl.utils.kernels.gae import compute_gae_triton_scalar

    def fn(values, rewards, dones, term_v, term_d, trunc):
        return compute_gae_triton_scalar(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )

    return fn


def _impl_triton_scan():
    from dex_rl.utils.kernels.gae import compute_gae_triton_scan

    def fn(values, rewards, dones, term_v, term_d, trunc):
        return compute_gae_triton_scan(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )

    return fn


def _impl_warp_scan():
    from dex_rl.utils.kernels.gae import compute_gae_warp_scan

    def fn(values, rewards, dones, term_v, term_d, trunc):
        return compute_gae_warp_scan(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )

    return fn


def _impl_scan():
    from dex_rl.utils.kernels.gae import compute_gae_scan

    def fn(values, rewards, dones, term_v, term_d, trunc):
        return compute_gae_scan(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )

    return fn


def _impl_compile_scan():
    from dex_rl.utils.kernels.gae import compute_gae_scan

    compiled = torch.compile(compute_gae_scan, mode="default", dynamic=False, fullgraph=False)

    def fn(values, rewards, dones, term_v, term_d, trunc):
        return compiled(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )

    return fn


def _impl_warp():
    from dex_rl.utils.kernels.gae import compute_gae_warp

    def fn(values, rewards, dones, term_v, term_d, trunc):
        return compute_gae_warp(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )

    return fn


def _impl_warp_tiled():
    from dex_rl.utils.kernels.gae import compute_gae_warp_tiled

    def fn(values, rewards, dones, term_v, term_d, trunc):
        return compute_gae_warp_tiled(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=GAMMA,
            lam=LAM,
            truncated=trunc,
        )

    return fn


def _build_impl(name: str, dtype: torch.dtype, device_kind: str) -> Optional[Callable]:
    """Return a callable or None when the impl should be skipped on this device."""
    cuda = device_kind == "cuda"
    if name == "torch":
        return _impl_torch()
    if name == "compile-scan":
        # Must precede the generic "compile-*" branch which would
        # otherwise treat "scan" as a torch.compile mode name.
        if not cuda:
            return None
        try:
            return _impl_compile_scan()
        except ImportError:
            return None
    if name.startswith("compile-"):
        mode = name[len("compile-") :]
        # reduce-overhead = CUDA graphs; max-autotune leans on Inductor's
        # Triton path. Neither maps to MPS or CPU usefully.
        if mode in ("reduce-overhead", "max-autotune") and not cuda:
            return None
        return _impl_compile(mode)
    if name == "triton":
        if not cuda:
            return None
        try:
            return _impl_triton()
        except ImportError:
            return None
    if name == "triton-scalar":
        if not cuda:
            return None
        try:
            return _impl_triton_scalar()
        except ImportError:
            return None
    if name == "triton-scan":
        if not cuda:
            return None
        try:
            return _impl_triton_scan()
        except ImportError:
            return None
    if name == "warp":
        if not cuda:
            return None
        # Warp 1.6.1 supports fp32 + fp16 but not bf16.
        if dtype not in (torch.float32, torch.float16):
            return None
        try:
            return _impl_warp()
        except ImportError:
            return None
    if name == "warp-tiled":
        if not cuda:
            return None
        # Same dtype support as the per-env Warp kernel (fp32 + fp16, no bf16).
        if dtype not in (torch.float32, torch.float16):
            return None
        try:
            return _impl_warp_tiled()
        except ImportError:
            return None
    if name == "warp-scan":
        if not cuda:
            return None
        if dtype not in (torch.float32, torch.float16):
            return None
        try:
            return _impl_warp_scan()
        except ImportError:
            return None
    if name == "scan":
        if not cuda:
            return None
        try:
            return _impl_scan()
        except ImportError:
            return None
    raise ValueError(f"unknown impl {name!r}")


# ----- timing -----------------------------------------------------------------


@dataclass
class Row:
    impl: str
    T: int
    N: int
    dtype: str
    truncated: bool
    n_iters: int
    median_ms: float
    p95_ms: float
    gb_per_s: float
    # Memory (CUDA only; NaN elsewhere). ``input_mem_mb`` is the resident input
    # batch; ``peak_mem_mb`` is the absolute allocator high-water mark during one
    # call; ``work_mem_mb`` is the transient working set the impl needs *beyond*
    # the inputs (its output advantages/returns + any scratch/intermediates).
    # ``work_ratio`` normalizes ``work_mem_mb`` by the theoretical output size
    # (2*T*N elements) — 1.0× means "allocates only the output", higher means
    # the impl materializes extra intermediates.
    input_mem_mb: float = float("nan")
    peak_mem_mb: float = float("nan")
    work_mem_mb: float = float("nan")
    work_ratio: float = float("nan")
    skipped: bool = False
    skip_reason: str = ""
    env: dict = field(default_factory=dict)


def _bandwidth_gb_s(T: int, N: int, dtype: torch.dtype, ms: float, truncated: bool) -> float:
    itemsize = torch.tensor([], dtype=dtype).element_size()
    # Per-step inputs read from HBM: rewards, values, dones, and value[t+1]
    # is reused as value[t] on the previous step, so amortize as ~3*T*N.
    # Plus (terminal_value, terminal_done) at the boundary ~ 2*N, and the
    # advantage write of T*N. Optional truncated adds T*N more.
    bytes_in = (3 * T * N + 2 * N) * itemsize
    if truncated:
        bytes_in += T * N * itemsize
    bytes_out = T * N * itemsize  # advantages; returns add is a separate small op
    total = bytes_in + bytes_out
    return total / (ms * 1e-3) / 1e9


def _sync(device_kind: str) -> None:
    if device_kind == "cuda":
        torch.cuda.synchronize()
    elif device_kind == "mps":
        torch.mps.synchronize()


def _measure_peak_memory(
    fn, inputs, device_kind: str, dtype: torch.dtype, T: int, N: int, warmup: int = 2
) -> tuple[float, float, float, float]:
    """Peak CUDA allocator footprint of one call, isolated from compile/cache.

    Returns ``(input_mem_mb, peak_mem_mb, work_mem_mb, work_ratio)``. Non-CUDA
    devices return NaNs — ``torch.cuda.max_memory_allocated`` has no portable
    equivalent and peak tracking on MPS/CPU is unreliable for this purpose.

    Strategy: warm up first so torch.compile codegen, Triton autotune buffers,
    Warp module loads, and any one-time caches are already resident and excluded
    from the per-call delta. Then reset the peak counter and run exactly once;
    ``max_memory_allocated`` − ``input_mem`` is the transient working set (the
    output tensors plus whatever scratch the impl materializes).
    """
    if device_kind != "cuda":
        return (float("nan"),) * 4

    for _ in range(warmup):
        fn(*inputs)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    input_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn(*inputs)
    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated()
    del out

    mb = 1024.0 * 1024.0
    input_mem_mb = input_bytes / mb
    peak_mem_mb = peak_bytes / mb
    work_mem_mb = max(0.0, (peak_bytes - input_bytes) / mb)
    # Theoretical output: advantages + returns, each T*N elements.
    out_bytes = 2 * T * N * torch.tensor([], dtype=dtype).element_size()
    work_ratio = (work_mem_mb * mb) / out_bytes if out_bytes else float("nan")
    return input_mem_mb, peak_mem_mb, work_mem_mb, work_ratio


def _time_iters(fn, inputs, warmup: int, iters: int, device_kind: str) -> tuple[float, float, int]:
    # Warmup
    for _ in range(warmup):
        fn(*inputs)
    _sync(device_kind)

    timings_ms: list[float] = []
    for _ in range(iters):
        if device_kind == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn(*inputs)
            end.record()
            end.synchronize()
            timings_ms.append(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            fn(*inputs)
            _sync(device_kind)
            t1 = time.perf_counter()
            timings_ms.append((t1 - t0) * 1e3)
    timings_ms.sort()
    median = statistics.median(timings_ms)
    p95 = timings_ms[max(0, int(len(timings_ms) * 0.95) - 1)]
    return median, p95, len(timings_ms)


def _run_case(
    impl_name: str,
    T: int,
    N: int,
    dtype_name: str,
    truncated: bool,
    device: torch.device,
    warmup: int,
    iters: int,
    env: dict,
) -> Row:
    dtype = DTYPE_MAP[dtype_name]
    device_kind = device.type
    fn = _build_impl(impl_name, dtype, device_kind=device_kind)
    base = Row(
        impl=impl_name,
        T=T,
        N=N,
        dtype=dtype_name,
        truncated=truncated,
        n_iters=0,
        median_ms=float("nan"),
        p95_ms=float("nan"),
        gb_per_s=float("nan"),
        env=env,
    )
    if fn is None:
        base.skipped = True
        if impl_name in ("warp", "warp-tiled", "warp-scan") and dtype not in (torch.float32, torch.float16):
            base.skip_reason = "warp supports fp32 + fp16 only (no bf16)"
        elif device_kind != "cuda":
            base.skip_reason = f"requires CUDA (got {device_kind})"
        else:
            base.skip_reason = "package unavailable"
        return base

    try:
        values, rewards, dones, truncated_t, term_v, term_d = _make_batch(T, N, dtype, device)
    except (RuntimeError, TypeError) as exc:
        # MPS lacks support for some dtypes (e.g. bf16 prior to torch 2.4) and
        # for ``torch.Generator(device='mps')``. Skip rather than crash the sweep.
        base.skipped = True
        base.skip_reason = f"unsupported dtype on {device_kind}: {exc}"
        return base
    trunc = truncated_t if truncated else None
    inputs = (values, rewards, dones, term_v, term_d, trunc)

    try:
        median, p95, n = _time_iters(fn, inputs, warmup=warmup, iters=iters, device_kind=device_kind)
    except Exception as exc:  # noqa: BLE001 — surface anything as a skipped row, never crash the sweep
        base.skipped = True
        base.skip_reason = f"{type(exc).__name__}: {exc}"
        return base

    base.n_iters = n
    base.median_ms = median
    base.p95_ms = p95
    base.gb_per_s = _bandwidth_gb_s(T, N, dtype, median, truncated)

    try:
        input_mem, peak_mem, work_mem, work_ratio = _measure_peak_memory(
            fn, inputs, device_kind=device_kind, dtype=dtype, T=T, N=N
        )
        base.input_mem_mb = input_mem
        base.peak_mem_mb = peak_mem
        base.work_mem_mb = work_mem
        base.work_ratio = work_ratio
    except Exception:  # noqa: BLE001 — memory probe must never sink a timed row
        pass
    return base


# ----- pretty table -----------------------------------------------------------


def _print_table(rows: list[Row]) -> None:
    # group by (T, N, dtype, truncated), one row per impl
    rows = sorted(rows, key=lambda r: (r.T, r.N, r.dtype, r.truncated, r.impl))
    header = (
        f"{'impl':<26} {'T':>5} {'N':>7} {'dtype':>5} {'trunc':>6} "
        f"{'median_ms':>11} {'p95_ms':>9} {'GB/s':>8} {'peak_MB':>9} {'work_MB':>9} {'work×':>7}  status"
    )
    print(header)
    print("-" * len(header))
    last_key = None
    for r in rows:
        key = (r.T, r.N, r.dtype, r.truncated)
        if last_key is not None and key != last_key:
            print()
        last_key = key
        if r.skipped:
            line = (
                f"{r.impl:<26} {r.T:>5} {r.N:>7} {r.dtype:>5} {str(r.truncated):>6} "
                f"{'-':>11} {'-':>9} {'-':>8} {'-':>9} {'-':>9} {'-':>7}  skipped: {r.skip_reason}"
            )
        else:
            line = (
                f"{r.impl:<26} {r.T:>5} {r.N:>7} {r.dtype:>5} {str(r.truncated):>6} "
                f"{r.median_ms:>11.4f} {r.p95_ms:>9.4f} {r.gb_per_s:>8.2f} "
                f"{r.peak_mem_mb:>9.2f} {r.work_mem_mb:>9.2f} {r.work_ratio:>7.2f}"
            )
        print(line)


# ----- matplotlib plot --------------------------------------------------------


def _plot(rows: list[Row], out_dir: Path, env: dict) -> Optional[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    # Filter to fp32 + truncated=False for the headline plot, faceted by N.
    # Top row: throughput (GB/s, linear). Bottom row: median latency (ms,
    # log-y so the fast kernel and the baseline share the chart cleanly).
    sel = [r for r in rows if not r.skipped and r.dtype == "fp32" and not r.truncated]
    if not sel:
        return None
    ns = sorted({r.N for r in sel})
    impls = sorted({r.impl for r in sel})
    fig, axes = plt.subplots(
        2, len(ns), figsize=(4 * len(ns), 7), sharex="col", squeeze=False
    )
    for col, N in enumerate(ns):
        ax_gbps = axes[0, col]
        ax_ms = axes[1, col]
        for impl in impls:
            xs, gbps, ms = [], [], []
            for r in sel:
                if r.N == N and r.impl == impl:
                    xs.append(r.T)
                    gbps.append(r.gb_per_s)
                    ms.append(r.median_ms)
            order = sorted(range(len(xs)), key=lambda i: xs[i])
            xs = [xs[i] for i in order]
            gbps = [gbps[i] for i in order]
            ms = [ms[i] for i in order]
            ax_gbps.plot(xs, gbps, marker="o", label=impl)
            ax_ms.plot(xs, ms, marker="o", label=impl)
        ax_gbps.set_title(f"N = {N}")
        ax_ms.set_xlabel("horizon T")
        ax_gbps.set_xscale("log", base=2)
        ax_ms.set_xscale("log", base=2)
        ax_ms.set_yscale("log")
        ax_gbps.grid(True, which="both", alpha=0.3)
        ax_ms.grid(True, which="both", alpha=0.3)
    axes[0, 0].set_ylabel("throughput (GB/s)")
    axes[1, 0].set_ylabel("median latency (ms, log)")
    # Shared legend at the bottom; one entry per impl.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center", ncol=min(len(impls), 6), fontsize=8,
        frameon=False,
    )
    fig.suptitle(
        f"GAE throughput + latency (fp32, no truncation) — {env.get('device_name', 'cpu')}",
        fontsize=11,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"gae_throughput_{env.get('host', 'host')}_{int(time.time())}.png"
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _plot_memory(rows: list[Row], out_dir: Path, env: dict) -> Optional[Path]:
    """Peak working-memory plot: absolute MB (top) + work× ratio (bottom)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    import math

    sel = [
        r
        for r in rows
        if not r.skipped
        and r.dtype == "fp32"
        and not r.truncated
        and not math.isnan(r.work_mem_mb)
    ]
    if not sel:
        return None
    ns = sorted({r.N for r in sel})
    impls = sorted({r.impl for r in sel})
    fig, axes = plt.subplots(
        2, len(ns), figsize=(4 * len(ns), 7), sharex="col", squeeze=False
    )
    for col, N in enumerate(ns):
        ax_mb = axes[0, col]
        ax_ratio = axes[1, col]
        for impl in impls:
            xs, work_mb, ratio = [], [], []
            for r in sel:
                if r.N == N and r.impl == impl:
                    xs.append(r.T)
                    work_mb.append(r.work_mem_mb)
                    ratio.append(r.work_ratio)
            order = sorted(range(len(xs)), key=lambda i: xs[i])
            xs = [xs[i] for i in order]
            work_mb = [work_mb[i] for i in order]
            ratio = [ratio[i] for i in order]
            ax_mb.plot(xs, work_mb, marker="o", label=impl)
            ax_ratio.plot(xs, ratio, marker="o", label=impl)
        ax_mb.set_title(f"N = {N}")
        ax_ratio.set_xlabel("horizon T")
        ax_mb.set_xscale("log", base=2)
        ax_ratio.set_xscale("log", base=2)
        ax_mb.set_yscale("log")
        ax_mb.grid(True, which="both", alpha=0.3)
        ax_ratio.grid(True, which="both", alpha=0.3)
        ax_ratio.axhline(1.0, color="#888", ls="--", lw=1, alpha=0.7)
    axes[0, 0].set_ylabel("working memory (MB, log)")
    axes[1, 0].set_ylabel("work× (vs 2·T·N output)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center", ncol=min(len(impls), 6), fontsize=8,
        frameon=False,
    )
    fig.suptitle(
        f"GAE peak working memory (fp32, no truncation) — {env.get('device_name', 'cpu')}",
        fontsize=11,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"gae_memory_{env.get('host', 'host')}_{int(time.time())}.png"
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ----- main -------------------------------------------------------------------


def run_bench(
    horizons: list[int],
    num_envs: list[int],
    dtypes: list[str],
    impls: list[str],
    warmup: int = 5,
    iters: int = 20,
    truncated_modes: tuple[bool, ...] = (False, True),
    out: Optional[Path] = None,
) -> list[Row]:
    device = _select_device()
    env = _env_tag()
    if device.type != "cuda":
        print(
            f"[gae-bench] CUDA not available — running on {device.type}. "
            "Only torch + compile-default will produce meaningful numbers.",
            file=sys.stderr,
        )
    rows: list[Row] = []
    for T in horizons:
        for N in num_envs:
            for dtype_name in dtypes:
                for truncated in truncated_modes:
                    for impl in impls:
                        rows.append(
                            _run_case(
                                impl_name=impl,
                                T=T,
                                N=N,
                                dtype_name=dtype_name,
                                truncated=truncated,
                                device=device,
                                warmup=warmup,
                                iters=iters,
                                env=env,
                            )
                        )

    _print_table(rows)

    out_dir = (out.parent if out is not None else Path("tests/bench/results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if out is None:
        out = out_dir / f"gae_{env.get('host', 'host')}_{int(time.time())}.json"
    out.write_text(json.dumps({"env": env, "rows": [asdict(r) for r in rows]}, indent=2))
    print(f"\n[gae-bench] wrote {out}")
    plot_path = _plot(rows, out_dir, env)
    if plot_path is not None:
        print(f"[gae-bench] wrote {plot_path}")
    else:
        print("[gae-bench] matplotlib unavailable or no plottable rows — skipping plot")
    mem_plot_path = _plot_memory(rows, out_dir, env)
    if mem_plot_path is not None:
        print(f"[gae-bench] wrote {mem_plot_path}")
    return rows


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GAE benchmark sweep.")
    p.add_argument("--horizons", type=int, nargs="*", default=DEFAULT_HORIZONS)
    p.add_argument("--num-envs", type=int, nargs="*", default=DEFAULT_NUM_ENVS)
    p.add_argument("--dtypes", nargs="*", default=DEFAULT_DTYPES, choices=list(DTYPE_MAP))
    p.add_argument("--impls", nargs="*", default=DEFAULT_IMPLS, choices=DEFAULT_IMPLS)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument(
        "--truncated",
        choices=["both", "only", "off"],
        default="both",
        help="`both` = sweep with and without; `only` = with only; `off` = without only.",
    )
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    if args.truncated == "both":
        trunc_modes: tuple[bool, ...] = (False, True)
    elif args.truncated == "only":
        trunc_modes = (True,)
    else:
        trunc_modes = (False,)
    run_bench(
        horizons=args.horizons,
        num_envs=args.num_envs,
        dtypes=args.dtypes,
        impls=args.impls,
        warmup=args.warmup,
        iters=args.iters,
        truncated_modes=trunc_modes,
        out=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
