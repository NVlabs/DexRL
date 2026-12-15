"""Dump Inductor's generated Triton code for the compiled GAE.

Sets ``TORCH_LOGS=output_code`` and enables the Inductor trace; runs
the compiled ``compute_gae`` once on a representative shape and
writes the captured Triton source under ``tests/bench/results/``
alongside a short summary so you can diff it against the hand-written
scalar kernel (``compute_gae_triton_scalar`` in
``src/dex_rl/utils/kernels/gae/triton.py``).

Run on a CUDA box:

    python tests/bench/inspect_compile.py --mode max-autotune --T 128 --N 16384

CPU is supported too; you'll get Inductor's C++/OpenMP code instead
of Triton, which is still informative.
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

import torch

from dex_rl.utils.returns import compute_gae


def _make_batch(T: int, N: int, dtype: torch.dtype, device: torch.device, seed: int = 0):
    g = torch.Generator(device=device).manual_seed(seed)
    values = torch.randn(T, N, dtype=dtype, device=device, generator=g)
    rewards = torch.randn(T, N, dtype=dtype, device=device, generator=g)
    dones = (torch.rand(T, N, device=device, generator=g) < 1.0 / T).to(dtype)
    truncated = (torch.rand(T, N, device=device, generator=g) < 0.5 / T).to(dtype)
    terminal_value = torch.randn(N, dtype=dtype, device=device, generator=g)
    terminal_done = (torch.rand(N, device=device, generator=g) < 1.0 / T).to(dtype)
    return values, rewards, dones, truncated, terminal_value, terminal_done


def _capture_inductor_output(fn, args, kwargs):
    """Run ``fn`` once with Inductor's output_code logger redirected to a buffer.

    Returns the captured text (which contains the generated Triton/C++
    source). Best-effort — different torch versions emit different
    payloads but all flow through the ``torch._inductor.output_code``
    logger.
    """
    import io

    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(message)s")
    handler.setFormatter(fmt)
    loggers = [
        logging.getLogger("torch._inductor.output_code"),
        logging.getLogger("torch._inductor.graph"),
    ]
    prev_levels = []
    for lg in loggers:
        prev_levels.append(lg.level)
        lg.setLevel(logging.DEBUG)
        lg.addHandler(handler)
    try:
        fn(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    finally:
        for lg, lvl in zip(loggers, prev_levels):
            lg.removeHandler(handler)
            lg.setLevel(lvl)
    return buf.getvalue()


def _summarize(text: str) -> str:
    lines = text.splitlines()
    n_kernels = len(re.findall(r"@triton\.jit", text))
    has_persistent = "persistent" in text.lower()
    has_scan = "scan" in text.lower()
    has_reverse = "reverse" in text.lower() or "[::-1]" in text
    block_sizes = sorted(set(re.findall(r"BLOCK[_A-Z]*\s*[:=]\s*(\d+)", text)))
    return (
        f"lines: {len(lines)}\n"
        f"triton.jit kernels found: {n_kernels}\n"
        f"mentions persistent: {has_persistent}\n"
        f"mentions scan: {has_scan}\n"
        f"mentions reverse: {has_reverse}\n"
        f"block-size constants spotted: {block_sizes if block_sizes else 'none'}\n"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="max-autotune",
                        choices=["default", "reduce-overhead", "max-autotune"])
    parser.add_argument("--T", type=int, default=128)
    parser.add_argument("--N", type=int, default=16384)
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--truncated", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("tests/bench/results"))
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Routing all logs through Python's logging is enough for output_code;
    # also set TORCH_LOGS for completeness in case downstream tools tail
    # stderr directly.
    os.environ.setdefault("TORCH_LOGS", "output_code")
    try:
        from torch._logging import set_logs

        set_logs(output_code=True)
    except ImportError:
        pass

    compiled = torch.compile(compute_gae, mode=args.mode, dynamic=False, fullgraph=False)
    values, rewards, dones, truncated_t, term_v, term_d = _make_batch(args.T, args.N, dtype, device)
    trunc = truncated_t if args.truncated else None

    # Warmup compile + first execution (this is where Inductor emits code).
    text = _capture_inductor_output(
        compiled,
        args=(),
        kwargs=dict(
            values=values,
            rewards=rewards,
            dones=dones,
            terminal_value=term_v,
            terminal_done=term_d,
            gamma=0.99,
            lam=0.95,
            truncated=trunc,
        ),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "trunc" if args.truncated else "notrunc"
    target = args.out_dir / f"compile_{args.mode}_{args.dtype}_T{args.T}_N{args.N}_{suffix}.txt"
    target.write_text(text or "[no output captured — try a newer torch or check TORCH_LOGS]")
    print(f"[inspect_compile] wrote {target} ({len(text)} bytes)")
    print(_summarize(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
