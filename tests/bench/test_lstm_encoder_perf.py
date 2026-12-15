"""LSTM encoder performance sweep.

Not collected by pytest (see ``tests/conftest.py``). Run directly on a CUDA box:

    python tests/bench/test_lstm_encoder_perf.py --out tests/bench/results/lstm_run1.json

Times ``LSTMEncoderBlock``'s training forward + backward and its rollout step, eager against
CUDA-graph replay and torch.compile's modes, records each measurement's peak allocated memory,
and saves a JSON of every row with an environment tag. Numbers are never asserted.

Cells follow the shipped recurrent configs — the shadow-hand PPO and SAC windows (1024 units,
512-wide MLP, obs 42 / privileged 187, seq 4, the SAC target span 5), the cartpole SAC window
(128 units, burn-in 16 + seq 16 + n-step 1 = 33 rows) and a two-layer actor — plus a rollout
step at the env counts those runs use. The ``dextrah`` group is the dex teacher
(kuka_allegro PPO: obs 209 -> LSTM 1024 -> LN -> cat obs -> MLP [512, 512]; asymmetric critic obs
244 -> LSTM 2048 -> LN -> cat obs -> MLP [1024, 512]; 1024 envs per rank, seq 24, 24 576 rows per
minibatch) swept over the sequence length at fixed rows per minibatch — what changing
``seq_length`` in the config does — and over the window count at the shipped sequence length.
Dones are drawn at 1 % per step, so every large window holds episode boundaries, as a real
minibatch does.

Modes. ``eager`` is the step as the learners run it; ``captured`` records that step — grad
zeroing, forward, backward — in one ``torch.cuda.CUDAGraph`` and replays it (the
``algo_cfg.cuda_graph`` mechanism). ``compiled`` wraps the forward + loss in
``torch.compile(mode="default", fullgraph=True)`` — AOTAutograd compiles the backward with it,
and ``.backward()`` is called outside, as ``OptimizerStep`` does around the forward
``StepRunner.compile`` wraps. ``compiled-<mode>``
uses the other inductor modes; ``reduce-overhead`` and ``max-autotune`` are backed by cudagraph
trees, torch's own compile + graph combination. ``compiled-captured`` records the
``default``-compiled step inside a manual graph (the ``cuda_graph`` + ``compile_mode: default``
pairing; the cudagraph-tree modes cannot be nested in a manual capture). The rollout modes
mirror these for ``predict``. The setup column is the first call, compilation included.

Precision follows ``dex_rl.utils.seed.set_seed`` (TF32 matmuls, cuDNN autotuning) unless
``--fp32``. ``--impl cudnn`` times ``torch.nn.LSTM`` over the unbroken window with the same
LayerNorm and MLP behind it: the floor for a window without boundaries, which no done mask
can use. Develop's block is measured by running this script with a develop checkout first on
``PYTHONPATH``; a mode the block cannot run is reported with the error, not skipped silently.
Every measurement runs in its own process: a failed capture leaves the allocator and the RNG
mid-capture, which would fail every later cell for that reason alone.

    PYTHONPATH=<develop checkout> python tests/bench/test_lstm_encoder_perf.py --modes eager eager-nodones
    python tests/bench/test_lstm_encoder_perf.py --impl cudnn
    python tests/bench/test_lstm_encoder_perf.py --cells dextrah --modes eager captured compiled compiled-captured
"""
from __future__ import annotations

import argparse
import json
import platform
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import torch
import torch.nn as nn

from dex_rl.nn.blocks.encoders.lstm import LSTMEncoderBlock, LSTMEncoderConfig
from dex_rl.utils.seed import set_seed

DONE_RATE = 0.01
TRAIN_MODES = ("eager", "eager-nodones", "captured", "compiled", "compiled-captured",
               "compiled-reduce-overhead", "compiled-max-autotune-no-cudagraphs",
               "compiled-max-autotune")
ROLLOUT_MODES = ("predict", "predict-captured", "predict-compiled", "predict-compiled-captured",
                 "predict-reduce-overhead")
#: The torch.compile mode behind each compiled bench mode.
COMPILE_MODES = {
    "compiled": "default", "compiled-captured": "default",
    "compiled-reduce-overhead": "reduce-overhead",
    "compiled-max-autotune-no-cudagraphs": "max-autotune-no-cudagraphs",
    "compiled-max-autotune": "max-autotune",
    "predict-compiled": "default", "predict-compiled-captured": "default",
    "predict-reduce-overhead": "reduce-overhead",
}
#: Inductor modes backed by cudagraph trees: they need the step boundary declared.
CUDAGRAPH_TREE_MODES = ("reduce-overhead", "max-autotune")


# ----- environment tagging -----------------------------------------------------


def _env_tag() -> dict[str, str | int | bool | None]:
    info = {
        "torch": torch.__version__,
        "device_name": torch.cuda.get_device_name(0),
        "device_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }
    return info


# ----- cells -------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    name: str
    batch: int
    steps: int          # window length; a training cell at 1 is the flat seq_length=1 mode
    obs_dim: int
    units: int
    mlp: tuple[int, ...]
    layers: int = 1
    layer_norm: bool = True
    activation: str = "relu"
    # rl_games' layouts, as LSTMEncoderConfig spells them; the shipped cells are LSTM-first.
    before_mlp: bool = True
    concat_input: bool = False
    concat_output: bool = False
    rollout: bool = False   # the predict step (no_grad, steps must be 1) instead of a training window


CELLS = (
    Cell("shadow_ppo_actor", 4096, 4, 42, 1024, (512,)),
    Cell("shadow_ppo_critic", 4096, 4, 187, 1024, (512,)),
    Cell("shadow_sac_actor_span5", 1787, 5, 42, 1024, (512,)),
    Cell("shadow_sac_critic_span5", 1787, 5, 187, 768, (512,)),
    Cell("two_layer_actor", 2048, 4, 42, 1024, (512, 512, 256), layers=2),
    Cell("cartpole_sac_span33", 16, 33, 4, 128, (), layer_norm=False),
    Cell("rollout_4096", 4096, 1, 42, 1024, (512,), rollout=True),
    Cell("rollout_16384", 16384, 1, 42, 1024, (512,), rollout=True),
)

DEXTRAH_ROWS = 24576   # rows per minibatch per rank (algo_cfg.batch_size); seq 24 -> 1024 windows


def _dextrah(name: str, batch: int, steps: int, *, critic: bool = False, rollout: bool = False) -> Cell:
    if critic:
        return Cell(name, batch, steps, 244, 2048, (1024, 512), activation="elu", concat_output=True,
                    rollout=rollout)
    return Cell(name, batch, steps, 209, 1024, (512, 512), activation="elu", concat_output=True,
                rollout=rollout)


DEXTRAH_CELLS = (
    # sequence length at fixed rows per minibatch (the config's seq_length knob)
    *(_dextrah(f"dextrah_actor_rows24576_T{t}", DEXTRAH_ROWS // t, t) for t in (1, 2, 4, 8, 24)),
    # window count at the shipped sequence length (envs per rank)
    *(_dextrah(f"dextrah_actor_T24_B{b}", b, 24) for b in (256, 512, 2048, 4096)),
    *(_dextrah(f"dextrah_critic_rows24576_T{t}", DEXTRAH_ROWS // t, t, critic=True) for t in (1, 4, 8, 24)),
    _dextrah("dextrah_rollout_1024", 1024, 1, rollout=True),
    _dextrah("dextrah_rollout_4096", 4096, 1, rollout=True),
)

# Long windows, beyond anything shipped: where the stepped recurrence's per-step cost meets cuDNN's
# fused sequence kernel. At fixed rows the windows shrink with T; at fixed windows the work grows.
DEXTRAH_LONG_CELLS = (
    *(_dextrah(f"dextrah_actor_rows24576_T{t}", DEXTRAH_ROWS // t, t) for t in (48, 96, 192)),
    *(_dextrah(f"dextrah_actor_B1024_T{t}", 1024, t) for t in (48, 96)),
    *(_dextrah(f"dextrah_critic_rows24576_T{t}", DEXTRAH_ROWS // t, t, critic=True) for t in (48, 96)),
)

CELL_GROUPS = {"shipped": CELLS, "dextrah": DEXTRAH_CELLS, "dextrah_long": DEXTRAH_LONG_CELLS}
ALL_CELLS = CELLS + DEXTRAH_CELLS + DEXTRAH_LONG_CELLS


@dataclass
class Row:
    cell: str
    impl: str
    mode: str
    ms: float | None
    setup_s: float | None = None
    peak_mb: float | None = None    # torch.cuda.max_memory_allocated over the timed iterations
    error: str | None = None


class CudnnReference(nn.Module):
    """``nn.LSTM`` over the whole window, then the block's LayerNorm and MLP."""

    def __init__(self, cell: Cell) -> None:
        super().__init__()
        if not cell.before_mlp:
            raise ValueError("the cuDNN reference mirrors the LSTM-first layout only")
        self.lstm = nn.LSTM(cell.obs_dim, cell.units, cell.layers, batch_first=True)
        self.ln = nn.LayerNorm(cell.units) if cell.layer_norm else nn.Identity()
        self.concat_output = cell.concat_output
        activation = nn.ELU if cell.activation == "elu" else nn.ReLU
        layers: list[nn.Module] = []
        width = cell.units + (cell.obs_dim if cell.concat_output else 0)
        for hidden in cell.mlp:
            layers += [nn.Linear(width, hidden), activation()]
            width = hidden
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        out, _ = self.lstm(x, state)
        emb = self.ln(out)
        if self.concat_output:
            emb = torch.cat([emb, x], dim=-1)
        return self.mlp(emb)


def _build_block(cell: Cell, device: torch.device) -> LSTMEncoderBlock:
    cfg = LSTMEncoderConfig(
        inputs={"x": "obs", "dones": "dones"}, outputs={"embedding": "emb"},
        predict_inputs={"x": "obs"}, input_dim=cell.obs_dim, lstm_units=cell.units,
        mlp_units=list(cell.mlp), lstm_layers=cell.layers, activation=cell.activation,
        layer_norm=cell.layer_norm, before_mlp=cell.before_mlp, concat_input=cell.concat_input,
        concat_output=cell.concat_output)
    return LSTMEncoderBlock(cfg).to(device)


def _first_call(fn: Callable[[], object]) -> float:
    """Seconds for the first call: compilation, autotuning and the grads' allocation."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def _timed(fn: Callable[[], object], iters: int, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1e3


def _capture(fn: Callable[[], object]) -> torch.cuda.CUDAGraph:
    """Warm up on a side stream, then record ``fn`` (the pattern ``OffPolicy`` captures with)."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def _zero_grads(params: Iterable[torch.Tensor], compile_mode: str | None) -> None:
    """In place, so a manual capture keeps the grads' addresses — except under cudagraph
    trees, whose compiled backward hands autograd its output buffers as the grads; the next
    replay overwrites those, so they are dropped and re-taken every step, as an optimizer's
    ``zero_grad()`` does."""
    for p in params:
        if compile_mode in CUDAGRAPH_TREE_MODES:
            p.grad = None
        elif p.grad is not None:
            p.grad.zero_()


def _run(step: Callable[[], object], mode: str, iters: int, warmup: int) -> tuple[float, float, float]:
    """``(ms per iteration, setup seconds, peak MiB)`` for ``step``, replayed from a graph when
    asked. The peak is ``torch.cuda.max_memory_allocated`` over the timed iterations: parameters,
    gradients and the activations the backward keeps live (a graph's private pool included), the
    number a run's memory budget has to hold."""
    setup_s = _first_call(step)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()        # after the first call: compilation's transients are not the step's
    fn = step
    if mode.endswith("captured"):
        fn = _capture(step).replay              # the pool the recording allocates is the step's memory
    ms = _timed(fn, iters, warmup)
    return ms, setup_s, torch.cuda.max_memory_allocated() / 2**20


def _train_step(cell: Cell, impl: str, mode: str, device: torch.device,
                iters: int) -> tuple[float, float, float]:
    torch.manual_seed(0)
    x = torch.randn(cell.batch, cell.steps, cell.obs_dim, device=device)
    dones = torch.rand(cell.batch, cell.steps, device=device) < DONE_RATE
    if mode == "eager-nodones" or impl == "cudnn":
        dones = torch.zeros_like(dones)
    zeros = (torch.zeros(cell.layers, cell.batch, cell.units, device=device),
             torch.zeros(cell.layers, cell.batch, cell.units, device=device))

    if impl == "cudnn":
        net = CudnnReference(cell).to(device)
        params = list(net.parameters())

        def loss_fn(x: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
            return net(x, zeros).square().mean()
    else:
        block = _build_block(cell, device)
        params = list(block.parameters())

        def loss_fn(x: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
            block.set_state(zeros)
            return block.forward({"obs": x, "dones": dones})["emb"].square().mean()

    compile_mode = COMPILE_MODES.get(mode)
    loss = torch.compile(loss_fn, mode=compile_mode, fullgraph=True) if compile_mode else loss_fn

    def step() -> None:
        if compile_mode in CUDAGRAPH_TREE_MODES:
            # Cudagraph trees reuse their output buffers; the boundary tells them the previous
            # iteration's outputs are dead (StepRunner.run declares it the same way).
            torch.compiler.cudagraph_mark_step_begin()
        _zero_grads(params, compile_mode)
        loss(x, dones).backward()

    return _run(step, mode, iters, warmup=5)


def _rollout_step(cell: Cell, impl: str, mode: str, device: torch.device,
                  iters: int) -> tuple[float, float, float]:
    torch.manual_seed(0)
    obs = torch.randn(cell.batch, cell.obs_dim, device=device)
    state = (torch.zeros(cell.layers, cell.batch, cell.units, device=device),
             torch.zeros(cell.layers, cell.batch, cell.units, device=device))

    if impl == "cudnn":
        net = CudnnReference(cell).to(device)

        def predict(obs: torch.Tensor) -> torch.Tensor:
            x = obs.unsqueeze(1)
            out, (h, c) = net.lstm(x, state)
            state[0].copy_(h)
            state[1].copy_(c)
            emb = net.ln(out)
            if net.concat_output:
                emb = torch.cat([emb, x], dim=-1)
            return net.mlp(emb)
    else:
        block = _build_block(cell, device)
        block.set_state(state)

        def predict(obs: torch.Tensor) -> torch.Tensor:
            return block.predict({"obs": obs})["emb"]

    compile_mode = COMPILE_MODES.get(mode)
    if compile_mode:
        predict = torch.compile(predict, mode=compile_mode, fullgraph=True)

    def step() -> None:
        if compile_mode in CUDAGRAPH_TREE_MODES:
            torch.compiler.cudagraph_mark_step_begin()
        with torch.no_grad():
            predict(obs)

    return _run(step, mode, iters, warmup=20)


def _measure(cell: Cell, impl: str, mode: str, iters: int) -> Row:
    try:
        fn = _rollout_step if cell.rollout else _train_step
        ms, setup_s, peak_mb = fn(cell, impl, mode, torch.device("cuda"), iters)
        return Row(cell.name, impl, mode, ms, setup_s, peak_mb)
    except Exception as exc:  # noqa: BLE001 — the failure IS the measurement
        return Row(cell.name, impl, mode, None, None, None,
                   f"{type(exc).__name__}: {(str(exc).splitlines() or [''])[0][:160]}")


def _measure_isolated(cell: Cell, impl: str, mode: str, iters: int, fp32: bool) -> Row:
    """Run one measurement in a child process and read its row back."""
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/row.json"
        cmd = [sys.executable, __file__, "--impl", impl, "--cells", cell.name, "--modes", mode,
               "--iters", str(iters), "--out", out, "--no-isolate"]
        if fp32:
            cmd.append("--fp32")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            tail = proc.stderr.strip().splitlines()[-1][:160] if proc.stderr.strip() else ""
            return Row(cell.name, impl, mode, None, None, None,
                       f"worker exited {proc.returncode}: {tail}")
        with open(out) as f:
            return Row(**json.load(f)["rows"][0])


def run(cells: tuple[Cell, ...], impl: str, modes: list[str], iters: int, *, fp32: bool,
        isolate: bool) -> list[Row]:
    rows: list[Row] = []
    for cell in cells:
        for mode in modes:
            if cell.rollout != mode.startswith("predict"):
                continue
            if isolate:
                row = _measure_isolated(cell, impl, mode, iters, fp32)
            else:
                row = _measure(cell, impl, mode, iters)
                torch._dynamo.reset()
            rows.append(row)
            print(_format(row), flush=True)
    return rows


def _format(row: Row) -> str:
    if row.ms is None:
        value = f"FAILED  {row.error}"
    else:
        value = f"{row.ms:8.3f} ms | setup {row.setup_s:6.1f} s | peak {row.peak_mb:7.0f} MiB"
    return f"| {row.cell:24s} | {row.impl:6s} | {row.mode:36s} | {value} |"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LSTM encoder benchmark sweep.")
    p.add_argument("--impl", default="block", choices=("block", "cudnn"))
    p.add_argument("--modes", nargs="+", default=list(TRAIN_MODES + ROLLOUT_MODES))
    p.add_argument("--cells", nargs="+", default=["shipped"],
                   help="cell names and/or groups: " + ", ".join(CELL_GROUPS))
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--fp32", action="store_true", help="no TF32 matmuls (set_seed enables them)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--isolate", action=argparse.BooleanOptionalAction, default=True,
                   help="one process per measurement (see the module docstring)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not torch.cuda.is_available():
        print("this benchmark needs a CUDA device", file=sys.stderr)
        return 2
    set_seed(0)
    if args.fp32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    wanted: list[str] = []
    for name in args.cells:
        wanted += [c.name for c in CELL_GROUPS[name]] if name in CELL_GROUPS else [name]
    unknown = set(wanted) - {c.name for c in ALL_CELLS}
    if unknown:
        print(f"unknown cells {sorted(unknown)}; choose from {[c.name for c in ALL_CELLS]} "
              f"or the groups {list(CELL_GROUPS)}", file=sys.stderr)
        return 2
    unknown_modes = set(args.modes) - set(TRAIN_MODES + ROLLOUT_MODES)
    if unknown_modes:
        print(f"unknown modes {sorted(unknown_modes)}; choose from {list(TRAIN_MODES + ROLLOUT_MODES)}",
              file=sys.stderr)
        return 2
    for cell in ALL_CELLS:
        if cell.rollout and cell.steps != 1:
            raise ValueError(f"rollout cell {cell.name} must have steps=1, got {cell.steps}")
    cells = tuple(c for c in ALL_CELLS if c.name in wanted)
    env = _env_tag()
    print(f"device {env['device_name']} | torch {env['torch']} | impl {args.impl} | "
          f"tf32 {env['tf32_matmul']} | iters {args.iters}")
    print(f"| {'cell':24s} | {'impl':6s} | {'mode':36s} | {'ms / iter':12s} | {'setup':12s} | {'peak':12s} |")
    rows = run(cells, args.impl, args.modes, args.iters, fp32=args.fp32, isolate=args.isolate)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"env": env, "rows": [asdict(r) for r in rows]}, indent=2))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
