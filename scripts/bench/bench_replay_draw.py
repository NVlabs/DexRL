"""Per-op host cost of the off-policy replay path at the shadow_hand_ff SAC geometry.

Drives a local ``SlotBuffer`` exactly as ``LocalCollector`` + ``OffPolicy.update``
do — one ``begin_rollout`` / ``add_timestep`` / ``end_rollout`` round, then
``gradient_steps`` × ``draw_nstep`` (``draw_anchors`` + ``gather`` + ``end_draw``)
and one ``read_since`` for the observation normalizer — on synthetic CPU payloads,
fills past one full ring wrap, and reports steady-state milliseconds per op.

``--backend ring`` runs develop's per-step ``ReplayBuffer`` (``sample`` / ``recent``)
at the same geometry; run it with a develop checkout first on ``PYTHONPATH``.

Examples::

    python scripts/bench/bench_replay_draw.py --window_mode logical --threads 1
    python scripts/bench/bench_replay_draw.py --window_mode logical --profile both
    PYTHONPATH=<develop> python scripts/bench/bench_replay_draw.py --backend ring --threads 1
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import resource
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Callable

import torch

GAMMA = 0.998
DRAW_OPS = ("draw_anchors", "gather", "gather_boundary", "end_draw")
ROLLOUT_OPS = ("begin_rollout", "add_timestep", "end_rollout", "write_timestep", "complete_rollout")
NORMALIZER_OPS = ("read_since", "recent")
# aten ops that name a host sync, a scan, or an allocation-heavy remap.
WATCH_OPS = ("searchsorted", "index_select", "index", "nonzero", "unique", "sort", "argsort",
             "_local_scalar_dense", "item", "masked_select", "index_add_", "index_copy_",
             "scatter_reduce", "cumsum", "bincount", "cat", "randint", "randperm", "copy_",
             "arange", "empty", "zeros", "gather", "where", "remainder", "floor_divide")


class Timers:
    """Accumulated wall time and call counts per op name."""

    def __init__(self) -> None:
        self.total: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)

    @contextmanager
    def time(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.total[name] += time.perf_counter() - t0
            self.calls[name] += 1

    def wrap(self, obj, name: str) -> None:
        fn = getattr(obj, name)

        def timed(*args, **kwargs):
            with self.time(name):
                return fn(*args, **kwargs)

        setattr(obj, name, timed)

    def reset(self) -> None:
        self.total.clear()
        self.calls.clear()


def _specs(args):
    from dex_rl.core.types import TensorSpec
    return [
        TensorSpec("obs", (args.obs_dim,)),
        TensorSpec("action", (args.action_dim,)),
        TensorSpec("reward", ()),
        TensorSpec("done", (), dtype="bool"),
        TensorSpec("terminated", (), dtype="bool"),
        TensorSpec("truncated", (), dtype="bool"),
        TensorSpec("critic_obs", (args.critic_obs_dim,)),
    ]


def _trailing_specs(specs, n_step):
    """Mirror ``OffPolicy.trailing_tensor_specs`` for feed-forward SAC."""
    from dataclasses import replace
    out = []
    for spec in specs:
        steps = 0
        if spec.name in ("obs", "critic_obs"):
            steps = n_step
        elif spec.name in ("reward", "terminated", "truncated"):
            steps = n_step - 1
        out.append(replace(spec, trailing_steps=steps))
    return out


def _round_data(args, device):
    n = args.num_envs
    g = torch.Generator().manual_seed(0)
    return {
        "obs": torch.randn(n, args.obs_dim, generator=g).to(device),
        "action": torch.randn(n, args.action_dim, generator=g).to(device),
        "reward": torch.randn(n, generator=g).to(device),
        "done": (torch.rand(n, generator=g) < 0.01).to(device),
        "terminated": (torch.rand(n, generator=g) < 0.005).to(device),
        "truncated": (torch.rand(n, generator=g) < 0.005).to(device),
        "critic_obs": torch.randn(n, args.critic_obs_dim, generator=g).to(device),
    }


class SlotHarness:
    """The dex-rl SlotBuffer driven the way LocalCollector and OffPolicy drive it."""

    name = "slot"

    def __init__(self, args, timers: Timers) -> None:
        from dex_rl.algos.off_policy.replay import draw_nstep
        from dex_rl.buffers import ReplayRules, SlotBuffer
        from dex_rl.buffers.sampling import UniformWindows

        self.args, self.timers = args, timers
        self.cuda = torch.device(args.device).type == "cuda"
        self.span = args.n_step + 1  # no terminal_<obs> boundary field: OffPolicy.min_draw_span
        rules = ReplayRules.from_config({"retention": "RecycleOldest", "flow_control": "NoFlowControl"})
        t0 = time.perf_counter()
        self.buf = SlotBuffer(args.horizon, args.num_envs, args.device, capacity_slots=args.capacity_slots,
                              min_complete_slots=args.min_complete_slots, replay_rules=rules,
                              learner_read="zero_copy", window_mode=args.window_mode)
        specs = _specs(args)
        if args.window_mode == "trailing":
            specs = _trailing_specs(specs, args.n_step)
        self.strategy = UniformWindows()
        # Same order as Algorithm.bind_buffer: composition check, then allocation.
        self.buf.check_composition(self.strategy, "window", min_draw_span=self.span,
                                   consumer="bench", specs=specs)
        self.buf.create_from_specs(specs)
        self.construct_s = time.perf_counter() - t0
        self.draw_nstep = draw_nstep
        self.next_keys = ["obs", "critic_obs"]
        self.cursor = 0
        self.version = 0
        self.pending: list[tuple[object, int]] = []
        self.data = _round_data(args, args.device)
        for op in DRAW_OPS + ROLLOUT_OPS + ("read_since",):
            timers.wrap(self.buf, op)

    @property
    def capacity_rounds(self) -> int:
        return self.buf.capacity_rounds

    def rollout(self) -> None:
        buf, T = self.buf, self.args.horizon
        handle = buf.begin_rollout(self.version)
        for _ in range(T):
            buf.add_timestep(handle, **self.data)
            if self.args.window_mode == "trailing":
                self._write_trailing_rows()
        buf.end_rollout(handle)
        if self.args.window_mode == "trailing":
            self.pending.append((handle, 0))
        self.version += 1

    def _write_trailing_rows(self) -> None:
        # LocalCollector._write_trailing_rows: pending slots take one tail row per env step.
        steps = self.buf.trailing_steps
        length = max(steps.values())
        for i, (handle, offset) in enumerate(self.pending):
            fields = {k: self.data[k] for k, count in steps.items() if offset < count}
            self.buf.write_timestep(handle, self.args.horizon + offset, **fields)
            if offset + 1 == length:
                self.buf.complete_rollout(handle)
            self.pending[i] = (handle, offset + 1)
        self.pending = [(h, o) for h, o in self.pending if o < length]

    def ready(self) -> bool:
        return self.buf.ready_to_draw()

    def draw(self, batch_size: int) -> dict:
        with self.timers.time("draw"):
            return self.draw_nstep(
                self.buf,
                batch_size,
                strategy=self.strategy,
                n_step=self.args.n_step,
                next_keys=self.next_keys,
            )

    def normalizer_read(self) -> int:
        with self.timers.time("normalizer"):
            self.cursor, fresh = self.buf.read_since(self.cursor, self.next_keys)
        return int(fresh["obs"].shape[0]) if fresh else 0

    def stats(self) -> dict:
        return {"complete_slots": int(self.buf.complete_slots), "num_transitions": int(self.buf.num_transitions)}


class RingHarness:
    """develop's per-step ReplayBuffer at the same geometry (the pre-slot baseline)."""

    name = "ring"

    def __init__(self, args, timers: Timers) -> None:
        from dex_rl.buffers.replay import ReplayBuffer

        self.args, self.timers = args, timers
        self.cuda = torch.device(args.device).type == "cuda"
        t0 = time.perf_counter()
        self.buf = ReplayBuffer(args.capacity_slots // args.num_envs, args.num_envs, args.device)
        self.buf.create_from_specs(_specs(args))
        self.construct_s = time.perf_counter() - t0
        self.next_keys = ["obs", "critic_obs"]
        self.seen = 0
        self.data = _round_data(args, args.device)
        for op in ("add_timestep", "sample", "recent"):
            timers.wrap(self.buf, op)

    @property
    def capacity_rounds(self) -> int:
        return self.buf.T

    def rollout(self) -> None:
        for _ in range(self.args.horizon):
            self.buf.add_timestep(**self.data)

    def ready(self) -> bool:
        return self.buf.num_transitions >= self.args.min_complete_slots and self.buf.size > self.args.n_step

    def draw(self, batch_size: int) -> dict:
        with self.timers.time("draw"):
            return self.buf.sample(batch_size, n_step=self.args.n_step, gamma=GAMMA, next_keys=self.next_keys)

    def normalizer_read(self) -> int:
        with self.timers.time("normalizer"):
            fresh = min(self.buf.total_writes - self.seen, self.buf.size)
            self.seen = self.buf.total_writes
            if fresh <= 0:
                return 0
            out = self.buf.recent(fresh, self.next_keys)
        return int(out["obs"].shape[0])

    def stats(self) -> dict:
        return {"num_transitions": int(self.buf.num_transitions), "size_rows": int(self.buf.size)}


def run_rounds(h, rounds: int, batch_size: int, gradient_steps: int, draw: bool = True) -> int:
    """One learner iteration per round: collect, then update (normalizer read + draws)."""
    draws = 0
    for _ in range(rounds):
        h.rollout()
        if not draw or not h.ready():
            continue
        h.normalizer_read()
        for _ in range(gradient_steps):
            h.draw(batch_size)
            draws += 1
            if h.cuda:
                # Host timers above measure launch cost only; the device work is timed apart.
                with h.timers.time("cuda_sync"):
                    torch.cuda.synchronize()
    return draws


def report(timers: Timers, rounds: int, draws: int, title: str) -> dict:
    per_draw = {k: 1e3 * v / max(draws, 1) for k, v in timers.total.items()}
    per_round = {k: 1e3 * v / max(rounds, 1) for k, v in timers.total.items()}
    draw_total = per_draw.get("draw", 0.0)
    print(f"\n== {title}: {rounds} rounds, {draws} draws ==")
    print(f"{'op':<18}{'calls/round':>12}{'ms/call':>10}{'ms/draw':>10}{'ms/round':>10}{'% of draw':>10}")
    for name in sorted(timers.total, key=lambda k: -timers.total[k]):
        calls = timers.calls[name]
        ms_call = 1e3 * timers.total[name] / max(calls, 1)
        share = 100 * per_draw[name] / draw_total if draw_total else 0.0
        print(f"{name:<18}{calls / max(rounds, 1):>12.2f}{ms_call:>10.3f}{per_draw[name]:>10.3f}"
              f"{per_round[name]:>10.3f}{share:>10.1f}")
    rollout_ms = sum(per_round[k] for k in ROLLOUT_OPS if k in per_round)
    norm_ms = per_round.get("normalizer", 0.0)
    print(
        f"-- per round: rollout write {rollout_ms:.3f} ms, normalizer {norm_ms:.3f} ms, "
        f"draws {per_round.get('draw', 0.0):.3f} ms ({draws / max(rounds, 1):.1f} draws) => "
        f"buffer host total {rollout_ms + norm_ms + per_round.get('draw', 0.0):.3f} ms"
        + (
            f"; device work waited {per_round['cuda_sync']:.3f} ms"
            if "cuda_sync" in per_round
            else ""
        )
    )
    return {"ms_per_draw": per_draw, "ms_per_round": per_round, "calls": dict(timers.calls),
            "rounds": rounds, "draws": draws}


def profile_cprofile(fn: Callable[[], None], top: int) -> str:
    prof = cProfile.Profile()
    prof.enable()
    fn()
    prof.disable()
    out = io.StringIO()
    for key in ("cumulative", "tottime"):
        out.write(f"\n--- cProfile sorted by {key} (top {top}) ---\n")
        stats = pstats.Stats(prof, stream=out)
        stats.strip_dirs().sort_stats(key).print_stats(top)
    return out.getvalue()


def profile_torch(fn: Callable[[], None], draws: int, top: int) -> tuple[str, list[dict]]:
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU], record_shapes=False, with_stack=False) as prof:
        fn()
    rows = []
    for ev in prof.key_averages():
        if not ev.key.startswith("aten::") and not ev.key.startswith("bench/"):
            continue
        rows.append({"op": ev.key, "count": ev.count, "self_ms_total": ev.self_cpu_time_total / 1e3,
                     "cpu_ms_total": ev.cpu_time_total / 1e3,
                     "self_ms_per_draw": ev.self_cpu_time_total / 1e3 / max(draws, 1),
                     "count_per_draw": ev.count / max(draws, 1)})
    rows.sort(key=lambda r: -r["self_ms_total"])
    total_self = sum(r["self_ms_total"] for r in rows if r["op"].startswith("aten::"))
    out = io.StringIO()
    out.write(f"\n--- torch.profiler CPU aten ops over {draws} draws, sorted by self time (top {top}); "
              f"total aten self = {total_self / max(draws, 1):.3f} ms/draw ---\n")
    out.write(f"{'op':<36}{'calls/draw':>11}{'self ms/draw':>14}{'% aten':>8}\n")
    for r in rows[:top]:
        share = 100 * r["self_ms_total"] / total_self if total_self and r["op"].startswith("aten::") else 0.0
        out.write(f"{r['op']:<36}{r['count_per_draw']:>11.1f}{r['self_ms_per_draw']:>14.3f}{share:>8.1f}\n")
    watched = [r for r in rows if any(w in r["op"] for w in WATCH_OPS)]
    out.write("\n--- watched ops (syncs / scans / remaps / allocations) ---\n")
    for r in watched[:top]:
        out.write(f"{r['op']:<36}{r['count_per_draw']:>11.1f}{r['self_ms_per_draw']:>14.3f}\n")
    return out.getvalue(), rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=("slot", "ring"), default="slot")
    p.add_argument("--window_mode", choices=("default", "logical", "trailing"), default="logical")
    p.add_argument("--threads", type=int, default=0, help="torch.set_num_threads; 0 keeps the default")
    p.add_argument("--gradient_steps", type=int, default=2)
    p.add_argument("--rounds", type=int, default=20, help="measured steady-state rounds")
    p.add_argument("--fill_rounds", type=int, default=0,
                   help="rounds before measuring; 0 = capacity_rounds + 8 (ring wrapped at least once)")
    p.add_argument("--warmup_batch", type=int, default=0,
                   help="draw size during fill (marks blocks read so RecycleOldest can recycle); 0 = batch_size")
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--capacity_slots", type=int, default=8_388_608)
    p.add_argument("--horizon", type=int, default=1, help="rollout_horizon (slot T); default mode needs >= n_step+1")
    p.add_argument("--n_step", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16384)
    p.add_argument("--min_complete_slots", type=int, default=16384)
    p.add_argument("--obs_dim", type=int, default=8)
    p.add_argument("--action_dim", type=int, default=4)
    p.add_argument("--critic_obs_dim", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--profile", choices=("none", "cprofile", "torch", "both"), default="none")
    p.add_argument("--profile_rounds", type=int, default=5)
    p.add_argument("--profile_top", type=int, default=35)
    p.add_argument("--json", default=None, help="write the measured breakdown here")
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    if args.backend == "slot" and args.window_mode == "default" and args.horizon < args.n_step + 1:
        raise SystemExit(f"window_mode=default needs --horizon >= n_step+1={args.n_step + 1} (a window must fit a slot)")

    timers = Timers()
    h = SlotHarness(args, timers) if args.backend == "slot" else RingHarness(args, timers)
    label = f"{h.name}" + (f"/{args.window_mode}" if h.name == "slot" else "") + f" T={args.horizon} threads={torch.get_num_threads()}"
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[bench] {label}: construct {h.construct_s:.2f}s, capacity_rounds={h.capacity_rounds}, "
          f"batch={args.batch_size}, n_step={args.n_step}, gradient_steps={args.gradient_steps}, maxrss {rss0:.0f} MB")

    fill_rounds = args.fill_rounds or h.capacity_rounds + 8
    warm_batch = args.warmup_batch or args.batch_size
    t0 = time.perf_counter()
    warm_draws = run_rounds(h, fill_rounds, warm_batch, 1)
    fill_s = time.perf_counter() - t0
    print(f"[bench] filled {fill_rounds} rounds ({warm_draws} warm-up draws of {warm_batch}) in {fill_s:.1f}s; "
          f"{h.stats()}; maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    timers.reset()

    draws = run_rounds(h, args.rounds, args.batch_size, args.gradient_steps)
    result = report(timers, args.rounds, draws, f"{label} steady state")
    result.update(label=label, args=vars(args))

    if args.profile in ("cprofile", "both"):
        print(profile_cprofile(lambda: run_rounds(h, args.profile_rounds, args.batch_size, args.gradient_steps),
                               args.profile_top))
    if args.profile in ("torch", "both"):
        text, rows = profile_torch(
            lambda: run_rounds(h, args.profile_rounds, args.batch_size, args.gradient_steps),
            args.profile_rounds * args.gradient_steps, args.profile_top)
        print(text)
        result["torch_profile"] = rows[:200]
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1, default=str)


if __name__ == "__main__":
    main()
