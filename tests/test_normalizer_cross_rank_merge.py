"""Cross-rank RunningNorm merge correctness — fresh and resumed.

The merge reduces each rank's delta since its synced baseline, so it is
correct only when ranks share an identical baseline: fresh init (Σx²
baseline must equal initial_count, not 0) and resume (every rank loads the
checkpoint). Both must converge to stats identical across ranks and equal
to one norm that absorbed all ranks' data.
"""
from __future__ import annotations

import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_rl.utils.running_norm import RunningNorm, merge_running_norms_across_ranks

SHAPE = (3,)
WORLD = 2


def _rank_data(rank: int) -> torch.Tensor:
    """Distinct, deterministic per-rank batch → divergent pre-merge stats."""
    g = torch.Generator().manual_seed(100 + rank)
    return torch.randn(20, *SHAPE, generator=g) + rank


def _fresh_norm() -> RunningNorm:
    return RunningNorm(SHAPE, clip=5.0, initial_count=1.0)


def _resumed_norm(ckpt_path: str) -> RunningNorm:
    norm = _fresh_norm()
    norm.load_state_dict(torch.load(ckpt_path, weights_only=True))
    return norm


def _write_checkpoint(path: str) -> None:
    norm = _fresh_norm()
    norm.update(torch.randn(50, *SHAPE, generator=torch.Generator().manual_seed(0)))
    torch.save(norm.state_dict(), path)


# ── Single-process preconditions (no spawn) ────────────────────────────

def test_fresh_synced_baseline_is_self_consistent():
    """Σx² baseline must equal (var+mean²)·count, else the first merge
    inflates variance."""
    n = _fresh_norm()
    assert torch.equal(n._synced_n, n.count)
    assert torch.equal(n._synced_sum_x, n.mean * n.count)
    assert torch.equal(n._synced_sum_xsq, (n.var + n.mean * n.mean) * n.count)


def test_independent_load_yields_identical_baseline():
    """Two ranks loading the same checkpoint get identical baselines —
    the precondition the resume-path merge depends on."""
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "ckpt.pt")
        _write_checkpoint(ckpt)
        a, b = _resumed_norm(ckpt), _resumed_norm(ckpt)
        for buf in ("_synced_n", "_synced_sum_x", "_synced_sum_xsq", "mean", "var", "count"):
            assert torch.equal(getattr(a, buf), getattr(b, buf)), buf


def test_the_merge_reads_nothing_on_the_host(monkeypatch):
    """The off-policy ``reward_std`` path merges once per gradient step, so the zero-count skip
    is a ``torch.where`` on device, not an ``item()``. The process group is stood in for: a
    world of two whose all-reduce doubles every delta (an identical peer) -- the merged count
    doubles, mean and var stay -- and a never-updated norm keeps its seed state."""
    merged = _fresh_norm()
    merged.update(_rank_data(0))
    idle = _fresh_norm()
    empty = RunningNorm(SHAPE, clip=5.0)             # initial_count 0: nothing counted anywhere
    before = {k: v.clone() for k, v in idle.state_dict().items()}
    before_empty = {k: v.clone() for k, v in empty.state_dict().items()}
    # The reference the old (host-read) arithmetic produced for an identical peer.
    cur_n, cur_sx = merged.count.clone(), (merged.mean * merged.count).clone()
    cur_xx = ((merged.var + merged.mean * merged.mean) * merged.count).clone()
    ref_n = merged._synced_n + 2 * (cur_n - merged._synced_n)
    ref_sx = merged._synced_sum_x + 2 * (cur_sx - merged._synced_sum_x)
    ref_xx = merged._synced_sum_xsq + 2 * (cur_xx - merged._synced_sum_xsq)
    ref_mean = ref_sx / ref_n
    ref_var = (ref_xx / ref_n - ref_mean * ref_mean).clamp(min=0)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None: t.mul_(2))
    reads = {"n": 0}
    # Every spelling of a host read: ``item()``, ``float()``, ``bool()`` / ``if`` / ``and``,
    # ``int()`` -- a regression to ``if new_n > 0`` or ``float(new_n)`` must count too.
    for name in ("item", "__float__", "__bool__", "__int__"):
        original = getattr(torch.Tensor, name)

        def counting(self, _original=original):
            reads["n"] += 1
            return _original(self)

        monkeypatch.setattr(torch.Tensor, name, counting)
    merge_running_norms_across_ranks([merged, idle, empty])

    assert reads["n"] == 0, "the merge read a count on the host"
    torch.testing.assert_close(merged.count, ref_n)
    torch.testing.assert_close(merged.mean, ref_mean)
    torch.testing.assert_close(merged.var, ref_var)
    assert torch.equal(merged._synced_n, ref_n), "the next merge must subtract this baseline"
    for k, v in idle.state_dict().items():
        assert torch.equal(v, before[k]), f"the idle norm's {k} moved"
    for k, v in empty.state_dict().items():
        assert torch.equal(v, before_empty[k]), f"the empty norm's {k} moved (count 0 divides nothing)"
    assert torch.isfinite(empty.mean).all() and torch.isfinite(empty.var).all()


# ── Multi-process merge (gloo, 2 ranks) ─────────────────────────────────

def _merge_worker(rank: int, init_file: str, ckpt: str, out_tmpl: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    dist.init_process_group(
        backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    norm = _resumed_norm(ckpt) if ckpt else _fresh_norm()
    norm.update(_rank_data(rank))            # divergent per-rank update
    merge_running_norms_across_ranks([norm])
    torch.save({"mean": norm.mean.clone(), "var": norm.var.clone(),
                "count": norm.count.clone()}, out_tmpl.format(rank))
    dist.barrier()
    dist.destroy_process_group()


def _run_merge(ckpt: str | None):
    """Spawn 2 ranks, merge, return each rank's (mean,var,count) + the
    single-process reference absorbing both ranks' data."""
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "rendezvous")
        out_tmpl = os.path.join(tmp, "stats_{}.pt")
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_merge_worker, args=(r, init_file, ckpt or "", out_tmpl))
                 for r in range(WORLD)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=120)
        for p in procs:
            assert p.exitcode == 0, f"worker exited with {p.exitcode}"
        ranks = [torch.load(out_tmpl.format(r), weights_only=True) for r in range(WORLD)]

    ref = _resumed_norm(ckpt) if ckpt else _fresh_norm()
    for r in range(WORLD):
        ref.update(_rank_data(r))
    return ranks, ref


def _assert_identical_and_correct(ranks, ref):
    for buf in ("mean", "var", "count"):            # ranks converge
        assert torch.equal(ranks[0][buf], ranks[1][buf]), buf
    assert torch.allclose(ranks[0]["mean"], ref.mean, rtol=1e-6, atol=1e-9)
    assert torch.allclose(ranks[0]["var"], ref.var, rtol=1e-6, atol=1e-9)
    assert torch.equal(ranks[0]["count"], ref.count)


def test_fresh_merge_is_rank_identical_and_correct():
    """Regression: fails pre-fix (variance inflated by (W-1)·initial_count)."""
    _assert_identical_and_correct(*_run_merge(ckpt=None))


def test_resume_merge_is_rank_identical_and_correct():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "ckpt.pt")
        _write_checkpoint(ckpt)
        _assert_identical_and_correct(*_run_merge(ckpt=ckpt))
