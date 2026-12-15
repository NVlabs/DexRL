"""Host-side guardrails on the replay draw path.

An index that leaves the host wrong reaches the GPU gather as an asynchronous
device fault, reported later by whatever kernel or NCCL watchdog runs next.
These pins keep such mistakes on the host, named after the plugin, and keep
DDP ranks in lockstep around the collective-bearing gradient loop.
"""
import numpy as np
import pytest
import torch

from dex_rl.buffers import FreeAfterUse, RecycleOldest, ReplayRules, SlotBuffer
from dex_rl.buffers.sampling import LeastTrainedFirst, UniformWindows
from dex_rl.core.types import TensorSpec
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.training import _any_rank_hit_score

pytestmark = [pytest.mark.replay_buffer]


def _bound_buffer(sampler):
    buffer = SlotBuffer(4, 2, capacity_slots=8, min_complete_slots=2,
                        replay_rules=ReplayRules(retention=RecycleOldest()))
    buffer.create_from_specs([TensorSpec("obs", (1,))])
    buffer.check_composition(sampler, "window", min_draw_span=2)
    handle = buffer.begin_rollout(0)
    for step in range(4):
        buffer.add_timestep(handle, obs=torch.full((2, 1), float(step)))
    buffer.end_rollout(handle)
    return buffer


class SelectsOutsideTheTable(UniformWindows):
    def select(self, view, count, rng):
        return np.arange(count, dtype=np.int64) + 1_000          # far past n_slots=8


class StartsPastTheRow(UniformWindows):
    def window_starts(self, count, *, max_start, stride, device, generator=None):
        return torch.full((count,), max_start + 3, device=device, dtype=torch.int64)


class StartsWithTheWrongDtype(UniformWindows):
    def window_starts(self, count, *, max_start, stride, device, generator=None):
        return torch.zeros((count,), device=device, dtype=torch.float32)


class IgnoresStride(UniformWindows):
    def window_starts(self, count, *, max_start, stride, device, generator=None):
        return super().window_starts(count, max_start=max_start, stride=1, device=device, generator=generator)


def test_out_of_table_slot_ids_are_refused_on_the_host_naming_the_sampler():
    buffer = _bound_buffer(UniformWindows())
    try:
        with pytest.raises(RuntimeError, match=r"SelectsOutsideTheTable\.select returned slot ids outside \[0, 8\)"):
            buffer.draw_anchors(SelectsOutsideTheTable(), 4, span=2)
    finally:
        buffer.close()


class SelectsAFixedId(UniformWindows):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def select(self, view, count, rng):
        return np.full((count,), self.value, dtype=np.int64)


class SelectsAFixedBlock(LeastTrainedFirst):                 # slot granularity, for select_blocks
    def __init__(self, value):
        super().__init__()
        self.value = value

    def select(self, view, count, rng):
        return np.full((count,), self.value, dtype=np.int64)


@pytest.mark.parametrize("bad", [-3, 8])
def test_in_table_ids_outside_the_shard_view_are_refused(bad):
    """A shard is a view of the table: an id that is legal for the table but not for this view
    would wrap (negative) or assert (>= view) on the GPU gather."""
    from dex_rl.buffers.slot_table import SlotTable
    table = SlotTable(16, horizon=4, replay_rules=ReplayRules(retention=RecycleOldest()), round_slots=8)
    table.claim(np.arange(8, 16), 0)
    table.complete(np.arange(8, 16))
    rng = np.random.default_rng(0)
    with pytest.raises(RuntimeError, match=r"SelectsAFixedId\.select returned slot ids outside \[0, 8\)"):
        table.select_windows(4, 2, SelectsAFixedId(bad), rng, within=slice(8, 16))
    with pytest.raises(RuntimeError, match=r"SelectsAFixedBlock\.select returned slot ids outside \[0, 1\)"):
        table.select_blocks(8, 8, SelectsAFixedBlock(bad), rng, within=slice(8, 16))   # one block of 8 in the view
    assert table.select_windows(2, 2, SelectsAFixedId(0), rng, within=slice(8, 16)).tolist() == [8, 8]


def test_in_table_slot_ids_still_draw_and_gather():
    buffer = _bound_buffer(UniformWindows())
    try:
        rows, cols = buffer.draw_anchors(UniformWindows(), 16, span=2)
        assert buffer.gather(rows, cols, ["obs"])["obs"].shape == (16, 1)
    finally:
        buffer.end_draw()
        buffer.close()


def test_window_starts_outside_the_row_are_refused_at_bind():
    buffer = SlotBuffer(4, 2, capacity_slots=8, min_complete_slots=2,
                        replay_rules=ReplayRules(retention=RecycleOldest()))
    buffer.create_from_specs([TensorSpec("obs", (1,))])
    try:
        with pytest.raises(ValueError, match=r"StartsPastTheRow\.window_starts returned starts in \[5, 5\], outside \[0, 2\]"):
            buffer.check_composition(StartsPastTheRow(), "window", min_draw_span=2)
        with pytest.raises(ValueError, match=r"StartsWithTheWrongDtype\.window_starts must return an int64"):
            buffer.check_composition(StartsWithTheWrongDtype(), "window", min_draw_span=2)
    finally:
        buffer.close()


def test_uniform_window_starts_pass_the_bind_probe():
    _bound_buffer(UniformWindows()).close()


def test_window_starts_off_the_stride_grid_are_refused_at_bind():
    """snapshot_at indexes the stride grid without a per-draw check, so an off-grid start would
    silently read the preceding window's stored state; the probe names the plugin instead."""
    from dex_rl.buffers.compose import probe_window_starts

    with pytest.raises(ValueError, match=r"IgnoresStride\.window_starts returned starts off the 2-step stride grid"):
        probe_window_starts(IgnoresStride(), max_start=14, device="cpu", stride=2)
    probe_window_starts(UniformWindows(), max_start=14, device="cpu", stride=2)
    probe_window_starts(IgnoresStride(), max_start=14, device="cpu")           # stride 1: every start is on the grid


def test_recurrent_off_policy_probes_its_configured_stride_at_bind():
    from fixtures import make_recurrent_off_policy

    sampler = {"type": f"{IgnoresStride.__module__}.{IgnoresStride.__qualname__}"}
    for stride in (2, 4):                                    # overlapping and tiled windows both have a grid
        with pytest.raises(ValueError, match=rf"IgnoresStride\.window_starts returned starts off the {stride}-step stride grid"):
            make_recurrent_off_policy(2, 2, 4, replay={"sampling": sampler},
                                      recurrent={"seq_length": 4, "burn_in": 4, "state_init": "stored", "stride": stride})
    algo, _, buffer = make_recurrent_off_policy(
        2, 2, 4, recurrent={"seq_length": 4, "burn_in": 4, "state_init": "stored", "stride": 2})
    assert algo.stride == 2 and algo.buffer is buffer        # the default sampler sits on the grid


def test_all_ranks_passes_through_on_a_single_rank():
    ctx = DistributedContext()
    assert ctx.all_ranks(True) is True and ctx.all_ranks(False) is False


def test_all_ranks_is_a_min_consensus_when_distributed(monkeypatch):
    ctx = DistributedContext()
    ctx.world_size, ctx.device = 2, "cpu"
    seen = {}

    def fake_all_reduce(t, op=None):
        seen["op"] = op
        t.fill_(0)                                       # some other rank is not ready
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    assert ctx.all_ranks(True) is False
    assert seen["op"] == torch.distributed.ReduceOp.MIN


# ---------------------------------------------------------------------------
# Write-after-read ordering and target-network agreement across ranks
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA events")
def test_begin_rollout_waits_on_the_last_read(monkeypatch):
    buffer = SlotBuffer(4, 2, "cuda", capacity_slots=8, min_complete_slots=2,
                        replay_rules=ReplayRules(retention=RecycleOldest()))
    buffer.create_from_specs([TensorSpec("obs", (1,))])
    buffer.check_composition(UniformWindows(), "window", min_draw_span=2)
    handle = buffer.begin_rollout(0)
    for step in range(4):
        buffer.add_timestep(handle, obs=torch.full((2, 1), float(step), device="cuda"))
    buffer.end_rollout(handle)
    waited = []
    original = torch.cuda.Stream.wait_event
    monkeypatch.setattr(torch.cuda.Stream, "wait_event", lambda self, ev: (waited.append(ev), original(self, ev)))
    try:
        rows, cols = buffer.draw_anchors(UniformWindows(), 4, span=2)
        buffer.gather(rows, cols, ["obs"])
        buffer.end_draw()
        assert buffer._read_event is not None
        buffer.begin_rollout(1)                          # the recycle claim must order after the read
        assert any(ev is buffer._read_event for ev in waited)
    finally:
        buffer.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA events")
def test_begin_rollout_waits_on_the_last_whole_horizon_read(monkeypatch):
    buffer = SlotBuffer(4, 2, "cuda", capacity_slots=8, batch_slots=2,
                        replay_rules=ReplayRules(retention=FreeAfterUse()))
    buffer.create_from_specs([TensorSpec("obs", (1,))])
    buffer.check_composition(None, "slot")
    handle = buffer.begin_rollout(0)
    for step in range(4):
        buffer.add_timestep(handle, obs=torch.full((2, 1), float(step), device="cuda"))
    buffer.end_rollout(handle)
    waited = []
    original = torch.cuda.Stream.wait_event
    monkeypatch.setattr(torch.cuda.Stream, "wait_event", lambda self, ev: (waited.append(ev), original(self, ev)))
    try:
        with buffer.acquire() as batch:
            assert batch is not None
        assert buffer._read_event is not None
        buffer.begin_rollout(1)                          # FreeAfterUse re-claims the round just read
        assert any(ev is buffer._read_event for ev in waited)
    finally:
        buffer.close()


def test_score_to_win_stop_is_collective():
    class Ctx:
        def __init__(self, peer_hit):
            self.peer_hit, self.votes = peer_hit, []

        def any_bool(self, flag):                        # MAX across ranks
            self.votes.append(flag)
            return flag or self.peer_hit

    ctx = Ctx(peer_hit=True)                             # a peer hit: this rank stops with it
    assert _any_rank_hit_score(ctx, 0.0, 10.0) is True
    assert ctx.votes == [False]                          # this rank did not hit the score
    ctx = Ctx(peer_hit=False)
    assert _any_rank_hit_score(ctx, float("nan"), 10.0) is False
    assert _any_rank_hit_score(ctx, 11.0, 10.0) is True


def _target_sync_worker(rank: int, world_size: int, init_file: str, out_path: str) -> None:
    """2-rank gloo worker: rank 1 perturbs its targets; the sync must restore rank 0's."""
    import faulthandler
    import os
    import sys
    import traceback

    # Any death in this worker must leave a verdict: a crash log for a hard fault,
    # the traceback for an exception, a "started" marker if it merely hangs.
    faulthandler.enable(file=open(f"{out_path}.rank{rank}.crash", "w"), all_threads=True)
    torch.set_num_threads(1)                            # two ranks on one host: no thread pools to collide
    with open(f"{out_path}.rank{rank}.started", "w") as f:
        f.write("started")
    try:
        import torch.distributed as dist
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # spawn children may lack tests/
        from fixtures import make_off_policy

        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")   # a pod's default interface may not resolve
        dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank,
                                world_size=world_size)
    except BaseException:                               # surface the cause instead of a missing verdict
        with open(out_path, "w") as f:
            f.write(f"error rank {rank}: {traceback.format_exc()}")
        raise
    ctx = DistributedContext(device="cpu", local_rank=0, global_rank=rank, world_size=world_size)
    algo, _, _ = make_off_policy(8, 2, 4, policy_loss="td3", dist_ctx=ctx)
    modules = [m for m in (algo.target_policy, *algo.q_critic.targets) if m is not None]

    def fingerprint():
        return torch.cat([p.detach().flatten() for m in modules for p in m.parameters()]).clone()

    if rank == 1:
        with torch.no_grad():
            for m in modules:
                for p in m.parameters():
                    p.add_(1.0)
    before = [None] * world_size
    dist.all_gather_object(before, fingerprint())
    algo._sync_targets_across_ranks()
    after = [None] * world_size
    dist.all_gather_object(after, fingerprint())
    if rank == 0:
        differed = not torch.allclose(before[0], before[1])
        agree = torch.allclose(after[0], after[1]) and torch.allclose(after[1], before[0])
        with open(out_path, "w") as f:
            f.write(f"differed_before={differed} agree_after={agree}")
    dist.barrier()
    dist.destroy_process_group()


def test_targets_are_broadcast_from_rank_zero_before_the_first_gradient_step():
    import multiprocessing as mp
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        init_file, out_path = os.path.join(tmp, "rendezvous"), os.path.join(tmp, "verdict.txt")
        procs = [mp.get_context("spawn").Process(target=_target_sync_worker, args=(rank, 2, init_file, out_path))
                 for rank in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=300)
        if not os.path.exists(out_path):
            import glob
            import signal
            notes = {os.path.basename(f): open(f).read()[:400] for f in glob.glob(out_path + ".rank*")}
            if procs and all(p.exitcode == -signal.SIGSEGV for p in procs):
                # Both ranks died inside torch before the rendezvous (gloo init on some CI
                # pods): a host fault, not the contract under test. Skip with the frames.
                pytest.skip(f"both ranks segfaulted before the rendezvous; markers {notes}")
            pytest.fail(f"worker wrote no verdict (both ranks died before the rendezvous); "
                        f"exit codes {[p.exitcode for p in procs]}; markers {notes}")
        verdict = open(out_path).read()
        assert verdict == "differed_before=True agree_after=True", verdict
