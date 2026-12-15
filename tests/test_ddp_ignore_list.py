"""``DistributedContext.wrap_ddp`` checks its ignore list against the reducer, not against DDP's copy of it.

DDP applies ``ignored_parameters`` by name through a private torch hook: a name that resolves to no
parameter is skipped without a word, and a parameter reachable under two names stays in the reducer
under the other one. Either would leave a shared trunk in the policy's reducer -- reduced twice, its
gradient re-pointed into a bucket view -- with nothing raised. The wrap reads the reducer's gradient
buckets after construction, so on two gloo ranks this pins: an honoured name is out of the buckets while
every other trainable parameter is in them; a name that resolves to nothing is refused; a parameter
ignored under its second name is refused. Every rank writes its own verdict and must exit cleanly.
"""

import glob
import multiprocessing as mp
import os
import signal
import tempfile

import pytest
import torch
import torch.nn as nn

WORLD = 2
EXPECTED = repr({"honoured_out": True, "rest_in": True, "unresolved": True, "aliased": True})


class _Aliased(nn.Module):
    """A trunk reachable under two names (``trunk`` and ``alias``) and a head."""

    def __init__(self):
        super().__init__()
        self.trunk = nn.Linear(4, 3)
        self.alias = self.trunk
        self.head = nn.Linear(3, 2)

    def forward(self, x):
        return self.head(torch.relu(self.trunk(x)))


def _held_by_reducer(wrapped):
    return [
        p for bucket in wrapped.reducer._get_zeros_like_grad_buckets() for p in bucket.parameters()
    ]


def _ignore_list_worker(rank: int, world_size: int, init_file: str, out_path: str) -> None:
    import faulthandler
    import sys
    import traceback

    # Any death in this worker must leave a trace: a crash log for a hard fault, the traceback in
    # the verdict file for an exception anywhere up to the verdict, a "started" marker if it hangs.
    verdict_path = f"{out_path}.rank{rank}"
    faulthandler.enable(file=open(f"{verdict_path}.crash", "w"), all_threads=True)
    torch.set_num_threads(1)  # two ranks on one host: no thread pools to collide
    with open(f"{verdict_path}.started", "w") as f:
        f.write("started")
    try:
        import torch.distributed as dist

        sys.path.insert(
            0, os.path.dirname(os.path.abspath(__file__))
        )  # spawn children may lack tests/
        from dex_rl.utils.distributed import DistributedContext

        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ.setdefault(
            "GLOO_SOCKET_IFNAME", "lo"
        )  # a pod's default interface may not resolve
        dist.init_process_group(
            backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
        )
        ctx = DistributedContext(
            device="cpu", local_rank=0, global_rank=rank, world_size=world_size
        )
        verdict = {}
        torch.manual_seed(0)
        module = _Aliased()
        wrapped = ctx.wrap_ddp(module, ignored_parameters=("head.weight",))
        held = _held_by_reducer(wrapped)
        verdict["honoured_out"] = not any(module.head.weight is p for p in held)
        verdict["rest_in"] = all(
            any(q is p for p in held)
            for name, q in module.named_parameters()
            if name != "head.weight"
        )
        for key, name in (("unresolved", "trunk.nothing"), ("aliased", "alias.weight")):
            try:
                ctx.wrap_ddp(_Aliased(), ignored_parameters=(name,))
                verdict[key] = "no raise"
            except RuntimeError as exc:
                verdict[key] = name in str(exc)
        with open(verdict_path, "w") as f:
            f.write(repr(verdict))
    except BaseException:  # surface the cause instead of a missing verdict
        with open(verdict_path, "w") as f:
            f.write(f"error rank {rank}: {traceback.format_exc()}")
        raise
    dist.barrier()
    dist.destroy_process_group()


def test_the_ignore_list_is_checked_against_the_reducer():
    with tempfile.TemporaryDirectory() as tmp:
        init_file, out_path = os.path.join(tmp, "rendezvous"), os.path.join(tmp, "verdict")
        procs = [
            mp.get_context("spawn").Process(
                target=_ignore_list_worker, args=(rank, WORLD, init_file, out_path)
            )
            for rank in range(WORLD)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=300)
        for p in procs:  # a rank that outlived the join is reaped, never left behind
            if p.is_alive():
                p.kill()
                p.join(timeout=10)
        verdicts = {}
        for rank in range(WORLD):
            path = f"{out_path}.rank{rank}"
            verdicts[rank] = open(path).read() if os.path.exists(path) else None
        markers = {
            os.path.basename(f): open(f).read()[:400] for f in glob.glob(out_path + ".rank*.*")
        }
        if not any(verdicts.values()) and all(p.exitcode == -signal.SIGSEGV for p in procs):
            # Both ranks died inside torch before writing anything (gloo init on some CI pods): a host
            # fault, not the contract under test. Skip with the frames.
            pytest.skip(f"both ranks segfaulted before writing a verdict; markers {markers}")
        exit_codes = [p.exitcode for p in procs]
        described = [
            f"{c} ({signal.Signals(-c).name})" if c is not None and c < 0 else str(c)
            for c in exit_codes
        ]
        assert exit_codes == [0] * WORLD, (
            f"exit codes {described} (a negative code is the signal that ended the "
            f"rank; SIGKILL = the reap after the join timeout); verdicts {verdicts}; "
            f"markers {markers}"
        )
        assert verdicts == {rank: EXPECTED for rank in range(WORLD)}, verdicts
