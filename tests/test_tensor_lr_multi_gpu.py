"""Learning rates under multi-GPU training (two CUDA devices, one process per GPU).

Without ``algo_cfg.cuda_graph`` a ``capturable: true`` optimizer keeps a FLOAT lr, under DDP as
anywhere: no tensor to read, no device-to-host sync per metric (a recording gives its optimizers
the tensor lr, on every rank, see ``StepRunner.register``).
The dex-rl schedulers' ``broadcast_lr`` keeps the value in lockstep across ranks, ``current_lr``
reports it from the host, and ``restore_optimizer_state`` lands a checkpoint's value while keeping
the float. The tensor path is exercised per rank too: ``tensorize_lr`` puts the tensor on that
rank's own device (also when the tensor arrived on another device) with its host copy.
"""
import os
import queue
import socket

import pytest
import torch
import torch.multiprocessing as mp

WORLD = 2
LR0 = 1e-3
RESTORED_LR = 2e-4


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, port: int, backend: str, results) -> None:
    import torch.distributed as dist

    from dex_rl.utils.distributed import DistributedContext
    from dex_rl.utils.lr_scheduler import LinearLRScheduler
    from dex_rl.utils.optim import (
        build_optimizer,
        current_lr,
        restore_optimizer_state,
        tensorize_lr,
    )

    os.environ.update({"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(WORLD),
                       "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)})
    if backend == "gloo":
        os.environ["DEX_RL_LOCAL"] = "1"
    ctx = DistributedContext.from_env()
    device = torch.device(ctx.device)
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2).to(device)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index])
    params = list(ddp.parameters())
    opt = build_optimizer(params, {"type": "torch.optim.Adam", "lr": LR0,
                                   "capturable": True, "fused": True})
    sched = LinearLRScheduler(opt, num_updates=4, lr_min=0.0, dist_ctx=ctx)
    out = {"is_float": [], "value": []}
    x = torch.randn(8, 4, device=device)
    for _ in range(3):
        loss = ddp(x).pow(2).mean()
        ctx.backward_step(loss, opt, params)
        sched.step()
        out["is_float"].append(isinstance(opt.param_groups[0]["lr"], float))
        out["value"].append(current_lr(opt, sched))

    # Rank 0's checkpoint restored on every rank: the float stays a float at the saved value.
    state = [opt.state_dict() if rank == 0 else None]
    dist.broadcast_object_list(state, src=0)
    state[0]["param_groups"][0]["lr"] = RESTORED_LR
    restore_optimizer_state(opt, state[0])
    out["restored_is_float"] = isinstance(opt.param_groups[0]["lr"], float)
    out["restored_value"] = current_lr(opt)
    loss = ddp(x).pow(2).mean()
    ctx.backward_step(loss, opt, params)                 # the fused step with the restored lr

    # The tensor path, per rank: a tensor that arrived on another device lands on this rank's.
    other = torch.device(f"cuda:{(rank + 1) % WORLD}")
    opt.param_groups[0]["lr"] = torch.tensor(LR0, device=other)
    tensorize_lr(opt)
    lr = opt.param_groups[0]["lr"]
    out["tensor_device_index"] = lr.device.index
    out["tensor_host_value"] = lr.host_value
    torch.cuda.synchronize(device)
    ctx.close()
    results.put((rank, out))


def _collect(procs, results, expected: int) -> dict:
    """Gather one result per rank; fail fast on a rank that died before reporting."""
    outs = {}
    while len(outs) < expected:
        try:
            rank, out = results.get(timeout=5)
            outs[rank] = out
        except queue.Empty:
            dead = [(i, p.exitcode) for i, p in enumerate(procs) if p.exitcode not in (None, 0)]
            if dead:
                raise AssertionError(f"rank(s) died before reporting: {dead}")
    return outs


@pytest.mark.skipif(torch.cuda.device_count() < WORLD, reason="needs two CUDA devices")
# gloo is dex-rl's documented co-located-workstation backend (``DEX_RL_LOCAL=1``) and runs this in
# ~3 s; NCCL takes minutes to bring up a communicator across this box's two GPU generations. The
# lr handling under test is backend-independent; ``DEX_RL_TEST_DDP_BACKEND=nccl`` runs the real one.
@pytest.mark.parametrize("backend", [os.environ.get("DEX_RL_TEST_DDP_BACKEND", "gloo")])
def test_the_lr_stays_a_host_float_per_rank_and_in_lockstep(backend):
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(rank, port, backend, results))
             for rank in range(WORLD)]
    for p in procs:
        p.start()
    try:
        outs = _collect(procs, results, WORLD)
    finally:
        for p in procs:
            p.join(timeout=60)
            if p.is_alive():            # a rank left blocking in a collective after its peer failed
                p.terminate()
                p.join(timeout=10)
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    assert sorted(outs) == list(range(WORLD))
    for rank, out in outs.items():
        assert all(out["is_float"]), f"rank {rank}: a tensor lr appeared under DDP"
        assert out["restored_is_float"] and out["restored_value"] == pytest.approx(RESTORED_LR)
        assert out["tensor_device_index"] == rank, "tensorize_lr must land on the rank's own device"
        assert out["tensor_host_value"] == pytest.approx(LR0)
    # LinearLRScheduler over num_updates=4 from 1e-3: 7.5e-4, 5e-4, 2.5e-4 -- identical on every rank.
    assert outs[0]["value"] == pytest.approx([7.5e-4, 5e-4, 2.5e-4])
    assert outs[1]["value"] == outs[0]["value"]
