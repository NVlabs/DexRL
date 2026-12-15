"""Non-finite hardening from the async 3:1 blow-up post-mortem.

Two holes, both of which turned one bad batch into a permanently poisoned
run: (1) backward_step with GradScaler off had no inf/nan step-skip —
clip_grad_norm_ scales by max_norm/inf = 0·inf = NaN and one optimizer
step NaN'd the whole policy Adam group; (2) RunningNorm.update folded a
non-finite batch into its fp64 running stats, after which every
normalize() emits NaN forever.
"""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.amp.grad_scaler import GradScaler
from torch.utils._python_dispatch import TorchDispatchMode

from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.running_norm import RunningNorm


def _ctx():
    return DistributedContext(device="cpu")


def test_backward_step_skips_on_nonfinite_grads():
    net = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    before = [p.detach().clone() for p in net.parameters()]

    loss = net(torch.ones(2, 4)).sum() * float("inf")
    _ctx().backward_step(loss, opt, net.parameters())

    for p, b in zip(net.parameters(), before):
        assert torch.equal(p, b), "step must be SKIPPED on non-finite grads"
        assert p.grad is None, "grads must be cleared after a skipped step"
        assert torch.isfinite(p).all()


def test_backward_step_normal_path_still_steps():
    net = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    before = [p.detach().clone() for p in net.parameters()]

    loss = net(torch.ones(2, 4)).pow(2).sum()
    _ctx().backward_step(loss, opt, net.parameters())

    assert any(not torch.equal(p, b)
               for p, b in zip(net.parameters(), before))
    assert all(torch.isfinite(p).all() for p in net.parameters())


@pytest.mark.parametrize("disabled_scaler", [False, True])
def test_backward_step_can_fail_before_a_nonfinite_optimizer_step(disabled_scaler: bool) -> None:
    net = torch.nn.Linear(4, 1)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.1)
    before = [parameter.detach().clone() for parameter in net.parameters()]
    scaler = torch.amp.GradScaler("cuda", enabled=False) if disabled_scaler else None
    loss = net(torch.ones(2, 4)).sum() * float("inf")
    with pytest.raises(RuntimeError, match="non-finite"):
        _ctx().backward_step(
            loss, optimizer, net.parameters(), scaler=scaler, fail_on_nonfinite=True
        )
    assert not optimizer.state
    for parameter, expected in zip(net.parameters(), before, strict=True):
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


def test_fail_on_nonfinite_keeps_finite_optimizer_steps() -> None:
    parameter = torch.nn.Parameter(torch.ones(4))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    norm = _ctx().backward_step(
        parameter.square().sum(), optimizer, [parameter], fail_on_nonfinite=True
    )
    assert torch.isfinite(norm) and torch.isfinite(parameter).all()
    assert not torch.equal(parameter, torch.ones(4))


@pytest.mark.parametrize("overflow", [False, True])
def test_fail_on_nonfinite_preserves_enabled_scaler_semantics(overflow: bool) -> None:
    parameter = torch.nn.Parameter(torch.ones(4))
    optimizer = torch.optim.Adam([parameter], lr=0.1)
    scaler = GradScaler("cpu", init_scale=8.0)
    before = parameter.detach().clone()
    loss = parameter.square().sum()
    if overflow:
        loss = loss * float("inf")
    norm = _ctx().backward_step(loss, optimizer, [parameter], scaler=scaler, fail_on_nonfinite=True)
    if overflow:
        torch.testing.assert_close(parameter, before, rtol=0, atol=0)
        assert not optimizer.state
        assert scaler.get_scale() == 4.0 and not torch.isfinite(norm)
    else:
        assert not torch.equal(parameter, before)
        assert scaler.get_scale() == 8.0 and torch.isfinite(norm)


def _nonfinite_ddp_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(4, 1))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        loss = model(torch.ones(2, 4)).sum()
        if rank == 1:
            loss = loss * float("nan")
        context = DistributedContext(device="cpu", global_rank=rank, world_size=2)
        with pytest.raises(RuntimeError, match="non-finite"):
            context.backward_step(loss, optimizer, model.parameters(), fail_on_nonfinite=True)
        assert not optimizer.state
        for parameter, expected in zip(model.parameters(), before, strict=True):
            torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_nonfinite_gradient_aborts_both_ddp_ranks(tmp_path: Path) -> None:
    mp.spawn(_nonfinite_ddp_worker, args=(str(tmp_path / "gloo"),), nprocs=2)


def test_running_norm_skips_nonfinite_batch():
    rn = RunningNorm(3)
    rn.update(torch.randn(16, 3))
    mean, var, count = rn.mean.clone(), rn.var.clone(), rn.count.clone()

    bad = torch.randn(8, 3)
    bad[3, 1] = float("nan")
    rn.update(bad)
    assert torch.equal(rn.mean, mean) and torch.equal(rn.var, var) \
        and torch.equal(rn.count, count), "poisoned batch must not touch stats"

    bad2 = torch.randn(8, 3)
    bad2[0, 0] = float("inf")
    rn.update(bad2)
    assert torch.equal(rn.count, count)

    # recovery: the next finite batch updates normally
    rn.update(torch.randn(8, 3))
    assert float(rn.count) == 24.0
    assert torch.isfinite(rn.mean).all() and torch.isfinite(rn.var).all()
    out = rn.normalize(torch.randn(5, 3))
    assert torch.isfinite(out).all()


def test_backward_step_skips_on_nonfinite_grads_with_a_disabled_scaler():
    """The shape every algorithm actually calls it in.

    PPO, DAgger and OffPolicy all construct a `GradScaler` unconditionally —
    `enabled=self.amp` — and pass it on every step, so with amp off they hand
    `backward_step` a *disabled* scaler rather than `None`. Branching on
    `scaler is not None` made that the AMP path: a disabled scaler's `step()`
    calls the optimizer straight through without checking anything, so the guard
    above never ran and `clip_grad_norm_` had already turned the inf into NaN
    across every parameter. Reproduced as `[nan nan nan nan]` with 0 skips
    recorded before the fix; the test above missed it by passing no scaler.
    """
    net = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    before = [p.detach().clone() for p in net.parameters()]
    disabled = torch.amp.GradScaler("cuda", enabled=False)

    ctx = _ctx()
    loss = net(torch.ones(2, 4)).sum() * float("inf")
    ctx.backward_step(loss, opt, net.parameters(), scaler=disabled)

    for p, b in zip(net.parameters(), before):
        assert torch.equal(p, b), "step must be SKIPPED on non-finite grads"
        assert torch.isfinite(p).all(), "a disabled scaler must not bypass the guard"


def test_backward_step_normal_path_still_steps_with_a_disabled_scaler():
    """The fix must not turn the ordinary path into a no-op."""
    net = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    before = [p.detach().clone() for p in net.parameters()]
    disabled = torch.amp.GradScaler("cuda", enabled=False)

    loss = net(torch.ones(2, 4)).pow(2).sum()
    _ctx().backward_step(loss, opt, net.parameters(), scaler=disabled)

    assert any(not torch.equal(p, b) for p, b in zip(net.parameters(), before))
    assert all(torch.isfinite(p).all() for p in net.parameters())


# ---------------------------------------------------------------------------
# The device-side path: skip without reading the verdict on the host
# ---------------------------------------------------------------------------

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                                     reason="fused optimizers are CUDA-only")


@requires_cuda
def test_fused_optimizer_skips_a_nonfinite_step_without_a_host_read():
    """The whole point: the same skip, decided on device.

    `bool(torch.isfinite(total_norm))` is a host read per backward — measured at
    ~0.7 ms of a 19 ms off-policy step across both backwards. A fused optimizer
    takes `found_inf` as a tensor and skips inside the kernel, so the verdict
    never reaches the CPU.
    """
    param = torch.nn.Parameter(torch.ones(4, device="cuda"))
    opt = torch.optim.Adam([param], lr=0.1, fused=True)
    ctx = DistributedContext(device="cuda")

    loss = (param * float("inf")).sum()
    ctx.backward_step(loss, opt, [param], max_grad_norm=1.0)

    assert torch.equal(param.detach(), torch.ones(4, device="cuda")), \
        "a non-finite gradient must not move the parameters"
    assert ctx.nonfinite_grad_skips == 1
    # The attributes GradScaler's protocol attaches must not outlive the step:
    # left behind, they would decide the next one too.
    assert not hasattr(opt, "found_inf") and not hasattr(opt, "grad_scale")


@requires_cuda
def test_fused_optimizer_still_steps_on_a_finite_gradient():
    """The device-side path must not turn every step into a skip."""
    param = torch.nn.Parameter(torch.ones(4, device="cuda"))
    opt = torch.optim.Adam([param], lr=0.1, fused=True)
    ctx = DistributedContext(device="cuda")

    ctx.backward_step((param * 2.0).sum(), opt, [param], max_grad_norm=1.0)

    assert not torch.equal(param.detach(), torch.ones(4, device="cuda"))
    assert ctx.nonfinite_grad_skips == 0


@requires_cuda
def test_the_fused_path_costs_no_host_synchronization():
    """Asserted, not assumed — this is the property the branch exists for, and a
    torch change to the `_step_supports_amp_scaling` protocol would silently
    return us to the host read."""
    param = torch.nn.Parameter(torch.ones(4, device="cuda"))
    fused = torch.optim.Adam([param], lr=0.1, fused=True)
    plain = torch.optim.Adam([param], lr=0.1)
    ctx = DistributedContext(device="cuda")

    def syncs(optimizer):
        count = {"n": 0}
        original = torch.Tensor.__bool__

        def counting(self):
            if self.is_cuda:
                count["n"] += 1
            return original(self)

        torch.Tensor.__bool__ = counting
        try:
            ctx.backward_step((param * 2.0).sum(), optimizer, [param],
                              max_grad_norm=1.0)
        finally:
            torch.Tensor.__bool__ = original
        return count["n"]

    assert syncs(plain) == 1, "the fallback reads the verdict on the host"
    assert syncs(fused) == 0, "the fused path must not read it at all"


def test_constructing_a_context_needs_no_gpu():
    """``device`` defaults to ``"cuda"``, so anything the constructor allocates
    on it initializes CUDA for *every* ``DistributedContext()`` — including the
    CPU-only ones the tests and the CPU code paths build.

    The device-side skip counter was materialized there and took the MR pipeline
    down with it: 285 tests, every one "Found no NVIDIA driver", on a CI runner
    with no GPU. The counter is allocated on the first device-side skip instead,
    which is the only place one exists.

    A subprocess, because CUDA initialization is process-global and irreversible
    — asserting on ``torch.cuda.is_initialized()`` in-process would pass or fail
    on test ordering rather than on this.
    """
    import os
    import subprocess
    import sys

    probe = ("from dex_rl.utils.distributed import DistributedContext\n"
             "ctx = DistributedContext()\n"
             "assert ctx.nonfinite_grad_skips == 0\n"
             "print('ok')\n")
    result = subprocess.run(
        [sys.executable, "-c", probe],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True, text=True, timeout=300)

    assert result.returncode == 0, (
        f"DistributedContext() failed without a GPU:\n{result.stderr[-1500:]}")
    assert "ok" in result.stdout


# ---------------------------------------------------------------------------
# The normalizers' guards are decided on the device: the running normalizer's
# non-finite skip and the reward normalizer's before-stats check cost no host read.
# ---------------------------------------------------------------------------
#: The host-read tests run on every device the box has. The reads they count are
#: Python-level (``bool(t)``, ``t.item()``, ...) and happen the same on a CPU tensor, so
#: the CPU-only ``test:mr`` runner pins the property too instead of skipping it.
_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _count_host_reads(fn):
    """Calls of the tensor methods that read a tensor's value into Python inside ``fn`` —
    a device-to-host transfer on a CUDA tensor, counted on every device because the call
    sites are the same code."""
    count = {"n": 0}
    names = ("__bool__", "__float__", "__int__", "item", "tolist", "cpu", "numpy")
    originals = {name: getattr(torch.Tensor, name) for name in names}

    def wrap(name):
        original = originals[name]

        def counting(self, *args, **kwargs):
            count["n"] += 1
            return original(self, *args, **kwargs)
        return counting

    for name in names:
        setattr(torch.Tensor, name, wrap(name))
    try:
        fn()
    finally:
        for name, original in originals.items():
            setattr(torch.Tensor, name, original)
    return count["n"]


def test_running_norm_skips_nonfinite_batches_and_recovers():
    rn = RunningNorm(3)
    rn.update(torch.randn(16, 3))
    mean, var = rn.mean.clone(), rn.var.clone()
    bad = torch.randn(8, 3)
    bad[2, 0] = float("nan")
    rn.update(bad)
    rn.update(bad)
    assert float(rn.count) == 16.0, "skipped batches must not count"
    assert torch.equal(rn.mean, mean) and torch.equal(rn.var, var), "or move the stats"
    rn.update(torch.randn(4, 3))
    assert float(rn.count) == 20.0


@pytest.mark.parametrize("device", _DEVICES)
def test_running_norm_update_makes_no_host_read(device):
    rn = RunningNorm(3).to(device)
    x = torch.randn(16, 3, device=device)
    assert _count_host_reads(lambda: rn.update(x)) == 0
    assert _count_host_reads(lambda: rn.normalize(x)) == 0


def test_reward_normalizer_guard_survives_a_checkpoint_roundtrip():
    from dex_rl.utils.reward_norm import RewardNormalizer

    rn = RewardNormalizer(2, mode="reward_std")
    with pytest.raises(RuntimeError, match="before"):
        rn.normalize(torch.ones(4))
    rn.update_stats(torch.randn(8), torch.zeros(8))
    restored = RewardNormalizer(2, mode="reward_std")
    restored.load_state_dict(rn.state_dict())
    torch.testing.assert_close(restored.normalize(torch.ones(4)), rn.normalize(torch.ones(4)))
    empty = RewardNormalizer(2, mode="reward_std")
    empty.load_state_dict(RewardNormalizer(2, mode="reward_std").state_dict())
    with pytest.raises(RuntimeError, match="before"):
        empty.normalize(torch.ones(4))


@pytest.mark.parametrize("device", _DEVICES)
def test_reward_normalizer_makes_no_host_read_once_stats_exist(device):
    from dex_rl.utils.reward_norm import RewardNormalizer

    rn = RewardNormalizer(2, mode="reward_std", device=device)
    r = torch.randn(64, device=device)
    rn.update_stats(r, torch.zeros_like(r))
    assert _count_host_reads(lambda: rn.update_stats(r, torch.zeros_like(r))) == 0
    assert _count_host_reads(lambda: rn.normalize(r)) == 0


def _op_census(fn) -> list[str]:
    """The aten ops the dispatcher saw inside ``fn``, in order (``aten.clamp``, ...): the
    kernels a path launches, the same on every device."""
    ops: list[str] = []

    class Census(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            ops.append(str(func.overloadpacket))
            return func(*args, **(kwargs or {}))

    with Census():
        fn()
    return ops


#: one ``RunningNorm.denormalize`` call on dex-rl develop 2a0f05ef, the value normalizer's shape
#: and clip on a float32 input: a plain clamp, the two statistics cast to the input dtype and
#: the inversion
DEVELOP_DENORMALIZE_OPS = [
    "aten.clamp", "aten._to_copy", "aten._to_copy", "aten.add", "aten.sqrt", "aten.mul", "aten.add",
]


def test_running_norm_denormalize_launches_develops_kernels():
    """``denormalize`` runs on the actor path once per rollout step (the collector's value
    read-back), so it keeps develop's plain clamp rather than the finite-only clamp
    ``normalize`` and the reward path use: the finite guard is an ``isfinite`` and a ``where``
    more per step on every run, for a prediction the network itself produced (a non-finite one
    has already poisoned the forward, which the losses and ``nan_guard`` catch)."""
    n = RunningNorm((1,), clip=5.0, initial_count=1.0)
    x = torch.randn(8, 1)
    assert _op_census(lambda: n.denormalize(x)) == DEVELOP_DENORMALIZE_OPS


# ---------------------------------------------------------------------------
# The skip is silent on the device by design; its trace is a counter the algorithms
# report with their update metrics, and the reward normalizer's guard attests only a
# batch that was actually counted.
# ---------------------------------------------------------------------------

def test_running_norm_counts_the_batches_it_skipped():
    from dex_rl.utils.running_norm import skipped_batches

    rn = RunningNorm(3)
    rn.update(torch.randn(8, 3))
    assert float(rn.skipped) == 0.0
    bad = torch.randn(8, 3)
    bad[1, 2] = float("nan")
    rn.update(bad)
    rn.update(bad)
    assert float(rn.skipped) == 2.0, "every refused batch counts once"
    rn.update(torch.randn(8, 3))
    assert float(rn.skipped) == 2.0, "a finite batch does not"

    other = RunningNorm(2)
    other.update(torch.full((4, 2), float("inf")))
    assert float(skipped_batches([rn, other])) == 3.0
    assert float(skipped_batches([])) == 0.0
    # A diagnostic, not state: it is not in the checkpoint, so older ones still load.
    assert "skipped" not in rn.state_dict()


def test_reward_normalizer_first_all_nonfinite_batch_keeps_the_guard_up():
    """The merge base raised here; with the device-side skip the count stays 0 and the
    guard must not be fooled by the fact that update_stats() ran."""
    from dex_rl.utils.reward_norm import RewardNormalizer

    rn = RewardNormalizer(2, mode="reward_std")
    rn.update_stats(torch.full((8,), float("nan")), torch.zeros(8))
    with pytest.raises(RuntimeError, match="before"):
        rn.normalize(torch.ones(4))

    finite = torch.tensor([1.0, 3.0, 5.0, 7.0])
    rn.update_stats(finite, torch.zeros(4))
    denom = rn.denominator().clone()
    assert torch.isfinite(denom).all()
    torch.testing.assert_close(rn.normalize(finite), finite / denom.to(finite.dtype))

    rn.update_stats(torch.full((8,), float("inf")), torch.zeros(8))
    assert torch.equal(rn.denominator(), denom), "a poisoned batch after the first is skipped"
    assert float(rn._rms.skipped) == 2.0
    assert torch.isfinite(rn.normalize(finite)).all()


def test_reward_normalizer_records_only_after_the_update_succeeded(monkeypatch):
    from dex_rl.utils.reward_norm import RewardNormalizer

    rn = RewardNormalizer(2, mode="reward_std")

    def failing_update(x):
        raise RuntimeError("shape mismatch")

    monkeypatch.setattr(rn._rms, "update", failing_update)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        rn.update_stats(torch.randn(8), torch.zeros(8))
    with pytest.raises(RuntimeError, match="before"):
        rn.normalize(torch.ones(4))
