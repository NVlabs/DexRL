from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing.spawn import spawn

from dex_rl.algos.sapg.primitives import SapgRunningNorm
from dex_rl.utils.running_norm import RunningNorm


@pytest.mark.parametrize("correction, expected_variance", [(0, 11 / 9), (1, 17 / 9)])
def test_variance_convention_is_explicit(correction: int, expected_variance: float) -> None:
    norm = RunningNorm((1,), initial_count=1, variance_correction=correction)
    norm.update(torch.tensor([[0.0], [2.0]]))
    torch.testing.assert_close(norm.mean, torch.tensor([2 / 3], dtype=torch.float64))
    torch.testing.assert_close(norm.var, torch.tensor([expected_variance], dtype=torch.float64))
    assert norm.count.item() == 3


def test_shared_normalizer_preserves_output_dtype() -> None:
    norm = RunningNorm(
        (2,),
        initial_count=1,
        output_dtype=torch.float32,
        variance_correction=1,
    )
    values = torch.tensor([[0.0, 2.0], [2.0, 4.0]])
    norm.update(values)
    result = norm.normalize(values)
    assert result.dtype == torch.float32
    torch.testing.assert_close(norm.mean, torch.tensor([2 / 3, 2.0], dtype=torch.float64))
    plain = RunningNorm((2,), output_dtype=torch.float32)
    assert plain.normalize(torch.ones(2, 2, dtype=torch.float64)).dtype == torch.float32


@pytest.mark.parametrize("poison", [float("nan"), float("inf"), -float("inf")])
def test_sapg_rejects_nonfinite_moments_without_poisoning_snapshots(poison: float) -> None:
    norm = SapgRunningNorm((2,), clip=5.0, initial_count=1)
    norm.update(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    before = {name: value.clone() for name, value in norm.named_buffers() if name != "skipped"}
    norm.update(torch.tensor([[poison, 2.0], [3.0, 4.0]]))
    for name, value in norm.named_buffers():
        if name != "skipped":
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert norm.skipped.item() == 1
    norm.update(torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
    assert torch.isfinite(norm.normalize(torch.ones(2, 2))).all()
    assert norm.count.item() == 5


def _synchronized_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        norm = RunningNorm((1,), initial_count=1, variance_correction=1, synchronize_on_update=True)
        local = torch.tensor([[0.0], [2.0]]) + rank * 4
        norm.update(local)
        expected = torch.tensor([[0.0], [2.0], [4.0], [6.0]], dtype=torch.float64)
        expected_mean = expected.mean(0) * 4 / 5
        expected_var = (1 + expected.var(0) * 4 + expected.mean(0).square() * 4 / 5) / 5
        torch.testing.assert_close(norm.mean, expected_mean)
        torch.testing.assert_close(norm.var, expected_var)
        norm.merge_across_ranks()
        assert norm.count.item() == 5
        before = {name: value.clone() for name, value in norm.named_buffers() if name != "skipped"}
        if rank == 1:
            local[0] = float("nan")
        norm.update(local)
        for name, value in norm.named_buffers():
            if name != "skipped":
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        assert norm.skipped.item() == 1
        sparse = RunningNorm((1,), variance_correction=1, synchronize_on_update=True)
        rows = torch.empty(0, 1) if rank == 0 else torch.tensor([[2.0], [4.0]])
        sparse.update(rows)
        torch.testing.assert_close(sparse.mean, torch.tensor([3.0], dtype=torch.float64))
        torch.testing.assert_close(sparse.var, torch.tensor([2.0], dtype=torch.float64))
        assert sparse.count.item() == 2
        sparse.update(torch.empty(0, 1))
        assert sparse.count.item() == 2 and sparse.skipped.item() == 0
        rows = torch.empty(0, 1) if rank == 0 else torch.tensor([[5.0]])
        with pytest.raises(ValueError, match="two global rows"):
            sparse.update(rows)
        stable = RunningNorm((1,), variance_correction=1, synchronize_on_update=True)
        rows = torch.tensor([[-1.0], [1.0]], dtype=torch.float64) + 1e8 + rank * 4
        stable.update(rows)
        variance = stable.var.clone()
        stable.merge_across_ranks()
        torch.testing.assert_close(stable.var, variance, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_synchronized_sample_moments_and_joint_nonfinite_guard(tmp_path: Path) -> None:
    spawn(_synchronized_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2)


# ── grouped estimators ───────────────────────────────────────────────────

# ── grouped range check ──────────────────────────────────────────────────────

