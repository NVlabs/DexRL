from collections.abc import Callable

import pytest
import torch
import torch.distributed as dist

from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.returns import (
    normalize_advantages,
    normalize_value_targets,
)
from dex_rl.utils.running_norm import RunningNorm


def test_normalize_advantages_zero_mean_unit_std():
    a = torch.randn(2000) * 5 + 3
    out = normalize_advantages(a)
    assert abs(out.mean().item()) < 1e-4
    assert abs(out.std().item() - 1.0) < 1e-2


def test_normalize_advantages_cross_rank_false_matches_local():
    a = torch.randn(64)
    assert torch.allclose(normalize_advantages(a, cross_rank=True), normalize_advantages(a))


def test_value_targets_update_from_returns_only():
    vn = RunningNorm((1,), initial_count=0.0)
    normalize_value_targets(torch.full((8,), 5.0), torch.full((8,), 1.0), vn, update_from="returns")
    assert abs(vn.mean.item() - 1.0) < 1e-6
    assert vn.count.item() == 8


def test_value_targets_update_from_both():
    vn = RunningNorm((1,), initial_count=0.0)
    normalize_value_targets(torch.full((8,), 5.0), torch.full((8,), 1.0), vn,
                            update_from="values_and_returns")
    assert abs(vn.mean.item() - 3.0) < 1e-6
    assert vn.count.item() == 16


def test_value_targets_leave_module_mode_alone():
    """The normalizer is driven by explicit update()/normalize(); its train/eval mode is not ours to flip."""
    vn = RunningNorm((1,), initial_count=0.0).eval()
    normalize_value_targets(torch.ones(8), torch.ones(8), vn)
    assert not vn.training
    assert vn.count.item() == 16                      # statistics still advance through update()


def _standardized(values: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Float64 oracle: zero mean / unit population variance over all of ``values``, computed
    two-pass so no offset can cancel; ``eps`` is the normalizers' divisor floor (it matters once
    the spread is within a few decades of it)."""
    x = values.double()
    return (x - x.mean()) / (x.std(unbiased=False) + eps)


def test_pooled_cross_rank_normalization_survives_a_large_common_offset():
    from tests.test_membership_context import IdenticalPeers

    x = torch.tensor([100.0, 100.01, 100.02, 100.03], dtype=torch.float32)
    peers = IdenticalPeers()
    peers.size = 2                        # a doubled count/sum/M2 slot pools like two equal ranks
    ctx = DistributedContext(device="cpu", backend=peers)
    out = normalize_advantages(x, cross_rank=True, dist_ctx=ctx)
    assert peers.reductions == 1 and out.dtype == torch.float32
    torch.testing.assert_close(out.double(), _standardized(x), atol=1e-3, rtol=0)


def test_pooled_normalization_is_exact_at_an_offset_of_1e8():
    """1e8 and 1e8 + 8 are exactly representable float32 values (the spacing there is 8)."""
    from tests.test_membership_context import IdenticalPeers

    x = torch.tensor([1e8, 1e8 + 8.0, 1e8, 1e8 + 8.0], dtype=torch.float32)
    assert x[1] - x[0] == 8.0                         # the inputs carry the spread exactly
    peers = IdenticalPeers()
    peers.size = 2
    pooled = normalize_advantages(x, cross_rank=True, dist_ctx=DistributedContext(device="cpu", backend=peers))
    torch.testing.assert_close(pooled.double(), _standardized(x), atol=1e-6, rtol=0)
    assert peers.reductions == 1                      # count, sum and centered moment in one buffer


class DisjointPeers:
    """The collective of a group whose ranks hold DIFFERENT rows, emulated in one process: a
    first pass over the ranks records what each contributes, a second hands every rank the sum
    of all contributions. Sound only for a function that issues exactly one all-reduce per
    call (a second one would have to see the first's result), which the recording pass pins."""

    def __init__(self, size: int) -> None:
        self.rank = 0
        self.size = size
        self.contributions: list[torch.Tensor] = []
        self.pooled: torch.Tensor | None = None

    def all_reduce(self, tensor: torch.Tensor, op: dist.ReduceOp) -> None:
        assert op == dist.ReduceOp.SUM
        if self.pooled is None:
            self.contributions.append(tensor.clone())
        else:
            tensor.copy_(self.pooled)

    def run(self, per_rank: Callable[[int, DistributedContext], torch.Tensor]) -> list[torch.Tensor]:
        """Every rank's result of ``per_rank(rank, ctx)``, in rank order."""
        ctx = DistributedContext(device="cpu", backend=self)
        for self.rank in range(self.size):
            per_rank(self.rank, ctx)
        assert len(self.contributions) == self.size, "exactly one all-reduce per rank per call"
        self.pooled = torch.stack(self.contributions).sum(0)
        outputs = []
        for self.rank in range(self.size):
            outputs.append(per_rank(self.rank, ctx))
        return outputs


def _two_ranks_match_the_concatenation(rows: list[torch.Tensor], **tolerance: float) -> None:
    pooled = DisjointPeers(len(rows)).run(
        lambda rank, ctx: normalize_advantages(rows[rank], cross_rank=True, dist_ctx=ctx))
    assert all(out.dtype == torch.float32 for out in pooled)
    torch.testing.assert_close(torch.cat(pooled).double(), _standardized(torch.cat(rows)), **tolerance)


def test_two_ranks_with_different_rows_merge_their_moments_exactly():
    """Uneven per-rank counts and rank means a spread apart at an offset of 1e4 with unit
    spread: the between-rank term is a quarter of the pooled variance, so a merge that drops it
    or weights it by the wrong count is off by far more than the float32 output rounding the
    tolerance allows. Reference: a float64 two-pass over the concatenated rows."""
    gen = torch.Generator().manual_seed(0)
    rows = [torch.randn(1000, generator=gen) + 1e4 + 0.5, torch.randn(1500, generator=gen) + 1e4 - 0.5]
    _two_ranks_match_the_concatenation(rows, rtol=1e-6, atol=1e-6)


def test_two_ranks_with_different_rows_are_exact_at_an_offset_of_1e8():
    """Rank means that differ at an offset of 1e8 with a spread of 8 (float32-exact values):
    pooling Σx² − N·M² in float64 loses a few percent of the spread here, the parallel-variance
    merge none of it."""
    rows = [torch.tensor([1e8, 1e8 + 8.0, 1e8 + 16.0]), torch.tensor([1e8 + 8.0, 1e8 + 24.0])]
    _two_ranks_match_the_concatenation(rows, rtol=0, atol=1e-6)


@pytest.mark.parametrize("dtype,values", [
    (torch.float16, [1.0, 1.0, 1.0, 1.0]),
    (torch.float16, [-300.0, -100.0, 100.0, 300.0]),
    (torch.float32, [-1e20, -1e19, 1e19, 1e20]),
])
def test_cross_rank_normalization_holds_the_input_dtypes_whole_range(dtype, values):
    """The moments and the division are formed in float64, never in the rows' dtype: FP16
    squares overflow past 255 (and FP32 squares past ~1e19), and eps cast to FP16 is zero, so
    constant FP16 rows would divide zero by zero. Two identical peers: the pooled statistics are
    the single-rank ones, and the result must match the float64 reference cast to the dtype."""
    from tests.test_membership_context import IdenticalPeers
    x = torch.tensor(values, dtype=dtype)
    peers = IdenticalPeers()
    peers.size = 2
    out = normalize_advantages(x, cross_rank=True, dist_ctx=DistributedContext("cpu", backend=peers))
    ref = ((x.double() - x.double().mean()) / (x.double().std(unbiased=False) + 1e-8)).to(dtype)
    torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_cross_rank_normalization_leaves_its_input_untouched(dtype):
    """The float64 working copy is a copy for every input dtype: a float64 input is not the
    same storage, so the in-place centering and scaling never reach the caller's tensor."""
    from tests.test_membership_context import IdenticalPeers
    x = torch.tensor([2.0, 4.0, 6.0, 8.0], dtype=dtype)
    before = x.clone()
    peers = IdenticalPeers()
    peers.size = 2
    out = normalize_advantages(x, cross_rank=True, dist_ctx=DistributedContext("cpu", backend=peers))
    assert torch.equal(x, before)
    assert out.data_ptr() != x.data_ptr()
    assert out.dtype == dtype
