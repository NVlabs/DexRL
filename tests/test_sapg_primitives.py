from collections.abc import Callable, Sequence
from datetime import timedelta
from pathlib import Path
from typing import TypeVar

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.overrides import TorchFunctionMode

from dex_rl.algos.sapg.ladder import (
    build_ladder,
    capture_rng_state,
    coefficient_indices,
    donor_blocks_from_repeat_indices,
    even_donor_shard,
    global_block_location,
    restore_rng_state,
    sample_repeat_indices,
)
from dex_rl.algos.sapg.primitives import SapgMinibatchPlanner, SapgRunningNorm
from dex_rl.utils.running_norm import merge_running_norms_across_ranks


def _welford_reference(chunks: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Sample-variance running moments with an initial pseudo-count of one."""
    mean = torch.zeros(chunks[0].shape[-1], dtype=torch.float64)
    var = torch.ones_like(mean)
    count = 1.0
    for values in chunks:
        values = values.double()
        n = values.shape[0]
        delta = values.mean(0) - mean
        total = count + n
        new_mean = mean + delta * n / total
        var = (var * count + values.var(0) * n + delta.square() * count * n / total) / total
        mean, count = new_mean, total
    return mean, var, count


def _assert_normalizer_matches_reference(rank: int = 0, world_size: int = 1) -> None:
    native = SapgRunningNorm((3,), clip=5.0, initial_count=1.0)
    seen: list[torch.Tensor] = []
    for step in range(3):
        local = [
            torch.randn(24, 3, generator=torch.Generator().manual_seed(42 + r + step))
            + 3.0 * r
            + step
            for r in range(world_size)
        ]
        seen.append(torch.cat(local))
        native.update(local[rank])
        mean, var, count = _welford_reference(seen)
        torch.testing.assert_close(native.mean.double(), mean, rtol=0, atol=1e-5)
        torch.testing.assert_close(native.var.double(), var, rtol=0, atol=1e-5)
        assert native.count.item() == count
        merge_running_norms_across_ranks([native])
        torch.testing.assert_close(native.mean.double(), mean, rtol=0, atol=1e-5)
        assert native.count.item() == count


def test_sample_variance_normalizer_tracks_global_moments() -> None:
    _assert_normalizer_matches_reference()


def _distributed_normalizer_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        _assert_normalizer_matches_reference(rank, world_size=2)
    finally:
        dist.destroy_process_group()


def test_global_sample_variance_on_two_ranks(tmp_path) -> None:
    mp.spawn(_distributed_normalizer_worker, args=(str(tmp_path / "gloo"),), nprocs=2)




def test_normalizer_state_roundtrip_and_denormalization() -> None:
    source = SapgRunningNorm((1,), clip=5.0, initial_count=1.0)
    values = torch.arange(8, dtype=torch.float32).unsqueeze(-1)
    source.update(values)
    restored = SapgRunningNorm((1,), clip=5.0, initial_count=1.0)
    restored.load_state_dict(source.state_dict())
    assert torch.equal(source.normalize(values), restored.normalize(values))
    assert torch.equal(source.denormalize(values), restored.denormalize(values))


@pytest.mark.parametrize(
    ("total", "chunk", "expected"),
    [
        (4224, 512, [512] * 7 + [640]),
        (10, 4, [4, 6]),
        (3, 8, [3]),
    ],
)
def test_minibatches_keep_order_and_absorb_tail(
    total: int, chunk: int, expected: list[int]
) -> None:
    planner = SapgMinibatchPlanner(shuffle=False)
    rows = torch.arange(total)
    actual = list(
        planner.plan(total, chunk, 3, device=torch.device("cpu"), can_slice=False, meta={})
    )
    assert len(actual) == 3 * len(expected)
    for epoch in range(3):
        batches = [indices for current_epoch, indices in actual if current_epoch == epoch]
        assert [batch.numel() for batch in batches] == expected
        assert torch.equal(torch.cat(batches), rows)


def test_planner_slice_path_matches_tensor_path() -> None:
    planner = SapgMinibatchPlanner(shuffle=False)
    sliced = list(planner.plan(10, 4, 1, device=torch.device("cpu"), can_slice=True, meta={}))
    assert all(isinstance(indices, slice) for _, indices in sliced)
    assert [torch.arange(10)[indices].numel() for _, indices in sliced] == [4, 6]


def test_planner_refuses_independent_reshuffling() -> None:
    with pytest.raises(ValueError, match="shared sequence permutation"):
        SapgMinibatchPlanner(shuffle=True)


def test_ladder_descends_and_rank_zero_hosts_exploit_under_xrank() -> None:
    single = build_ladder(num_envs=8, block_size=2, entropy_coefficient_scale=0.002)
    torch.testing.assert_close(
        single.global_coefficient_ids, torch.tensor([50.0, 50.0 * 2 / 3, 50.0 / 3, 0.0])
    )
    assert (single.local_coefficient_ids == 0).sum() == 2
    top, bottom = (
        build_ladder(
            num_envs=4,
            block_size=2,
            entropy_coefficient_scale=1.0,
            world_size=2,
            global_rank=rank,
            xrank=True,
        )
        for rank in (0, 1)
    )
    assert top.num_global_blocks == bottom.num_global_blocks == 4
    assert (top.local_coefficient_ids == 0).sum() == 2
    assert not (bottom.local_coefficient_ids == 0).any()
    assert bottom.local_coefficient_ids[0] == 50.0 and top.local_coefficient_ids[-1] == 0.0
    assert global_block_location(3, local_blocks=2, world_size=2) == (0, 1)
    assert even_donor_shard(4, 2, 1) == slice(2, 4)


def test_coefficient_lookup_rejects_unknown_ids() -> None:
    known = torch.tensor([50.0, 25.0, 0.0])
    assert coefficient_indices(torch.tensor([[0.0], [50.0]]), known).tolist() == [2, 0]
    with pytest.raises(ValueError, match="exactly one known row"):
        coefficient_indices(torch.tensor([7.0]), known)


Result = TypeVar("Result")


class RejectHostTensorReads(TorchFunctionMode):
    def __torch_function__(
        self,
        func: Callable[..., Result],
        types: Sequence[type],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> Result:
        if func in (
            torch.Tensor.__bool__,
            torch.Tensor.item,
            torch.Tensor.tolist,
            torch.Tensor.cpu,
            torch.Tensor.__float__,
            torch.Tensor.__int__,
        ):
            raise AssertionError("Host tensor read")
        if kwargs is None:
            kwargs = {}
        return func(*args, **kwargs)


@pytest.mark.parametrize("method", ["__bool__", "item", "tolist", "cpu", "__float__", "__int__"])
def test_host_read_guard_rejects_extraction_methods(method: str) -> None:
    value = torch.ones(1)
    with pytest.raises(AssertionError, match="Host tensor read"), RejectHostTensorReads():
        getattr(value, method)()
    torch.testing.assert_close(torch.tensor([value[0]]), torch.ones(1))






def test_donor_sampling_excludes_on_policy_block() -> None:
    assert sample_repeat_indices(4, 0.0) == [0]
    repeats = sample_repeat_indices(4, 2.0)
    assert repeats[0] == 0 and len(set(repeats)) == 3 and all(1 <= r < 4 for r in repeats[1:])
    assert donor_blocks_from_repeat_indices([0, 3, 1]) == [2, 0]
    with pytest.raises(ValueError, match="on-policy index 0"):
        donor_blocks_from_repeat_indices([1])


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA RNG remapping requires CUDA"
            ),
        ),
    ],
)
def test_rng_state_weights_only_load_restores_mapped_streams(tmp_path: Path, device: str) -> None:
    import numpy as np

    state = capture_rng_state(cuda_device=device)
    expected_cpu = torch.rand(3)
    expected_numpy = np.random.rand(3)
    expected_device = torch.rand(3, device=device)
    path = tmp_path / "rng.pth"
    torch.save(state, path)
    restored = torch.load(path, weights_only=True, map_location=device)
    restore_rng_state(restored, cuda_device=device)
    assert torch.equal(torch.rand(3), expected_cpu)
    assert (np.random.rand(3) == expected_numpy).all()
    assert torch.equal(torch.rand(3, device=device), expected_device)


def test_rng_state_roundtrip_restores_torch_and_numpy_streams() -> None:
    import numpy as np

    torch.manual_seed(1)
    np.random.seed(1)
    state = capture_rng_state(cuda_device="cpu")
    expected = (torch.rand(3), np.random.rand(3))
    torch.manual_seed(99)
    np.random.seed(99)
    restore_rng_state(state, cuda_device="cpu")
    assert torch.equal(torch.rand(3), expected[0])
    assert (np.random.rand(3) == expected[1]).all()
    with pytest.raises(ValueError, match="keys mismatch"):
        restore_rng_state({"python": None})


def test_integer_embedding_has_no_host_reads():
    table = torch.nn.Embedding(3, 4)
    ids = torch.tensor([2, 0], dtype=torch.int64)
    with RejectHostTensorReads():
        output = table(ids)
    torch.testing.assert_close(output, table.weight[[2, 0]])
    output.sum().backward()


def test_explicit_collector_assignment_preserves_float_metadata_and_integer_model_ids():
    assignments = [0., 50., 0., 50.]
    ladder = build_ladder(num_envs=4, block_size=2, entropy_coefficient_scale=.002,
                          coefficients=assignments)
    assert ladder.local_coefficient_ids.tolist() == assignments
    assert ladder.local_block_ids.tolist() == [1,0,1,0]
    with pytest.raises(ValueError, match='one coefficient'):
        build_ladder(num_envs=4, block_size=2, entropy_coefficient_scale=.002, coefficients=[0.])
