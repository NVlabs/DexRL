"""SAPG coefficient ladder, donor selection and cross-rank donor collectives."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor


@dataclass(frozen=True)
class SapgLadder:
    """Resolved global SAPG ladder and this rank's per-environment view."""

    global_coefficient_ids: Tensor
    global_entropy_coefficients: Tensor
    local_coefficient_ids: Tensor
    local_block_ids: Tensor
    num_local_blocks: int
    num_global_blocks: int
    block_offset: int


def build_ladder(
    *,
    num_envs: int,
    block_size: int,
    entropy_coefficient_scale: float,
    world_size: int = 1,
    global_rank: int = 0,
    xrank: bool = False,
    device: torch.device | str | None = None,
    coefficients: Sequence[float] | None = None,
) -> SapgLadder:
    """Coefficient IDs descend 50→0 and entropy coefficients ``0.5*scale``→0.

    Under xrank, rank 0 owns the final (exploit) band so exploit-only metrics
    stay local to rank 0.
    """
    if num_envs <= 0 or block_size <= 0:
        raise ValueError("num_envs and block_size must be positive")
    if num_envs % block_size:
        raise ValueError(f"num_envs {num_envs} must be divisible by block_size {block_size}")
    if world_size <= 0 or not 0 <= global_rank < world_size:
        raise ValueError(
            f"invalid rank topology: global_rank={global_rank}, world_size={world_size}"
        )
    if entropy_coefficient_scale < 0.0:
        raise ValueError("entropy_coefficient_scale must be non-negative")

    num_local_blocks = num_envs // block_size
    num_global_blocks = num_local_blocks * (world_size if xrank else 1)
    block_offset = (world_size - 1 - global_rank) * num_local_blocks if xrank else 0

    global_ids = torch.linspace(50.0, 0.0, num_global_blocks, device=device, dtype=torch.float32)
    global_entropy = torch.linspace(
        0.5, 0.0, num_global_blocks, device=device, dtype=torch.float32
    ) * float(entropy_coefficient_scale)
    local_env_indices = (
        block_offset + torch.arange(num_local_blocks, device=device)
    ).repeat_interleave(block_size)
    local_ids = global_ids[local_env_indices]
    if coefficients is not None:
        local_ids = torch.as_tensor(coefficients, dtype=torch.float32, device=device)
        if local_ids.shape != (num_envs,):
            raise ValueError("coefficients must contain one coefficient per local environment")
        coefficient_indices(local_ids, global_ids)
        if not xrank and not bool((local_ids == global_ids[-1]).any()):
            raise ValueError("SAPG reporting requires at least one exploit environment")
        if xrank and int((local_ids == global_ids[-1]).sum()) != (block_size if global_rank == 0 else 0):
            raise ValueError("xrank reporting requires the exploit band on collector rank zero")
    return SapgLadder(
        global_coefficient_ids=global_ids,
        global_entropy_coefficients=global_entropy,
        local_coefficient_ids=local_ids,
        local_block_ids=coefficient_indices(local_ids, global_ids),
        num_local_blocks=num_local_blocks,
        num_global_blocks=num_global_blocks,
        block_offset=block_offset,
    )


def _coefficient_rows(observed_ids: Tensor, known_ids: Tensor) -> tuple[Tensor, Tensor]:
    """Find exact table rows with O(rows + coefficients) temporary storage."""
    observed = observed_ids.reshape(-1).contiguous()
    known = known_ids.reshape(-1).to(device=observed.device, dtype=observed.dtype)
    if known.numel() == 0:
        raise ValueError("known_ids must not be empty")
    ordered, order = known.sort()
    left = torch.searchsorted(ordered, observed)
    right = torch.searchsorted(ordered, observed, right=True)
    index = left.clamp_max(known.numel() - 1)
    valid = (right - left == 1) & (ordered[index] == observed)
    return order[index], valid


def coefficient_indices(observed_ids: Tensor, known_ids: Tensor) -> Tensor:
    """Validate coefficient IDs at a configuration boundary and return their rows."""
    rows, valid = _coefficient_rows(observed_ids, known_ids)
    if not valid.all():
        bad = observed_ids.reshape(-1)[~valid].detach().cpu().tolist()
        raise ValueError(f"coefficient IDs must match exactly one known row; bad={bad}")
    return rows


def donor_block_count(num_blocks: int, off_policy_ratio: float) -> int:
    """Number of donor blocks appended to each update, capped by the ladder."""
    if num_blocks <= 0:
        raise ValueError("num_blocks must be positive")
    if (
        isinstance(off_policy_ratio, bool)
        or not isinstance(off_policy_ratio, (int, float))
        or not math.isfinite(off_policy_ratio)
        or off_policy_ratio < 0
        or int(off_policy_ratio) != off_policy_ratio
    ):
        raise ValueError("sapg.off_policy_ratio must be a finite nonnegative integer")
    return min(num_blocks - 1, int(off_policy_ratio))


def sample_repeat_indices(num_blocks: int, off_policy_ratio: float) -> list[int]:
    """Index zero is the on-policy batch; nonzero ``r`` selects donor block ``r - 1``."""
    num_repeat = donor_block_count(num_blocks, off_policy_ratio) + 1
    if num_repeat == 1:
        return [0]
    donors = np.random.choice(np.arange(1, num_blocks), size=num_repeat - 1, replace=False)
    return [0, *(int(value) for value in donors)]


def donor_blocks_from_repeat_indices(repeat_indices: Sequence[int]) -> list[int]:
    if not repeat_indices or int(repeat_indices[0]) != 0:
        raise ValueError("repeat_indices must start with the on-policy index 0")
    donors = [int(value) - 1 for value in repeat_indices[1:]]
    if any(value < 0 for value in donors):
        raise ValueError("donor repeat indices must be positive")
    return donors


def even_donor_shard(block_size: int, world_size: int, global_rank: int) -> slice:
    """Return this rank's whole-environment slice of a donor block."""
    if block_size <= 0 or world_size <= 0:
        raise ValueError("block_size and world_size must be positive")
    if block_size % world_size:
        raise ValueError(f"donor block_size {block_size} must divide by world_size {world_size}")
    if not 0 <= global_rank < world_size:
        raise ValueError(f"global_rank {global_rank} must be in [0, {world_size})")
    shard_size = block_size // world_size
    return slice(global_rank * shard_size, (global_rank + 1) * shard_size)


def global_block_location(
    global_block: int, *, local_blocks: int, world_size: int
) -> tuple[int, int]:
    """Map ladder order to source rank/local block (rank 0 owns exploit)."""
    total = local_blocks * world_size
    if not 0 <= global_block < total:
        raise ValueError(f"global block {global_block} outside [0, {total})")
    return world_size - 1 - global_block // local_blocks, global_block % local_blocks


def broadcast_global_donor_env_shards(
    local_values: Tensor,
    global_blocks: Sequence[int],
    *,
    env_axis: int,
    block_size: int,
    local_blocks: int,
    target_rank: int,
    world_size: int,
    donor_indices: Mapping[int, Tensor] | None = None,
    source_ranks: Mapping[int, int] | None = None,
) -> Tensor:
    """Scatter each selected donor block's disjoint whole-environment shards."""
    shard = even_donor_shard(block_size, world_size, target_rank)
    pieces = []
    for global_block in global_blocks:
        if source_ranks is None:
            source_rank, local_block = global_block_location(
                global_block, local_blocks=local_blocks, world_size=world_size
            )
        else:
            source_rank = source_ranks[global_block]
            local_block = 0
        shape = list(local_values.shape)
        shape[env_axis] = shard.stop - shard.start
        payload = torch.empty(shape, dtype=local_values.dtype, device=local_values.device)
        source_shards = None
        if dist.get_rank() == source_rank:
            block = (
                local_values.index_select(env_axis, donor_indices[global_block])
                if donor_indices is not None
                else local_values.narrow(env_axis, local_block * block_size, block_size)
            )
            source_shards = [
                part.contiguous() for part in block.split(shape[env_axis], dim=env_axis)
            ]
        dist.scatter(payload, scatter_list=source_shards, src=source_rank)
        pieces.append(payload)
    if not pieces:
        return local_values.narrow(env_axis, 0, 0)
    return torch.cat(pieces, dim=env_axis)


def broadcast_int_list(values: Sequence[int] | None, *, source: int = 0) -> list[int]:
    payload = [values]
    dist.broadcast_object_list(payload, src=source)
    return [int(value) for value in payload[0]]


def distributed_normalize_advantages(values: Tensor) -> Tensor:
    """Normalize with the sample mean/variance over every xrank replica."""
    if not dist.is_initialized():
        raise RuntimeError("xrank SAPG requires an initialized process group")
    active = values.reshape(-1)
    stats = torch.stack(
        (
            active.double().sum(),
            active.double().square().sum(),
            torch.tensor(float(active.numel()), device=values.device, dtype=torch.float64),
        )
    )
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    total, square_total, count = stats.unbind(0)
    if count.item() <= 1:
        raise RuntimeError("global advantage normalization needs at least two rows")
    mean = total / count
    variance = (square_total - total.square() / count) / (count - 1.0)
    std = torch.sqrt(variance.clamp_min(0.0))
    return (values - mean.to(values.dtype)) / (std.to(values.dtype) + 1e-8)


_RNG_STATE_SCHEMA_VERSION = 1


def _cuda_rng_device(cuda_device: torch.device | str | None) -> torch.device | None:
    if cuda_device is None:
        return None
    device = torch.device(cuda_device)
    if device.type == "cpu":
        return None
    if device.type != "cuda":
        raise ValueError(f"SAPG RNG state supports only CPU or CUDA, got {device}")
    if not torch.cuda.is_available():
        raise RuntimeError("SAPG checkpoint requires CUDA RNG state but CUDA is unavailable")
    return device


def capture_rng_state(*, cuda_device: torch.device | str | None = None) -> dict[str, object]:
    """Capture the process RNG streams that SAPG donor sampling consumes."""
    numpy_state = np.random.get_state()
    device = _cuda_rng_device(cuda_device)
    return {
        "schema_version": _RNG_STATE_SCHEMA_VERSION,
        "python": random.getstate(),
        "numpy": (
            numpy_state[0],
            numpy_state[1].tolist(),
            int(numpy_state[2]),
            int(numpy_state[3]),
            float(numpy_state[4]),
        ),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": (
            torch.cuda.get_rng_state(device).cpu().clone() if device is not None else None
        ),
    }


def restore_rng_state(state: object, *, cuda_device: torch.device | str | None = None) -> None:
    """Validate then restore a rank-local RNG continuation point."""
    if not isinstance(state, Mapping):
        raise TypeError("SAPG rank RNG state must be a mapping")
    expected_keys = {"schema_version", "python", "numpy", "torch_cpu", "torch_cuda"}
    if set(state) != expected_keys:
        raise ValueError(
            "SAPG rank RNG state keys mismatch: "
            f"expected={sorted(expected_keys)}, actual={sorted(state)}"
        )
    if state["schema_version"] != _RNG_STATE_SCHEMA_VERSION:
        raise ValueError("SAPG rank RNG state schema version mismatch")
    python_state, numpy_state = state["python"], state["numpy"]
    try:
        random.Random().setstate(python_state)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid SAPG Python RNG state") from error
    try:
        np.random.RandomState().set_state(numpy_state)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid SAPG NumPy RNG state") from error
    torch_cpu = state["torch_cpu"]
    if not isinstance(torch_cpu, Tensor):
        raise TypeError("SAPG Torch CPU RNG state must be a tensor")
    torch_cpu = torch_cpu.cpu()
    if torch_cpu.dtype != torch.uint8 or torch_cpu.ndim != 1:
        raise TypeError("SAPG Torch CPU RNG state must be a one-dimensional CPU byte tensor")
    try:
        torch.Generator(device="cpu").set_state(torch_cpu)
    except RuntimeError as error:
        raise ValueError("invalid SAPG Torch CPU RNG state") from error
    device = _cuda_rng_device(cuda_device)
    torch_cuda = state["torch_cuda"]
    if device is None:
        if torch_cuda is not None:
            raise ValueError("SAPG CPU resume cannot apply a CUDA RNG state")
    else:
        if not isinstance(torch_cuda, Tensor):
            raise TypeError("SAPG Torch CUDA RNG state must be a tensor")
        torch_cuda = torch_cuda.cpu()
        if torch_cuda.dtype != torch.uint8 or torch_cuda.ndim != 1:
            raise TypeError("SAPG Torch CUDA RNG state must be a one-dimensional CPU byte tensor")
        try:
            torch.Generator(device=device).set_state(torch_cuda)
        except RuntimeError as error:
            raise ValueError("invalid SAPG Torch CUDA RNG state") from error
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_cpu)
    if device is not None:
        assert torch_cuda is not None
        torch.cuda.set_rng_state(torch_cuda, device)
