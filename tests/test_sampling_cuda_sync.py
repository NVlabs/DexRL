"""Sampling must enqueue GPU work without blocking on device results."""

import pytest
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from dex_rl.algos.batch_samplers import VersionStratifiedBatchSampler
from dex_rl.algos.off_policy.replay import draw_nstep, draw_sequences
from dex_rl.buffers import RecycleOldest, ReplayRules, SlotBuffer
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.core.types import TensorSpec
from tests.helpers import reduce_windows

pytestmark = [
    pytest.mark.replay_buffer,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"),
]
# Highest index: a non-default device wherever one exists, so a result that leaked onto the
# default device fails the device pins below; cuda:0 on a single-GPU host.
DEVICE = f"cuda:{max(torch.cuda.device_count() - 1, 0)}"


def assert_no_cuda_wait(profiler: profile, scope: str) -> None:
    waits = []
    for event in profiler.events():
        if "Synchronize" not in event.name and "DtoH" not in event.name:
            continue
        parent = event.cpu_parent
        while parent is not None:
            if parent.name == scope:
                waits.append(event.name)
                break
            parent = parent.cpu_parent
    assert not waits, waits


def test_default_anchor_upload_does_not_wait_for_cuda() -> None:
    buffer = SlotBuffer(
        4, 4, DEVICE, capacity_slots=4096, replay_rules=ReplayRules(retention=RecycleOldest())
    )
    buffer.create_from_specs([TensorSpec("obs", (1,))])
    handle = buffer.begin_rollout(0)
    for _ in range(4):
        buffer.add_timestep(handle, obs=torch.ones(4, 1, device=DEVICE))
    buffer.end_rollout(handle)
    buffer.draw_anchors(UniformWindows(), 128, span=4)
    torch.cuda.synchronize(DEVICE)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        with record_function("sample_anchors"):
            rows, slots = buffer.draw_anchors(UniformWindows(), 128, span=4)
    assert_no_cuda_wait(trace, "sample_anchors")
    assert not rows.any() and set(slots.tolist()) == {0, 1, 2, 3}
    buffer.close()


@pytest.mark.parametrize("mode", ["default", "trailing", "logical"])
@pytest.mark.parametrize("truncation_bootstrap", ["pre_timeout", "terminal_obs"])
def test_nstep_payloads_and_returns_stay_on_gpu(mode: str, truncation_bootstrap: str) -> None:
    """``terminal_obs`` adds an obs-sized ``final_<key>`` gather and a ``where`` to the draw
    path; the sync-free property is pinned for that branch too, with truncated windows drawn so
    the ``where`` takes both sides. Rows are numbered ``rollout * 4 + row`` and ``final_obs`` is
    that number plus 100; under ``terminal_obs`` row 2 of every slot truncates, so a window
    anchored at row ``a <= 2`` ends there with ``K = 3 - a`` and bootstraps from the report."""
    terminal = truncation_bootstrap == "terminal_obs"
    buffer = SlotBuffer(
        4,
        4,
        DEVICE,
        capacity_slots=64,
        window_mode=mode,
        replay_rules=ReplayRules(retention=RecycleOldest()),
    )
    tail = 3 if mode == "trailing" else 0
    specs = [
        TensorSpec("obs", (1,), trailing_steps=tail),
        TensorSpec("reward", (), trailing_steps=max(0, tail - 1)),
        TensorSpec("terminated", (), dtype="bool", trailing_steps=max(0, tail - 1)),
        TensorSpec("truncated", (), dtype="bool", trailing_steps=max(0, tail - 1)),
    ]
    if terminal:
        specs.append(TensorSpec("final_obs", (1,), trailing_steps=max(0, tail - 1)))
    buffer.create_from_specs(specs)
    for rollout in range(8):
        handle = buffer.begin_rollout(rollout)
        for row in range(4 + tail):
            number = float(rollout * 4 + row)
            values = {
                "obs": torch.full((4, 1), number, device=DEVICE),
                "reward": torch.ones(4, device=DEVICE),
                "terminated": torch.zeros(4, dtype=torch.bool, device=DEVICE),
                "truncated": torch.full((4,), terminal and row % 4 == 2, dtype=torch.bool, device=DEVICE),
            }
            if terminal:
                values["final_obs"] = torch.full((4, 1), number + 100.0, device=DEVICE)
            if row < 4:
                buffer.add_timestep(handle, **values)
            else:
                buffer.write_timestep(
                    handle,
                    row,
                    **{
                        key: value
                        for key, value in values.items()
                        if row < 4 + buffer.trailing_steps[key]
                    },
                )
        buffer.end_rollout(handle)
        if mode == "trailing":
            buffer.complete_rollout(handle)
    kwargs = dict(
        strategy=UniformWindows(),
        n_step=3,
        next_keys=["obs"],
        truncation_bootstrap=truncation_bootstrap,
    )
    draw_nstep(buffer, 128, **kwargs)
    torch.cuda.synchronize(DEVICE)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        with record_function("assemble_nstep"):
            batch = draw_nstep(buffer, 128, **kwargs)
    assert_no_cuda_wait(trace, "assemble_nstep")
    assert all(value.device == torch.device(DEVICE) for value in batch.values())
    reduce_windows(batch, gamma=0.5)
    anchor_reward = batch["reward"][:, 0]
    if not terminal:
        torch.testing.assert_close(batch["next_obs"], batch["obs"] + 3)
        torch.testing.assert_close(batch["nstep_reward"], torch.full_like(anchor_reward, 1.75))
    else:
        anchor_row = torch.remainder(batch["obs"], 4.0)  # rows are numbered rollout*4 + row
        hits = anchor_row <= 2  # the window reaches row 2's truncation
        k = 3.0 - anchor_row  # ... after K = 3 - a transitions
        expected_next = torch.where(
            hits, batch["obs"] + (2.0 - anchor_row) + 100.0, batch["obs"] + 3
        )
        torch.testing.assert_close(batch["next_obs"], expected_next)
        expected_reward = torch.where(
            hits.squeeze(-1),
            (1 - 0.5 ** k.squeeze(-1)) / (1 - 0.5),
            torch.full_like(anchor_reward, 1.75),
        )
        torch.testing.assert_close(batch["nstep_reward"], expected_reward)
        assert bool(hits.any()) and bool(batch["bootstrap_mask"][hits.squeeze(-1)].eq(1).all())
    buffer.close()


def test_sequence_draw_with_stored_state_does_not_wait_for_cuda() -> None:
    buffer = SlotBuffer(
        8, 4, DEVICE, capacity_slots=64, replay_rules=ReplayRules(retention=RecycleOldest())
    )
    buffer.create_from_specs(
        [
            TensorSpec("obs", (1,)),
            TensorSpec("reward", ()),
            TensorSpec("terminated", (), dtype="bool"),
            TensorSpec("truncated", (), dtype="bool"),
            TensorSpec("hidden", (1,), time_steps=4),
        ]
    )
    for rollout in range(4):
        handle = buffer.begin_rollout(rollout)
        for row in range(8):
            step = torch.full((4, 1), float(rollout * 8 + row), device=DEVICE)
            if row % 2 == 0:
                buffer.add_state_snapshot(handle, "hidden", step)
            buffer.add_timestep(
                handle,
                obs=step,
                reward=torch.ones(4, device=DEVICE),
                terminated=torch.zeros(4, dtype=torch.bool, device=DEVICE),
                truncated=torch.zeros(4, dtype=torch.bool, device=DEVICE),
            )
        buffer.end_rollout(handle)
    kwargs = dict(strategy=UniformWindows(), seq_length=2, burn_in=2, n_step=1, stride=2)
    draw_sequences(buffer, 128, **kwargs)
    torch.cuda.synchronize(DEVICE)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        with record_function("assemble_sequences"):
            batch = draw_sequences(buffer, 128, **kwargs)
    assert_no_cuda_wait(trace, "assemble_sequences")
    torch.testing.assert_close(batch["hidden"], batch["obs"][:, 0])   # the state filed at each window's start
    buffer.close()


def test_version_stratification_does_not_wait_for_cuda() -> None:
    versions = torch.arange(1024, device=DEVICE) % 7
    sampler = VersionStratifiedBatchSampler()
    sampler._stratified_order(versions)
    torch.cuda.synchronize(DEVICE)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        with record_function("stratify_versions"):
            order = sampler._stratified_order(versions)
    assert_no_cuda_wait(trace, "stratify_versions")
    torch.testing.assert_close(order.sort().values, torch.arange(1024, device=DEVICE))
