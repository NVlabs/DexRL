"""SlotBuffer's public sampling-RNG state and payload description."""

import numpy as np
import pytest
import torch

from dex_rl.buffers import RecycleOldest, ReplayRules, SlotBuffer
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.core.types import TensorSpec

pytestmark = [pytest.mark.replay_buffer]


def _filled_buffer(rank: int = 0) -> SlotBuffer:
    buffer = SlotBuffer(
        4,
        2,
        capacity_slots=8,
        min_complete_slots=2,
        replay_rules=ReplayRules(retention=RecycleOldest()),
        rank=rank,
    )
    buffer.create_from_specs(
        [TensorSpec("obs", (1,)), TensorSpec("terminal_value", (1,), per_timestep=False)]
    )
    buffer.check_composition(UniformWindows(), "window", min_draw_span=2)
    for round_idx in range(3):
        handle = buffer.begin_rollout(round_idx)
        for step in range(4):
            buffer.add_timestep(handle, obs=torch.full((2, 1), float(step)))
        buffer.set_batch_tensor(handle, "terminal_value", torch.zeros(2, 1))
        buffer.end_rollout(handle)
    return buffer


def _draws(buffer: SlotBuffer, n: int) -> list[tuple[list[int], list[int]]]:
    out = []
    for _ in range(n):
        starts, columns = buffer.draw_anchors(UniformWindows(), 3, span=2)
        out.append((starts.tolist(), columns.tolist()))
        buffer.end_draw()
    return out


def test_restored_sampling_state_continues_the_same_draws():
    buffer = _filled_buffer()
    try:
        _draws(buffer, 2)  # the window stream now exists
        state = buffer.sampling_rng_state()
        first = _draws(buffer, 5)
        advanced = buffer.sampling_rng_state()
        buffer.validate_sampling_rng_state(state)  # adopts nothing
        assert buffer.sampling_rng_state()["slot"] == advanced["slot"] != state["slot"]
        buffer.load_sampling_rng_state(state)
        assert _draws(buffer, 5) == first
    finally:
        buffer.close()


def test_an_undrawn_window_stream_stays_lazy_across_a_restore():
    source, receiver = _filled_buffer(rank=1), _filled_buffer(rank=0)
    try:
        state = source.sampling_rng_state()
        assert state["window"] is None
        receiver.load_sampling_rng_state(state)
        assert receiver.sampling_rng_state()["window"] is None
        assert _draws(receiver, 4) == _draws(
            source, 4
        )  # both create the window stream from the restored seed
    finally:
        source.close()
        receiver.close()


@pytest.mark.parametrize("drawn", [False, True])
@pytest.mark.parametrize("seed", [-1, 2**63, 2**64])
def test_an_out_of_range_window_seed_is_refused_whether_or_not_the_stream_exists(drawn, seed):
    buffer = _filled_buffer()
    try:
        if drawn:
            _draws(buffer, 1)
        before = buffer.sampling_rng_state()
        bad = buffer.sampling_rng_state()
        bad["window_seed"] = seed
        with pytest.raises(ValueError, match="window_seed"):
            buffer.load_sampling_rng_state(bad)
        after = buffer.sampling_rng_state()
        assert after["slot"] == before["slot"] and after["window_seed"] == before["window_seed"]
        assert (after["window"] is None) == (before["window"] is None) == (not drawn)
        _draws(buffer, 1)  # the kept seed still creates or continues a valid stream
    finally:
        buffer.close()


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (lambda s: s.pop("window_seed"), "exactly the keys"),
        (lambda s: s.update(window_seed=True), "window_seed"),
        (
            lambda s: s.update(slot={"bit_generator": "MT19937", "state": {}}),
            "is not a PCG64 state",
        ),
        (lambda s: s["window"].update(device_type="cuda"), "saved on 'cuda'"),
        (lambda s: s["window"].update(state=torch.zeros(3, dtype=torch.uint8)), "does not fit"),
    ],
)
def test_a_malformed_sampling_state_is_refused_before_any_stream_changes(corrupt, message):
    buffer = _filled_buffer()
    try:
        _draws(buffer, 1)
        before = buffer.sampling_rng_state()
        bad = buffer.sampling_rng_state()
        corrupt(bad)
        with pytest.raises(ValueError, match=message):
            buffer.validate_sampling_rng_state(bad)
        with pytest.raises(ValueError, match=message):
            buffer.load_sampling_rng_state(bad)
        after = buffer.sampling_rng_state()
        assert after["slot"] == before["slot"] and after["window_seed"] == before["window_seed"]
        assert torch.equal(after["window"]["state"], before["window"]["state"])
    finally:
        buffer.close()


def test_storage_description_lists_every_payload_tensor_without_returning_one():
    buffer = _filled_buffer()
    try:
        entries = buffer.storage_description()
        kinds = [(e["kind"], e["name"], e["round"]) for e in entries]
        assert ("per_step", "obs", None) in kinds
        boundary = [e for e in entries if e["kind"] == "boundary"]
        assert sorted(e["round"] for e in boundary) == [0, 1, 2] and {
            e["name"] for e in boundary
        } == {"terminal_value"}
        obs = next(e for e in entries if e["name"] == "obs")
        assert (
            obs["shape"][1] == 8
            and obs["dtype"] == torch.float32
            and obs["device"] == torch.device("cpu")
        )
        ptr, nbytes = obs["storage"]
        assert isinstance(ptr, int) and nbytes >= int(np.prod(obs["shape"])) * 4
        assert not any(isinstance(v, torch.Tensor) for e in entries for v in e.values())
    finally:
        buffer.close()
