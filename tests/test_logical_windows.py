"""Logical replay uses the same SlotTable protocol in local and IPC hosts."""

import pytest
import torch

from dex_rl.algos.off_policy.replay import draw_nstep
from dex_rl.buffers import ReplayRules, SlotBuffer
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.core.buffer import NotEnoughUnits
from tests.helpers import reduce_windows

pytestmark = pytest.mark.replay_buffer


def make_buffer(horizon=1, device="cpu", capacity=32):
    buf = SlotBuffer(
        horizon,
        2,
        device,
        capacity_slots=capacity,
        min_complete_slots=4,
        replay_rules=ReplayRules.from_config({"retention": "RecycleOldest"}),
        window_mode="logical",
    )
    for key, dtype in (
        ("obs", torch.float32),
        ("reward", torch.float32),
        ("terminated", torch.bool),
        ("truncated", torch.bool),
    ):
        buf.create_tensor(key, (), dtype=dtype)
    return buf


def fill(buf, start, rounds):
    for index in range(rounds):
        handle = buf.begin_rollout(0)
        for row in range(buf.T):
            step = start + index * buf.T + row
            value = torch.arange(2, device=buf.device).float() + step * 10
            flags = torch.full((2,), False, device=buf.device, dtype=torch.bool)
            buf.add_timestep(
                handle,
                obs=value,
                reward=torch.full_like(value, float(step)),
                terminated=flags,
                truncated=flags,
            )
        buf.end_rollout(handle)


def test_routed_writer_gap_starts_a_new_stream_without_discarding_data():
    buf = make_buffer(horizon=2)
    fill(buf, 0, 2)
    table = buf.table
    before = table.logical.stream_identity(torch.arange(4))[0].clone()
    table.logical.end_writer_stream(0)
    fill(buf, 100, 2)
    after = table.logical.stream_identity(torch.arange(8))[0]
    torch.testing.assert_close(after[:4], before)
    assert (after[4:] != before[0]).all()
    # Any sampled four-row window stays wholly on one side of the routing gap.
    starts, cols = buf.draw_anchors(UniformWindows(), 100, span=4)
    data = buf.gather(starts[:, None] + torch.arange(4), cols, ["obs"])["obs"]
    torch.testing.assert_close(data[:, 1:] - data[:, :-1], torch.full_like(data[:, 1:], 10))
    assert (data[:, 0] < 1000).any() and (data[:, 0] >= 1000).any()
    buf.end_draw()
    buf.close()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
        ),
    ],
)
@pytest.mark.parametrize("horizon", [1, 3, 4])
def test_targets_cross_collection_boundaries(device, horizon):
    buf = make_buffer(horizon, device)
    fill(buf, 0, 8)
    batch = reduce_windows(
        draw_nstep(buf, 256, strategy=UniformWindows(), n_step=3, next_keys=["obs"]), gamma=0.5
    )
    start = torch.floor(batch["obs"] / 10)
    expected = start + 0.5 * (start + 1) + 0.25 * (start + 2)
    torch.testing.assert_close(batch["nstep_reward"], expected)
    torch.testing.assert_close(batch["next_obs"], batch["obs"] + 30)
    assert not buf.table.lease.any()
    buf.close()


def test_unready_context_does_not_lease_partial_window():
    buf = make_buffer()
    buf.check_composition(UniformWindows(), "window", min_draw_span=4)
    fill(buf, 0, 3)
    assert not buf.ready_to_draw()
    with pytest.raises(NotEnoughUnits):
        buf.draw_anchors(UniformWindows(), 8, span=4)
    assert not buf.table.lease.any()
    fill(buf, 3, 1)
    assert buf.ready_to_draw()


def test_recurrent_window_longer_than_slot_and_snapshot_alignment():
    buf = make_buffer(4)
    buf.create_tensor("hidden", (1,), time_steps=2)
    fill(buf, 0, 8)
    for slot in range(buf.n_slots):
        buf._snapshots["hidden"][:, slot, 0] = torch.tensor([slot // 2 * 4, slot // 2 * 4 + 2])
    starts, cols = buf.draw_anchors(UniformWindows(), 256, span=11, stride=2)
    data = buf.gather(starts[:, None] + torch.arange(11), cols, ["obs"])["obs"]
    assert torch.equal(data[:, 1:] - data[:, :-1], torch.full_like(data[:, 1:], 10))
    torch.testing.assert_close(
        buf.snapshot_at(starts, cols)["hidden"][:, 0], torch.floor(data[:, 0] / 10)
    )
    assert {0, 2} == set(buf._logical_draw.rows[:, 0].tolist())
    buf.end_draw()


def test_eviction_never_reconnects_stale_links():
    buf = make_buffer(capacity=16)
    for start in range(0, 100, 4):
        fill(buf, start, 4)
        batch = draw_nstep(buf, 32, strategy=UniformWindows(), n_step=3, next_keys=["obs"])
        torch.testing.assert_close(batch["next_obs"], batch["obs"] + 30)
        assert not buf.table.lease.any()


def test_default_still_rejects_a_window_longer_than_its_slot():
    buf = SlotBuffer(1, 2, capacity_slots=16,
                     replay_rules=ReplayRules.from_config({"retention": "RecycleOldest"}))
    assert buf.window_mode == "default"
    with pytest.raises(ValueError, match="does not fit"):
        buf.draw_anchors(UniformWindows(), 4, span=4)


def test_gather_can_reorder_and_subset_duplicate_anchor_slots():
    buf = make_buffer(4)
    fill(buf, 0, 8)
    starts, slots = buf.draw_anchors(UniformWindows(), 256, span=9)
    whole = buf.gather(starts[:, None] + torch.arange(9), slots, ["obs"])["obs"]
    subset = torch.tensor([17, 2, 117, 4, 17, 0])
    selected = buf.gather(starts[subset] + 8, slots[subset], ["obs"])["obs"]
    torch.testing.assert_close(selected, whole[subset, 8])
    buf.end_draw()


def test_gather_by_row_serves_only_the_drawn_anchor_tensor():
    buf = make_buffer(4)
    fill(buf, 0, 8)
    starts, slots = buf.draw_anchors(UniformWindows(), 256, span=9)
    rows = starts[:, None] + torch.arange(9)
    by_row = buf.gather(rows, slots, ["obs"])["obs"]
    # An equal-valued copy is not the drawn tensor: it resolves by value, to the same rows.
    torch.testing.assert_close(buf.gather(rows, slots.clone(), ["obs"])["obs"], by_row)
    subset = torch.tensor([17, 2, 117, 4, 17, 0])
    selected = buf.gather(rows[subset], slots[subset], ["obs"])["obs"]
    torch.testing.assert_close(selected, by_row[subset])
    # The drawn tensor itself is read by position, so it needs one row per anchor.
    with pytest.raises(ValueError, match="one row per anchor"):
        buf.gather(rows[subset], slots, ["obs"])
    buf.end_draw()


def test_training_draw_does_not_materialize_diagnostic_coordinates():
    buf = make_buffer(4)
    fill(buf, 0, 8)
    starts, slots = buf.draw_anchors(UniformWindows(), 256, span=9)
    plan = buf._logical_draw
    data = buf.gather(starts[:, None] + torch.arange(9), slots, ["obs"])["obs"]
    buf.end_draw()
    assert not {"rows", "columns"}.intersection(vars(plan))
    expected = buf._tensors["obs"][torch.from_numpy(plan.rows), torch.from_numpy(plan.columns)]
    torch.testing.assert_close(data, expected)
    assert plan.rows is plan.rows and plan.columns is plan.columns


def test_recent_logical_rows_use_block_residency_without_scanning_slots(monkeypatch):
    buf = make_buffer(4, capacity=16)

    def no_slot_scan(*args, **kwargs):
        raise AssertionError("logical residency already indexes complete blocks")

    monkeypatch.setattr(buf.table, "complete_blocks", no_slot_scan)
    for step in range(0, 80, 4):
        fill(buf, step, 1)
        expected = torch.arange(step, step + 4)[:, None] * 10 + torch.arange(2)
        torch.testing.assert_close(buf.recent(4, ["obs"])["obs"], expected.float())
        if buf.ready_to_draw():
            buf.draw_anchors(UniformWindows(), 256, span=1)
            buf.end_draw()


def test_termination_stops_a_cross_slot_return():
    buf = make_buffer(1)
    fill(buf, 0, 8)
    buf._tensors["terminated"][0, 6:8] = True
    batch = reduce_windows(
        draw_nstep(buf, 256, strategy=UniformWindows(), n_step=3, next_keys=["obs"]), gamma=0.5
    )
    for obs, reward, mask in zip(batch["obs"], batch["nstep_reward"], batch["bootstrap_mask"]):
        start = int(obs) // 10
        last = min(start + 2, 3) if start <= 3 else start + 2
        expected = sum(0.5 ** (step - start) * step for step in range(start, last + 1))
        assert float(reward) == expected
        assert bool(mask) == (not start <= 3 <= start + 2)


def test_bad_logical_config_fails_loudly():
    with pytest.raises(ValueError, match="window_mode"):
        SlotBuffer(1, 2, window_mode="true")
    with pytest.raises(ValueError, match="retaining"):
        SlotBuffer(1, 2, window_mode="logical")
    buf = SlotBuffer(1, 2, capacity_slots=8, min_complete_slots=5, window_mode="logical",
                     replay_rules=ReplayRules.from_config({"retention": "RecycleOldest"}))
    with pytest.raises(ValueError, match="capacity"):
        buf.check_composition(UniformWindows(), "window", min_draw_span=5)

    # A single T=4 round fits a span=4 at row zero, but cannot ever retain
    # successor context for the remaining rows while collecting the next round.
    buf = SlotBuffer(4, 2, capacity_slots=2, min_complete_slots=1, window_mode="logical",
                     replay_rules=ReplayRules.from_config({"retention": "RecycleOldest"}))
    with pytest.raises(ValueError, match="capacity"):
        buf.check_composition(UniformWindows(), "window", min_draw_span=4)


@pytest.mark.parametrize("algorithm", ["sac", "td3"])
def test_standalone_collect_update_with_horizon_one(monkeypatch, algorithm):
    import fixtures

    from dex_rl.collectors.local import LocalCollector
    from tests.test_off_policy_pipeline import _ReachEnv

    def logical_buffer(*args, **kwargs):
        kwargs["window_mode"] = "logical"
        kwargs["horizon"] = 1
        return SlotBuffer(*args, **kwargs)

    monkeypatch.setattr(fixtures, "SlotBuffer", logical_buffer)
    algo, _, buf = fixtures.make_off_policy(
        2,
        2,
        8,
        policy_loss=algorithm,
        n_step=3,
        batch_size=16,
        gradient_steps=2,
        min_complete_slots=4,
    )
    collector = LocalCollector(
        _ReachEnv(),
        policy=algo.rollout_policy,
        buffer=buf,
        rollout_horizon=1,
        num_envs=8,
        seq_length=algo.seq_length,
        reward_normalizer=algo.reward_normalizer,
    )
    iterator = iter(collector)
    updates = 0
    for _ in range(16):
        next(iterator)
        logs = algo.update()
        if buf.ready_to_draw():
            updates += 1
            assert all(torch.isfinite(torch.as_tensor(value)).all() for value in logs.values())
    assert updates > 8
    assert buf.table.counters.trained > 0
    assert not buf.table.lease.any()
    buf.close()


def test_standalone_factory_accepts_opt_in_and_default():
    from types import SimpleNamespace

    from dex_rl.algos.off_policy.assembly import assemble_off_policy_buffer

    for enabled in (False, True):
        exp = SimpleNamespace(
            buffer={"capacity_slots": 32, "window_mode": "logical" if enabled else "default"},
            algo_cfg={"replay": {"retention": "RecycleOldest", "min_complete_slots": 4}},
            rollout_horizon=2,                      # default mode must hold n_step + 1 = 2 rows in a slot
            num_envs=2,
        )
        buf = assemble_off_policy_buffer(exp=exp, device="cpu")
        assert buf.window_mode == ("logical" if enabled else "default")
