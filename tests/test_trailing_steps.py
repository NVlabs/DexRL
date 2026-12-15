"""Selective collector-filled tails on the ordinary SlotBuffer."""

import pytest
import torch

from dex_rl.buffers import ReplayRules, SlotBuffer
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.collectors.local import LocalCollector
from dex_rl.core.types import TensorSpec

pytestmark = pytest.mark.replay_buffer


def buffer(horizon=2, n=3, device="cpu"):
    b = SlotBuffer(
        horizon,
        2,
        device,
        capacity_slots=32,
        min_complete_slots=2,
        replay_rules=ReplayRules.from_config({"retention": "RecycleOldest"}),
        window_mode="trailing",
    )
    specs = [
        TensorSpec("obs", (2,), trailing_steps=n),
        TensorSpec("reward", (), trailing_steps=n - 1),
        TensorSpec("done", (), dtype="bool"),
        TensorSpec("terminated", (), dtype="bool", trailing_steps=n - 1),
        TensorSpec("truncated", (), dtype="bool", trailing_steps=n - 1),
        TensorSpec("action", (1,)),
    ]
    b.create_from_specs(specs)
    b.check_composition(UniformWindows(), "window", min_draw_span=n + 1)
    return b


def fields(step, device="cpu"):
    v = torch.arange(2, device=device).float() + step * 10
    return dict(
        obs=v[:, None].expand(2, 2),
        reward=v,
        done=torch.zeros(2, device=device, dtype=torch.bool),
        terminated=torch.zeros(2, device=device, dtype=torch.bool),
        truncated=torch.zeros(2, device=device, dtype=torch.bool),
        action=v[:, None],
    )


def collector_for(buffer):
    collector = object.__new__(LocalCollector)
    collector.buffer = buffer
    collector.rollout_horizon = buffer.T
    collector.decision_horizon = buffer.T
    collector._pending_rollouts = []
    return collector


def collect(b, start, rounds, collector=None):
    collector = collector_for(b) if collector is None else collector
    handles = []
    for r in range(start, start + rounds):
        h = b.begin_rollout(r)
        for row in range(b.T):
            values = fields(start + (r - start) * b.T + row, b.device)
            b.add_timestep(h, **values)
            collector._write_trailing_rows(values)
        b.end_rollout(h)
        collector._pending_rollouts.append((h, 0))
        handles.append(h)
    return handles


@pytest.mark.parametrize("horizon,n", [(1, 1), (1, 3), (2, 5), (4, 3)])
def test_tail_completion_and_all_anchor_rows(horizon, n):
    b = buffer(horizon, n)
    collector = collector_for(b)
    first = collect(b, 0, 1, collector)[0]
    assert b.complete_slots == 0
    assert b._tensors["obs"].shape[0] == horizon + n
    assert b._tensors["reward"].shape[0] == horizon + n - 1
    assert b._tensors["action"].shape[0] == horizon
    collect(b, horizon, (n + horizon - 1) // horizon + 1, collector)
    assert b.complete_slots >= 2
    for step in range(horizon + n):
        torch.testing.assert_close(b._tensors["obs"][step, first.slots], fields(step)["obs"])
    starts, cols = b.draw_anchors(UniformWindows(), 1000, span=n + 1)
    assert set(starts.tolist()) == set(range(horizon))
    initial = b.gather(starts, cols, ["obs"])["obs"]
    future = b.gather(starts + n, cols, ["obs"])["obs"]
    torch.testing.assert_close(future - initial, torch.full_like(initial, n * 10))


@pytest.mark.parametrize("invalid", [-1, True, 1.5])
def test_invalid_lengths_fail(invalid):
    with pytest.raises(ValueError):
        TensorSpec("obs", (2,), trailing_steps=invalid)


def test_default_rejects_unrequested_trailing_specs():
    b = SlotBuffer(4, 2)
    with pytest.raises(ValueError, match="trailing"):
        b.create_from_specs([TensorSpec("obs", (2,), trailing_steps=1)])


def test_single_environment_tail_and_missing_producer():
    b = SlotBuffer(
        1,
        1,
        capacity_slots=8,
        min_complete_slots=1,
        window_mode="trailing",
        replay_rules=ReplayRules.from_config({"retention": "RecycleOldest"}),
    )
    b.create_from_specs([TensorSpec("obs", (2,), trailing_steps=2)])
    h = b.begin_rollout(0)
    b.add_timestep(h, obs=torch.ones(2))
    b.end_rollout(h)
    collector = collector_for(b)
    collector._pending_rollouts.append((h, 0))
    with pytest.raises(KeyError, match="obs"):
        collector._write_trailing_rows({})
    collector._write_trailing_rows({"obs": torch.full((1, 2), 2.0)})
    assert b.complete_slots == 0
    collector._write_trailing_rows({"obs": torch.full((1, 2), 3.0)})
    assert b.complete_slots == 1
    torch.testing.assert_close(
        b._tensors["obs"][:3, h.slots.start], torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    )


def test_reclaimed_pending_handle_cannot_write_or_publish():
    b = buffer()
    handle = collect(b, 0, 1)[0]
    b.table.claim_seq[handle.slots] += 1
    with pytest.raises(RuntimeError, match="reclaimed"):
        b.write_timestep(handle, b.T, obs=fields(2)["obs"])
    assert b.complete_slots == 0


def test_insufficient_capacity_and_mixed_layouts_fail():
    with pytest.raises(ValueError, match="window_mode"):
        SlotBuffer(1, 2, window_mode="invalid")
    b = SlotBuffer(
        1,
        2,
        capacity_slots=8,
        min_complete_slots=2,
        window_mode="trailing",
        replay_rules=ReplayRules.from_config({"retention": "RecycleOldest"}),
    )
    with pytest.raises(ValueError, match="capacity"):
        b.check_composition(UniformWindows(), "window", min_draw_span=4)


def test_completed_tail_survives_eviction_of_its_source_round():
    b = buffer(1, 3)
    handles = collect(b, 0, 5)
    source = handles[1]
    b._tensors["obs"][:, source.slots] = -123
    b.table.claim_seq[source.slots] += 1
    torch.testing.assert_close(b._tensors["obs"][3, handles[0].slots], fields(3)["obs"])


def test_reset_discards_pending_context():
    b = buffer()
    collector = collector_for(b)
    collect(b, 0, 1, collector)
    collector._discard_pending_rollouts()
    assert not collector._pending_rollouts
    assert b.complete_slots == 0
    collect(b, 100, 1)
    assert b.complete_slots == 0


@pytest.mark.parametrize("algorithm", ["sac", "td3"])
@pytest.mark.parametrize("asymmetric", [False, True])
def test_algorithm_declarations_and_collector(monkeypatch, algorithm, asymmetric):
    import fixtures
    from test_off_policy_pipeline import _ReachEnv

    from dex_rl.collectors.local import LocalCollector

    def factory(*args, **kwargs):
        kwargs.update(window_mode="trailing", horizon=1)
        return SlotBuffer(*args, **kwargs)

    monkeypatch.setattr(fixtures, "SlotBuffer", factory)
    algo, _, b = fixtures.make_off_policy(
        2,
        2,
        8,
        policy_loss=algorithm,
        n_step=3,
        batch_size=16,
        gradient_steps=2,
        min_complete_slots=4,
        critic_obs_dim=3 if asymmetric else None,
    )
    assert b.trailing_steps["obs"] == 3
    assert "action" not in b.trailing_steps
    assert ("critic_obs" in b.trailing_steps) is asymmetric
    # Auxiliary observations present in replay must not acquire trailing rows
    # unless target-action/value computation declares them as input fields.
    declared = list(algo.policy.obs_specs.values()) + algo.algo_tensor_specs()
    declared.append(TensorSpec("unused_environment_observation", (4096,)))
    selected = algo.trailing_tensor_specs(declared)
    observation_tails = {spec.name for spec in selected if spec.trailing_steps == algo.n_step}
    assert observation_tails == set(algo._next_keys)
    assert sum(spec.name == "obs" for spec in selected) == 1
    assert (
        next(
            spec for spec in selected if spec.name == "unused_environment_observation"
        ).trailing_steps
        == 0
    )
    allocation = SlotBuffer(
        1,
        8,
        capacity_slots=64,
        window_mode="trailing",
        replay_rules=ReplayRules.from_config({"retention": "RecycleOldest"}),
    )
    allocation.create_from_specs(selected)
    assert allocation._tensors["unused_environment_observation"].shape == (1, 64, 4096)
    assert allocation._tensors["obs"].shape == (4, 64, 2)
    if asymmetric:
        assert allocation._tensors["critic_obs"].shape == (4, 64, 3)
    c = LocalCollector(
        _ReachEnv(critic_obs_dim=3 if asymmetric else 0),
        policy=algo.rollout_policy,
        buffer=b,
        rollout_horizon=1,
        num_envs=8,
        seq_length=algo.seq_length,
    )
    stream = iter(c)
    for _ in range(10):
        next(stream)
        if b.ready_to_draw():
            metrics = algo.update()
            assert metrics and all(
                torch.isfinite(torch.as_tensor(v)) for v in metrics.values() if isinstance(v, float)
            )
