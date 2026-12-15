"""Publication reads identify fresh resident transitions independently of claims."""

import pytest
import torch

from dex_rl.buffers import ReplayRules, SlotBuffer
from dex_rl.core.types import TensorSpec

pytestmark = pytest.mark.replay_buffer


def _buffer(mode="default", *, horizon=2, num_envs=2, rounds=8):
    buffer = SlotBuffer(
        horizon, num_envs, capacity_slots=rounds * num_envs,
        min_complete_slots=num_envs, window_mode=mode,
        replay_rules=ReplayRules.from_config({"retention": "RecycleOldest"}),
    )
    tail = 1 if mode == "trailing" else 0
    buffer.create_from_specs([
        TensorSpec("obs", (1,), trailing_steps=tail),
        TensorSpec("critic_obs", (2,), trailing_steps=tail),
    ])
    return buffer


def _fill(buffer, version, value):
    handle = buffer.begin_rollout(version)
    for _ in range(buffer.T):
        buffer.add_timestep(
            handle, obs=torch.full((buffer.N, 1), float(value)),
            critic_obs=torch.full((buffer.N, 2), float(value * 10)))
    buffer.end_rollout(handle)
    return handle


def _publish_tail(buffer, handle):
    buffer.write_timestep(
        handle, buffer.T,
        obs=torch.full((buffer.N, 1), 999.0),
        critic_obs=torch.full((buffer.N, 2), 999.0))
    buffer.complete_rollout(handle)


@pytest.mark.parametrize("mode", ["default", "logical", "trailing"])
@pytest.mark.parametrize("horizon,num_envs", [(1, 1), (2, 3)])
def test_read_since_only_returns_new_published_nominal_rows(mode, horizon, num_envs):
    buffer = _buffer(mode, horizon=horizon, num_envs=num_envs)
    handle = _fill(buffer, 0, 2)
    if mode == "trailing":
        cursor, data = buffer.read_since(0, ["obs"])
        assert data == {}, "nominal rows remain unpublished until their tails finish"
        _publish_tail(buffer, handle)

    cursor, data = buffer.read_since(0, ["obs"])
    assert set(data) == {"obs"}
    torch.testing.assert_close(data["obs"], torch.full((horizon * num_envs, 1), 2.0))
    assert buffer.table.counters.trained == 0, "freshness reads do not train replay slots"
    assert buffer.read_since(cursor, ["obs"])[1] == {}

    pending = buffer.begin_rollout(1)
    assert buffer.read_since(cursor, ["obs"])[1] == {}, "a claim is not a publication"
    buffer.abandon_rollout(pending)


def test_read_since_returns_out_of_order_publications_once():
    buffer = _buffer("trailing")
    first = _fill(buffer, 0, 1)
    second = _fill(buffer, 1, 2)

    _publish_tail(buffer, second)
    cursor, data = buffer.read_since(0, ["obs", "critic_obs"])
    torch.testing.assert_close(data["obs"], torch.full((4, 1), 2.0))
    torch.testing.assert_close(data["critic_obs"], torch.full((4, 2), 20.0))

    _publish_tail(buffer, first)
    cursor, data = buffer.read_since(cursor, ["obs", "critic_obs"])
    torch.testing.assert_close(data["obs"], torch.full((4, 1), 1.0))
    torch.testing.assert_close(data["critic_obs"], torch.full((4, 2), 10.0))
    assert buffer.read_since(cursor, ["obs"])[1] == {}


def test_read_since_skips_evicted_publications_and_returns_private_data():
    buffer = _buffer(rounds=1)
    first = _fill(buffer, 0, 1)
    cursor, data = buffer.read_since(0, ["obs"])
    # Administrative release models eviction before a lagging reader visits it.
    buffer.table.free(torch.arange(first.slots.start, first.slots.stop))
    _fill(buffer, 1, 2)

    current, latest = buffer.read_since(0, ["obs"])
    torch.testing.assert_close(latest["obs"], torch.full((4, 1), 2.0))
    torch.testing.assert_close(data["obs"], torch.full((4, 1), 1.0))
    torch.testing.assert_close(buffer.read_since(cursor, ["obs"])[1]["obs"], latest["obs"])
    assert buffer.read_since(current, ["obs"])[1] == {}


def test_read_since_handles_partially_evicted_rounds():
    buffer = _buffer()
    first = _fill(buffer, 0, 1)
    _fill(buffer, 1, 3)
    buffer.table.free(torch.tensor([first.slots.start]))

    _, data = buffer.read_since(0, ["obs"])

    torch.testing.assert_close(data["obs"], torch.tensor([[1.], [1.], [3.], [3.], [3.], [3.]]))


def test_read_since_rounds_folds_whole_rounds_time_major_per_env():
    buffer = _buffer()
    for version in range(2):
        handle = buffer.begin_rollout(version)
        for step in range(buffer.T):
            obs = torch.arange(buffer.N, dtype=torch.float32)[:, None] + version * 10 + step * 2
            buffer.add_timestep(handle, obs=obs, critic_obs=obs.expand(-1, 2))
        buffer.end_rollout(handle)
    expected = torch.stack([
        torch.arange(buffer.N, dtype=torch.float32)[:, None] + version * 10 + step * 2
        for version in range(2) for step in range(buffer.T)])

    _, data = buffer.read_since(0, ["obs", "critic_obs"], rounds=True)

    torch.testing.assert_close(data["obs"], expected)
    assert data["critic_obs"].shape == (2 * buffer.T, buffer.N, 2)
    # The same rows the flat read serves, folded (round, time)-major over envs.
    torch.testing.assert_close(data["obs"].reshape(-1, 1), buffer.read_since(0, ["obs"])[1]["obs"])


def test_read_publications_whole_rounds_is_the_one_definition_both_hosts_read():
    """The fold's whole-round check lives in ``SlotTable.read_publications`` so the local and
    the shared reader cannot drift on what a whole round is: ranges split at gaps and at the
    N-grid, every one must be N wide."""
    from dex_rl.buffers.slot_table import round_ranges

    slots = torch.tensor([4, 5, 0, 1, 2, 3, 8, 9])            # rounds 2, 0 whole; round 4 partial
    assert round_ranges(slots, 2) == [(4, 6), (0, 2), (2, 4), (8, 10)]
    assert round_ranges(slots, 4) == [(4, 6), (0, 4), (8, 10)]
    buffer = _buffer()
    first = _fill(buffer, 0, 1)                              # two rounds of N slots
    _fill(buffer, 1, 3)
    cursor, whole = buffer.table.read_publications(0, whole_rounds=buffer.N)
    assert whole.numel() == 2 * buffer.N
    buffer.table.free(torch.tensor([first.slots.start]))
    with pytest.raises(ValueError, match="whole rounds"):
        buffer.table.read_publications(0, whole_rounds=buffer.N)
    _, plain = buffer.table.read_publications(0)             # the flat read still serves
    assert plain.numel() == 2 * buffer.N - 1


def test_read_since_rounds_refuses_a_partially_evicted_round():
    buffer = _buffer()
    first = _fill(buffer, 0, 1)
    _fill(buffer, 1, 3)
    buffer.table.free(torch.tensor([first.slots.start]))

    with pytest.raises(ValueError, match="whole rounds"):
        buffer.read_since(0, ["obs"], rounds=True)


def test_read_since_preserves_local_row_order_for_normalizer_reductions():
    buffer = _buffer()
    for version in range(3):
        handle = buffer.begin_rollout(version)
        for step in range(buffer.T):
            obs = torch.arange(buffer.N, dtype=torch.float32)[:, None] + version * 10 + step * 2
            buffer.add_timestep(handle, obs=obs, critic_obs=obs.expand(-1, 2))
        buffer.end_rollout(handle)
    expected = buffer.recent(3 * buffer.T, ["obs"])["obs"].reshape(-1, 1)

    _, data = buffer.read_since(0, ["obs"])

    assert torch.equal(data["obs"], expected)


def _algorithm(monkeypatch, *, normalize=True):
    import fixtures

    def factory(*args, **kwargs):
        kwargs.update(horizon=1, window_mode="trailing")
        return SlotBuffer(*args, **kwargs)

    monkeypatch.setattr(fixtures, "SlotBuffer", factory)
    critic = fixtures.make_q_critic_cfg(2, 1, obs_key="critic_obs", normalize_input=normalize)
    algorithm, _, buffer = fixtures.make_off_policy(
        1, 1, 2, q_critic_cfg=critic, min_complete_slots=2,
        normalization={"obs": {"enabled": normalize, "clip": 5.0},
                       "reward": {"enabled": False}})
    return algorithm, buffer


def _fill_algorithm(buffer, version, value):
    handle = buffer.begin_rollout(version)
    buffer.add_timestep(
        handle, obs=torch.full((buffer.N, 1), float(value)),
        critic_obs=torch.full((buffer.N, 2), float(value * 10)),
        action=torch.zeros(buffer.N, 1), reward=torch.zeros(buffer.N),
        done=torch.zeros(buffer.N, dtype=torch.bool),
        terminated=torch.zeros(buffer.N, dtype=torch.bool),
        truncated=torch.zeros(buffer.N, dtype=torch.bool))
    buffer.end_rollout(handle)
    return handle


@pytest.mark.parametrize("complete_during_read", [False, True])
def test_actor_and_critic_stats_follow_publications_not_claim_order(monkeypatch, complete_during_read):
    algorithm, buffer = _algorithm(monkeypatch)
    first = _fill_algorithm(buffer, 0, 1)
    second = _fill_algorithm(buffer, 1, 3)
    _publish_tail(buffer, second)
    read_since = buffer.read_since

    if complete_during_read:
        def read_then_publish(cursor, keys, **kwargs):
            result = read_since(cursor, keys, **kwargs)
            _publish_tail(buffer, first)
            return result

        monkeypatch.setattr(buffer, "read_since", read_then_publish)

    algorithm._advance_normalizer_stats()
    actor = algorithm.policy.obs_normalizer.norms["obs"]
    critic = algorithm.q_critic.obs_normalizer.norms["critic_obs"]
    assert float(actor.count) == float(critic.count) == 3.0
    torch.testing.assert_close(actor.mean, torch.tensor([2.0], dtype=torch.float64))
    torch.testing.assert_close(critic.mean, torch.full((2,), 20.0, dtype=torch.float64))

    monkeypatch.setattr(buffer, "read_since", read_since)
    if not complete_during_read:
        _publish_tail(buffer, first)
    algorithm._advance_normalizer_stats()
    assert float(actor.count) == float(critic.count) == 5.0
    torch.testing.assert_close(actor.mean, torch.tensor([1.6], dtype=torch.float64))
    torch.testing.assert_close(critic.mean, torch.full((2,), 16.0, dtype=torch.float64))

    algorithm._advance_normalizer_stats()
    assert float(actor.count) == float(critic.count) == 5.0


def test_normalizer_cursor_is_not_acknowledged_when_critic_update_fails(monkeypatch):
    algorithm, buffer = _algorithm(monkeypatch)
    handle = _fill_algorithm(buffer, 0, 2)
    _publish_tail(buffer, handle)
    before = algorithm._normalizer_cursor

    def fail(obs):
        raise RuntimeError("critic statistics failed")

    monkeypatch.setattr(algorithm.q_critic, "update_obs_stats", fail)
    with pytest.raises(RuntimeError, match="critic statistics failed"):
        algorithm._advance_normalizer_stats()
    assert algorithm._normalizer_cursor == before


def test_a_plain_run_reads_with_the_two_argument_contract(monkeypatch):
    """dex-scale's ``SharedSlotBuffer.read_since(cursor, keys)`` has no ``rounds`` keyword.
    Without an exploration module the algorithm must not pass one: every shipped off-policy
    config runs an obs normalizer and reads here on its first update."""
    algorithm, buffer = _algorithm(monkeypatch)
    _publish_tail(buffer, _fill_algorithm(buffer, 0, 2))
    read_since = buffer.read_since
    monkeypatch.setattr(buffer, "read_since", lambda cursor, keys: read_since(cursor, keys))

    algorithm._advance_normalizer_stats()

    # Two published rows on top of the normalizer's unit prior.
    assert float(algorithm.policy.obs_normalizer.norms["obs"].count) == 3.0


def test_disabled_normalizers_do_not_read_publications(monkeypatch):
    algorithm, buffer = _algorithm(monkeypatch, normalize=False)

    def unexpected_read(cursor, keys, **kwargs):
        raise AssertionError("disabled normalizers requested payload data")

    monkeypatch.setattr(buffer, "read_since", unexpected_read)
    algorithm._advance_normalizer_stats()
