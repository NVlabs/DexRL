"""Continuous collector returns, cumulative delivery and learner-owned normalization."""

from copy import deepcopy

import pytest
import torch

from dex_rl.core.reward_statistics import RewardStatisticsSource, combine_reward_moments
from dex_rl.utils.reward_norm import RewardNormalizer
from tests.fixtures import fill_replay, make_off_policy


class Source(RewardStatisticsSource):
    def __init__(self, session="experiment"):
        self.session_id = session
        self.value = torch.zeros(4, dtype=torch.float64)

    def read(self):
        return self.value.clone()


def algorithm(source):
    algo, _, _ = make_off_policy(
        1,
        1,
        2,
        normalization={
            "obs": {"enabled": False},
            "reward": {"enabled": True, "mode": "return_std", "g_max": 10.0},
        },
    )
    algo.bind_reward_statistics(source)
    algo.validate_external_collection()
    return algo


def test_interleaved_collectors_keep_distinct_continuous_returns():
    source = Source()
    algo = algorithm(source)
    collectors = [RewardNormalizer(2, mode="return_std", gamma=0.9) for _ in range(2)]
    returns = [torch.zeros(2, dtype=torch.float64) for _ in range(2)]
    samples = []
    # Different collectors' horizons alternate; individual streams remain continuous.
    for writer in (0, 1, 1, 0, 1, 0):
        for step in range(3):
            rewards = torch.tensor([writer + 1.0, step + 2.0], dtype=torch.float64)
            done = torch.tensor([step == 1, False])
            returns[writer] = 0.9 * returns[writer] + rewards
            samples.append(returns[writer].clone())
            returns[writer][done] = 0
            collectors[writer].update_stats(rewards, done)
        source.value = combine_reward_moments(*(c.moments() for c in collectors))
        algo.update()  # Empty replay still merges statistics.
        expected = torch.cat(samples)
        actual = algo.reward_normalizer.moments()
        torch.testing.assert_close(
            actual[0], torch.tensor(float(expected.numel()), dtype=torch.float64)
        )
        torch.testing.assert_close(actual[1], expected.mean())
        torch.testing.assert_close(actual[2], ((expected - expected.mean()) ** 2).sum())
        torch.testing.assert_close(actual[3], expected.abs().max())
        algo.update()  # Re-reading the same snapshot is not another contribution.
        torch.testing.assert_close(algo.reward_normalizer.moments(), actual)


def test_restart_and_new_experiment_checkpoint_baselines():
    source = Source()
    source.value = torch.tensor([4.0, 3.0, 8.0, 5.0], dtype=torch.float64)
    original = algorithm(source)
    original.update()
    state = deepcopy(original.checkpoint_state())
    resumed = algorithm(source)
    resumed.restore_checkpoint(state)
    resumed.update()
    torch.testing.assert_close(resumed.reward_normalizer.moments(), source.value)
    delta = torch.tensor([2.0, 7.0, 2.0, 8.0], dtype=torch.float64)
    source.value = combine_reward_moments(source.value, delta)
    resumed.update()
    torch.testing.assert_close(resumed.reward_normalizer.moments(), source.value)

    new_source = Source("different-experiment")
    new_source.value = delta
    new_job = algorithm(new_source)
    new_job.restore_checkpoint(state)
    new_job.update()
    torch.testing.assert_close(new_job.reward_normalizer.moments(), source.value)

    missing = Source()
    broken_resume = algorithm(missing)
    broken_resume.restore_checkpoint(state)
    with pytest.raises(RuntimeError, match="lost since checkpoint"):
        broken_resume.update()


def test_restore_before_bind_counts_checkpoint_history_once():
    source = Source()
    source.value = torch.tensor([4.0, 3.0, 8.0, 5.0], dtype=torch.float64)
    original = algorithm(source)
    original.update()
    state = deepcopy(original.checkpoint_state())
    source.value = combine_reward_moments(source.value, torch.tensor([2.0, 7.0, 2.0, 8.0], dtype=torch.float64))

    bind_first = algorithm(source)
    bind_first.restore_checkpoint(state)
    algo, _, _ = make_off_policy(
        1, 1, 2, normalization={"obs": {"enabled": False},
                                "reward": {"enabled": True, "mode": "return_std", "g_max": 10.0}})
    algo.restore_checkpoint(state)   # host restores first ...
    algo.bind_reward_statistics(source)   # ... and binds afterwards: the entry is adopted, not double counted
    algo.validate_external_collection()
    for candidate in (bind_first, algo):
        candidate.update()
        torch.testing.assert_close(candidate.reward_normalizer.moments(), source.value)
    assert algo._restored_collector_statistics is None

    lost = make_off_policy(
        1, 1, 2, normalization={"obs": {"enabled": False},
                                "reward": {"enabled": True, "mode": "return_std", "g_max": 10.0}})[0]
    lost.restore_checkpoint(state)
    lost.bind_reward_statistics(Source())
    with pytest.raises(RuntimeError, match="lost since checkpoint"):
        lost.update()


def test_bind_faults_fail_with_their_own_message():
    source = Source()
    algo = algorithm(source)
    with pytest.raises(RuntimeError, match="already bound"):
        algo.bind_reward_statistics(Source())

    class Unnamed(RewardStatisticsSource):   # forgot session_id: the ABC default is empty
        def read(self):
            return torch.zeros(4, dtype=torch.float64)

    fresh = make_off_policy(
        1, 1, 2, normalization={"obs": {"enabled": False},
                                "reward": {"enabled": True, "mode": "return_std", "g_max": 10.0}})[0]
    with pytest.raises(ValueError, match="session id"):
        fresh.bind_reward_statistics(Unnamed())


def test_old_hosts_continue_to_reject_missing_statistics_transport():
    algo, _, _ = make_off_policy(
        1, 1, normalization={"reward": {"enabled": True, "mode": "return_std", "g_max": 10.0}}
    )
    with pytest.raises(ValueError, match="external collection"):
        algo.validate_external_collection()


def _rank_worker(rank, world, rendezvous, output):
    from datetime import timedelta

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=45),
    )
    try:
        source = Source()
        # Three learners/two collectors; or two nodes with two learner ranks
        # each. Only one rank per node contributes its node-local snapshot.
        owners = (0, 1) if world == 3 else (0, 2)
        if rank in owners:
            source.value = torch.tensor(
                [rank + 2.0, rank + 1.0, 0.5, rank + 2.0], dtype=torch.float64
            )
        algo = algorithm(source)
        for _ in range(3):
            algo.update()
        result = algo.reward_normalizer.moments()
        if rank == 0:

            def fail():
                raise OSError("statistics store unavailable")

            source.read = fail
        try:
            algo.update()
        except RuntimeError as error:
            assert "could not read" in str(error)
        else:
            raise AssertionError("every rank must reject a failed statistics source")
        torch.save(result, f"{output}/{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [3, 4])
def test_uneven_collector_learner_groups_and_collective_failures(tmp_path, world):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(
            target=_rank_worker, args=(rank, world, str(tmp_path / "rendezvous"), str(tmp_path))
        )
        for rank in range(world)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=90)
        assert [p.exitcode for p in processes] == [0] * world
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)
    expected = torch.zeros(4, dtype=torch.float64)
    for rank in (0, 1) if world == 3 else (0, 2):
        expected = combine_reward_moments(
            expected, torch.tensor([rank + 2.0, rank + 1.0, 0.5, rank + 2.0], dtype=torch.float64)
        )
    for rank in range(world):
        torch.testing.assert_close(torch.load(tmp_path / f"{rank}.pt", weights_only=True), expected)


@pytest.mark.parametrize("mode", ["return_std", "reward_std", "scalar"])
def test_external_rollout_assembly_declares_collector_tracking(mode):
    from types import SimpleNamespace

    from dex_rl.algos.off_policy.assembly import assemble_off_policy_rollout_policy
    from tests.fixtures import make_off_policy_algo_cfg, make_policy_cfg

    reward = {"enabled": True, "mode": mode}
    if mode == "return_std":
        reward["g_max"] = 10.0
    if mode == "scalar":
        reward["scale"] = 1.0
    cfg = make_off_policy_algo_cfg(1, 1, 2, normalization={"reward": reward})
    rollout = assemble_off_policy_rollout_policy(
        exp=SimpleNamespace(
            algo_cfg=cfg,
            policy=make_policy_cfg(1, 1, value_head=False),
            q_critic=None,
            num_envs=2,
            rollout_horizon=1,
            device="cpu",
        )
    )
    if mode == "scalar":
        assert rollout.reward_statistics is None
    else:
        assert rollout.reward_statistics.mode == mode
        assert rollout.reward_statistics.gamma == cfg["gamma"]


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
@pytest.mark.parametrize("mode", ["return_std", "reward_std"])
def test_collector_statistics_drive_real_gradient_updates(policy_loss, mode):
    reward_cfg = {"enabled": True, "mode": mode}
    if mode == "return_std":
        reward_cfg["g_max"] = 10.0
    algo, policy, buffer = make_off_policy(
        2,
        1,
        2,
        policy_loss=policy_loss,
        normalization={"obs": {"enabled": False}, "reward": reward_cfg},
    )
    source = Source()
    source.value = torch.tensor([100.0, 2.0, 400.0, 8.0], dtype=torch.float64)
    algo.bind_reward_statistics(source)
    algo.validate_external_collection()
    fill_replay(buffer, 2, 2, 1)
    before = [p.detach().clone() for p in policy.parameters()]
    metrics = algo.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert any(not torch.equal(old, new) for old, new in zip(before, policy.parameters()))
    expected = source.value.clone()
    if mode == "reward_std":
        expected[3] = 0.0
    torch.testing.assert_close(algo.reward_normalizer.moments(), expected)


def test_first_publication_between_stats_and_readiness_does_not_use_empty_stats(monkeypatch):
    source = Source()
    algo = algorithm(source)
    original = algo.buffer.ready_to_draw

    def publish_then_check():
        source.value = torch.tensor([4.0, 2.0, 4.0, 3.0], dtype=torch.float64)
        fill_replay(algo.buffer, 2, 1, 1)
        return original()

    monkeypatch.setattr(algo.buffer, "ready_to_draw", publish_then_check)
    algo.update()
    torch.testing.assert_close(algo.reward_normalizer.moments(), source.value)


@pytest.mark.parametrize("full_restore", [False, True])
def test_live_checkpoint_load_preserves_continuous_collector_statistics(full_restore):
    source = Source()
    source.value = torch.tensor([4.0, 3.0, 8.0, 5.0], dtype=torch.float64)
    algo = algorithm(source)
    algo.update()
    saved = deepcopy(algo.checkpoint_state())
    delta = torch.tensor([2.0, 7.0, 2.0, 8.0], dtype=torch.float64)
    source.value = combine_reward_moments(source.value, delta)
    algo.update()
    change = algo.prepare_modification(
        {"target.tau": .2}, checkpoint=saved, restore_training_state=full_restore)
    algo.apply_modification(change)
    algo.update()
    assert algo.target_tau == .2
    torch.testing.assert_close(algo.reward_normalizer.moments(), source.value)
    algo.update()
    torch.testing.assert_close(algo.reward_normalizer.moments(), source.value)


@pytest.mark.parametrize("invalid", ["source", "config"])
def test_bind_contract_faults_participate_in_agreement(monkeypatch, invalid):
    from unittest.mock import Mock

    import torch.distributed as dist

    algo, _, _ = make_off_policy(
        1, 1, 2, normalization={"obs": {"enabled": False},
        "reward": ({"enabled": True, "mode": "scalar", "scale": 1.0} if invalid == "config"
                   else {"enabled": True, "mode": "return_std", "g_max": 10.0})},
    )
    gather = Mock(side_effect=lambda peers, local: peers.__setitem__(slice(None), [local, local]))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    with pytest.raises((TypeError, ValueError)):
        algo.bind_reward_statistics(object() if invalid == "source" else Source())
    gather.assert_called_once()
