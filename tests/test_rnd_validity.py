"""Decision endpoint validity stays outside the intrinsic reward model's event shape."""

import copy

import pytest
import torch

from dex_rl.utils.reward_norm import RewardNormalizer
from tests.test_rnd import D, N, T, _bound, _build, _data


@pytest.mark.parametrize("mode", ["return_std", "reward_std"])
def test_invalid_endpoints_exclude_nan_inputs_statistics_and_predictor_loss(mode: str) -> None:
    normalization = {"enabled": True, "mode": mode, "clip": None}
    if mode == "return_std":
        normalization["g_max"] = float("inf")
    module = _build(reward_normalization=normalization)
    data = _data(13)
    valid = torch.ones(T, N, dtype=torch.bool)
    valid[1::2, 0] = False
    data["obs"][2::2, 0] = float("nan")
    data["terminal_obs"][0] = float("nan")
    bonus, metrics = module.score_rollout(data, valid=valid)
    assert torch.isfinite(bonus).all()
    assert not bonus[~valid].any()
    assert module.obs_normalizer.norms["obs"].count == valid.sum()
    assert module.reward_normalizer.moments()[0] == valid.sum()
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    rows = module.train_rows(slice(None))
    loss, _, _ = module.predictor_loss(rows)
    selected = valid.T.reshape(-1)
    expected, _, _ = module.predictor_loss({"obs": rows["obs"][selected]})
    torch.testing.assert_close(loss, expected)
    _bound(module).train_step(rows)
    assert all(torch.isfinite(parameter).all() for parameter in module.predictor.parameters())


def test_all_invalid_first_rollout_has_zero_bonus_and_no_training_signal() -> None:
    module = _build()
    data = {
        "obs": torch.full((T, N, D), float("nan")),
        "terminal_obs": torch.full((N, D), float("nan")),
    }
    bonus, metrics = module.score_rollout(data, valid=torch.zeros(T, N, dtype=torch.bool))
    assert not bonus.any()
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert module.obs_normalizer.norms["obs"].count == 0
    loss, _, _ = module.predictor_loss(module.train_rows(slice(None)))
    assert loss == 0
    loss.backward()
    assert all(not p.grad.any() for p in module.predictor.parameters())


def test_absent_fresh_endpoints_decay_return_but_replayed_rows_do_not() -> None:
    module = _build(gamma=0.8**4)
    module.score_rollout(_data(3))
    previous = module.reward_normalizer.G.clone()
    moments = module.reward_normalizer.moments().clone()
    valid = torch.zeros(T, N, dtype=torch.bool)
    bonus, _ = module.score_rollout(_data(8), valid=valid)
    assert not bonus.any()
    torch.testing.assert_close(module.reward_normalizer.G, previous * (0.8**4) ** T)
    torch.testing.assert_close(module.reward_normalizer.moments(), moments)
    previous = module.reward_normalizer.G.clone()
    module.score_rollout(_data(8), fresh=valid, valid=valid)
    torch.testing.assert_close(module.reward_normalizer.G, previous)


def test_invalid_return_sample_advances_clock_without_recording() -> None:
    normalizer = RewardNormalizer(mode="return_std", num_envs=2, gamma=0.5)
    normalizer.update_stats(torch.tensor([4.0, 8.0]), torch.zeros(2))
    before = copy.deepcopy(normalizer.state_dict())
    normalizer.update_stats(
        torch.full((2,), float("nan")),
        torch.zeros(2),
        valid=torch.zeros(2, dtype=torch.bool),
        advance_invalid=True,
    )
    torch.testing.assert_close(normalizer.G, before["G"] * 0.5)
    for key, value in before.items():
        if key != "G":
            torch.testing.assert_close(normalizer.state_dict()[key], value)


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_ppo_exploration_discount_and_reset_endpoint_contract(chunk_size: int) -> None:
    from dex_rl.algos.ppo import PPO
    from dex_rl.buffers import SlotBuffer
    from dex_rl.collectors.local import LocalCollector
    from tests.fixtures import make_rnd_cfg
    from tests.test_action_chunking import _chunk_policy, _ChunkEnv

    algo = PPO(
        _chunk_policy(chunk_size),
        None,
        {
            "num_envs": 2,
            "device": "cpu",
            "minibatch_size": 4,
            "num_epochs": 1,
            "gamma": 0.91,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            "exploration": make_rnd_cfg(5),
            "env_obs_shapes": {"obs": (5,)},
        },
        rollout_horizon=8,
    )
    assert algo.exploration.reward_normalizer.gamma == 0.91**chunk_size
    buffer = SlotBuffer(algo.decision_horizon, slots_per_round=2)
    algo.bind_buffer(buffer)
    collector = LocalCollector(
        _ChunkEnv(num_envs=2, done_at=2, done_envs=(0,)),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=8,
        num_envs=2,
        discount=algo.gamma,
    )
    next(iter(collector))
    with buffer.acquire() as batch:
        valid = algo.exploration_validity(batch.data)
        if chunk_size == 1:
            assert valid is None
        else:
            torch.testing.assert_close(valid, torch.tensor([[False, True], [True, True]]))
        logs = algo.train_on(batch)
    assert all(torch.isfinite(torch.tensor(value)) for value in logs.values())
    assert algo.exploration.obs_normalizer.norms["obs"].count == (16 if chunk_size == 1 else 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA capture")
def test_predictor_validity_changes_under_cuda_capture() -> None:
    module = _build(device="cuda")
    module.score_rollout({key: value.cuda() for key, value in _data(0).items()})
    inputs = {
        "obs": torch.randn(8, D, device="cuda"),
        module.VALID_KEY: torch.ones(8, dtype=torch.bool, device="cuda"),
    }
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            module.predictor_loss(inputs)[0].backward()
            module.predictor.zero_grad(set_to_none=False)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss, _, _ = module.predictor_loss(inputs)
        loss.backward()
    inputs[module.VALID_KEY][::2] = False
    inputs["obs"][::2] = float("nan")
    module.predictor.zero_grad(set_to_none=False)
    graph.replay()
    expected, _, _ = module.predictor_loss({"obs": inputs["obs"][1::2]})
    torch.testing.assert_close(loss, expected)
    assert all(torch.isfinite(p.grad).all() for p in module.predictor.parameters())
