import torch

from dex_rl.algos.ppo import PPO
from tests.fixtures import make_ppo
from tests.helpers import end_rollout, rollout_step


def _make_algo(schedule_type: str) -> PPO:
    algo, _, _ = make_ppo(
        obs_dim=4, action_dim=2, num_envs=1, horizon=2,
        hidden_dims=[8, 8], minibatch_size=1, num_epochs=3,
        kl_threshold=0.01, schedule_type=schedule_type,
    )
    return algo


def _fill_rollout(algo: PPO) -> None:
    obs = {"obs": torch.randn(1, 4)}
    for _ in range(2):
        next_obs = {"obs": torch.randn(1, 4)}
        rollout_step(algo, obs, torch.zeros(algo.num_envs), torch.zeros(algo.num_envs, dtype=torch.bool))
        obs = next_obs
    end_rollout(algo, obs)


def test_schedule_type_standard_adapts_per_mini_epoch():
    algo = _make_algo("standard")
    _fill_rollout(algo)
    calls = []
    orig_step = algo.lr_scheduler.step
    algo.lr_scheduler.step = lambda kl: calls.append(float(kl)) or orig_step(kl)
    algo.update()
    assert len(calls) == 3


def test_schedule_type_legacy_adapts_per_minibatch():
    algo = _make_algo("legacy")
    _fill_rollout(algo)
    calls = []
    orig_step = algo.lr_scheduler.step
    algo.lr_scheduler.step = lambda kl: calls.append(float(kl)) or orig_step(kl)
    algo.update()
    # rollout_horizon=2, minibatch_size=1, num_epochs=3 => 2 * 3 minibatches
    assert len(calls) == 6


def test_schedule_type_standard_averages_the_epoch_kls_in_fp64():
    """The ``standard`` schedule decides once per epoch on the mean of that epoch's per-minibatch
    KLs -- the fp64 average of their host values, as the loop it replaced summed their
    ``.item()``-ed floats, not an fp32 tensor mean: the mean is what the scheduler holds against
    ``kl_threshold``. KLs of 1 and three of 2^-30 tell the two apart, since 1 + 2^-30 is 1 in fp32."""
    algo = _make_algo("standard")
    calls = []
    algo.lr_scheduler.step = lambda kl: calls.append(kl)
    kls = [torch.tensor(v, dtype=torch.float32) for v in (1.0, 2.0**-30, 2.0**-30, 2.0**-30)]
    algo._end_epoch(1, kls)
    assert calls == [(1.0 + 3 * 2.0**-30) / 4], calls
    assert calls[0] != 0.25  # what the fp32 mean would have handed over
    assert kls == []  # the epoch's list is spent
