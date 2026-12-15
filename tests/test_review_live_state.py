"""Live updates retain checkpoint semantics and authored schedule horizons."""
import math
from copy import deepcopy

import pytest
import torch

from dex_rl.utils.lr_scheduler import build_lr_scheduler, set_update_horizon
from dex_rl.utils.running_norm import RunningNorm, merge_running_norms_across_ranks
from tests.fixtures import make_off_policy


@pytest.mark.parametrize('steps', [4, 10])
def test_cosine_extension_uses_the_new_curve(steps):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.001)
    scheduler = build_lr_scheduler(optimizer, {'type': 'torch.optim.lr_scheduler.CosineAnnealingLR', 'eta_min': 1e-5}, num_updates=10)
    for _ in range(steps):
        optimizer.step()
        scheduler.step()
    set_update_horizon(scheduler, 100, cfg={})
    optimizer.step()
    scheduler.step()
    expected = 1e-5 + (0.001 - 1e-5) * (1 + math.cos(math.pi * (steps + 1) / 100)) / 2
    assert optimizer.param_groups[0]['lr'] == pytest.approx(expected)


@pytest.mark.parametrize('kind,key', [('torch.optim.lr_scheduler.CosineAnnealingLR', 'T_max'), ('dex_rl.utils.lr_scheduler.LinearLRScheduler', 'num_updates')])
def test_explicit_scheduler_horizon_survives_budget_change(kind, key):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.001)
    scheduler = build_lr_scheduler(optimizer, {'type': kind, key: 13}, num_updates=10)
    set_update_horizon(scheduler, 100, cfg={key: 13})
    assert getattr(scheduler, key) == 13


@pytest.mark.parametrize('ranks', [2, 3, 4])
def test_live_checkpoint_does_not_recontribute_observation_baseline(monkeypatch, ranks):
    algo, policy, _ = make_off_policy(3, 2)
    state = deepcopy(algo.checkpoint_state())
    for key, value in state['policy'].items():
        if key.startswith('_obs_norm_module.'):
            value.fill_(7.)
    algo.apply_modification(algo.prepare_modification({}, checkpoint=state))
    norms = [m for m in policy.obs_normalizer.modules() if isinstance(m, RunningNorm)]
    expected = [(n.mean.clone(), n.var.clone(), n.count.clone()) for n in norms]
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda: ranks)
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    monkeypatch.setattr(torch.distributed, 'all_reduce', lambda tensor, op: tensor.mul_(ranks))
    merge_running_norms_across_ranks(norms)
    for norm, (mean, var, count) in zip(norms, expected):
        torch.testing.assert_close(norm.count, count)
        torch.testing.assert_close(norm.mean, mean)
        torch.testing.assert_close(norm.var, var)


def test_authored_qcritic_budget_survives_algorithm_budget_change():
    from tests.fixtures import make_q_critic_cfg

    cfg = make_q_critic_cfg(3, 2)
    cfg['num_updates'] = 13
    cfg['lr_scheduler'] = {'type': 'torch.optim.lr_scheduler.CosineAnnealingLR'}
    algo, _, _ = make_off_policy(3, 2, q_critic_cfg=cfg, num_updates=10)
    algo.apply_modification(algo.prepare_modification({'num_updates': 100}))
    assert algo.q_critic.lr_scheduler.T_max == 13


def test_cosine_shortening_exhausted_budget_reaches_floor():
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.001)
    scheduler = build_lr_scheduler(optimizer, {'type': 'torch.optim.lr_scheduler.CosineAnnealingLR', 'eta_min': 1e-5}, num_updates=100)
    for _ in range(95):
        optimizer.step()
        scheduler.step()
    set_update_horizon(scheduler, 50, cfg={})
    assert optimizer.param_groups[0]['lr'] == pytest.approx(1e-5)


def test_target_trunk_snap_copies_buffers():
    from types import SimpleNamespace

    from dex_rl.algos.off_policy.algo import OffPolicy
    from dex_rl.core.modification import Modification
    source = torch.nn.BatchNorm1d(3)
    target = deepcopy(source)
    source.running_mean.fill_(4)
    source.num_batches_tracked.fill_(9)
    owner = SimpleNamespace(step_runner=SimpleNamespace(invalidate_recordings=lambda: None),
                            _target_trunk=target, _trunk=source, _cfg={})
    from unittest.mock import patch
    with patch('dex_rl.core.modification.apply_checkpoint'):
        OffPolicy.apply_modification(owner, Modification({}, {}, False))
    for key, value in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[key], value)


@pytest.mark.parametrize('authored', [False, True])
def test_scheduler_horizon_ownership_comes_from_current_config_after_restore(authored):
    kind = 'torch.optim.lr_scheduler.CosineAnnealingLR'
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.001)
    scheduler = build_lr_scheduler(optimizer, {'type': kind}, num_updates=10)
    saved = scheduler.state_dict()
    saved['_dex_horizon_from_budget'] = authored  # legacy checkpoint's opposite ownership
    scheduler.load_state_dict(saved)
    cfg = {'type': kind, **({'T_max': 10} if authored else {})}
    set_update_horizon(scheduler, 100, cfg=cfg)
    assert scheduler.T_max == (10 if authored else 100)
