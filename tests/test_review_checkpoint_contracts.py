"""Checkpoint initialization preserves typed configuration and effective sigma."""
from types import SimpleNamespace

import pytest
import torch

from dex_rl.algos.dagger.surgery import perform_surgery
from dex_rl.algos.registry import assemble_algorithm
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.dex_rl_cfg import _set_nested
from dex_rl.utils.launch import build_train_parser
from tests.fixtures import make_policy


@pytest.mark.parametrize('checkpoint', [False, True])
def test_surgery_converts_unbounded_sigma_into_bounded_student(checkpoint):
    teacher = make_policy(5, 2, hidden_dims=[8], log_std_init=-2.0)
    student = make_policy(5, 2, hidden_dims=[8], log_std_init=-2.0,
                          log_std_bounds=(-5.0, -1.2))
    source = teacher.state_dict() if checkpoint else teacher
    perform_surgery(student, source, copy_obs_stats=False, copy_sigma=True)
    expected = torch.full((1, 2), torch.exp(torch.tensor(-2.0)))
    actual = student.action_head.predict({'emb': torch.zeros(1, 8)})['scale']
    torch.testing.assert_close(actual, expected)


def test_postponed_typed_class_name_is_not_a_mapping():
    class DictNoiseCfg:
        pass

    class Config:
        field: 'DictNoiseCfg | None' = None
    cfg = Config()
    with pytest.raises((AttributeError, TypeError, ValueError), match='field'):
        _set_nested(cfg, 'field.std', 0.1)
    assert cfg.field is None


def test_init_fields_reach_native_config():
    cfg = {'policy': {}, 'algo_cfg': {}, 'init_components': ['policy', 'value_normalizer'],
           'init_policy_perturb': {'shrink': 0.5}}
    exp = TrainingRunConfig.from_dex_rl_cfg(cfg, task_id='test', algorithm='ppo',
                                           num_envs=4, device='cpu')
    assert exp.init_components == ['policy', 'value_normalizer']
    assert exp.init_policy_perturb == {'shrink': 0.5}


def test_init_fields_have_cli_surface():
    args = build_train_parser().parse_args([
        '--task', 'test', '--init_policy_perturb', '{"shrink": 0.5}'])
    assert args.init_policy_perturb == {'shrink': 0.5}


@pytest.mark.parametrize('algorithm,resume', [('ppo', False), ('sac', True), ('dagger', True)])
def test_resume_perturb_refuses_unimplemented_paths(algorithm, resume):
    exp = SimpleNamespace(critic=None, init_components=None, init_policy_ckpt=None, init_policy_perturb={'shrink': 0.5})
    with pytest.raises(ValueError, match='resume|PPO'):
        assemble_algorithm(algorithm, exp=exp, resume=resume)


def test_warm_critic_requires_value_normalizer_state(tmp_path):
    from dex_rl.utils.checkpoint import warm_start_from_checkpoint
    from tests.test_init_policy_ckpt import _cpu_ctx, _make_algo, _value_statistics_keys

    norm = {"obs": {"enabled": True, "clip": 5.0}, "value": {"enabled": True, "mode": "running", "clip": None, "update_from": "returns"}}
    algo = _make_algo(seed=1, normalization=norm)
    state = algo.policy.state_dict()
    for key in _value_statistics_keys(algo.policy):
        del state[key]
    path = tmp_path / 'missing.pth'
    torch.save({'policy': state}, path)
    with pytest.raises(ValueError, match='value_normalizer.*missing'):
        warm_start_from_checkpoint(algo, str(path), _cpu_ctx(), components=("policy", "value_normalizer"))


def test_resume_perturb_is_not_repeated_from_its_checkpoint():
    from tests.test_init_policy_ckpt import _make_algo
    source = _make_algo(seed=1)
    source.resume_perturb = {'shrink': 0.5}
    source.apply_startup_modifications()
    state = source.checkpoint_state()
    target = _make_algo(seed=2)
    target.resume_perturb = {'shrink': 0.5}
    target.restore_checkpoint(state)
    target.apply_startup_modifications()
    for name, value in source.policy.state_dict().items():
        torch.testing.assert_close(target.policy.state_dict()[name], value)


@pytest.mark.parametrize('spec', [{'seed': 3}, {'modules': ['encoder']}])
def test_perturb_refuses_no_operation(spec):
    from dex_rl.utils.checkpoint import validate_policy_perturb
    with pytest.raises(ValueError, match='operation'):
        validate_policy_perturb(spec)


def test_null_scheduler_requires_whole_block_override():
    cfg = {'lr_scheduler': None}
    with pytest.raises(ValueError, match='whole block'):
        _set_nested(cfg, 'lr_scheduler.kl_threshold', 0.01)
    assert cfg['lr_scheduler'] is None


@pytest.mark.parametrize('spec', [{'unpin_log_std': True}, {'shrink': 0.5, 'modules': ['does_not_exist']}])
def test_perturb_refuses_inapplicable_operation_without_mutation(spec):
    from dex_rl.utils.checkpoint import perturb_policy
    policy = make_policy(5, 2, hidden_dims=[8])
    before = {name: value.clone() for name, value in policy.state_dict().items()}
    with pytest.raises(ValueError, match='finite bounds|matches no'):
        perturb_policy(policy, spec)
    for name, value in policy.state_dict().items():
        torch.testing.assert_close(value, before[name])
