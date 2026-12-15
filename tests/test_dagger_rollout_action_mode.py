"""Tests for algo_cfg.rollout_action_mode — which action drives the env
during DAgger rollouts (student sample / student mean / teacher mean /
per-env mixed means).
"""
import pytest
import torch

from dex_rl.algos.dagger.algo import DAgger
from dex_rl.algos.dagger.assembly import assemble_dagger_rollout_policy
from dex_rl.algos.dagger.rollout_policy import (
    DEFAULT_ROLLOUT_ACTION_MODE,
    ROLLOUT_ACTION_MODES,
    DAggerRolloutPolicy,
    rollout_action_mode_from_cfg,
)
from dex_rl.buffers import SlotBuffer
from tests.fixtures import make_policy, make_policy_cfg

OBS_DIM = 6
ACTION_DIM = 3
NUM_ENVS = 8


def _make_pair():
    student = make_policy(OBS_DIM, ACTION_DIM, hidden_dims=[16])
    teacher = make_policy(OBS_DIM, ACTION_DIM, hidden_dims=[32])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return student, teacher


def _make_rollout(mode: str) -> DAggerRolloutPolicy:
    student, teacher = _make_pair()
    return DAggerRolloutPolicy(policy=student, teacher_policy=teacher,
                               rollout_action_mode=mode)


def _obs() -> dict:
    return {"obs": torch.randn(NUM_ENVS, OBS_DIM)}


def test_student_sample_is_default_and_keeps_sampled_action():
    torch.manual_seed(0)
    assert DEFAULT_ROLLOUT_ACTION_MODE == "student_sample"
    assert DEFAULT_ROLLOUT_ACTION_MODE in ROLLOUT_ACTION_MODES
    student, teacher = _make_pair()
    rp = DAggerRolloutPolicy(policy=student, teacher_policy=teacher)
    record = rp.act(_obs())
    # Sampled action: almost surely not the mean.
    assert not torch.equal(record.action, record.extras["loc"])


def test_student_mean_executes_student_loc():
    torch.manual_seed(1)
    rp = _make_rollout("student_mean")
    record = rp.act(_obs())
    assert torch.equal(record.action, record.extras["loc"])


def test_teacher_mean_executes_teacher_loc():
    torch.manual_seed(2)
    rp = _make_rollout("teacher_mean")
    record = rp.act(_obs())
    assert torch.equal(record.action, record.extras["teacher_loc"])
    assert not torch.equal(record.action, record.extras["loc"])


@pytest.mark.parametrize("mode, key", [("student_mean", "loc"),
                                      ("teacher_mean", "teacher_loc")])
def test_mean_modes_do_not_alias_the_stored_dist_params(mode, key):
    torch.manual_seed(5)
    rp = _make_rollout(mode)
    record = rp.act(_obs())
    assert torch.equal(record.action, record.extras[key])
    assert record.action.data_ptr() != record.extras[key].data_ptr()
    record.action.add_(1.0)  # an in-place edit downstream must not touch the label
    assert not torch.equal(record.action, record.extras[key])


def test_mixed_mean_picks_per_env_from_either_mean():
    torch.manual_seed(3)
    rp = _make_rollout("mixed_mean")
    teacher_rows = student_rows = 0
    for _ in range(8):
        record = rp.act(_obs())
        for i in range(NUM_ENVS):
            from_teacher = torch.equal(record.action[i],
                                       record.extras["teacher_loc"][i])
            from_student = torch.equal(record.action[i],
                                       record.extras["loc"][i])
            assert from_teacher or from_student
            teacher_rows += from_teacher
            student_rows += from_student
    # p=0.5 per env per step: both sources must appear over 64 draws.
    assert teacher_rows > 0
    assert student_rows > 0


def test_mixed_mean_keeps_student_log_prob_and_dist_params():
    torch.manual_seed(4)
    student, teacher = _make_pair()
    plain = DAggerRolloutPolicy(policy=student, teacher_policy=teacher,
                                rollout_action_mode="student_sample")
    mixed = DAggerRolloutPolicy(policy=student, teacher_policy=teacher,
                                rollout_action_mode="mixed_mean")

    obs = _obs()
    torch.manual_seed(6)
    rec_plain = plain.act(obs)
    torch.manual_seed(6)
    rec_mixed = mixed.act(obs)
    # Only the executed action changes; the recorded student step is intact.
    assert torch.equal(rec_plain.log_prob, rec_mixed.log_prob)
    assert torch.equal(rec_plain.extras["loc"], rec_mixed.extras["loc"])
    assert torch.equal(rec_plain.extras["scale"], rec_mixed.extras["scale"])


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="rollout_action_mode"):
        _make_rollout("teacher_sample")


def test_cfg_read_defaults_and_validates():
    assert rollout_action_mode_from_cfg({}) == DEFAULT_ROLLOUT_ACTION_MODE
    assert rollout_action_mode_from_cfg(
        {"rollout_action_mode": "mixed_mean"}) == "mixed_mean"
    with pytest.raises(ValueError, match="rollout_action_mode"):
        rollout_action_mode_from_cfg({"rollout_action_mode": "teacher_sample"})


def test_unknown_mode_raises_on_the_learner_too():
    # A distributed learner never builds a DAggerRolloutPolicy, so the cfg
    # read is its only chance to reject a misspelled mode.
    student, teacher = _make_pair()
    buffer = SlotBuffer(horizon=2, slots_per_round=NUM_ENVS, device="cpu")
    cfg = {
        "obs_shape": (OBS_DIM,),
        "action_shape": (ACTION_DIM,),
        "num_envs": NUM_ENVS,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
        "actor_coef": 0.0,
        "rollout_action_mode": "teacher_sample",
    }
    with pytest.raises(ValueError, match="rollout_action_mode"):
        DAgger(student, buffer, cfg, teacher_policy=teacher)


def test_assembler_forwards_rollout_action_mode(monkeypatch):
    # The dex-scale rollout-worker path: the mode must reach the
    # DAggerRolloutPolicy the assembler builds, not fall back to the default.
    from types import SimpleNamespace

    import dex_rl.algos.dagger.assembly as assembly

    torch.manual_seed(3)
    _, teacher = _make_pair()
    monkeypatch.setattr(assembly, "_build_teacher_and_transform",
                        lambda exp, device, dist_ctx, augmentation: (teacher, None, None))
    exp = SimpleNamespace(
        env_info=SimpleNamespace(critic_obs_dim=0),
        device="cpu",
        num_envs=NUM_ENVS,
        rollout_horizon=8,
        policy=make_policy_cfg(OBS_DIM, ACTION_DIM, hidden_dims=[16]),
        critic=None,
        algo_cfg={"rollout_action_mode": "teacher_mean"},
        teacher_ckpt="teacher.pth",
    )
    rp = assemble_dagger_rollout_policy(exp=exp)
    assert isinstance(rp, DAggerRolloutPolicy)
    record = rp.act(_obs())
    assert torch.equal(record.action, record.extras["teacher_loc"])
    assert not torch.equal(record.action, record.extras["loc"])


def test_mean_mode_with_actor_coef_raises():
    student, teacher = _make_pair()
    buffer = SlotBuffer(horizon=2, slots_per_round=NUM_ENVS, device="cpu")
    cfg = {
        "obs_shape": (OBS_DIM,),
        "action_shape": (ACTION_DIM,),
        "num_envs": NUM_ENVS,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
        "actor_coef": 0.5,
        "rollout_action_mode": "mixed_mean",
    }
    with pytest.raises(ValueError, match="pure BC"):
        DAgger(student, buffer, cfg, teacher_policy=teacher)


def test_mean_mode_without_run_teacher_raises_at_setup():
    from types import SimpleNamespace

    student, _ = _make_pair()
    buffer = SlotBuffer(horizon=2, slots_per_round=NUM_ENVS, device="cpu")
    exp = SimpleNamespace(
        algo_cfg={
            "obs_shape": (OBS_DIM,),
            "action_shape": (ACTION_DIM,),
            "num_envs": NUM_ENVS,
            "device": "cpu",
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
            "actor_coef": 0.0,
            "rollout_action_mode": "mixed_mean",
        },
        critic=None,
        teacher_ckpt=None,
    )
    with pytest.raises(ValueError, match="teacher_ckpt"):
        DAgger.setup(exp=exp, policy=student, buffer=buffer)


def test_mean_mode_with_teacherless_learner_is_allowed():
    # Distributed learners (build_teacher=False) legitimately construct
    # DAgger with teacher_policy=None while their rollout processes own the
    # live teacher — the mode must not raise on the local object.
    student, _ = _make_pair()
    buffer = SlotBuffer(horizon=2, slots_per_round=NUM_ENVS, device="cpu")
    cfg = {
        "obs_shape": (OBS_DIM,),
        "action_shape": (ACTION_DIM,),
        "num_envs": NUM_ENVS,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
        "actor_coef": 0.0,
        "rollout_action_mode": "mixed_mean",
    }
    algo = DAgger(student, buffer, cfg, teacher_policy=None)
    assert type(algo.rollout_policy) is not DAggerRolloutPolicy


def test_mean_mode_with_squashed_head_raises():
    from tests.fixtures import make_policy as make_fixture_policy

    student = make_fixture_policy(OBS_DIM, ACTION_DIM, hidden_dims=[16],
                                  squash="tanh", action_bounds=[-1.0, 1.0])
    teacher = make_fixture_policy(OBS_DIM, ACTION_DIM, hidden_dims=[32])
    with pytest.raises(ValueError, match="squash"):
        DAggerRolloutPolicy(policy=student, teacher_policy=teacher,
                            rollout_action_mode="teacher_mean")


def test_pure_bc_update_runs_with_mixed_mean():
    torch.manual_seed(7)
    student, teacher = _make_pair()
    horizon = 4
    buffer = SlotBuffer(horizon=horizon, slots_per_round=NUM_ENVS,
                        device="cpu")
    cfg = {
        "obs_shape": (OBS_DIM,),
        "action_shape": (ACTION_DIM,),
        "num_envs": NUM_ENVS,
        "device": "cpu",
        "minibatch_size": NUM_ENVS * horizon,
        "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
        "actor_coef": 0.0,
        "bc_loss_type": "mse",
        "rollout_action_mode": "mixed_mean",
    }
    algo = DAgger(student, buffer, cfg, teacher_policy=teacher)
    from tests.helpers import end_rollout, rollout_step
    obs = {"obs": torch.randn(NUM_ENVS, OBS_DIM)}
    for _ in range(horizon):
        rollout_step(algo, obs, torch.zeros(NUM_ENVS),
                     torch.zeros(NUM_ENVS, dtype=torch.bool))
        obs = {"obs": torch.randn(NUM_ENVS, OBS_DIM)}
    end_rollout(algo, obs)
    logs = algo.update()
    assert torch.isfinite(torch.tensor(logs["bc_loss"]))


def test_teacher_config_and_weights_share_resolved_checkpoint(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import dex_rl.algos.dagger as dagger
    import dex_rl.algos.dagger.assembly as assembly
    from dex_rl.utils import checkpoint

    exp = SimpleNamespace(teacher_ckpt="wandb:e/p/run", num_envs=4)
    resolve = Mock(return_value="/local/run/nn/latest.pth")
    monkeypatch.setattr(checkpoint, "resolve_checkpoint", resolve)
    configs = []
    def build(local_exp):
        configs.append(local_exp.teacher_ckpt)
        return {}, ["obs"]
    monkeypatch.setattr(dagger, "build_teacher_cfg", build)
    run_configs = []
    def run_config(path):
        run_configs.append(path)
        return {"algo_cfg": {"normalization": {"obs": {"enabled": True, "clip": 7.0}}}}
    monkeypatch.setattr(checkpoint, "load_run_config", run_config)
    load = Mock(return_value=object())
    monkeypatch.setattr(assembly, "load_policy", load)
    assembly._build_teacher_and_transform(exp, "cpu", None, None)
    assert configs == ["/local/run/nn/latest.pth"]
    assert run_configs == configs
    assert load.call_args.args[0] == configs[0]
    # The teacher's own recorded clip, not the student's block.
    assert load.call_args.kwargs["normalization"]["obs_clip"] == 7.0
    assert exp.teacher_ckpt == "wandb:e/p/run"
    resolve.assert_called_once_with(exp.teacher_ckpt, dist_ctx=None)
