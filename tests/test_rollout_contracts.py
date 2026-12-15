"""Rollout-policy contracts a host relies on: declared aux targets reach the buffer whatever their name,
an actor-only recurrent bootstrap is repeatable and leaves the state alone, an enabled vision transform
runs once per frame for the student and the teacher alike, DAgger checkpoints carry one policy entry,
and bind gathers the rank's actual critic declaration."""

import copy

import pytest
import torch

from dex_rl.algos.dagger.rollout_policy import DAggerRolloutPolicy
from dex_rl.collectors.local import LocalCollector
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.types import TensorSpec
from dex_rl.utils.image_augmentation import ImageAugmentation, VisionObsTransform
from tests.fixtures import make_lstm_policy, make_policy, make_ppo


class AuxEnv:
    num_envs = 2

    def __init__(self, key):
        self.key = key

    def reset(self):
        return {"obs": torch.zeros(2, 3)}, {}

    def step(self, action):
        return ({"obs": torch.zeros(2, 3)}, torch.zeros(2),
                torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool),
                {"aux_info": {self.key: torch.full((2, 1), 0.75)}})

    def close(self):
        pass


@pytest.mark.parametrize("key", ["object_target", "mask_target", "unmasked_target"])
def test_plain_rollout_preserves_declared_auxiliary_targets(key):
    _, policy, buffer = make_ppo(3, 2, num_envs=2, horizon=2)
    buffer.create_from_specs([TensorSpec(name=f"aux_{key}", shape=(1,), dtype="float32")])
    collector = LocalCollector(AuxEnv(key), RolloutPolicy(policy), buffer,
                               rollout_horizon=2, num_envs=2)
    next(iter(collector))
    with buffer.acquire() as batch:
        assert torch.equal(batch.data[f"aux_{key}"], torch.full((2, 2, 1), 0.75))


def test_lstm_actor_bootstrap_is_repeatable_without_a_privileged_critic():
    policy = make_lstm_policy(3, 2, num_envs=2, lstm_units=8)
    rp = RolloutPolicy(policy)
    rp.act({"obs": torch.randn(2, 3)})
    before = copy.deepcopy(policy.get_state())
    obs = {"obs": torch.randn(2, 3)}
    first = rp.estimate_value(obs).clone()
    second = rp.estimate_value(obs).clone()
    assert torch.equal(first, second)
    assert before.keys() == policy.get_state().keys()
    torch.testing.assert_close(policy.get_state(), before, rtol=0, atol=0)


@pytest.mark.parametrize("dagger", [False, True])
def test_enabled_float_vision_transform_and_teacher_receive_one_frame(dagger):
    color = dict(aug_prob=1.0, saturation_range=[1.0, 1.0], contrast_range=[1.0, 1.0],
                 brightness_range=[0.5, 0.5], hue_range=[0.0, 0.0])
    transform = VisionObsTransform(ImageAugmentation(2, "cpu", color_cfg=color,
                                                   motion_blur_cfg=None, background_cfg=None), ["img_left"])
    student = make_policy(3, 2, num_envs=2)
    teacher = make_policy(3, 2, num_envs=2)
    student_seen, teacher_seen = [], []
    for policy, seen in ((student, student_seen), (teacher, teacher_seen)):
        predict = policy.predict

        def record(obs, predict=predict, seen=seen):
            seen.append(obs["img_left"].clone())
            return predict(obs)

        policy.predict = record
    rp = (DAggerRolloutPolicy(student, teacher, obs_transform=transform) if dagger
          else RolloutPolicy(student, obs_transform=transform))
    raw = {"obs": torch.ones(2, 3), "img_left": torch.full((2, 3, 8, 8), 0.8)}
    original = raw["img_left"].clone()
    record = rp.act(raw)
    assert torch.equal(raw["img_left"], original)
    assert torch.allclose(student_seen[0], original * 0.5)
    assert torch.equal(rp.last_obs["img_left"], student_seen[0])
    if dagger:
        assert torch.equal(teacher_seen[0], student_seen[0])
        assert "teacher_loc" in record.extras
    boundary = rp.transform_obs(raw)
    rp.estimate_value(boundary)
    assert torch.equal(student_seen[-1], boundary["img_left"])
    rp.reset(torch.tensor([True, False]))


def test_dagger_checkpoint_and_update_have_no_shadow():
    from tests.test_dagger import SimpleEnv, _make_bc, _make_teacher
    algo, _, buffer = _make_bc(teacher=_make_teacher())
    collector = LocalCollector(SimpleEnv(), algo.rollout_policy, buffer,
                               rollout_horizon=4, num_envs=4)
    next(iter(collector))
    algo.update()
    state = copy.deepcopy(algo.checkpoint_state())
    assert "policy_ema" not in state and "ema_steps" not in state
    other, _, _ = _make_bc(teacher=_make_teacher())
    other.restore_checkpoint(state)
    restored = other.checkpoint_state()
    assert restored["update_count"] == state["update_count"]
    assert all(torch.equal(v, restored["policy"][k]) for k, v in state["policy"].items())
