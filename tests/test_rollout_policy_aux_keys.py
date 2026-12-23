"""Which env-side ``aux_info`` keys a rollout policy consumes (and keeps out of the buffer)."""
import torch

from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.nn.text.instruction_table import VOCABULARY_DIGEST_KEY
from tests.test_dagger import _make_policy


class _MaskTransform:
    def __call__(self, obs, masks=None):
        return obs

    def reset(self, dones):
        pass


def test_a_policy_without_a_transform_claims_no_aux_key():
    rp = RolloutPolicy(policy=_make_policy())
    assert rp.is_observed_aux_key("mask_obs") is False
    assert rp.is_observed_aux_key("teacher_loc") is False
    rp.observe_step({"aux_info": {"mask_obs": torch.ones(2, 1, 4, 4)}})
    assert rp._last_masks is None


def test_a_policy_without_an_instruction_reads_no_vocabulary():
    """Only a policy that reads an instruction checks, and consumes, the env's vocabulary digest
    (tests/test_vision_language_fusion.py)."""
    rp = RolloutPolicy(policy=_make_policy())
    rp.observe_step(None)
    rp.observe_step({"aux_info": {VOCABULARY_DIGEST_KEY: torch.zeros(2, 1, dtype=torch.int64)}})
    assert rp.is_observed_aux_key(VOCABULARY_DIGEST_KEY) is False


def test_a_policy_with_a_transform_claims_only_mask_keys():
    rp = RolloutPolicy(policy=_make_policy(), obs_transform=_MaskTransform())
    assert rp.is_observed_aux_key("mask_obs") is True
    assert rp.is_observed_aux_key("teacher_loc") is False
    rp.observe_step({"aux_info": {"mask_obs": torch.ones(2, 1, 4, 4), "teacher_loc": torch.zeros(2, 2)}})
    assert set(rp._last_masks) == {"mask_obs"}


def test_dagger_follows_the_base_rule_without_a_transform():
    """A DAgger policy without an ``obs_transform`` claims no aux key either, so a host's declared
    ``aux_mask_*`` targets reach the buffer; with a transform the mask keys are its inputs."""
    from dex_rl.algos.dagger.rollout_policy import DAggerRolloutPolicy
    from tests.test_dagger import _make_teacher
    rp = DAggerRolloutPolicy(policy=_make_policy(), teacher_policy=_make_teacher())
    assert rp.is_observed_aux_key("mask_obs") is False
    assert rp.is_observed_aux_key("teacher_loc") is False
    rp.observe_step({"aux_info": {"mask_obs": torch.ones(2, 1, 4, 4)}})
    assert rp._last_masks is None
    rp = DAggerRolloutPolicy(policy=_make_policy(), teacher_policy=_make_teacher(), obs_transform=_MaskTransform())
    assert rp.is_observed_aux_key("mask_obs") is True
    assert rp.is_observed_aux_key("teacher_loc") is False
