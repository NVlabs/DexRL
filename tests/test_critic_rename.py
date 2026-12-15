"""The top-level critic block is ``critic``.

The role the standalone ``Critic`` plays is asymmetric (it sees observations
the actor does not), but that is a property, not a name: neither the original
``privileged_critic`` nor the interim ``asymmetric_critic`` spelling is
accepted. A config still using either fails loud at the top-level parse — a
sibling of ``policy`` / ``algo_cfg`` / ``q_critic``, so ``reject_renamed_keys``
(which guards ``algo_cfg``) is not where it would be caught.
"""
import pytest

from dex_rl.config import TrainingRunConfig


def test_the_old_top_level_key_raises_naming_the_new_one():
    with pytest.raises(ValueError, match="'privileged_critic' was renamed to 'critic'"):
        TrainingRunConfig.from_yaml({"algorithm": "ppo", "privileged_critic": {"obs_specs": {}}})
    with pytest.raises(ValueError, match="renamed to 'critic'"):
        TrainingRunConfig.from_dex_rl_cfg(
            {"algorithm": "ppo", "privileged_critic": {}}, task_id="Isaac-Test-v0",
            num_envs=1, device="cpu", seed=0, algorithm="ppo")


def test_the_interim_asymmetric_critic_key_also_raises():
    with pytest.raises(ValueError, match="'asymmetric_critic' was renamed to 'critic'"):
        TrainingRunConfig.from_yaml({"algorithm": "ppo", "asymmetric_critic": {"obs_specs": {}}})


def test_the_new_key_is_read():
    exp = TrainingRunConfig.from_yaml({"algorithm": "ppo", "critic": {"obs_specs": {}}})
    assert exp.critic == {"obs_specs": {}}
