"""ObsConfig.extract must flatten the Isaac Lab ``dict_obs=True`` nested
shape ``{"policy": {key1, key2}, "critic": flat}`` so per-key lookups work
identically whether the env nests or not.

Regression: before 2026-06-02, the runtime extract returned
``policy_obs = {"policy": <inner_dict>, "critic": <flat>}`` and the
VisionBackbone hit ``KeyError: 'depth'`` on the very first step because
``raw_obs["depth"]`` lived at ``raw_obs["policy"]["depth"]``.
"""
import torch

from dex_rl.utils.obs_config import ObsConfig


def test_nested_dict_obs_is_flattened():
    cfg = ObsConfig(policy_keys=["depth", "proprio"], critic_keys=["critic"])
    raw = {
        "policy": {
            "depth":   torch.randn(4, 1, 120, 160),
            "proprio": torch.randn(4, 159),
        },
        "critic": torch.randn(4, 244),
    }
    policy_obs, critic_obs = cfg.extract(raw)
    assert set(policy_obs) == {"depth", "proprio"}
    assert policy_obs["depth"].shape == (4, 1, 120, 160)
    assert policy_obs["proprio"].shape == (4, 159)
    assert critic_obs is not None and critic_obs.shape == (4, 244)


def test_flat_top_level_keys_unchanged():
    """Pre-existing dex flat-keyed envs must keep working."""
    cfg = ObsConfig(
        policy_keys=["proprio_noisy", "object_goal"],
        critic_keys=["proprio", "hand_forces"],
    )
    raw = {
        "proprio_noisy": torch.randn(4, 159),
        "object_goal":   torch.randn(4, 7),
        "proprio":       torch.randn(4, 200),
        "hand_forces":   torch.randn(4, 12),
    }
    policy_obs, critic_obs = cfg.extract(raw)
    assert list(policy_obs) == ["proprio_noisy", "object_goal"]
    assert critic_obs.shape == (4, 212)


def test_critic_in_nested_path_is_resolved():
    """When obs is nested, ``critic`` (top-level sibling of ``policy``) must
    still be found after the flatten — it shouldn't get swallowed."""
    cfg = ObsConfig(policy_keys=["depth"], critic_keys=["critic"])
    raw = {
        "policy": {"depth": torch.randn(2, 1, 120, 160)},
        "critic": torch.randn(2, 100),
    }
    _, critic_obs = cfg.extract(raw)
    assert critic_obs is not None
    assert critic_obs.shape == (2, 100)


def test_program_env_dict_roles_flattened():
    """DexProgramEnv distill students emit dict-valued CRITIC (and aux)
    roles alongside the nested policy dict and a flat teacher tensor.
    All dict-valued roles must flatten into the shared namespace;
    tensor-valued roles (teacher) stay addressable by role name."""
    cfg = ObsConfig(
        policy_keys=["img_left", "proprio_noisy", "object_goal"],
        critic_keys=["proprio", "hand_forces", "object_goal"],
        teacher_keys=["teacher"],
    )
    shared_goal = torch.randn(4, 3)
    raw = {
        "policy": {
            "img_left":     torch.randn(4, 3, 120, 160),
            "proprio_noisy": torch.randn(4, 76),
            "object_goal":  shared_goal,
        },
        "critic": {
            "proprio":     torch.randn(4, 76),
            "hand_forces": torch.randn(4, 6),
            "object_goal": shared_goal,
        },
        "teacher": torch.randn(4, 209),
    }
    policy_obs, critic_obs = cfg.extract(raw)
    assert set(policy_obs) == {"img_left", "proprio_noisy", "object_goal"}
    assert critic_obs is not None and critic_obs.shape == (4, 76 + 6 + 3)


def test_colliding_role_channels_fail_loud():
    """Same-named channels across roles must alias ONE tensor; a
    different tensor under a shared name raises instead of silently
    training on whichever role flattened first."""
    import pytest
    cfg = ObsConfig(policy_keys=["object_goal"], critic_keys=["proprio"])
    raw = {
        "policy": {"object_goal": torch.randn(4, 3)},
        "critic": {"object_goal": torch.randn(4, 3),  # different tensor!
                   "proprio": torch.randn(4, 76)},
    }
    with pytest.raises(ValueError, match="different tensor"):
        cfg.extract(raw)
