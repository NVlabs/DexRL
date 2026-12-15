"""Missing critic channels must fail at the live observation boundary."""

import numpy as np
import pytest
import torch
from gymnasium import spaces
from torch import Tensor

from dex_rl.utils.env import TrainingEnv
from dex_rl.utils.obs_config import ObsConfig

RawObs = dict[str, Tensor | dict[str, Tensor]]


def _observation(nested: bool, keys: tuple[str, ...]) -> RawObs:
    actor = torch.full((2, 3), 2.0, dtype=torch.float64)
    critic = {key: torch.full((2, 1), float(i + 7)) for i, key in enumerate(keys)}
    if nested:
        return {"policy": {"actor": actor}, "critic": critic}
    return {"actor": actor, **critic}


class _LiveEnv:
    """A Direct-style declaration exposes actor data; live observations may expose more."""

    def __init__(self, nested: bool, declared_critic: bool = False) -> None:
        self.num_envs = 2
        declared = {"actor": spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32)}
        if declared_critic:
            declared["force"] = spaces.Box(-np.inf, np.inf, (1,), dtype=np.float32)
        self.single_observation_space = spaces.Dict(declared)
        self.observation_space = self.single_observation_space
        self.action_space = spaces.Box(-1.0, 1.0, (2, 1), dtype=np.float32)
        self.raw_obs = _observation(nested, ("force",))
        self.final_obs = _observation(nested, ())

    def reset(self) -> tuple[RawObs, dict[str, Tensor]]:
        return self.raw_obs, {}

    def step(self, actions: Tensor) -> tuple[RawObs, Tensor, Tensor, Tensor, dict[str, RawObs]]:
        return (
            self.raw_obs,
            torch.zeros(2),
            torch.zeros(2, dtype=torch.bool),
            torch.ones(2, dtype=torch.bool),
            {"final_obs": self.final_obs},
        )


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("present", [(), ("force",)])
def test_extract_refuses_missing_states_and_names_available_channels(
    nested: bool, present: tuple[str, ...]
) -> None:
    cfg = ObsConfig(policy_keys=["actor"], critic_keys=["force", "velocity"])
    with pytest.raises(ValueError) as error:
        cfg.extract(_observation(nested, present))
    message = str(error.value)
    assert "obs_groups.states" in message
    assert "velocity" in message
    assert "actor" in message
    if not present:
        assert "force" in message


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("declared_critic", [False, True])
@pytest.mark.parametrize("boundary", ["reset", "step"])
def test_wrapper_refuses_a_missing_live_channel_even_when_space_does_not_declare_it(
    nested: bool, declared_critic: bool, boundary: str
) -> None:
    raw = _LiveEnv(nested, declared_critic)
    env = TrainingEnv(raw, obs_groups={"obs": ["actor"], "states": ["force"]})
    if boundary == "step":
        env.reset()
        torch.testing.assert_close(env.critic_obs, torch.full((2, 1), 7.0))
    raw.raw_obs = _observation(nested, ())
    with pytest.raises(ValueError, match=r"force.*obs_groups.states"):
        if boundary == "reset":
            env.reset()
        else:
            env.step(torch.zeros(2, 1))


@pytest.mark.parametrize("nested", [False, True])
def test_valid_critic_channels_keep_config_order_and_may_share_actor_input(nested: bool) -> None:
    cfg = ObsConfig(policy_keys=["actor"], critic_keys=["velocity", "actor", "force"])
    policy, critic = cfg.extract(_observation(nested, ("force", "velocity")))
    torch.testing.assert_close(policy["actor"], torch.full((2, 3), 2.0))
    torch.testing.assert_close(critic, torch.tensor([[8.0, 2.0, 2.0, 2.0, 7.0]]).repeat(2, 1))
    assert set(policy) == {"actor"}


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_policy_only_final_obs_preserves_cast_clip_packing_and_live_critic(
    nested: bool, packed: bool
) -> None:
    raw = _LiveEnv(nested)
    env = TrainingEnv(
        raw,
        obs_groups={"obs": ["actor"], "states": ["force"]},
        pack_policy_obs=packed,
        clip_obs=1.0,
    )
    env.reset()
    obs, *_, info = env.step(torch.zeros(2, 1))
    key = "obs" if packed else "actor"
    assert set(info["final_obs"]) == set(obs) == {key}
    torch.testing.assert_close(info["final_obs"][key], torch.ones(2, 3))
    torch.testing.assert_close(env.critic_obs, torch.full((2, 1), 7.0))


def test_a_plain_tensor_cannot_satisfy_named_critic_channels() -> None:
    cfg = ObsConfig(critic_keys=["force"])
    with pytest.raises(ValueError, match=r"force.*obs_groups.states"):
        cfg.extract(torch.ones(2, 3))


@pytest.mark.parametrize("critic_keys", [None, []])
def test_no_critic_selection_keeps_plain_tensor_behavior(critic_keys: list[str] | None) -> None:
    policy, critic = ObsConfig(critic_keys=critic_keys).extract(torch.ones(2, 3))
    assert critic is None
    torch.testing.assert_close(policy["obs"], torch.ones(2, 3))


def test_role_name_mistake_keeps_its_specific_error() -> None:
    cfg = ObsConfig(policy_keys=["actor"], critic_keys=["critic"])
    with pytest.raises(ValueError, match=r"critic.*names a role.*force"):
        cfg.extract(_observation(True, ("force",)))
