"""Test that asymmetric critic receives correct observations.

Verifies the critic obs wiring for two env conventions matching
flat and role-keyed observations:

1. Flat asymmetric observations:
   - Isaac Lab convention: {"policy": (N,209), "critic": (N,244)}
   - No obs_groups. TrainingEnv renames policy→obs, includes _critic_obs.
   - obs_dim=209, critic_obs_dim=244, action_dim=11

2. Role-keyed asymmetric observations:
   - Role-keyed Dict obs: {"policy": {channels}, "critic": {channels}}
   - obs_groups.obs: 7 keys (proprio_noisy, object_state_noisy, ...)
   - obs_groups.states: 9 keys (proprio, hand_forces, ...) → critic_obs_dim=244
   - Groups can be inferred from roles or supplied explicitly.

The regression was: _critic_obs_keys being None for flat observations meant
the asymmetric critic never received the 244-dim privileged state,
causing critic loss to blow up from 0.2 → 4.0.
"""

import math
from dataclasses import dataclass

import pytest
import torch

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.local import LocalCollector
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.env import TrainingEnv
from tests.helpers import read
from tests.program_wiring import (
    PROGRAM_ACTION_DIM,
    PROGRAM_CRITIC_DIM,
    PROGRAM_OBS_DIM,
    PROGRAM_OBS_KEYS,
    PROGRAM_STATE_KEYS,
    channel_slices,
)

# ---------------------------------------------------------------------------
# Exact dimensions from the real tasks
# ---------------------------------------------------------------------------

# Flat asymmetric observations
# Distinct actor and critic widths expose accidental observation aliasing.
FLAT_OBS_DIM = 209
FLAT_CRITIC_DIM = 244
FLAT_ACTION_DIM = 11

NUM_ENVS = 4
HORIZON = 4


# ---------------------------------------------------------------------------
# Minimal space mock (no gymnasium dependency)
# ---------------------------------------------------------------------------


class _Box:
    def __init__(self, shape):
        self.shape = shape


class _DictSpace:
    def __init__(self, d):
        self.spaces = d

    def __contains__(self, k):
        return k in self.spaces


# ---------------------------------------------------------------------------
# Mock envs matching real dextrah tasks
# ---------------------------------------------------------------------------


class FlatRoleEnv:
    """Flat role observations: {"policy": (N,209), "critic": (N,244)}.

    No obs_groups. Standard Isaac Lab asymmetric convention.
    Critic obs has +100 offset so we can verify it's the right tensor.
    """

    def __init__(self, num_envs=NUM_ENVS):
        self.num_envs = num_envs
        self._steps = None
        self.observation_space = _DictSpace(
            {
                "policy": _Box((num_envs, FLAT_OBS_DIM)),
                "critic": _Box((num_envs, FLAT_CRITIC_DIM)),
            }
        )
        self.single_observation_space = _DictSpace(
            {
                "policy": _Box((FLAT_OBS_DIM,)),
                "critic": _Box((FLAT_CRITIC_DIM,)),
            }
        )
        self.action_space = _Box((num_envs, FLAT_ACTION_DIM))

    def reset(self):
        self._steps = torch.zeros(self.num_envs)
        return {
            "policy": torch.randn(self.num_envs, FLAT_OBS_DIM),
            "critic": torch.randn(self.num_envs, FLAT_CRITIC_DIM) + 100,
        }, {}

    def step(self, action):
        self._steps += 1
        obs = {
            "policy": torch.randn(self.num_envs, FLAT_OBS_DIM),
            "critic": torch.randn(self.num_envs, FLAT_CRITIC_DIM) + 100,
        }
        terminated = self._steps >= 50
        if terminated.any():
            self._steps[terminated] = 0
        return (
            obs,
            torch.zeros(self.num_envs),
            terminated,
            torch.zeros(self.num_envs, dtype=torch.bool),
            {},
        )

    def close(self):
        pass


class ProgramDextrahEnv:
    """KA pose lift teacher with ordered policy/critic channel dictionaries.

    Shared channels reference the same tensor in both roles. Critic-only
    channels have a +100 offset to distinguish them from policy inputs.
    """

    ALL_KEYS = {**PROGRAM_OBS_KEYS, **PROGRAM_STATE_KEYS}
    # Keys that are ONLY in states (not in obs) — have +100 offset
    STATES_ONLY_KEYS = set(PROGRAM_STATE_KEYS.keys()) - set(PROGRAM_OBS_KEYS.keys())

    def __init__(self, num_envs: int = NUM_ENVS) -> None:
        self.num_envs = num_envs
        self._steps = None
        batched_spaces = {}
        single_spaces = {}
        for role, channels in (("policy", PROGRAM_OBS_KEYS), ("critic", PROGRAM_STATE_KEYS)):
            batched_spaces[role] = _DictSpace({k: _Box((num_envs, d)) for k, d in channels.items()})
            single_spaces[role] = _DictSpace({k: _Box((d,)) for k, d in channels.items()})
        self.observation_space = _DictSpace(batched_spaces)
        self.single_observation_space = _DictSpace(single_spaces)
        self.action_space = _Box((num_envs, PROGRAM_ACTION_DIM))

    def _make_obs(self) -> dict[str, dict[str, torch.Tensor]]:
        """Preserve channel order and shared tensor identity across roles."""
        obs = {}
        for k, d in self.ALL_KEYS.items():
            if k in self.STATES_ONLY_KEYS:
                # Critic-only keys: +100 offset for verification
                obs[k] = torch.randn(self.num_envs, d) + 100
            else:
                obs[k] = torch.randn(self.num_envs, d)
        return {
            "policy": {k: obs[k] for k in PROGRAM_OBS_KEYS},
            "critic": {k: obs[k] for k in PROGRAM_STATE_KEYS},
        }

    def reset(self):
        self._steps = torch.zeros(self.num_envs)
        return self._make_obs(), {}

    def step(self, action):
        self._steps += 1
        terminated = self._steps >= 50
        if terminated.any():
            self._steps[terminated] = 0
        return (
            self._make_obs(),
            torch.zeros(self.num_envs),
            terminated,
            torch.zeros(self.num_envs, dtype=torch.bool),
            {},
        )

    def close(self):
        pass


# The obs_groups of the Dextrah-KukaAllegro-Pose-Lift-Program task
PROGRAM_OBS_GROUPS = {
    "obs": list(PROGRAM_OBS_KEYS.keys()),
    "states": list(PROGRAM_STATE_KEYS.keys()),
}
CONVENTION_CASES = [("flat_roles", None), ("program_dextrah", PROGRAM_OBS_GROUPS)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_policy(obs_dim, action_dim, obs_keys=("obs",), obs_shapes=None):
    from tests.fixtures import make_policy_cfg

    cfg = make_policy_cfg(
        obs_dim, action_dim, hidden_dims=[32], obs_keys=obs_keys, obs_shapes=obs_shapes
    )
    return ComposedPolicy(cfg, num_envs=1)


def _make_critic(critic_obs_dim, obs_keys=None):
    from tests.fixtures import make_critic

    graph = make_critic(critic_obs_dim, hidden_dims=[32])
    if obs_keys is not None:
        graph.obs_keys = list(obs_keys)
    return graph


@dataclass
class _EnvCase:
    wrapped: TrainingEnv
    expected_obs_dim: int
    expected_critic_dim: int
    action_dim: int
    policy_shapes: dict[str, tuple[int, ...]]
    critic_keys: list[str] | None


def _make_env_case(
    convention: str,
    *,
    obs_groups: dict[str, list[str]] | None,
    clip_obs: float | None = None,
) -> _EnvCase:
    """Select the observation contract once, preserving explicit or inferred groups."""
    if convention == "flat_roles":
        return _EnvCase(
            TrainingEnv(FlatRoleEnv(), obs_groups=obs_groups, clip_obs=clip_obs),
            FLAT_OBS_DIM,
            FLAT_CRITIC_DIM,
            FLAT_ACTION_DIM,
            {"obs": (FLAT_OBS_DIM,)},
            None,
        )
    if convention == "program_dextrah":
        return _EnvCase(
            TrainingEnv(ProgramDextrahEnv(), obs_groups=obs_groups, clip_obs=clip_obs),
            PROGRAM_OBS_DIM,
            PROGRAM_CRITIC_DIM,
            PROGRAM_ACTION_DIM,
            {key: (width,) for key, width in PROGRAM_OBS_KEYS.items()},
            list(PROGRAM_STATE_KEYS),
        )
    raise ValueError(f"Unknown observation convention: {convention}")


def _make_rollout(case: _EnvCase) -> tuple[PPO, SlotBuffer, LocalCollector]:
    """Build the same PPO collection path for either observation contract."""
    policy = _make_policy(
        case.expected_obs_dim,
        case.action_dim,
        obs_keys=list(case.policy_shapes),
        obs_shapes=case.policy_shapes,
    )
    critic = _make_critic(case.expected_critic_dim, obs_keys=case.critic_keys)
    buffer = SlotBuffer(horizon=HORIZON, slots_per_round=NUM_ENVS, device="cpu")
    algo = PPO(
        policy,
        buffer,
        {
            "device": "cpu",
            "num_envs": NUM_ENVS,
            "minibatch_size": NUM_ENVS * HORIZON,
            "num_epochs": 1,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        },
        critic=critic,
        critic_cfg={
            "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4},
            "obs_specs": {"critic_obs": {"shape": [case.expected_critic_dim], "dtype": "float32"}},
        },
    )
    collector = LocalCollector(
        case.wrapped,
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=algo.buffer.T,
        num_envs=NUM_ENVS,
    )
    return algo, buffer, collector


# ==================================================================
# Tests: flat observations, no obs_groups
# ==================================================================


class TestFlatRole:
    """Flat roles: {"policy": (N,209), "critic": (N,244)} without obs_groups."""

    def test_env_wrapper_extracts_critic_obs(self):
        """TrainingEnv should extract critic obs via ObsConfig."""
        env = FlatRoleEnv()
        wrapped = TrainingEnv(env)
        obs, _ = wrapped.reset()

        assert "obs" in obs, "Should rename 'policy' → 'obs'"
        assert obs["obs"].shape == (NUM_ENVS, FLAT_OBS_DIM), (
            f"Policy obs should be (N,{FLAT_OBS_DIM}), got {obs['obs'].shape}"
        )
        assert "critic" not in obs, "Critic should not be in policy obs dict"
        assert wrapped.critic_obs is not None, "TrainingEnv._critic_obs should be set"
        assert wrapped.critic_obs.shape == (NUM_ENVS, FLAT_CRITIC_DIM), (
            f"Critic obs should be (N,{FLAT_CRITIC_DIM}), got {wrapped.critic_obs.shape}"
        )
        assert wrapped.critic_obs.mean() > 50, "Critic obs should be privileged state (+100 offset)"

    def test_buffer_receives_244dim_critic_obs(self):
        """Buffer should have critic_obs with shape (T, N, 244)."""
        case = _make_env_case("flat_roles", obs_groups=None)
        algo, buffer, collector = _make_rollout(case)
        next(iter(collector))
        data = read(buffer)

        assert "critic_obs" in data, "Buffer must have critic_obs"
        assert data["critic_obs"].shape == (HORIZON, NUM_ENVS, FLAT_CRITIC_DIM), (
            f"Expected (T={HORIZON}, N={NUM_ENVS}, {FLAT_CRITIC_DIM}), got {data['critic_obs'].shape}"
        )
        assert data["critic_obs"].mean() > 50, (
            f"critic_obs should be privileged state, got mean={data['critic_obs'].mean():.1f}"
        )

    def test_critic_loss_is_reasonable(self):
        """Asymmetric critic training with correct 244-dim obs should produce reasonable loss."""
        torch.manual_seed(0)
        case = _make_env_case("flat_roles", obs_groups=None)
        algo, buffer, collector = _make_rollout(case)
        next(iter(collector))
        logs = algo.update()

        assert "critic_loss" in logs
        loss = logs["critic_loss"]
        assert math.isfinite(loss) and loss < 500, (
            f"Asymmetric critic loss should be finite and reasonable, got {loss}"
        )


# ==================================================================
# Tests: Dextrah-KukaAllegro-Pose-Lift-Program (dex, with obs_groups)
# ==================================================================


class TestProgramDextrah:
    """Program dextrah: role dictionaries with explicit or inferred groups."""

    @pytest.mark.parametrize("obs_groups", [None, PROGRAM_OBS_GROUPS])
    def test_buffer_receives_244dim_critic_obs(
        self, obs_groups: dict[str, list[str]] | None
    ) -> None:
        """Buffer should have critic_obs with shape (T, N, 244)."""
        case = _make_env_case("program_dextrah", obs_groups=obs_groups)
        algo, buffer, collector = _make_rollout(case)
        next(iter(collector))
        data = read(buffer)

        assert "critic_obs" in data, "Buffer must have critic_obs"
        assert data["critic_obs"].shape == (HORIZON, NUM_ENVS, PROGRAM_CRITIC_DIM), (
            f"Expected (T={HORIZON}, N={NUM_ENVS}, {PROGRAM_CRITIC_DIM}), got {data['critic_obs'].shape}"
        )
        for key, channel_slice in channel_slices(PROGRAM_STATE_KEYS).items():
            if key in ProgramDextrahEnv.STATES_ONLY_KEYS:
                assert data["critic_obs"][..., channel_slice].mean() > 50
            else:
                torch.testing.assert_close(data["critic_obs"][..., channel_slice], data[key])
        logs = algo.update()
        assert math.isfinite(logs["policy_loss"])
        assert math.isfinite(logs["critic_loss"])


# ==================================================================
# Tests: Both conventions must deliver 244-dim privileged state
# ==================================================================


class TestBothConventions:
    @pytest.mark.parametrize(
        ("convention", "obs_groups"),
        CONVENTION_CASES,
    )
    def test_critic_obs_dim_is_244(
        self, convention: str, obs_groups: dict[str, list[str]] | None
    ) -> None:
        """Both env conventions must deliver 244-dim privileged state to the buffer."""
        case = _make_env_case(convention, obs_groups=obs_groups)
        algo, buffer, collector = _make_rollout(case)
        next(iter(collector))
        data = read(buffer)

        assert "critic_obs" in data, f"{convention}: critic_obs missing from buffer"
        actual_dim = data["critic_obs"].shape[-1]
        assert actual_dim == case.expected_critic_dim, (
            f"{convention}: critic_obs dim={actual_dim}, expected {case.expected_critic_dim}"
        )

    @pytest.mark.parametrize(
        ("convention", "obs_groups"),
        CONVENTION_CASES,
    )
    def test_policy_obs_is_not_critic_obs(
        self, convention: str, obs_groups: dict[str, list[str]] | None
    ) -> None:
        """Stored policy and critic observations retain their distinct widths."""
        case = _make_env_case(convention, obs_groups=obs_groups)
        algo, buffer, collector = _make_rollout(case)
        next(iter(collector))
        data = read(buffer)

        policy_obs = torch.cat([data[key] for key in case.policy_shapes], dim=-1)
        assert policy_obs.shape == (HORIZON, NUM_ENVS, case.expected_obs_dim)
        assert data["critic_obs"].shape[-1] == case.expected_critic_dim, (
            f"{convention}: critic dim={data['critic_obs'].shape[-1]}, expected {case.expected_critic_dim}"
        )
        assert policy_obs.shape[-1] != data["critic_obs"].shape[-1]


class TestTrainingEnvClipping:
    """TrainingEnv with clip_obs must not crash (caught NameError: Tensor)."""

    @pytest.mark.parametrize(
        ("convention", "obs_groups"),
        CONVENTION_CASES,
    )
    def test_clip_obs_does_not_crash(
        self, convention: str, obs_groups: dict[str, list[str]] | None
    ) -> None:
        """TrainingEnv with clip_obs should clip without NameError."""
        case = _make_env_case(convention, obs_groups=obs_groups, clip_obs=5.0)
        obs, _ = case.wrapped.reset()
        assert isinstance(obs, dict)
        # All values should be clipped to [-5, 5]
        for k, v in obs.items():
            if isinstance(v, torch.Tensor):
                assert v.max() <= 5.0, f"{k} not clipped: max={v.max()}"
                assert v.min() >= -5.0, f"{k} not clipped: min={v.min()}"

    @pytest.mark.parametrize(
        ("convention", "obs_groups"),
        CONVENTION_CASES,
    )
    def test_full_rollout_with_clipping(
        self, convention: str, obs_groups: dict[str, list[str]] | None
    ) -> None:
        """Full collector rollout with clip_obs should work end-to-end."""
        case = _make_env_case(convention, obs_groups=obs_groups, clip_obs=5.0)
        algo, buffer, collector = _make_rollout(case)

        # This must not crash
        next(iter(collector))
        logs = algo.update()
        assert "policy_loss" in logs


class TestProgramObsGroups:
    """Role dictionaries support inference and explicit channel selection."""

    @pytest.mark.parametrize("obs_groups", [None, PROGRAM_OBS_GROUPS])
    def test_program_roles_extract_ordered_channels(
        self, obs_groups: dict[str, list[str]] | None
    ) -> None:
        """Role inference and explicit groups must produce the same ordered inputs."""
        env = ProgramDextrahEnv()
        wrapped = TrainingEnv(env, obs_groups=obs_groups)
        obs, _ = wrapped.reset()

        assert list(obs) == list(PROGRAM_OBS_KEYS)
        for key, width in PROGRAM_OBS_KEYS.items():
            assert obs[key].shape == (NUM_ENVS, width)
        assert wrapped.critic_obs.shape == (NUM_ENVS, PROGRAM_CRITIC_DIM)
        for key, channel_slice in channel_slices(PROGRAM_STATE_KEYS).items():
            channel = wrapped.critic_obs[:, channel_slice]
            if key in env.STATES_ONLY_KEYS:
                assert channel.mean() > 50
            else:
                torch.testing.assert_close(channel, obs[key])

    def test_flat_roles_auto_detects_without_obs_groups(self):
        """Flat roles auto-detect critic from 'critic' key without explicit obs_groups."""
        env = FlatRoleEnv()
        # Don't pass obs_groups — auto-detect should work
        wrapped = TrainingEnv(env, clip_obs=5.0)
        obs, _ = wrapped.reset()

        assert wrapped.critic_obs is not None, (
            "Flat roles should auto-detect critic obs from 'critic' key"
        )
        assert wrapped.critic_obs.shape[-1] == FLAT_CRITIC_DIM
