"""Role-keyed observation probing.

An observation ``Dict`` is read as roles: every top-level entry is a role, a Dict role
contributes its children as channels, a leaf role contributes one channel named after
itself, and every role lands in one flat channel namespace. The same rule is applied to
the declared space (``flatten_role_space``) and to the live ``reset()`` / ``step()``
dict (``flatten_role_obs``); these tests hold both to the same synthetic trees.

Real ``gymnasium.spaces`` and torch tensors, a fake vectorized env, no simulator.
"""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gymnasium import spaces

from dex_rl.algos.dagger.rollout_policy import DAggerRolloutPolicy
from dex_rl.utils.env import (
    EnvInfo,
    TrainingEnv,
    build_obs_keys_shapes,
    detect_dims,
    detect_obs_groups,
    flatten_role_space,
)
from dex_rl.utils.obs_config import ObsConfig, flatten_role_obs, resolve_obs_config

NUM_ENVS = 4
ACTION_DIM = 5


def _box(*shape: int) -> spaces.Box:
    return spaces.Box(-np.inf, np.inf, shape=shape, dtype=np.float32)


def _batched(space: spaces.Space, num_envs: int) -> spaces.Space:
    """The vectorized twin of a per-env space: a leading ``num_envs`` axis on every leaf."""
    if isinstance(space, spaces.Dict):
        return spaces.Dict(OrderedDict((k, _batched(v, num_envs)) for k, v in space.spaces.items()))
    return _box(num_envs, *space.shape)


class _RoleEnv:
    """Vectorized env stand-in: per-env ``single_observation_space``, batched
    ``observation_space`` and ``action_space``."""

    def __init__(self, single_space: spaces.Space) -> None:
        self.num_envs = NUM_ENVS
        self.single_observation_space = single_space
        self.observation_space = _batched(single_space, NUM_ENVS)
        self.single_action_space = _box(ACTION_DIM)
        self.action_space = _box(NUM_ENVS, ACTION_DIM)

    @property
    def unwrapped(self) -> _RoleEnv:
        return self


class _BatchedOnlyEnv(_RoleEnv):
    """Only the batched ``observation_space`` is declared (Gymnasium convention)."""

    def __init__(self, single_space: spaces.Space) -> None:
        super().__init__(single_space)
        del self.single_observation_space


class _SteppingRoleEnv(_RoleEnv):
    """A role env that steps: ``reset()`` and ``step()`` return the same role-keyed dict."""

    def __init__(self, single_space: spaces.Space, obs: dict) -> None:
        super().__init__(single_space)
        self.raw_obs = obs

    def reset(self) -> tuple[dict, dict]:
        return self.raw_obs, {}

    def step(
        self, actions: torch.Tensor
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        zeros = torch.zeros(NUM_ENVS)
        return self.raw_obs, zeros, zeros.bool(), zeros.bool(), {}


class _FinalObsRoleEnv(_SteppingRoleEnv):
    """A stepping role env whose ``step()`` info reports ``final_obs`` in a second layout."""

    def __init__(
        self,
        single_space: spaces.Space,
        obs: dict[str, torch.Tensor],
        final_obs: dict[str, dict[str, torch.Tensor]],
    ) -> None:
        super().__init__(single_space, obs)
        self.final_obs = final_obs

    def step(
        self, actions: torch.Tensor
    ) -> tuple[
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, dict[str, dict[str, torch.Tensor]]],
    ]:
        obs, reward, terminated, truncated, _ = super().step(actions)
        return obs, reward, terminated, truncated, {"final_obs": self.final_obs}


class _CountingResetEnv(_RoleEnv):
    """A role env whose ``reset()`` counts its calls, to see whether a probe spent one."""

    def __init__(self, single_space: spaces.Space, obs: dict) -> None:
        super().__init__(single_space)
        self._obs = obs
        self.resets = 0

    def reset(self) -> tuple[dict, dict]:
        self.resets += 1
        return self._obs, {}


class _ResetEnv:
    """Declares no observation space; ``reset()`` is the only source of shapes."""

    def __init__(self, obs: dict) -> None:
        self._obs = obs

    def reset(self) -> tuple[dict, dict]:
        return self._obs, {}


def _role_tree() -> spaces.Dict:
    return spaces.Dict(
        {
            "policy": spaces.Dict({"a": _box(7), "b": _box(3, 8, 8)}),
            "critic": spaces.Dict({"c": _box(13)}),
            "teacher": spaces.Dict({"a": _box(7), "e": _box(2)}),
        }
    )


ROLE_SHAPES = {"a": (7,), "b": (3, 8, 8), "c": (13,), "e": (2,)}
ROLE_LISTS = {"policy": ["a", "b"], "critic": ["c"], "teacher": ["a", "e"]}
POLICY_DIM = 7 + 3 * 8 * 8


def _role_obs() -> dict[str, dict[str, torch.Tensor]]:
    a = torch.randn(NUM_ENVS, 7)
    return {
        "policy": {"a": a, "b": torch.randn(NUM_ENVS, 3, 8, 8)},
        "critic": {"c": torch.randn(NUM_ENVS, 13)},
        "teacher": {"a": a, "e": torch.randn(NUM_ENVS, 2)},
    }


# ---------------------------------------------------------------------------
# Space level: flatten_role_space and its consumers
# ---------------------------------------------------------------------------


class TestFlattenRoleSpace:
    def test_every_role_lands_in_one_namespace_with_per_role_lists(self) -> None:
        channels = flatten_role_space(_role_tree())
        assert channels.shapes == ROLE_SHAPES
        assert channels.roles == ROLE_LISTS

    def test_a_box_role_is_one_channel_named_after_the_role(self) -> None:
        channels = flatten_role_space(spaces.Dict({"policy": _box(209), "critic": _box(244)}))
        assert channels.shapes == {"policy": (209,), "critic": (244,)}
        assert channels.roles == {"policy": ["policy"], "critic": ["critic"]}

    def test_a_flat_dict_of_boxes_is_its_own_flattening(self) -> None:
        channels = flatten_role_space(spaces.Dict({"proprio": _box(76), "object_goal": _box(7)}))
        assert channels.shapes == {"proprio": (76,), "object_goal": (7,)}
        assert channels.roles == {"proprio": ["proprio"], "object_goal": ["object_goal"]}

    def test_channel_order_follows_the_space(self) -> None:
        # gymnasium sorts a plain-dict Dict's keys; an OrderedDict keeps authoring order.
        ordered = spaces.Dict(
            OrderedDict(
                [
                    ("teacher", spaces.Dict(OrderedDict([("e", _box(2)), ("a", _box(7))]))),
                    ("policy", spaces.Dict(OrderedDict([("b", _box(3, 8, 8)), ("a", _box(7))]))),
                ]
            )
        )
        channels = flatten_role_space(ordered)
        assert list(channels.shapes) == ["e", "a", "b"]
        assert channels.roles == {"teacher": ["e", "a"], "policy": ["b", "a"]}

    def test_a_shapeless_leaf_names_its_channel_but_declares_no_shape(self) -> None:
        # A space object without ``shape`` (a placeholder space) is still a role's channel,
        # so the groups and the by-name split see it; only the shape map leaves it out.
        tree = SimpleNamespace(spaces={"policy": SimpleNamespace(), "critic": SimpleNamespace()})
        channels = flatten_role_space(tree)
        assert channels.shapes == {}
        assert channels.roles == {"policy": ["policy"], "critic": ["critic"]}
        env = _RoleEnv(_box(3))
        env.single_observation_space = tree
        assert detect_obs_groups(env) == {"obs": ["policy"], "states": ["critic"]}

    def test_two_shapes_under_one_name_raise_naming_both_roles(self) -> None:
        tree = spaces.Dict(
            {"policy": spaces.Dict({"a": _box(7)}), "teacher": spaces.Dict({"a": _box(9)})}
        )
        with pytest.raises(ValueError, match=r"'a'.*\(7,\).*'policy'.*\(9,\).*'teacher'"):
            flatten_role_space(tree)

    def test_a_mapping_below_a_channel_raises(self) -> None:
        tree = spaces.Dict({"policy": spaces.Dict({"x": spaces.Dict({"y": _box(1)})})})
        with pytest.raises(
            ValueError, match=r"'policy' nests a mapping at channel 'x'.*does not guess"
        ):
            flatten_role_space(tree)


class TestShapelessChannelSizing:
    """A channel a role names but cannot size raises where a width or a key shape is read
    (it used to raise there, on ``len(None)``); a name that is neither a channel nor a role
    still adds 0."""

    SHAPELESS = r"observation channel 'policy' of role 'policy' declares no shape"

    @staticmethod
    def _env(tree) -> _RoleEnv:
        env = _RoleEnv(_box(3))
        env.single_observation_space = tree
        env.observation_space = tree
        return env

    def test_a_shapeless_policy_channel_raises_at_every_width_reader(self) -> None:
        env = self._env(
            SimpleNamespace(spaces={"policy": SimpleNamespace(), "critic": _box(NUM_ENVS, 2)})
        )
        groups = detect_obs_groups(env)
        assert groups == {"obs": ["policy"], "states": ["critic"]}
        with pytest.raises(ValueError, match=self.SHAPELESS):
            detect_dims(env, groups)
        with pytest.raises(ValueError, match=self.SHAPELESS):
            detect_dims(env)
        with pytest.raises(ValueError, match=self.SHAPELESS):
            build_obs_keys_shapes(env, groups)
        with pytest.raises(ValueError, match=self.SHAPELESS):
            EnvInfo.from_env(env)
        with pytest.raises(ValueError, match=self.SHAPELESS):
            TrainingEnv(env).get_env_info()

    def test_a_shapeless_critic_channel_raises_on_both_critic_paths(self) -> None:
        env = self._env(
            SimpleNamespace(spaces={"policy": _box(NUM_ENVS, 3), "critic": SimpleNamespace()})
        )
        with pytest.raises(ValueError, match=r"'critic' of role 'critic' declares no shape"):
            detect_dims(env)  # _critic_obs_dim, no groups
        with pytest.raises(ValueError, match=r"'critic' of role 'critic' declares no shape"):
            detect_dims(env, {"obs": ["policy"], "states": ["critic"]})

    def test_an_unselected_shapeless_role_is_ignored_and_an_undeclared_name_adds_zero(self) -> None:
        env = self._env(
            SimpleNamespace(
                spaces={
                    "policy": SimpleNamespace(spaces={"a": _box(NUM_ENVS, 7)}),
                    "critic": _box(NUM_ENVS, 2),
                    "teacher": SimpleNamespace(),
                }
            )
        )
        groups = {"obs": ["a", "not_in_the_space"], "states": ["critic"]}
        assert detect_dims(env, groups) == (7, ACTION_DIM, 2)
        assert build_obs_keys_shapes(env, groups) == {"a": (7,)}
        # Without groups every non-critic channel is policy input, the teacher's too.
        with pytest.raises(ValueError, match=r"'teacher' of role 'teacher' declares no shape"):
            detect_dims(env)


class TestRoleNameAsGroupKey:
    """An ``obs_groups`` key that names a Dict role rather than its channels raises naming
    the channels (it used to raise on ``len(None)``); a leaf role's name is its one channel,
    so the flat pair still sizes."""

    POLICY_ROLE = (
        r"observation group key 'policy' names a role, not a channel; "
        r"role 'policy' has channels \['a', 'b'\]"
    )

    def test_a_dict_role_named_as_a_group_key_raises_at_every_width_reader(self) -> None:
        env = _RoleEnv(_role_tree())
        groups = {"obs": ["policy"], "states": ["critic"]}
        with pytest.raises(ValueError, match=self.POLICY_ROLE):
            detect_dims(env, groups)
        with pytest.raises(ValueError, match=self.POLICY_ROLE):
            build_obs_keys_shapes(env, groups)
        with pytest.raises(ValueError, match=self.POLICY_ROLE):
            EnvInfo.from_env(env, groups)
        with pytest.raises(ValueError, match=self.POLICY_ROLE):
            TrainingEnv(env, obs_groups=groups).get_env_info()
        with pytest.raises(
            ValueError,
            match=r"'critic' names a role, not a channel; role 'critic' has channels \['c'\]",
        ):
            detect_dims(env, {"obs": ["a", "b"], "states": ["critic"]})

    def test_a_leaf_role_named_as_a_group_key_is_its_own_channel(self) -> None:
        env = _RoleEnv(spaces.Dict({"policy": _box(209), "critic": _box(244)}))
        groups = {"obs": ["policy"], "states": ["critic"]}
        assert detect_dims(env, groups) == (209, ACTION_DIM, 244)
        assert build_obs_keys_shapes(env, groups) == {"policy": (209,)}

    def test_a_channel_that_shares_a_roles_name_is_still_that_channel(self) -> None:
        # ``critic`` is a channel of the policy role and also a role: the group key finds
        # the channel; an undeclared name keeps adding 0.
        env = _RoleEnv(
            spaces.Dict(
                {"policy": spaces.Dict({"critic": _box(3)}), "critic": spaces.Dict({"c": _box(13)})}
            )
        )
        groups = {"obs": ["critic", "not_in_the_space"], "states": ["c"]}
        assert detect_dims(env, groups) == (3, ACTION_DIM, 13)
        assert build_obs_keys_shapes(env, groups) == {"critic": (3,)}


class TestSpaceProbes:
    def test_probe_from_single_observation_space_keeps_per_env_shapes(self) -> None:
        assert EnvInfo._probe_from_space(_RoleEnv(_role_tree())) == ROLE_SHAPES

    def test_probe_from_batched_observation_space_strips_the_batch_axis(self) -> None:
        assert EnvInfo._probe_from_space(_BatchedOnlyEnv(_role_tree())) == ROLE_SHAPES

    def test_obs_groups_default_from_the_roles(self) -> None:
        assert detect_obs_groups(_RoleEnv(_role_tree())) == {
            "obs": ["a", "b"],
            "states": ["c"],
            "teacher": ["a", "e"],
        }

    def test_no_policy_role_means_no_groups(self) -> None:
        tree = spaces.Dict({"critic": spaces.Dict({"c": _box(13)}), "rnd_state": _box(4)})
        assert detect_obs_groups(_RoleEnv(tree)) is None

    def test_a_zero_width_channel_of_another_role_does_not_force_a_reset(self) -> None:
        # The degeneracy judgement reads the policy's own channels: a complete policy
        # declaration is kept, and no reset() is spent, whatever the critic declares.
        env = _CountingResetEnv(
            spaces.Dict(
                {"policy": spaces.Dict({"a": _box(7)}), "critic": spaces.Dict({"c": _box(0)})}
            ),
            {"policy": {"a": torch.zeros(NUM_ENVS, 7)}, "critic": {"c": torch.zeros(NUM_ENVS, 3)}},
        )
        assert EnvInfo._probe_obs_space_shapes(env) == {"a": (7,), "c": (0,)}
        assert env.resets == 0

    def test_the_policy_role_is_read_from_the_space_the_shapes_came_from(self) -> None:
        # A non-Dict single_observation_space sends the shape probe to the batched
        # observation_space; the policy channels it judges come from that same space.
        env = _CountingResetEnv(
            spaces.Dict(
                {"policy": spaces.Dict({"a": _box(7)}), "teacher": spaces.Dict({"e": _box(0)})}
            ),
            {"policy": {"a": torch.zeros(NUM_ENVS, 7)}},
        )
        env.single_observation_space = _box(7)
        assert EnvInfo._probe_obs_space_shapes(env) == {"a": (7,), "e": (0,)}
        assert env.resets == 0

    @pytest.mark.parametrize(
        "tree",
        [
            spaces.Dict({"policy": _box(0), "critic": _box(3)}),  # degenerate policy role
            spaces.Dict({"proprio": _box(0), "goal": _box(3)}),  # no policy role: whole namespace
        ],
        ids=["policy-role", "no-policy-role"],
    )
    def test_a_degenerate_policy_declaration_still_falls_back_to_reset(self, tree) -> None:
        env = _CountingResetEnv(
            tree, {"policy": torch.zeros(NUM_ENVS, 5), "critic": torch.zeros(NUM_ENVS, 3)}
        )
        assert EnvInfo._probe_obs_space_shapes(env) == {"policy": (5,), "critic": (3,)}
        assert env.resets == 1

    def test_dims_and_key_shapes_read_the_flat_namespace(self) -> None:
        env = _RoleEnv(_role_tree())
        groups = detect_obs_groups(env)
        assert detect_dims(env, groups) == (POLICY_DIM, ACTION_DIM, 13)
        # Without groups every non-critic channel is policy input, once each.
        assert detect_dims(env) == (POLICY_DIM + 2, ACTION_DIM, 13)
        assert build_obs_keys_shapes(env, groups) == {"a": (7,), "b": (3, 8, 8)}

    def test_a_policy_role_that_is_a_dict_is_sized_from_its_channels(self) -> None:
        """``detect_obs_groups`` names the channels of the ``policy`` role; the dims,
        the key shapes and the wrapper's metadata read the same flattened namespace,
        so a Dict-valued role is sized exactly like a flat Dict of the same channels
        (instead of an empty width from a top-level lookup that finds no channel)."""
        env = _RoleEnv(
            spaces.Dict({"policy": spaces.Dict({"img": _box(3, 64, 64), "obs": _box(10)})})
        )
        groups = detect_obs_groups(env)
        assert detect_dims(env, groups) == (3 * 64 * 64 + 10, ACTION_DIM, 0)
        assert detect_dims(env) == (3 * 64 * 64 + 10, ACTION_DIM, 0)
        assert build_obs_keys_shapes(env, groups) == {"img": (3, 64, 64), "obs": (10,)}
        info = TrainingEnv(env, obs_groups=groups).get_env_info()
        assert info["obs_shape_metadata"]["keys"] == {
            "img": {"shape": (3, 64, 64), "dtype": "float32"},
            "obs": {"shape": (10,), "dtype": "float32"},
        }
        assert info["obs_shape"] == (3, 64, 64)
        assert info["state_shape"] is None

    def test_from_env_end_to_end(self) -> None:
        info = EnvInfo.from_env(_RoleEnv(_role_tree()))
        assert (info.obs_dim, info.action_dim, info.critic_obs_dim) == (POLICY_DIM, ACTION_DIM, 13)
        assert info.obs_groups == {"obs": ["a", "b"], "states": ["c"], "teacher": ["a", "e"]}
        assert info.obs_space_shapes == ROLE_SHAPES


# ---------------------------------------------------------------------------
# Runtime level: flatten_role_obs and its consumers
# ---------------------------------------------------------------------------


class TestFlattenRoleObs:
    def test_every_role_lands_in_one_namespace(self) -> None:
        obs = _role_obs()
        flat = flatten_role_obs(obs)
        assert list(flat) == ["a", "b", "c", "e"]
        assert flat["a"] is obs["policy"]["a"]
        assert flat["c"] is obs["critic"]["c"]

    def test_a_flat_dict_is_returned_as_is(self) -> None:
        obs = {"proprio": torch.randn(NUM_ENVS, 76), "object_goal": torch.randn(NUM_ENVS, 7)}
        assert flatten_role_obs(obs) is obs

    def test_a_tensor_role_is_one_channel_named_after_the_role(self) -> None:
        obs = {"policy": {"a": torch.randn(NUM_ENVS, 7)}, "critic": torch.randn(NUM_ENVS, 13)}
        flat = flatten_role_obs(obs)
        assert list(flat) == ["a", "critic"]
        assert flat["critic"] is obs["critic"]

    def test_the_same_tensor_under_one_name_in_two_roles_is_kept_once(self) -> None:
        obs = _role_obs()
        assert flatten_role_obs(obs)["a"] is obs["policy"]["a"]

    def test_two_tensors_under_one_name_raise_naming_both_roles(self) -> None:
        obs = _role_obs()
        obs["teacher"]["a"] = obs["policy"]["a"].clone()  # equal values, different tensor
        with pytest.raises(
            ValueError, match=r"'a' is a different tensor in role 'policy' and role 'teacher'"
        ):
            flatten_role_obs(obs)

    def test_a_mapping_below_a_channel_raises(self) -> None:
        obs = {"policy": {"x": {"y": torch.randn(NUM_ENVS, 1)}}}
        with pytest.raises(
            ValueError, match=r"'policy' nests a mapping at channel 'x'.*does not guess"
        ):
            flatten_role_obs(obs)


class TestResetProbe:
    def test_reset_dict_is_flattened_and_batch_stripped(self) -> None:
        assert EnvInfo._probe_from_reset(_ResetEnv(_role_obs())) == ROLE_SHAPES

    def test_reset_probe_backs_a_degenerate_declared_space(self) -> None:
        env = _RoleEnv(spaces.Dict({"policy": _box(0)}))
        env.reset = _ResetEnv(_role_obs()).reset
        assert EnvInfo._probe_obs_space_shapes(env) == ROLE_SHAPES

    def test_two_tensors_under_one_name_raise(self) -> None:
        obs = _role_obs()
        obs["teacher"]["a"] = obs["policy"]["a"].clone()
        with pytest.raises(ValueError, match="different tensor"):
            EnvInfo._probe_from_reset(_ResetEnv(obs))

    def test_a_mapping_below_a_channel_raises(self) -> None:
        obs = {"policy": {"x": {"y": torch.randn(NUM_ENVS, 1)}}}
        with pytest.raises(ValueError, match="does not guess"):
            EnvInfo._probe_from_reset(_ResetEnv(obs))


class TestExtractAndResolve:
    def test_extract_reads_channels_of_every_role(self) -> None:
        cfg = ObsConfig(policy_keys=["a", "b"], critic_keys=["c"], teacher_keys=["a", "e"])
        obs = _role_obs()
        policy_obs, critic_obs = cfg.extract(obs)
        assert list(policy_obs) == ["a", "b"]
        assert torch.equal(policy_obs["a"], obs["policy"]["a"])
        assert critic_obs is not None and torch.equal(critic_obs, obs["critic"]["c"])

    def test_extract_concatenates_a_critic_role_with_two_channels(self) -> None:
        cfg = ObsConfig(policy_keys=["a"], critic_keys=["c", "d"])
        obs = {
            "policy": {"a": torch.randn(NUM_ENVS, 7)},
            "critic": {"c": torch.randn(NUM_ENVS, 13), "d": torch.randn(NUM_ENVS, 2)},
        }
        _, critic_obs = cfg.extract(obs)
        assert critic_obs is not None and critic_obs.shape == (NUM_ENVS, 15)

    def test_extract_raises_on_a_collision(self) -> None:
        cfg = ObsConfig(policy_keys=["a"], critic_keys=["c"])
        obs = _role_obs()
        obs["teacher"]["a"] = obs["policy"]["a"].clone()
        with pytest.raises(ValueError, match="different tensor"):
            cfg.extract(obs)

    def test_resolve_obs_config_without_groups_reads_the_roles(self) -> None:
        assert resolve_obs_config(_RoleEnv(_role_tree())) == ObsConfig(
            policy_keys=["a", "b"], critic_keys=["c"], teacher_keys=["a", "e"]
        )

    @pytest.mark.parametrize(
        "groups",
        [None, {"obs": ["a", "b"], "states": ["c"], "teacher": ["a", "e"]}],
        ids=["detected", "explicit"],
    )
    def test_training_env_emits_policy_and_teacher_channels_of_every_role(self, groups) -> None:
        raw = _role_obs()
        wrapped = TrainingEnv(_SteppingRoleEnv(_role_tree(), raw), obs_groups=groups)
        assert wrapped.obs_config.teacher_keys == ["a", "e"]
        for obs in (wrapped.reset()[0], wrapped.step(torch.zeros(NUM_ENVS, ACTION_DIM))[0]):
            assert list(obs) == ["a", "b", "e"]
            assert torch.equal(obs["a"], raw["policy"]["a"])
            assert torch.equal(obs["e"], raw["teacher"]["e"])
            assert wrapped.critic_obs is not None
            assert torch.equal(wrapped.critic_obs, raw["critic"]["c"])

    @pytest.mark.parametrize("shared", [True, False], ids=["one-tensor", "two-tensors"])
    def test_a_term_two_groups_publish_is_judged_at_the_first_reset(self, shared) -> None:
        # policy {joint_pos} + critic {joint_pos, object_pose}: the declared space cannot
        # tell whether the roles publish one tensor or two, so every space probe accepts
        # it and the wrapper's first reset() judges. One tensor (an env whose roles select
        # from one namespace) is the accepted repeat; two tensors (a manager-based env
        # computing each group on its own) raise naming both roles and the remedy.
        tree = spaces.Dict(
            {
                "policy": spaces.Dict({"joint_pos": _box(24)}),
                "critic": spaces.Dict({"joint_pos": _box(24), "object_pose": _box(7)}),
            }
        )
        joint_pos = torch.randn(NUM_ENVS, 24)
        raw = {
            "policy": {"joint_pos": joint_pos},
            "critic": {
                "joint_pos": joint_pos if shared else joint_pos.clone(),
                "object_pose": torch.randn(NUM_ENVS, 7),
            },
        }
        env = _SteppingRoleEnv(tree, raw)
        assert flatten_role_space(tree).roles == {
            "policy": ["joint_pos"],
            "critic": ["joint_pos", "object_pose"],
        }
        assert detect_obs_groups(env) == {
            "obs": ["joint_pos"],
            "states": ["joint_pos", "object_pose"],
        }
        # The shared channel is the policy's own input: both width paths agree on it.
        assert detect_dims(env, detect_obs_groups(env)) == (24, ACTION_DIM, 24 + 7)
        assert detect_dims(env) == (24, ACTION_DIM, 24 + 7)
        assert EnvInfo.from_env(env).obs_space_shapes == {
            "joint_pos": (24,),
            "object_pose": (7,),
        }
        wrapped = TrainingEnv(env)
        if shared:
            obs, _ = wrapped.reset()
            assert list(obs) == ["joint_pos"]
            assert torch.equal(obs["joint_pos"], joint_pos)
            assert wrapped.critic_obs is not None
            assert wrapped.critic_obs.shape == (NUM_ENVS, 24 + 7)
        else:
            with pytest.raises(
                ValueError,
                match=r"'joint_pos' is a different tensor in role 'policy' and role 'critic'"
                r".*concatenate_terms=False.*rename the term in one group",
            ):
                wrapped.reset()

    def test_training_env_info_reports_policy_channels_and_state_width(self) -> None:
        info = TrainingEnv(_RoleEnv(_role_tree())).get_env_info()
        assert info["obs_shape_metadata"]["keys"] == {
            "a": {"shape": (7,), "dtype": "float32"},
            "b": {"shape": (3, 8, 8), "dtype": "float32"},
        }
        assert info["obs_shape"] == (3, 8, 8)
        assert info["state_shape"] == (13,)
        assert info["action_shape"] == (ACTION_DIM,)


class TestTeacherChannelNamedObs:
    """The legacy ``obs`` alias ``extract`` adds beside a lone ``policy`` channel is a property
    of the resolved config (``ObsConfig.emits_obs_alias``), not of one call: a teacher key named
    ``obs`` claims the name, the wrapper forwards that channel under it, and no alias exists on
    that wrapper -- not in the step observation, not in ``final_obs``, and a passthrough ``obs``
    is not dropped on its account. Where no teacher key claims ``obs`` the alias is as before."""

    @staticmethod
    def _tree(teacher_name: str, teacher_width: int) -> spaces.Dict:
        return spaces.Dict(
            {
                "policy": _box(3),
                "critic": _box(2),
                "teacher": spaces.Dict({teacher_name: _box(teacher_width)}),
            }
        )

    @staticmethod
    def _raw(teacher_name: str, teacher_width: int, fill: float) -> dict:
        return {
            "policy": torch.full((NUM_ENVS, 3), fill),
            "critic": torch.full((NUM_ENVS, 2), 10 * fill),
            "teacher": {teacher_name: torch.full((NUM_ENVS, teacher_width), -fill)},
        }

    @pytest.mark.parametrize("teacher_width", [3, 5], ids=["same-width", "wider"])
    @pytest.mark.parametrize("source", ["inferred", "groups", "config"])
    def test_a_selected_teacher_channel_named_obs_is_forwarded_and_the_alias_is_withheld(
        self, source: str, teacher_width: int
    ) -> None:
        raw = self._raw("obs", teacher_width, 1.0)
        final = self._raw("obs", teacher_width, 2.0)
        env = _FinalObsRoleEnv(self._tree("obs", teacher_width), raw, final)
        kwargs: dict = {}
        if source == "groups":
            kwargs["obs_groups"] = {"obs": ["policy"], "states": ["critic"], "teacher": ["obs"]}
        elif source == "config":
            kwargs["obs_config"] = ObsConfig(
                policy_keys=["policy"], critic_keys=["critic"], teacher_keys=["obs"]
            )
        wrapped = TrainingEnv(env, **kwargs)
        assert wrapped.obs_config.teacher_keys == ["obs"]
        assert wrapped.obs_config.emits_obs_alias is False
        # The split alone emits the policy channel under its own name only.
        assert list(wrapped.obs_config.extract(raw)[0]) == ["policy"]
        obs, _ = wrapped.reset()
        step_obs, _, _, _, info = wrapped.step(torch.zeros(NUM_ENVS, ACTION_DIM))
        for out in (obs, step_obs):
            assert list(out) == ["policy", "obs"]
            assert out["policy"] is raw["policy"]
            assert out["obs"] is raw["teacher"]["obs"]
            # The DAgger consumer selects the teacher key and gets the teacher's tensor.
            consumer = SimpleNamespace(_teacher_obs_keys=wrapped.obs_config.teacher_keys, _teacher_roles=None)
            teacher_obs = DAggerRolloutPolicy._build_teacher_obs(consumer, out)
            assert list(teacher_obs) == ["obs"]
            assert teacher_obs["obs"] is raw["teacher"]["obs"]
        assert wrapped.critic_obs is raw["critic"]
        # final_obs is the policy split alone: no teacher key, and no alias either.
        assert list(info["final_obs"]) == ["policy"]
        assert info["final_obs"]["policy"] is final["policy"]

    def test_the_alias_stays_where_no_teacher_key_claims_obs(self) -> None:
        # A teacher channel under another name: the alias and the teacher channel coexist.
        raw = self._raw("teacher_state", 5, 1.0)
        final = self._raw("teacher_state", 5, 2.0)
        wrapped = TrainingEnv(_FinalObsRoleEnv(self._tree("teacher_state", 5), raw, final))
        assert wrapped.obs_config.teacher_keys == ["teacher_state"]
        assert wrapped.obs_config.emits_obs_alias is True
        obs, _ = wrapped.reset()
        _, _, _, _, info = wrapped.step(torch.zeros(NUM_ENVS, ACTION_DIM))
        assert list(obs) == ["policy", "obs", "teacher_state"]
        assert obs["obs"] is obs["policy"] is raw["policy"]
        assert obs["teacher_state"] is raw["teacher"]["teacher_state"]
        assert list(info["final_obs"]) == ["policy", "obs"]
        assert info["final_obs"]["obs"] is final["policy"]
        # The same env with a teacher channel named "obs" that no group selects: the
        # unselected channel stays out of the policy observation and the alias stands.
        raw = self._raw("obs", 3, 1.0)
        wrapped = TrainingEnv(
            _SteppingRoleEnv(self._tree("obs", 3), raw),
            obs_groups={"obs": ["policy"], "states": ["critic"]},
        )
        assert wrapped.obs_config.teacher_keys is None
        assert wrapped.obs_config.emits_obs_alias is True
        obs, _ = wrapped.reset()
        assert list(obs) == ["policy", "obs"]
        assert obs["obs"] is obs["policy"] is raw["policy"]

    def test_a_passthrough_obs_names_the_teacher_channel_that_claims_it(self) -> None:
        # With a teacher key named "obs" there is no alias to satisfy the request, so the
        # requested key is kept and names the teacher channel. A critic's or an ungrouped
        # role's "obs", and the alias case, are ``TestPassthroughObsNamesTheDeclaredChannel``.
        raw = self._raw("obs", 3, 1.0)
        wrapped = TrainingEnv(_SteppingRoleEnv(self._tree("obs", 3), raw), passthrough_keys=["obs"])
        assert wrapped.obs_config.passthrough_keys == ["obs"]
        obs, _ = wrapped.reset()
        assert list(obs) == ["policy", "obs"]
        assert obs["obs"] is raw["teacher"]["obs"]


class TestPassthroughObsNamesTheDeclaredChannel:
    """A passthrough key named ``obs`` is judged at construction against what the env
    DECLARES: a channel of that name in any role of the declared space -- a critic channel,
    a leaf beside the policy role, a role no group names -- keeps the request, ``extract``
    forwards that channel and the legacy alias yields to it, at ``reset()``, ``step()`` and in
    ``final_obs``; a declared channel missing at runtime raises like any passthrough key.
    Where nothing declares one and the config emits the alias, the alias is the ``obs`` asked
    for and the request is dropped, as before. The declaration is read from the space the
    shape probe reads -- the per-env space when it is a Dict, else the batched one -- so the
    channel the request names is one ``obs_space_shapes`` reports. Deciding from the config's
    key lists alone once handed an exploration block the policy tensor in place of the critic
    channel it named, silently where the widths agreed."""

    ROLES = ["critic", "curiosity", "obs"]  # a critic Dict, an ungrouped Dict, a leaf role

    @staticmethod
    def _tree(role: str, width: int) -> spaces.Dict:
        real = _box(width) if role == "obs" else spaces.Dict({"obs": _box(width)})
        return spaces.Dict({"policy": _box(3), role: real})

    @staticmethod
    def _raw(role: str, width: int, fill: float) -> dict:
        real = torch.full((NUM_ENVS, width), -fill)
        return {
            "policy": torch.full((NUM_ENVS, 3), fill),
            role: real if role == "obs" else {"obs": real},
        }

    @staticmethod
    def _real(raw: dict, role: str) -> torch.Tensor:
        return raw["obs"] if role == "obs" else raw[role]["obs"]

    @pytest.mark.parametrize("width", [3, 5], ids=["same-width", "wider"])
    @pytest.mark.parametrize("role", ROLES, ids=["critic-role", "ungrouped-role", "leaf-role"])
    def test_a_declared_obs_channel_is_forwarded_and_the_alias_yields(
        self, role: str, width: int
    ) -> None:
        raw = self._raw(role, width, 1.0)
        final = self._raw(role, width, 2.0)
        env = _FinalObsRoleEnv(self._tree(role, width), raw, final)
        wrapped = TrainingEnv(env, passthrough_keys=["obs"])
        # The config emits the alias -- policy the sole key, no teacher "obs" -- yet the
        # request is kept, because the declared space carries a channel of that name.
        assert wrapped.obs_config.policy_keys == ["policy"]
        assert wrapped.obs_config.critic_keys == (["obs"] if role == "critic" else None)
        assert wrapped.obs_config.emits_obs_alias is True
        assert wrapped.obs_config.passthrough_keys == ["obs"]
        # The width an exploration block resolves "obs" against is the declared channel's.
        assert flatten_role_space(env.single_observation_space).shapes["obs"] == (width,)
        obs, _ = wrapped.reset()
        step_obs, _, _, _, info = wrapped.step(torch.zeros(NUM_ENVS, ACTION_DIM))
        for out in (obs, step_obs):
            assert list(out) == ["policy", "obs"]
            assert out["policy"] is raw["policy"]
            assert out["obs"] is self._real(raw, role)
            assert out["obs"].shape[-1] == width
        assert list(info["final_obs"]) == ["policy", "obs"]
        assert info["final_obs"]["policy"] is final["policy"]
        assert info["final_obs"]["obs"] is self._real(final, role)
        # The critic split is untouched by the forwarding.
        assert wrapped.critic_obs is (raw["critic"]["obs"] if role == "critic" else None)

    def test_an_explicit_states_group_naming_obs_keeps_the_request_too(self) -> None:
        # The declaration may come from the caller's groups rather than the space: an
        # explicit ``states: [obs]`` names the channel as real, whatever the space says.
        raw = self._raw("critic", 5, 1.0)
        wrapped = TrainingEnv(
            _SteppingRoleEnv(_box(0), raw),
            obs_groups={"obs": ["policy"], "states": ["obs"]},
            passthrough_keys=["obs"],
        )
        assert wrapped.obs_config.emits_obs_alias is True
        assert wrapped.obs_config.passthrough_keys == ["obs"]
        obs, _ = wrapped.reset()
        assert obs["obs"] is raw["critic"]["obs"]
        assert wrapped.critic_obs is raw["critic"]["obs"]

    def test_the_alias_satisfies_the_request_where_nothing_declares_an_obs_channel(self) -> None:
        tree = spaces.Dict({"policy": _box(3), "critic": spaces.Dict({"c": _box(2)})})
        raw = {
            "policy": torch.full((NUM_ENVS, 3), 1.0),
            "critic": {"c": torch.full((NUM_ENVS, 2), 10.0)},
        }
        final = {
            "policy": torch.full((NUM_ENVS, 3), 2.0),
            "critic": {"c": torch.full((NUM_ENVS, 2), 20.0)},
        }
        wrapped = TrainingEnv(_FinalObsRoleEnv(tree, raw, final), passthrough_keys=["obs"])
        # Dropped: no role declares an "obs" channel, so the alias is the "obs" asked for and
        # the env never emits one per-key (forwarding would raise at the first extraction).
        assert wrapped.obs_config.passthrough_keys == []
        assert wrapped.obs_config.emits_obs_alias is True
        obs, _ = wrapped.reset()
        step_obs, _, _, _, info = wrapped.step(torch.zeros(NUM_ENVS, ACTION_DIM))
        for out in (obs, step_obs):
            assert list(out) == ["policy", "obs"]
            assert out["obs"] is out["policy"] is raw["policy"]
        assert list(info["final_obs"]) == ["policy", "obs"]
        assert info["final_obs"]["obs"] is final["policy"]
        assert wrapped.critic_obs is raw["critic"]["c"]

    @pytest.mark.parametrize(
        "single_space", [_box(0), 0, None], ids=["zero-box", "int-zero", "batched-only"]
    )
    def test_the_declaration_is_read_from_the_space_the_shape_probe_reads(
        self, single_space: object
    ) -> None:
        # A non-Dict per-env space (such as ``observation_space: int = 0``) or none at
        # all yields to the batched role tree, exactly as the shape probe falls back -- so the
        # request is judged on the declaration whose width ``obs_space_shapes`` reports,
        # never dropped for the alias because the first source read was not a Dict.
        raw = self._raw("curiosity", 5, 1.0)
        env = _SteppingRoleEnv(self._tree("curiosity", 5), raw)
        if single_space is None:
            del env.single_observation_space
        else:
            env.single_observation_space = single_space
        assert EnvInfo._probe_space_channels(env).shapes["obs"] == (5,)
        # Explicit groups: ``detect_obs_groups`` keeps its narrower single-space read and
        # yields none for a non-Dict per-env space, so the groups name the policy key here.
        wrapped = TrainingEnv(env, obs_groups={"obs": ["policy"]}, passthrough_keys=["obs"])
        assert wrapped.obs_config.emits_obs_alias is True
        assert wrapped.obs_config.passthrough_keys == ["obs"]
        obs, _ = wrapped.reset()
        assert list(obs) == ["policy", "obs"]
        assert obs["obs"] is raw["curiosity"]["obs"]
        assert obs["obs"].shape[-1] == 5
        # With no Dict declared anywhere the request is dropped and the alias serves.
        bare = _SteppingRoleEnv(self._tree("curiosity", 5), {"policy": raw["policy"]})
        bare.single_observation_space = _box(0)
        bare.observation_space = _box(NUM_ENVS, 0)
        assert EnvInfo._probe_space_channels(bare) is None
        wrapped = TrainingEnv(bare, obs_groups={"obs": ["policy"]}, passthrough_keys=["obs"])
        assert wrapped.obs_config.passthrough_keys == []
        obs, _ = wrapped.reset()
        assert obs["obs"] is obs["policy"] is raw["policy"]

    def test_a_requested_key_the_env_lacks_still_raises(self) -> None:
        # Any other requested key the env lacks raises at the first extraction, as before.
        tree = spaces.Dict({"policy": _box(3), "critic": spaces.Dict({"c": _box(2)})})
        raw = {"policy": torch.zeros(NUM_ENVS, 3), "critic": {"c": torch.zeros(NUM_ENVS, 2)}}
        wrapped = TrainingEnv(_SteppingRoleEnv(tree, raw), passthrough_keys=["rnd_state"])
        assert wrapped.obs_config.emits_obs_alias is True
        with pytest.raises(KeyError, match="passthrough obs key 'rnd_state'"):
            wrapped.reset()
        # No alias (a multi-key policy): a requested "obs" the env lacks raises like any key.
        tree = spaces.Dict(
            {
                "policy": spaces.Dict({"a": _box(3), "b": _box(2)}),
                "critic": spaces.Dict({"c": _box(2)}),
            }
        )
        raw = {
            "policy": {"a": torch.zeros(NUM_ENVS, 3), "b": torch.zeros(NUM_ENVS, 2)},
            "critic": {"c": torch.zeros(NUM_ENVS, 2)},
        }
        wrapped = TrainingEnv(_SteppingRoleEnv(tree, raw), passthrough_keys=["obs"])
        assert wrapped.obs_config.emits_obs_alias is False
        assert wrapped.obs_config.passthrough_keys == ["obs"]
        with pytest.raises(KeyError, match="passthrough obs key 'obs'"):
            wrapped.reset()

    @pytest.mark.parametrize("missing_in", ["reset", "final_obs"])
    @pytest.mark.parametrize("role", ROLES, ids=["critic-role", "ungrouped-role", "leaf-role"])
    def test_a_declared_obs_channel_missing_at_runtime_raises_not_aliases(
        self, role: str, missing_in: str
    ) -> None:
        # The space declares a real "obs" (same width as the policy channel, so a substituted
        # alias would fit every downstream shape); a reset() or final_obs dict without it is
        # a broken declaration, and the explicit request raises rather than being met by the
        # policy tensor -- distinct from a space that declares no such channel at all.
        raw = self._raw(role, 3, 1.0)
        broken = {"policy": raw["policy"]} if role == "obs" else {"policy": raw["policy"], role: {}}
        env = _FinalObsRoleEnv(
            self._tree(role, 3), broken if missing_in == "reset" else raw, broken
        )
        wrapped = TrainingEnv(env, passthrough_keys=["obs"])
        assert wrapped.obs_config.passthrough_keys == ["obs"]
        assert wrapped.obs_config.emits_obs_alias is True
        with pytest.raises(KeyError, match="passthrough obs key 'obs'"):
            if missing_in == "reset":
                wrapped.reset()
            else:
                wrapped.reset()
                wrapped.step(torch.zeros(NUM_ENVS, ACTION_DIM))

    @pytest.mark.parametrize("role", ROLES, ids=["critic-role", "ungrouped-role", "leaf-role"])
    def test_a_kept_obs_request_beside_packed_policy_obs_raises(self, role: str) -> None:
        # ``pack_policy_obs`` writes the packed policy observation under "obs"; forwarding a
        # declared "obs" channel under the same name would replace it, and the policy would
        # read that channel in place of its own input -- silently where the widths agree.
        env = _SteppingRoleEnv(self._tree(role, 3), self._raw(role, 3, 1.0))
        with pytest.raises(ValueError, match="pack_policy_obs.*passthrough key 'obs'"):
            TrainingEnv(env, passthrough_keys=["obs"], pack_policy_obs=True)

    def test_a_kept_obs_request_beside_a_packed_multi_key_policy_raises(self) -> None:
        # No alias to weigh (a multi-key policy): the request is kept as given, and packing
        # claims the same name.
        tree = spaces.Dict(
            {
                "policy": spaces.Dict({"a": _box(3), "b": _box(2)}),
                "critic": spaces.Dict({"obs": _box(5)}),
            }
        )
        raw = {
            "policy": {"a": torch.zeros(NUM_ENVS, 3), "b": torch.zeros(NUM_ENVS, 2)},
            "critic": {"obs": torch.ones(NUM_ENVS, 5)},
        }
        with pytest.raises(ValueError, match="pack_policy_obs.*passthrough key 'obs'"):
            TrainingEnv(_SteppingRoleEnv(tree, raw), passthrough_keys=["obs"], pack_policy_obs=True)

    def test_packed_policy_obs_is_the_obs_asked_for_where_nothing_declares_one(self) -> None:
        tree = spaces.Dict({"policy": _box(3), "critic": spaces.Dict({"c": _box(2)})})
        raw = {
            "policy": torch.full((NUM_ENVS, 3), 1.0),
            "critic": {"c": torch.full((NUM_ENVS, 2), 10.0)},
        }
        wrapped = TrainingEnv(
            _SteppingRoleEnv(tree, raw), passthrough_keys=["obs"], pack_policy_obs=True
        )
        assert wrapped.obs_config.passthrough_keys == []
        obs, _ = wrapped.reset()
        assert list(obs) == ["obs"]
        torch.testing.assert_close(obs["obs"], raw["policy"])


class TestRoleNameAsRuntimeKey:
    """The runtime twin of ``TestRoleNameAsGroupKey``: a policy, critic or teacher key that
    names a Dict role of the live obs dict raises naming the role's channels, at
    ``ObsConfig.extract`` and at the wrapper's ``reset()``, ``step()`` and ``final_obs``
    (``raw_obs["critic"].float()`` used to raise ``AttributeError`` on the dict; the
    flattened namespace dropped the name without a word and ran on with no critic obs).
    A leaf role's name is its channel, a channel sharing a role's name is that channel, a
    policy key the dict carries nowhere is still dropped as it always was, and a critic key
    the dict carries nowhere raises (it used to be dropped, training the critic without it)."""

    CRITIC_ROLE = (
        r"observation group key 'critic' names a role, not a channel; "
        r"role 'critic' has channels \['c'\]: name the channels"
    )

    @pytest.mark.parametrize(
        ("cfg", "message"),
        [
            (ObsConfig(policy_keys=["a", "b"], critic_keys=["critic"]), CRITIC_ROLE),
            (ObsConfig(policy_keys=["a", "b"], critic_keys=["c", "critic"]), CRITIC_ROLE),
            (
                ObsConfig(policy_keys=["policy"], critic_keys=["c"]),
                r"'policy' names a role, not a channel; role 'policy' has channels \['a', 'b'\]",
            ),
            (
                ObsConfig(policy_keys=["a", "b"], critic_keys=["c"], teacher_keys=["teacher"]),
                r"'teacher' names a role, not a channel; role 'teacher' has channels \['a', 'e'\]",
            ),
        ],
        ids=["critic", "critic-beside-a-channel", "policy", "teacher"],
    )
    def test_a_dict_role_named_as_a_key_raises_at_extract_reset_step_and_final_obs(
        self, cfg: ObsConfig, message: str
    ) -> None:
        raw = _role_obs()
        with pytest.raises(ValueError, match=message):
            cfg.extract(raw)
        wrapped = TrainingEnv(_SteppingRoleEnv(_role_tree(), raw), obs_config=cfg)
        with pytest.raises(ValueError, match=message):
            wrapped.reset()
        with pytest.raises(ValueError, match=message):
            wrapped.step(torch.zeros(NUM_ENVS, ACTION_DIM))
        # The step's own observation is flat and passes (a leaf channel named ``critic``
        # meets the critic key there); its ``final_obs`` report carries the role and takes
        # the same split, so it is judged too.
        flat = {
            **raw["policy"],
            **raw["critic"],
            "critic": raw["critic"]["c"],
            "e": raw["teacher"]["e"],
        }
        wrapped = TrainingEnv(_FinalObsRoleEnv(_role_tree(), flat, raw), obs_config=cfg)
        with pytest.raises(ValueError, match=message):
            wrapped.step(torch.zeros(NUM_ENVS, ACTION_DIM))

    def test_a_role_the_declared_space_lacks_is_judged_at_the_first_reset(self) -> None:
        # A Direct env declares the policy channels alone, so ``states: [critic]`` is
        # invisible to every space reader (it adds 0, as it always has) and the first
        # ``reset()`` is the earliest point that can see the role.
        env = _SteppingRoleEnv(spaces.Dict({"a": _box(7), "b": _box(3, 8, 8)}), _role_obs())
        groups = {"obs": ["a", "b"], "states": ["critic"]}
        assert detect_dims(env, groups) == (POLICY_DIM, ACTION_DIM, 0)
        wrapped = TrainingEnv(env, obs_groups=groups)
        assert wrapped.get_env_info()["state_shape"] is None
        with pytest.raises(ValueError, match=self.CRITIC_ROLE):
            wrapped.reset()

    def test_a_leaf_role_a_shared_name_and_an_absent_name(self) -> None:
        # The flat pair: a leaf role's name is its one channel.
        pair = {"policy": torch.randn(NUM_ENVS, 209), "critic": torch.randn(NUM_ENVS, 244)}
        cfg = ObsConfig(policy_keys=["policy"], critic_keys=["critic"])
        policy_obs, critic_obs = cfg.extract(pair)
        assert torch.equal(policy_obs["policy"], pair["policy"])
        assert critic_obs is not None and torch.equal(critic_obs, pair["critic"])
        # ``critic`` is a channel of the policy role and also a role: the key finds the
        # channel; a policy key the dict carries nowhere is dropped without a word.
        shared = {
            "policy": {"critic": torch.randn(NUM_ENVS, 3)},
            "critic": {"c": torch.randn(NUM_ENVS, 13)},
        }
        cfg = ObsConfig(policy_keys=["critic", "not_in_the_dict"], critic_keys=["c"])
        policy_obs, critic_obs = cfg.extract(shared)
        assert list(policy_obs) == ["critic"]
        assert torch.equal(policy_obs["critic"], shared["policy"]["critic"])
        assert critic_obs is not None and torch.equal(critic_obs, shared["critic"]["c"])
        # A critic key the dict carries nowhere raises naming it and the channels there are.
        with pytest.raises(
            ValueError,
            match=r"critic observation keys \['not_in_the_dict'\] \(obs_groups\.states\) are "
            r"not in the env's observation \(channels \['a', 'b', 'c', 'e'\]\)",
        ):
            ObsConfig(policy_keys=["a"], critic_keys=["c", "not_in_the_dict"]).extract(_role_obs())


class TestResolveWithoutGroups:
    """``resolve_obs_config`` without ``obs_groups`` reaches every space with a ``policy``
    role through ``detect_obs_groups`` (there is no second role-inference rule behind it), and
    a space without one is a plain env. The critic role's channels never reach the policy
    split that way."""

    @pytest.mark.parametrize(
        "env_cls", [_RoleEnv, _BatchedOnlyEnv], ids=["single-space", "batched-only"]
    )
    def test_a_dict_policy_role_resolves_to_its_channels_and_keeps_the_critic_out(
        self, env_cls: type[_RoleEnv]
    ) -> None:
        tree = spaces.Dict(
            {"policy": spaces.Dict({"a": _box(3)}), "critic": spaces.Dict({"c": _box(11)})}
        )
        raw = {
            "policy": {"a": torch.randn(NUM_ENVS, 3)},
            "critic": {"c": torch.randn(NUM_ENVS, 11)},
        }
        env = env_cls(tree)
        env.reset = _ResetEnv(raw).reset
        assert resolve_obs_config(env) == ObsConfig(policy_keys=["a"], critic_keys=["c"])
        wrapped = TrainingEnv(env)
        obs, _ = wrapped.reset()
        assert list(obs) == ["a"]
        assert wrapped.critic_obs is not None
        assert torch.equal(wrapped.critic_obs, raw["critic"]["c"])

    @pytest.mark.parametrize(
        "env_cls", [_RoleEnv, _BatchedOnlyEnv], ids=["single-space", "batched-only"]
    )
    def test_a_wrapped_env_re_derives_every_group_the_raw_probe_reports(
        self, env_cls: type[_RoleEnv]
    ) -> None:
        """``TrainingEnv.obs_groups`` re-derived from the resolved config carries the teacher
        group too: the wrapper's groups equal ``detect_obs_groups(env)``, and a host that hands
        them to ``EnvInfo.from_env`` (the way a rollout worker builds the env info the DAgger
        teacher-key resolution reads) gets the same teacher channels as the raw probe."""
        env = env_cls(_role_tree())
        wrapped = TrainingEnv(env)
        assert wrapped.obs_config.teacher_keys == ROLE_LISTS["teacher"]
        assert wrapped.obs_groups == detect_obs_groups(env)
        assert wrapped.obs_groups == {"obs": ["a", "b"], "states": ["c"], "teacher": ["a", "e"]}
        info = EnvInfo.from_env(wrapped, obs_groups=wrapped.obs_groups)
        assert info.obs_groups == wrapped.obs_groups
        assert (info.obs_dim, info.critic_obs_dim) == (POLICY_DIM, 13)
        # An explicit config without groups re-derives the same way; explicit groups are
        # kept as given.
        cfg = ObsConfig(policy_keys=["a"], critic_keys=["c"], teacher_keys=["e"])
        assert TrainingEnv(env, obs_config=cfg).obs_groups == {
            "obs": ["a"],
            "states": ["c"],
            "teacher": ["e"],
        }
        assert TrainingEnv(env, obs_groups={"obs": ["a"]}).obs_groups == {"obs": ["a"]}

    def test_a_space_without_a_policy_role_is_a_plain_env(self) -> None:
        env = _RoleEnv(
            spaces.Dict(
                {"critic": spaces.Dict({"c": _box(11)}), "teacher": spaces.Dict({"e": _box(2)})}
            )
        )
        assert detect_obs_groups(env) is None
        assert resolve_obs_config(env) == ObsConfig()
        assert resolve_obs_config(env, teacher_keys=["e"]) == ObsConfig(teacher_keys=["e"])


class TestBareConfigCatchAll:
    """With no ``policy_keys`` resolved, ``extract``'s catch-all forwards the
    ``policy`` role's channels of a role-keyed dict and nothing of the other roles (once the
    flatten had dissolved the role names, every role's channels — the critic's privileged ones
    included — reached the actor as plain top-level tensors); a flat dict is still forwarded
    whole, as it always was; and a role-keyed dict with no ``policy`` role has nothing the
    catch-all may pick without guessing, so it raises. Reachable through the resolver: a
    declared space without a ``policy`` role, or one that lies about what ``reset()`` returns
    (``Box(0)`` beside a role-keyed dict), resolves to a bare ``ObsConfig``."""

    NO_POLICY_ROLE = r"roles \['critic', 'teacher'\] and no 'policy' role.*declare obs_groups"

    def test_a_role_keyed_dict_forwards_the_policy_role_alone(self) -> None:
        a, c = torch.randn(NUM_ENVS, 3), torch.randn(NUM_ENVS, 11)
        cases = [
            ({"policy": {"a": a}, "critic": {"c": c}}, {"a": a}),
            # a leaf beside a Dict policy role is a role of its own, not a channel the
            # policy reads
            ({"policy": {"a": a}, "critic": c}, {"a": a}),
            ({"policy": a, "critic": {"c": c}}, {"policy": a}),
            ({"policy": {"a": a, "_internal": c}, "critic": {"c": c}}, {"a": a}),
            ({"policy": {}, "critic": {"c": c}}, {}),
        ]
        for raw, expected in cases:
            policy_obs, critic_obs = ObsConfig().extract(raw)
            assert list(policy_obs) == list(expected), raw
            assert critic_obs is None
            for name, tensor in expected.items():
                assert torch.equal(policy_obs[name], tensor)
        # Critic keys beside no policy keys: the critic is split off and the policy role
        # still owns the catch-all.
        policy_obs, critic_obs = ObsConfig(critic_keys=["c"]).extract(
            {"policy": {"a": a}, "critic": {"c": c}}
        )
        assert list(policy_obs) == ["a"]
        assert critic_obs is not None and torch.equal(critic_obs, c)

    def test_a_flat_dict_is_still_forwarded_whole(self) -> None:
        pair = {"policy": torch.randn(NUM_ENVS, 209), "critic": torch.randn(NUM_ENVS, 244)}
        policy_obs, critic_obs = ObsConfig().extract(pair)
        assert list(policy_obs) == ["policy", "critic"]
        assert critic_obs is None
        flat = {
            "proprio": torch.randn(NUM_ENVS, 76),
            "_step": torch.zeros(NUM_ENVS),
            "object_goal": torch.randn(NUM_ENVS, 7),
        }
        policy_obs, _ = ObsConfig().extract(flat)
        assert list(policy_obs) == ["proprio", "object_goal"]

    def test_a_role_keyed_dict_without_a_policy_role_raises(self) -> None:
        raw = {
            "critic": {"c": torch.randn(NUM_ENVS, 11)},
            "teacher": {"e": torch.randn(NUM_ENVS, 2)},
        }
        for cfg in (ObsConfig(), ObsConfig(teacher_keys=["e"]), ObsConfig(critic_keys=["c"])):
            with pytest.raises(ValueError, match=self.NO_POLICY_ROLE):
                cfg.extract(raw)
        # One Dict-valued role makes the dict role-keyed, a leaf beside it included.
        with pytest.raises(ValueError, match=self.NO_POLICY_ROLE):
            ObsConfig().extract({"critic": torch.randn(NUM_ENVS, 11), "teacher": raw["teacher"]})

    def test_a_space_that_lies_about_its_roles_resolves_bare_and_splits_by_role(self) -> None:
        # The declared space is a degenerate Box while reset() / step() return a role-keyed
        # dict: detect_obs_groups sees no Dict, the resolver yields the bare config, and the
        # first reset() is the earliest point that can see the roles.
        a, c = torch.randn(NUM_ENVS, 3), torch.randn(NUM_ENVS, 11)
        raw = {"policy": {"a": a}, "critic": {"c": c}}
        env = _SteppingRoleEnv(_box(0), raw)
        assert resolve_obs_config(env) == ObsConfig()
        wrapped = TrainingEnv(env)
        obs, _ = wrapped.reset()
        assert list(obs) == ["a"]
        assert wrapped.critic_obs is None
        obs, _, _, _, _ = wrapped.step(torch.zeros(NUM_ENVS, ACTION_DIM))
        assert list(obs) == ["a"]
        # The step's own observation is the leaf pair (forwarded whole) and its final_obs
        # report is role-keyed: each takes its own split, and the critic cache is the step's.
        pair = {"policy": torch.randn(NUM_ENVS, 3), "critic": torch.randn(NUM_ENVS, 11)}
        wrapped = TrainingEnv(_FinalObsRoleEnv(_box(0), pair, raw))
        obs, _, _, _, info = wrapped.step(torch.zeros(NUM_ENVS, ACTION_DIM))
        assert list(obs) == ["policy", "critic"]
        assert list(info["final_obs"]) == ["a"]
        assert wrapped.critic_obs is None
        with pytest.raises(ValueError, match=self.NO_POLICY_ROLE):
            TrainingEnv(
                _SteppingRoleEnv(_box(0), {"critic": raw["critic"], "teacher": {"e": c}})
            ).reset()

    def test_passthrough_keys_are_honoured_on_a_bare_config(self) -> None:
        # The wrapper copies the requested keys whether or not policy keys resolved, so a
        # curiosity key outside the policy role reaches the output beside the policy role's
        # channels at reset(), step() and in the final_obs report -- a channel below another
        # Dict role and a top-level leaf beside the policy role alike.
        a = torch.randn(NUM_ENVS, 3)
        c = torch.randn(NUM_ENVS, 11)
        rnd = torch.randn(NUM_ENVS, 6)
        cases = [
            ({"policy": {"a": a}, "critic": {"c": c}}, ["c"], ["a", "c"]),
            ({"policy": {"a": a}, "rnd_state": rnd}, ["rnd_state"], ["a", "rnd_state"]),
            # A channel named "obs" is a real key here; with no policy keys resolved there
            # is no alias, so the request is copied as given.
            ({"policy": {"a": a}, "obs": rnd}, ["obs"], ["a", "obs"]),
        ]
        for raw, requested, expected in cases:
            wrapped = TrainingEnv(_FinalObsRoleEnv(_box(0), raw, raw), passthrough_keys=requested)
            assert wrapped.obs_config == ObsConfig(passthrough_keys=requested)
            obs, _ = wrapped.reset()
            assert list(obs) == expected, raw
            obs, _, _, _, info = wrapped.step(torch.zeros(NUM_ENVS, ACTION_DIM))
            assert list(obs) == expected
            assert list(info["final_obs"]) == expected
            assert wrapped.critic_obs is None
        # A requested key the env does not emit raises at the first extraction here too.
        wrapped = TrainingEnv(
            _SteppingRoleEnv(_box(0), {"policy": {"a": a}, "critic": {"c": c}}),
            passthrough_keys=["missing"],
        )
        with pytest.raises(KeyError, match="passthrough obs key 'missing'"):
            wrapped.reset()

    def test_teacher_keys_are_forwarded_from_the_whole_namespace(self) -> None:
        # The wrapper hands extract the roles and reads the teacher keys from the flattened
        # channels: a teacher channel outside the policy role still reaches the output.
        raw = _role_obs()
        wrapped = TrainingEnv(
            _SteppingRoleEnv(_role_tree(), raw), obs_config=ObsConfig(teacher_keys=["e"])
        )
        obs, _ = wrapped.reset()
        assert list(obs) == ["a", "b", "e"]
        assert torch.equal(obs["e"], raw["teacher"]["e"])
        assert wrapped.critic_obs is None


# ---------------------------------------------------------------------------
# Spaces without a second role are unchanged: literals captured on develop
# ---------------------------------------------------------------------------


class TestPolicyOnlyUnchanged:
    def test_policy_dict_only(self) -> None:
        # Deliberately not asserted here: detect_dims and build_obs_keys_shapes, which
        # develop reported as 0 / {} for this space (a top-level lookup that found no
        # channel); their corrected widths are pinned in
        # test_a_policy_role_that_is_a_dict_is_sized_from_its_channels.
        env = _RoleEnv(
            spaces.Dict({"policy": spaces.Dict({"img": _box(3, 64, 64), "obs": _box(10)})})
        )
        assert detect_obs_groups(env) == {"obs": ["img", "obs"]}
        assert EnvInfo._probe_from_space(env) == {"img": (3, 64, 64), "obs": (10,)}
        assert resolve_obs_config(env) == ObsConfig(policy_keys=["img", "obs"])
        policy_obs, critic_obs = resolve_obs_config(env).extract(
            {"policy": {"img": torch.zeros(NUM_ENVS, 3, 64, 64), "obs": torch.zeros(NUM_ENVS, 10)}}
        )
        assert list(policy_obs) == ["img", "obs"]
        assert critic_obs is None

    def test_flat_dict_with_explicit_groups(self) -> None:
        env = _RoleEnv(spaces.Dict({"proprio": _box(76), "object_goal": _box(7)}))
        groups = {"obs": ["proprio"], "states": ["object_goal"]}
        assert detect_obs_groups(env) is None
        assert EnvInfo._probe_from_space(env) == {"proprio": (76,), "object_goal": (7,)}
        assert detect_dims(env, groups) == (76, ACTION_DIM, 7)
        assert detect_dims(env) == (83, ACTION_DIM, 0)
        assert build_obs_keys_shapes(env, groups) == {"proprio": (76,)}
        assert resolve_obs_config(env) == ObsConfig()
        cfg = resolve_obs_config(env, obs_groups=groups)
        assert cfg == ObsConfig(policy_keys=["proprio"], critic_keys=["object_goal"])
        raw = {"proprio": torch.zeros(NUM_ENVS, 76), "object_goal": torch.zeros(NUM_ENVS, 7)}
        policy_obs, critic_obs = cfg.extract(raw)
        assert list(policy_obs) == ["proprio"]
        assert critic_obs is not None and critic_obs.shape == (NUM_ENVS, 7)

    def test_policy_and_critic_boxes(self) -> None:
        env = _RoleEnv(spaces.Dict({"policy": _box(209), "critic": _box(244)}))
        groups = detect_obs_groups(env)
        assert groups == {"obs": ["policy"], "states": ["critic"]}
        assert EnvInfo._probe_from_space(env) == {"policy": (209,), "critic": (244,)}
        assert detect_dims(env, groups) == (209, ACTION_DIM, 244)
        assert detect_dims(env) == (209, ACTION_DIM, 244)
        assert build_obs_keys_shapes(env, groups) == {"policy": (209,)}
        cfg = resolve_obs_config(env)
        assert cfg == ObsConfig(policy_keys=["policy"], critic_keys=["critic"])
        raw = {"policy": torch.zeros(NUM_ENVS, 209), "critic": torch.zeros(NUM_ENVS, 244)}
        policy_obs, critic_obs = cfg.extract(raw)
        assert list(policy_obs) == ["policy", "obs"]  # legacy alias shares the tensor
        assert policy_obs["obs"] is policy_obs["policy"]
        assert critic_obs is not None and critic_obs.shape == (NUM_ENVS, 244)
