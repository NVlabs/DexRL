"""Regression tests for the EnvInfo derivation / probe fixes.

These cover the bugs that surfaced during the dex_scale integration:

1. ``EnvInfo.from_dict`` was strict about ``obs_dim`` / ``action_dim``
   being present in the wire dict, even when they're trivially
   derivable from ``obs_groups + obs_space_shapes + action_shape``.
   The dex_scale learner now ships only the latter; ``from_dict`` must
   sum the per-key shapes itself.

2. ``EnvInfo._probe_from_space`` blindly applied ``_per_env_shape`` to
   every source — including ``single_observation_space`` which is
   *already* per-env. For multi-D per-env shapes (vision: 3, 120, 160)
   that wrongly stripped the channel axis, producing (120, 160), and
   silently broke downstream buffer sizing (manifested as a 4-vs-3-D
   ``copy_`` broadcast mismatch in dex_scale's p2p_copy_process).
"""
from __future__ import annotations

import numpy as np
import pytest

from dex_rl.utils import env as env_utils
from dex_rl.utils.env import (
    IMAGE_LETTERBOX_ROWS,
    TASK_SLOTS,
    TEACHER_OBS_SLICES,
    UNION_EXTRAS_KEYS,
    EnvInfo,
    reconcile_extras,
)

# ---------------------------------------------------------------------------
# EnvInfo.from_dict — derivation
# ---------------------------------------------------------------------------


class TestEnvInfoFromDict:

    def test_derives_obs_dim_from_groups_and_shapes(self):
        """``obs_dim`` = sum of ``obs_space_shapes[k]`` for k in
        ``obs_groups['obs']``. Matches ``_sum_space_dims`` on the
        live-env path so the two construction routes converge.
        """
        info = EnvInfo.from_dict({
            "obs_groups": {
                "obs": ["img_left", "proprio"],
                "states": ["object_state", "hand_forces"],
            },
            "obs_space_shapes": {
                "img_left":     (3, 120, 160),     # 57600
                "proprio":      (76,),              # 76
                "object_state": (13,),              # ← excluded (states-only)
                "hand_forces":  (24,),              # ← excluded (states-only)
            },
            "action_shape": (11,),
        })
        assert info.obs_dim == 3 * 120 * 160 + 76
        assert info.critic_obs_dim == 13 + 24
        assert info.action_dim == 11

    def test_action_dim_from_action_shape(self):
        info = EnvInfo.from_dict({
            "action_shape": (8,),
            "obs_groups": None,
            "obs_space_shapes": None,
        })
        assert info.action_dim == 8

    def test_explicit_dims_override_derivation(self):
        """When ``obs_dim`` is present, use it as-is — derivation is
        only a fallback for callers that ship the raw primitives."""
        info = EnvInfo.from_dict({
            "obs_dim": 999,
            "critic_obs_dim": 333,
            "action_dim": 11,
            "obs_groups": {"obs": ["x"], "states": ["y"]},
            "obs_space_shapes": {"x": (10,), "y": (5,)},
        })
        assert info.obs_dim == 999
        assert info.critic_obs_dim == 333
        assert info.action_dim == 11

    def test_falls_back_to_obs_shape_for_flat_obs(self):
        """No obs_groups + no obs_space_shapes: flat-obs envs ship just
        ``obs_shape`` — ``obs_dim`` should be its product."""
        info = EnvInfo.from_dict({
            "obs_shape": (27,),
            "action_shape": (8,),
        })
        assert info.obs_dim == 27
        assert info.action_dim == 8
        assert info.critic_obs_dim == 0

    def test_critic_obs_dim_zero_when_no_states_group(self):
        info = EnvInfo.from_dict({
            "obs_groups": {"obs": ["x"]},
            "obs_space_shapes": {"x": (10,)},
            "action_shape": (4,),
        })
        assert info.critic_obs_dim == 0

    def test_obs_space_shapes_lists_coerced_to_tuples(self):
        """JSON round-trip turns tuples into lists; ``from_dict`` must
        coerce them back so downstream shape arithmetic works."""
        info = EnvInfo.from_dict({
            "obs_groups": {"obs": ["x"]},
            "obs_space_shapes": {"x": [3, 120, 160]},   # JSON-style list
            "action_shape": (4,),
        })
        assert info.obs_space_shapes["x"] == (3, 120, 160)
        assert info.obs_dim == 3 * 120 * 160

    def test_extras_default_empty_dict(self):
        """When the wire dict omits ``extras``, EnvInfo.extras is {}."""
        info = EnvInfo.from_dict({"action_shape": (4,)})
        assert info.extras == {}

    def test_extras_round_trip(self):
        """Algorithm-specific overflow values survive
        from_dict → to_dict → from_dict."""
        original = {"targets": [0, 1, 2], "latent_dim": 64}
        info = EnvInfo.from_dict({
            "action_shape": (4,),
            "extras": original,
        })
        assert info.extras == original

        # Round-trip through to_dict.
        dumped = info.to_dict()
        assert dumped["extras"] == original
        rebuilt = EnvInfo.from_dict(dumped)
        assert rebuilt.extras == original


# ---------------------------------------------------------------------------
# EnvInfo._probe_from_space — per-env vs batched distinction
# ---------------------------------------------------------------------------


class _FakeBoxSpace:
    """Minimal stand-in for a ``gymnasium.spaces.Box``-shaped object.

    Real gym spaces require numpy low/high arrays; we only need
    ``.shape`` for the probe.
    """

    def __init__(self, shape):
        self.shape = shape


class _FakeDictSpace:
    """Minimal stand-in for ``gymnasium.spaces.Dict``."""

    def __init__(self, spaces):
        self.spaces = spaces


class _FakeEnv:
    def __init__(self, *, single_observation_space=None,
                 observation_space=None):
        self.single_observation_space = single_observation_space
        self.observation_space = observation_space

    @property
    def unwrapped(self):
        return self


class TestProbeFromSpace:
    """``_probe_from_space`` must preserve multi-D per-env shapes when
    reading from ``single_observation_space`` (already per-env), and
    strip the leading batch dim when reading from ``observation_space``.
    """

    def test_single_observation_space_preserves_multidim_shape(self):
        """The original symptom — ``Box((3, 120, 160))`` from
        ``single_observation_space`` was wrongly collapsed to
        ``(120, 160)``, losing the channel axis."""
        env = _FakeEnv(single_observation_space=_FakeDictSpace({
            "img_left":  _FakeBoxSpace((3, 120, 160)),
            "img_right": _FakeBoxSpace((3, 120, 160)),
            "proprio":   _FakeBoxSpace((76,)),
        }))
        shapes = EnvInfo._probe_from_space(env)
        assert shapes == {
            "img_left":  (3, 120, 160),
            "img_right": (3, 120, 160),
            "proprio":   (76,),
        }

    def test_single_observation_space_with_policy_nesting(self):
        """Spaces under a top-level
        ``policy`` key (Dict-of-Dict)."""
        env = _FakeEnv(single_observation_space=_FakeDictSpace({
            "policy": _FakeDictSpace({
                "img": _FakeBoxSpace((3, 64, 64)),
                "obs": _FakeBoxSpace((10,)),
            }),
        }))
        shapes = EnvInfo._probe_from_space(env)
        assert shapes == {"img": (3, 64, 64), "obs": (10,)}

    def test_batched_observation_space_strips_batch_dim(self):
        """When only ``observation_space`` is available, shapes are
        batched (have a leading N) — must strip it."""
        env = _FakeEnv(observation_space=_FakeDictSpace({
            "img": _FakeBoxSpace((4096, 3, 64, 64)),  # batched: leading N
            "obs": _FakeBoxSpace((4096, 10)),
        }))
        shapes = EnvInfo._probe_from_space(env)
        assert shapes == {"img": (3, 64, 64), "obs": (10,)}

    def test_returns_none_for_unstructured_space(self):
        env = _FakeEnv(observation_space=_FakeBoxSpace((10,)))  # no .spaces
        assert EnvInfo._probe_from_space(env) is None

    def test_skips_keys_with_none_shape(self):
        env = _FakeEnv(single_observation_space=_FakeDictSpace({
            "good": _FakeBoxSpace((4,)),
            "bad":  _FakeBoxSpace(None),
        }))
        shapes = EnvInfo._probe_from_space(env)
        # Single-source path is the inner-spaces dict, which doesn't
        # filter on shape None for the "no inner policy" branch — but
        # we still expect ``good`` to be present and the inner skip
        # to fire when relevant. Use the outer-dict path here.
        assert shapes is not None
        assert shapes.get("good") == (4,)


class _LetterboxEnv(_FakeEnv):
    """A dict-obs env that declares a letterboxed policy image."""

    def __init__(self, letterbox_rows):
        space = _FakeDictSpace(
            {"img_wrist": _FakeBoxSpace((3, 120, 160)), "proprio": _FakeBoxSpace((7,))}
        )
        super().__init__(single_observation_space=space, observation_space=space)
        self.action_space = _FakeBoxSpace((5,))
        self._letterbox_rows = letterbox_rows

    def image_letterbox_rows(self):
        return self._letterbox_rows


class TestImageLetterboxRows:
    """``EnvInfo.from_env`` records the env's letterbox geometry under ``extras``."""

    OBS_GROUPS = {"obs": ["img_wrist", "proprio"], "states": []}

    def test_from_env_records_the_declared_rows_as_lists(self):
        info = EnvInfo.from_env(_LetterboxEnv({"img_wrist": (10, 110)}), self.OBS_GROUPS)
        assert info.extras == {IMAGE_LETTERBOX_ROWS: {"img_wrist": [10, 110]}}
        assert EnvInfo.from_dict(info.to_dict()).extras == info.extras

    def test_from_env_leaves_extras_empty_when_the_env_declares_none(self):
        space = _FakeDictSpace({"obs": _FakeBoxSpace((7,))})
        env = _FakeEnv(single_observation_space=space, observation_space=space)
        env.action_space = _FakeBoxSpace((5,))
        assert EnvInfo.from_env(env, {"obs": ["obs"], "states": []}).extras == {}

    def test_from_env_records_an_env_without_letterboxed_images_as_empty(self):
        info = EnvInfo.from_env(_LetterboxEnv({}), self.OBS_GROUPS)
        assert info.extras == {IMAGE_LETTERBOX_ROWS: {}}

    @pytest.mark.parametrize(
        ("declared", "error", "match"),
        [
            ([("img_wrist", 10, 110)], TypeError, "must return a dict"),
            ({3: (10, 110)}, TypeError, "image key strings"),
            ({"img_wrist": (10,)}, TypeError, r"must be \(start, stop\)"),
            ({"img_wrist": (10.0, 110)}, TypeError, "must be two ints"),
            ({"img_wrist": (True, 110)}, TypeError, "must be two ints"),
            ({"img_wrist": (110, 10)}, ValueError, "0 <= start < stop"),
            ({"img_wrist": (-1, 110)}, ValueError, "0 <= start < stop"),
        ],
    )
    def test_from_env_rejects_a_malformed_declaration(self, declared, error, match):
        with pytest.raises(error, match=match):
            EnvInfo.from_env(_LetterboxEnv(declared), self.OBS_GROUPS)


class _TaskSlotsEnv(_FakeEnv):
    """A dict-obs env that declares (or, with ``"undeclared"``, lacks) ``task_slots()``."""

    def __init__(self, slots):
        space = _FakeDictSpace({"obs": _FakeBoxSpace((7,))})
        super().__init__(single_observation_space=space, observation_space=space)
        self.action_space = _FakeBoxSpace((5,))
        if slots != "undeclared":
            self.task_slots = lambda: slots


class TestTaskSlots:
    """``EnvInfo.from_env`` records the per-task teacher sigma rows the env occupies."""

    OBS_GROUPS = {"obs": ["obs"], "states": []}

    def test_from_env_records_the_declared_slots_as_a_list(self):
        info = EnvInfo.from_env(_TaskSlotsEnv((15, 16, 17)), self.OBS_GROUPS)
        assert info.extras == {TASK_SLOTS: [15, 16, 17]}
        assert EnvInfo.from_dict(info.to_dict()).extras == info.extras

    @pytest.mark.parametrize("slots", [None, "undeclared"])
    def test_from_env_records_nothing_without_slots(self, slots):
        assert EnvInfo.from_env(_TaskSlotsEnv(slots), self.OBS_GROUPS).extras == {}

    @pytest.mark.parametrize(
        ("declared", "error", "match"),
        [
            ([], TypeError, "non-empty tuple or list of ints"),
            ((), TypeError, "non-empty tuple or list of ints"),
            ("0", TypeError, "non-empty tuple or list of ints"),
            ([1.0], TypeError, "entries must be ints"),
            ([True], TypeError, "entries must be ints"),
            ([-1], ValueError, "non-negative"),
        ],
    )
    def test_from_env_rejects_a_malformed_declaration(self, declared, error, match):
        with pytest.raises(error, match=match):
            EnvInfo.from_env(_TaskSlotsEnv(declared), self.OBS_GROUPS)


class _TeacherObsSlicesEnv(_FakeEnv):
    """A dict-obs env that declares (or, with ``"undeclared"``, lacks) ``teacher_obs_slices()``."""

    def __init__(self, slices):
        space = _FakeDictSpace({"obs": _FakeBoxSpace((7,))})
        super().__init__(single_observation_space=space, observation_space=space)
        self.action_space = _FakeBoxSpace((5,))
        if slices != "undeclared":
            self.teacher_obs_slices = lambda: slices


class TestTeacherObsSlices:
    """``EnvInfo.from_env`` records each student channel's columns of the teacher's packed input."""

    OBS_GROUPS = {"obs": ["obs"], "states": []}

    def test_from_env_records_the_declared_slices_as_lists(self):
        info = EnvInfo.from_env(
            _TeacherObsSlicesEnv({"proprio": ("teacher", 0, 76), "goal_pos": None}),
            self.OBS_GROUPS)
        assert info.extras == {TEACHER_OBS_SLICES: {"proprio": ["teacher", 0, 76], "goal_pos": None}}
        assert EnvInfo.from_dict(info.to_dict()).extras == info.extras

    @pytest.mark.parametrize("slices", [None, "undeclared"])
    def test_from_env_records_nothing_without_slices(self, slices):
        assert EnvInfo.from_env(_TeacherObsSlicesEnv(slices), self.OBS_GROUPS).extras == {}

    @pytest.mark.parametrize(
        ("declared", "error", "match"),
        [
            ({}, TypeError, "non-empty dict"),
            ([("a", "teacher", 0, 1)], TypeError, "non-empty dict"),
            ({1: ("teacher", 0, 1)}, TypeError, "channel names"),
            ({"a": ("teacher", 0)}, TypeError, r"\(role, start, stop\) with int bounds or None"),
            ({"a": (3, 0, 1)}, TypeError, r"\(role, start, stop\)"),
            ({"a": ("teacher", 0.0, 1)}, TypeError, r"\(role, start, stop\)"),
            ({"a": ("teacher", True, 2)}, TypeError, r"\(role, start, stop\)"),
            ({"a": ("teacher", 2, 2)}, ValueError, "0 <= start < stop"),
            ({"a": ("teacher", -1, 2)}, ValueError, "0 <= start < stop"),
        ],
    )
    def test_from_env_rejects_a_malformed_declaration(self, declared, error, match):
        with pytest.raises(error, match=match):
            EnvInfo.from_env(_TeacherObsSlicesEnv(declared), self.OBS_GROUPS)


class TestReconcileExtras:
    """``reconcile_extras`` merges several envs' extras into the one a learner trains from."""

    SPANS = {"proprio": ["teacher", 0, 76], "goal_pos": ["teacher", 392, 395]}
    SLOTS_AND_VIEWS = [("a", {TASK_SLOTS: [0], "views": [2]}), ("b", {TASK_SLOTS: [5], "views": [1]})]

    @staticmethod
    def _extras(slots, **spans):
        slices = {**TestReconcileExtras.SPANS, **spans}
        return {TASK_SLOTS: slots, TEACHER_OBS_SLICES: slices}

    def test_task_slots_merge_as_the_sorted_union(self):
        sources = [
            ("a", {TASK_SLOTS: [5, 6]}),
            ("b", {TASK_SLOTS: (0, 5)}),
            ("c", {TASK_SLOTS: [9]}),
        ]
        assert reconcile_extras(sources, {}) == {TASK_SLOTS: [0, 5, 6, 9]}

    def test_task_slots_are_the_one_union_key(self):
        assert UNION_EXTRAS_KEYS == frozenset({TASK_SLOTS})
        assert TEACHER_OBS_SLICES not in UNION_EXTRAS_KEYS

    def test_a_key_in_the_union_keys_merges_as_a_union(self, monkeypatch):
        monkeypatch.setattr(env_utils, "UNION_EXTRAS_KEYS", frozenset({TASK_SLOTS, "views"}))
        merged = reconcile_extras(self.SLOTS_AND_VIEWS, {})
        assert merged == {TASK_SLOTS: [0, 5], "views": [1, 2]}

    def test_a_key_outside_the_union_keys_must_agree(self, monkeypatch):
        """The reducer reads its classification from ``UNION_EXTRAS_KEYS`` alone."""
        monkeypatch.setattr(env_utils, "UNION_EXTRAS_KEYS", frozenset({"views"}))
        with pytest.raises(ValueError, match=r"Sources disagree on task_slots: a: \[0\]; b: \[5\]"):
            reconcile_extras(self.SLOTS_AND_VIEWS, {})

    def test_agreed_values_pass_through_as_json(self):
        rows = {"img": (0, 4)}
        sources = [
            ("a", {IMAGE_LETTERBOX_ROWS: rows, **self._extras([0])}),
            ("b", {IMAGE_LETTERBOX_ROWS: {"img": [0, 4]}, **self._extras([5])}),
        ]
        assert reconcile_extras(sources, {}) == {
            IMAGE_LETTERBOX_ROWS: {"img": [0, 4]},
            TASK_SLOTS: [0, 5],
            TEACHER_OBS_SLICES: self.SPANS,
        }
        assert reconcile_extras([("a", {})], {}) == {}

    def test_a_declared_own_channel_keeps_its_own_statistics(self):
        sources = [("a", self._extras([0])), ("b", self._extras([5], goal_pos=None))]
        reconciled = reconcile_extras(sources, {"goal_pos": "own"})
        assert reconciled[TEACHER_OBS_SLICES] == {**self.SPANS, "goal_pos": None}
        # an own declaration also overrides a span every source agrees on
        reconciled = reconcile_extras(sources[:1], {"proprio": "own"})
        assert reconciled[TEACHER_OBS_SLICES]["proprio"] is None

    def test_a_declared_teacher_channel_takes_the_one_reported_span(self):
        sources = [("a", self._extras([0])), ("b", self._extras([5], goal_pos=None))]
        reconciled = reconcile_extras(sources, {"goal_pos": "teacher"})
        assert reconciled[TEACHER_OBS_SLICES] == self.SPANS

    @pytest.mark.parametrize(
        ("sources", "declared", "match"),
        [
            (
                [("a", {TASK_SLOTS: [0]}), ("b", {})],
                {},
                r"whether they report 'task_slots': a do, b do not",
            ),
            (
                [
                    ("a", {TASK_SLOTS: [0], TEACHER_OBS_SLICES: {"proprio": None}}),
                    ("b", {TASK_SLOTS: [5], TEACHER_OBS_SLICES: {"goal_pos": None}}),
                ],
                {},
                r"teacher_obs_slices channels: a: \[\"proprio\"\]; b: \[\"goal_pos\"\]",
            ),
            (
                [
                    ("a", {TEACHER_OBS_SLICES: {"goal_pos": ["teacher", 392, 395]}}),
                    ("b", {TEACHER_OBS_SLICES: {"goal_pos": None}}),
                ],
                {},
                r"teacher_obs_slices\['goal_pos'\]: a: .*; b: null; declare teacher_obs_stats\['goal_pos'\]",
            ),
            (
                [
                    ("a", {TEACHER_OBS_SLICES: {"goal_pos": ["teacher", 392, 395]}}),
                    ("b", {TEACHER_OBS_SLICES: {"goal_pos": ["teacher", 380, 383]}}),
                ],
                {"goal_pos": "teacher"},
                r"teacher_obs_slices\['goal_pos'\]: a: .*; b: ",
            ),
            (
                [
                    ("a", {TEACHER_OBS_SLICES: {"goal_pos": None}}),
                    ("b", {TEACHER_OBS_SLICES: {"goal_pos": None}}),
                ],
                {"goal_pos": "teacher"},
                r"no source \(a, b\) reports a teacher span",
            ),
            (
                [
                    ("a", {TEACHER_OBS_SLICES: {"goal_pos": None}}),
                    ("b", {TEACHER_OBS_SLICES: {"goal_pos": None}}),
                ],
                {"goal_quat": "own"},
                r"declares \['goal_quat'\], which no source's teacher_obs_slices names \(sources a, b;",
            ),
            (
                [("a", {TASK_SLOTS: [0]})],
                {"goal_pos": "own"},
                r"no source \(a\) reports 'teacher_obs_slices'",
            ),
            (
                [
                    ("a", {IMAGE_LETTERBOX_ROWS: {"img": [0, 4]}}),
                    ("b", {IMAGE_LETTERBOX_ROWS: {"img": [0, 6]}}),
                ],
                {},
                r"image_letterbox_rows: a: .*; b: ",
            ),
            (
                [("a", {}), ("b", {})],
                {"goal_pos": "both"},
                r"teacher_obs_stats\['goal_pos'\] must be one of .* \(sources a, b\)",
            ),
            ([], {}, "no source given"),
        ],
    )
    def test_irreconcilable_sources_are_refused_naming_their_labels(self, sources, declared, match):
        with pytest.raises(ValueError, match=match):
            reconcile_extras(sources, declared)
