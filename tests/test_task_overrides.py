"""Bare ``key=value`` tokens belong to the task's own config parser (Isaac Lab's
``physics=NAME`` / ``renderer=NAME``): dex-rl records them as ``task_overrides`` and
hands them to ``parse_env_cfg(overrides=)`` unchanged. ``env.*`` tokens are recorded in
the ``env`` block and applied to the env cfg as dotted leaf paths."""

from __future__ import annotations

import inspect
import sys
import types
from types import SimpleNamespace

import pytest

from dex_rl.config import TrainingRunConfig
from dex_rl.utils import env as env_module
from dex_rl.utils.checkpoint import load_run_config_for_resume
from dex_rl.utils.dex_rl_cfg import (
    TASK_OVERRIDES_KEY,
    apply_dex_rl_overrides,
    check_task_overrides,
    flatten_env_block,
    merge_task_overrides,
    task_override_tokens,
    unknown_overrides,
)
from dex_rl.utils.env import apply_env_block, parse_isaac_env_cfg


def _ppo_shaped():
    return {"algorithm": "ppo", "algo_cfg": {"gamma": 0.99}, "policy": {}, "rollout_horizon": 16}


# ── routing in the override channel ─────────────────────────────────────────────


def test_bare_tokens_dex_rl_does_not_own_are_task_overrides():
    cfg = _ppo_shaped()
    apply_dex_rl_overrides(
        cfg, ["physics=newton_mjwarp", "rollout_horizon=8", "renderer=isaacsim_rtx", "physics=physx"])
    assert cfg[TASK_OVERRIDES_KEY] == ["physics=physx", "renderer=isaacsim_rtx"]  # last wins per key, first position kept
    assert cfg["rollout_horizon"] == 8 and "physics" not in cfg and "renderer" not in cfg


def test_a_yaml_spelled_list_is_kept_and_a_cli_token_replaces_its_key():
    cfg = {**_ppo_shaped(), TASK_OVERRIDES_KEY: ["physics=newton_mjwarp", "renderer=newton_renderer"]}
    apply_dex_rl_overrides(cfg, ["physics=physx"])
    assert cfg[TASK_OVERRIDES_KEY] == ["physics=physx", "renderer=newton_renderer"]


def test_a_bare_token_naming_a_section_is_still_refused():
    assert unknown_overrides(_ppo_shaped(), ["algo_cfg=1"]) == ["algo_cfg=1"]
    assert unknown_overrides(_ppo_shaped(), ["physics=physx", "bogus.x=1"]) == ["bogus.x=1"]


def test_the_run_config_records_the_tokens_and_a_reload_reads_them_back():
    cfg = _ppo_shaped()
    apply_dex_rl_overrides(cfg, ["physics=physx"])
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg, task_id="Isaac-Test-v0", algorithm="ppo", num_envs=1, device="cpu", seed=0)
    assert exp.task_overrides == ["physics=physx"]
    snapshot = exp.to_dict()
    assert snapshot["task_overrides"] == ["physics=physx"]
    assert TrainingRunConfig.from_yaml_dict(snapshot).task_overrides == ["physics=physx"]


# ── env block: recorded and applied as leaf paths ────────────────────────────────


def test_env_tokens_are_recorded_without_an_env_block_and_flatten_to_leaf_paths():
    cfg = _ppo_shaped()
    apply_dex_rl_overrides(cfg, ["env.robot.joint_ordering=physx", "env.episode_length_s=20"])
    assert cfg["env"] == {"robot": {"joint_ordering": "physx"}, "episode_length_s": 20}
    assert flatten_env_block(cfg["env"]) == {"robot.joint_ordering": "physx", "episode_length_s": 20}


def test_an_empty_or_absent_env_block_is_no_leaf_and_a_nested_empty_block_fails_loud():
    assert flatten_env_block({}) == flatten_env_block(None) == {}
    cfg = SimpleNamespace(robot=SimpleNamespace(joint_ordering=None))
    before = dict(vars(cfg))
    apply_env_block(cfg, None)
    apply_env_block(cfg, {})
    assert vars(cfg) == before
    with pytest.raises(ValueError, match="'robot' is an empty mapping"):
        flatten_env_block({"robot": {}})
    exp = TrainingRunConfig(algo_cfg={"gamma": 0.99}, algorithm="ppo", task="Isaac-Test-v0", num_envs=1)
    exp.adopt_recorded({})
    assert exp.env is None and exp.task_overrides == []


def test_task_overrides_must_be_a_list_of_key_value_strings():
    with pytest.raises(ValueError, match="task_overrides must be a list"):
        apply_dex_rl_overrides({**_ppo_shaped(), TASK_OVERRIDES_KEY: "physics=physx"}, [])
    with pytest.raises(ValueError, match="'newton_mjwarp' is not a 'key=value' token"):
        check_task_overrides(["newton_mjwarp"])
    with pytest.raises(ValueError, match="task_overrides"):
        TrainingRunConfig.from_dex_rl_cfg({**_ppo_shaped(), TASK_OVERRIDES_KEY: "physics=physx"},
                                          task_id="Isaac-Test-v0", algorithm="ppo", num_envs=1, device="cpu")
    exp = TrainingRunConfig(algo_cfg={"gamma": 0.99}, algorithm="ppo", task="Isaac-Test-v0", num_envs=1)
    with pytest.raises(ValueError, match="recorded task_overrides"):
        exp.adopt_recorded({"task_overrides": "physics=physx"})


def test_resume_requires_the_recorded_run_config(tmp_path):
    ckpt = tmp_path / "run" / "nn" / "last_10.pth"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"")
    with pytest.raises(RuntimeError, match="no recorded run config"):
        load_run_config_for_resume(str(ckpt))
    configs = tmp_path / "run" / "configs"
    configs.mkdir()
    (configs / "dex_rl_exp.yaml").write_text("algorithm: ppo\ntask_overrides: [physics=physx]\nenv:\n  robot:\n    joint_ordering: physx\n")
    recorded = load_run_config_for_resume(str(ckpt))
    assert recorded["task_overrides"] == ["physics=physx"]


def test_apply_env_block_sets_leaves_and_keeps_the_nested_object():
    robot = SimpleNamespace(joint_ordering=None, other=1)
    cfg = SimpleNamespace(robot=robot, episode_length_s=10.0)
    apply_env_block(cfg, {"robot": {"joint_ordering": "physx"}, "episode_length_s": 20.0})
    assert cfg.robot is robot and robot.joint_ordering == "physx" and robot.other == 1
    assert cfg.episode_length_s == 20.0


def test_the_routing_rule_keeps_dex_rl_scalars_and_forwards_the_rest():
    """One rule, used by the override pass and by play: a run-config key or a key the
    config spells is dex-rl's; a section name is refused elsewhere; the rest is the task's."""
    cfg = _ppo_shaped()
    tokens = ["physics=physx", "rollout_horizon=1", "algorithm=ppo", "env.a.b=1", "algo_cfg.lr=1",
              "--flag", "renderer=newton_renderer", "algo_cfg=1"]
    assert task_override_tokens(cfg, tokens) == ["physics=physx", "renderer=newton_renderer"]
    assert merge_task_overrides(["physics=newton_mjwarp", "renderer=x"], None, ["physics=physx"]) == [
        "physics=physx", "renderer=x"]


def test_resume_adopts_the_recorded_tokens_and_env_block_with_this_launch_winning():
    exp = TrainingRunConfig(algo_cfg={"gamma": 0.99}, algorithm="ppo", task="Isaac-Test-v0", num_envs=1,
                            task_overrides=["renderer=newton_renderer"], env={"robot": {"other": 2}})
    exp.adopt_recorded({"task_overrides": ["physics=physx", "renderer=isaacsim_rtx"],
                        "env": {"robot": {"joint_ordering": "physx", "other": 1}}})
    assert exp.task_overrides == ["physics=physx", "renderer=newton_renderer"]
    assert exp.env == {"robot.joint_ordering": "physx", "robot.other": 2}
    exp.adopt_recorded(None)
    assert exp.task_overrides == ["physics=physx", "renderer=newton_renderer"]
    assert exp.env == {"robot.joint_ordering": "physx", "robot.other": 2}


# ── the builders forward to Isaac Lab (fake parse_env_cfg) ───────────────────────


def _fake_isaac_lab(monkeypatch, recorded, *, takes_overrides=True):
    def parse_env_cfg(task_id, device, num_envs, use_fabric=None, overrides=None):
        recorded.append({"task": task_id, "device": device, "num_envs": num_envs,
                         "use_fabric": use_fabric, "overrides": list(overrides or [])})
        return SimpleNamespace(seed=None, sim=SimpleNamespace(physics=SimpleNamespace()),
                               robot=SimpleNamespace(joint_ordering=None, other=None),
                               episode_length_s=None)

    def parse_env_cfg_old(task_id, device, num_envs, use_fabric=None):
        return parse_env_cfg(task_id, device, num_envs, use_fabric)

    utils = types.ModuleType("isaaclab_tasks.utils")
    utils.parse_env_cfg = parse_env_cfg if takes_overrides else parse_env_cfg_old
    pkg = types.ModuleType("isaaclab_tasks")
    pkg.utils = utils
    monkeypatch.setitem(sys.modules, "isaaclab_tasks", pkg)
    monkeypatch.setitem(sys.modules, "isaaclab_tasks.utils", utils)
    import gymnasium as gym

    monkeypatch.setattr(gym, "make", lambda task, cfg, **kw: SimpleNamespace(unwrapped=SimpleNamespace(cfg=cfg)))
    monkeypatch.setattr(env_module, "load_obs_groups", lambda _task: None)
    monkeypatch.setattr(env_module, "TrainingEnv", lambda env, **_kw: env)


def test_make_isaac_env_forwards_the_recorded_tokens_and_flattens_the_env_block(monkeypatch):
    recorded = []
    _fake_isaac_lab(monkeypatch, recorded)
    exp = SimpleNamespace(task="Fake-Task", device="cpu", num_envs=8, seed=3, obs_groups=None,
                          env={"robot": {"joint_ordering": "physx"}}, task_overrides=["physics=physx"])
    env, _ = env_module.make_isaac_env(exp, ["env.episode_length_s=20", "renderer=isaacsim_rtx"])
    # A bare CLI token is recorded by from_args, not re-read here.
    assert recorded == [{"task": "Fake-Task", "device": "cpu", "num_envs": 8, "use_fabric": None,
                         "overrides": ["physics=physx"]}]
    cfg = env.unwrapped.cfg
    assert cfg.robot.joint_ordering == "physx" and cfg.episode_length_s == 20 and cfg.seed == 3


def test_an_empty_list_and_no_env_block_forward_nothing_and_touch_nothing(monkeypatch):
    recorded = []
    _fake_isaac_lab(monkeypatch, recorded)
    exp = SimpleNamespace(task="Fake-Task", device="cpu", num_envs=8, seed=3, obs_groups=None, env=None,
                          task_overrides=[])
    env, _ = env_module.make_isaac_env(exp, [])
    assert recorded[0]["overrides"] == []
    assert "" not in vars(env.unwrapped.cfg)          # an absent env block sets no nameless attribute


def test_create_isaac_env_forwards_only_its_task_overrides_and_ignores_other_tokens(monkeypatch):
    """dex-scale hands its whole override list to ``env_overrides``, bare dex-rl scalars
    included (``rollout_horizon=1``, ``algorithm=ppo``); none of it may reach Isaac Lab.
    The task's share arrives routed, as ``task_overrides``."""
    recorded = []
    _fake_isaac_lab(monkeypatch, recorded)
    env = env_module.create_isaac_env(
        "Fake-Task", "cpu", 4,
        env_overrides=["algorithm=ppo", "rollout_horizon=1", "algo_cfg.seq_length=1", "env.robot.joint_ordering=physx"],
        env_yaml_block={"robot": {"other": 2}}, task_overrides=["physics=newton_mjwarp", "renderer=newton_renderer"],
        obs_groups={"obs": ["policy"]})
    assert recorded[0]["overrides"] == ["physics=newton_mjwarp", "renderer=newton_renderer"]
    assert recorded[0]["use_fabric"] is True
    assert env.unwrapped.cfg.robot.joint_ordering == "physx" and env.unwrapped.cfg.robot.other == 2
    recorded.clear()
    env_module.create_isaac_env("Fake-Task", "cpu", 4, env_overrides=["rollout_horizon=1"], obs_groups={"obs": ["policy"]})
    assert recorded[0]["overrides"] == []


def test_an_isaac_lab_without_the_overrides_surface_is_refused_loudly(monkeypatch):
    recorded = []
    _fake_isaac_lab(monkeypatch, recorded, takes_overrides=False)
    with pytest.raises(RuntimeError, match=r"parse_env_cfg\(overrides=\)"):
        parse_isaac_env_cfg("Fake-Task", "cpu", 4, task_overrides=["physics=physx"])
    parse_isaac_env_cfg("Fake-Task", "cpu", 4)  # nothing selected: the old surface serves
    assert recorded[0]["overrides"] == []


# ── the real Isaac Lab ───────────────────────────────────────────────────────────

il_utils = pytest.importorskip("isaaclab_tasks.utils")
ANT = "Isaac-Ant-Direct"


def _ant_registered() -> bool:
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401

    return ANT in gym.registry


TAKES_OVERRIDES = "overrides" in inspect.signature(il_utils.parse_env_cfg).parameters
needs_typed_overrides = pytest.mark.skipif(
    not TAKES_OVERRIDES,
    reason="installed Isaac Lab lacks parse_env_cfg(overrides=); "
           "test_the_installed_isaac_lab_takes_the_typed_overrides reports the pin")
needs_ant = pytest.mark.skipif(not _ant_registered(), reason="Isaac-Ant-Direct is not registered")


def test_the_installed_isaac_lab_takes_the_typed_overrides():
    """The pin this targets validates ``physics=`` / ``renderer=`` itself; an older one cannot."""
    assert TAKES_OVERRIDES


@needs_ant
def test_nothing_selected_is_isaac_labs_own_parse():
    ours = parse_isaac_env_cfg(ANT, "cpu", 4)
    apply_env_block(ours, None)                      # what the builders do on a YAML without env:
    theirs = il_utils.parse_env_cfg(ANT, device="cpu", num_envs=4)
    assert ours.to_dict() == theirs.to_dict()
    assert "" not in vars(ours)


@needs_ant
@needs_typed_overrides
def test_a_physics_selector_reaches_the_real_task_cfg_and_isaac_lab_validates_names():
    cfg = parse_isaac_env_cfg(ANT, "cpu", 4, task_overrides=["physics=physx"])
    assert type(cfg.sim.physics).__name__ in {"PhysxCfg", "PhysxAutoCfg"}
    with pytest.raises(ValueError, match=r"Unknown preset\(s\): bogus"):
        parse_isaac_env_cfg(ANT, "cpu", 4, task_overrides=["physics=bogus"])


def _articulation_path(cfg) -> list[str]:
    """Where the installed Isaac Lab keeps Ant's ``ArticulationCfg`` (moved under ``scene`` at 1e520e9d)."""
    return ["scene", "robot"] if hasattr(getattr(cfg, "scene", None), "robot") else ["robot"]


@needs_ant
def test_a_recorded_env_block_sets_joint_ordering_without_replacing_the_articulation_cfg():
    cfg = parse_isaac_env_cfg(ANT, "cpu", 4)
    path = _articulation_path(cfg)
    block: dict = {"joint_ordering": "physx", "body_ordering": "physx"}
    for name in reversed(path):
        block = {name: block}
    apply_env_block(cfg, block)
    robot = cfg
    for name in path:
        robot = getattr(robot, name)
    assert type(robot).__name__ == "ArticulationCfg"
    assert (robot.joint_ordering, robot.body_ordering) == ("physx", "physx")
