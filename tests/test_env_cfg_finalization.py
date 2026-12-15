import sys
from types import ModuleType, SimpleNamespace

import pytest

from dex_rl.utils import env as env_module
from dex_rl.utils.env import make_isaac_env


class _FakeEnvCfg:
    sim = SimpleNamespace(physics=SimpleNamespace())   # make_isaac_env names the resolved engine
    def __init__(self):
        self.seed = None
        self.observation_space = 0
        self.objects_dir = "default"
        self.finalized = False

    def finalize(self, obs_groups):
        self.finalized = True
        self.obs_groups = obs_groups

    def to_dict(self):
        return {
            "seed": self.seed,
            "observation_space": self.observation_space,
            "objects_dir": self.objects_dir,
            "finalized": self.finalized,
        }


def test_finalized_env_cfg_callback_runs_before_gym_mutates_config(monkeypatch):
    env_cfg = _FakeEnvCfg()
    exp = _experiment()
    snapshots = []

    def make_env(_task, *, cfg):
        cfg.observation_space = {"runtime": object()}
        return SimpleNamespace(unwrapped=SimpleNamespace(cfg=cfg))

    _install_fake_isaac_modules(monkeypatch, env_cfg, make_env)

    _env, obs_groups = make_isaac_env(
        exp,
        ["env.objects_dir=from-cli"],
        on_env_cfg_finalized=lambda cfg: snapshots.append(cfg.to_dict()),
    )

    assert snapshots == [
        {
            "seed": 17,
            "observation_space": 0,
            "objects_dir": "from-cli",
            "finalized": True,
        }
    ]
    assert obs_groups == {"obs": ["policy"]}
    assert env_cfg.observation_space.keys() == {"runtime"}


def test_make_isaac_env_forwards_render_mode(monkeypatch):
    env_cfg = _FakeEnvCfg()
    exp = _experiment()
    make_calls = []

    def make_env(_task, *, cfg, render_mode):
        make_calls.append((cfg, render_mode))
        return SimpleNamespace(unwrapped=SimpleNamespace(cfg=cfg))

    _install_fake_isaac_modules(monkeypatch, env_cfg, make_env)

    make_isaac_env(exp, render_mode="rgb_array")

    assert make_calls == [(env_cfg, "rgb_array")]


def test_callback_runs_for_env_cfg_without_finalize(monkeypatch):
    """A cfg that has no ``finalize()`` still gets the capture callback: the callback
    is about capturing the declarative cfg before ``gym.make`` mutates it, not about
    graph-built envs."""
    env_cfg = SimpleNamespace(seed=None, objects_dir="default", sim=SimpleNamespace(physics=SimpleNamespace()))
    exp = _experiment()
    seen = []
    make_calls = []

    def make_env(_task, *, cfg):
        make_calls.append(cfg)
        return SimpleNamespace(unwrapped=SimpleNamespace(cfg=cfg))

    _install_fake_isaac_modules(monkeypatch, env_cfg, make_env)

    _env, obs_groups = make_isaac_env(exp, on_env_cfg_finalized=seen.append)

    assert seen == [env_cfg]
    assert env_cfg.objects_dir == "from-agent"
    assert make_calls == [env_cfg]
    assert obs_groups == {"obs": ["policy"]}


@pytest.mark.parametrize(
    "yaml_seed,cli_seed,finalized_seed,expected_seed",
    [(7, None, None, 7), (7, 9, None, 9), (7, 9, 11, 11), (7, 0, None, 0)],
)
def test_runtime_factory_callback_sees_final_seed_before_construction(
    monkeypatch, yaml_seed, cli_seed, finalized_seed, expected_seed
):
    env_cfg = _FakeEnvCfg()
    events = []

    def finalize(obs_groups):
        env_cfg.obs_groups = obs_groups
        if finalized_seed is not None:
            env_cfg.seed = finalized_seed

    env_cfg.finalize = finalize

    def make_env(_task, *, cfg):
        events.append(("make", cfg.seed))
        return SimpleNamespace(unwrapped=SimpleNamespace(cfg=cfg))

    _install_fake_isaac_modules(monkeypatch, env_cfg, make_env)
    monkeypatch.setattr(env_module, "TrainingEnv", lambda env, **kwargs: env)
    env_module.create_isaac_env(
        "Example-Task", "cpu", 4, seed=42,
        env_yaml_block={"seed": yaml_seed},
        env_overrides=[] if cli_seed is None else [f"env.seed={cli_seed}"],
        obs_groups={"obs": ["policy"]},
        on_env_cfg_finalized=lambda cfg: events.append(("finalized", cfg.seed)),
    )

    assert events == [("finalized", expected_seed), ("make", expected_seed)]


def test_runtime_factory_callback_without_finalize_propagates_failure(monkeypatch):
    env_cfg = SimpleNamespace(seed=None, sim=SimpleNamespace(physics=SimpleNamespace()))
    make_calls = []
    _install_fake_isaac_modules(
        monkeypatch, env_cfg, lambda *_args, **_kwargs: make_calls.append(True)
    )

    def refuse(_cfg):
        raise ValueError("seed preparation failed")

    with pytest.raises(ValueError, match="seed preparation failed"):
        env_module.create_isaac_env(
            "Example-Task", "cpu", 4, on_env_cfg_finalized=refuse
        )

    assert make_calls == []


@pytest.mark.parametrize("callback", [None, lambda _cfg: None], ids=["no-callback", "callback"])
def test_finalize_env_cfg_without_obs_groups_raises(monkeypatch, callback):
    env_cfg = _FakeEnvCfg()
    exp = _experiment()
    exp.obs_groups = None
    make_calls = []
    monkeypatch.setattr(env_module, "load_obs_groups", lambda _task: None)
    _install_fake_isaac_modules(
        monkeypatch,
        env_cfg,
        lambda *_args, **_kwargs: make_calls.append(True),
    )

    with pytest.raises(RuntimeError, match="requires non-empty obs_groups"):
        make_isaac_env(exp, on_env_cfg_finalized=callback)

    assert make_calls == []
    assert env_cfg.finalized is False


def _experiment():
    return SimpleNamespace(
        task="Example-Task",
        device="cpu",
        num_envs=4,
        seed=17,
        env={"objects_dir": "from-agent"},
        obs_groups={"obs": ["policy"]},
        task_overrides=[],
    )


def _install_fake_isaac_modules(monkeypatch, env_cfg, make_env):
    gym = ModuleType("gymnasium")
    gym.make = make_env
    isaaclab_tasks = ModuleType("isaaclab_tasks")
    isaaclab_tasks_utils = ModuleType("isaaclab_tasks.utils")
    isaaclab_tasks_utils.parse_env_cfg = lambda *args, **kwargs: env_cfg
    isaaclab_tasks.utils = isaaclab_tasks_utils

    monkeypatch.setitem(sys.modules, "gymnasium", gym)
    monkeypatch.setitem(sys.modules, "isaaclab_tasks", isaaclab_tasks)
    monkeypatch.setitem(sys.modules, "isaaclab_tasks.utils", isaaclab_tasks_utils)
