"""Launch scripts must not import a task module before Kit starts.

Isaac Sim 6.0 ships its own USD under ``isaacsim/extscache/omni.usd.libs-*/pxr``
while ``usd-core`` puts a second one in ``site-packages/pxr``. Importing a task
module at module scope binds the site-packages copy, Kit then loads its own, and
the two USD/TBB runtimes abort startup with ``free(): invalid pointer``. The
import has to happen after ``AppLauncher`` returns.
"""

import ast
import sys
from argparse import Namespace
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _module_level_calls(source: str) -> set[str]:
    """Names of functions called from module scope, ignoring function bodies."""
    tree = ast.parse(source)
    called: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for inner in ast.walk(node):
            if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
                called.add(inner.func.id)
    return called


def test_train_does_not_register_the_task_before_kit_starts():
    source = (SCRIPTS / "train.py").read_text()
    assert "register_task" not in _module_level_calls(source), (
        "register_task() runs at module scope, before AppLauncher. It imports the "
        "task module, which pulls in pxr and gives the process two USD runtimes."
    )


def test_train_still_registers_the_task_somewhere():
    """The import has to move, not disappear — without it ``gym.make`` raises
    ``NameNotFound`` for any task outside ``isaaclab_tasks.direct.*``."""
    source = (SCRIPTS / "train.py").read_text()
    assert "register_task(" in source


@pytest.mark.parametrize("script", ["train.py"])
def test_app_launcher_is_constructed_at_module_scope(script):
    """Kit must start during module execution: the imports below it — torch, the
    dex_rl algos, the env helpers — all assume a live SimulationApp."""
    source = (SCRIPTS / script).read_text()
    assert "AppLauncher" in _module_level_calls(source)


@pytest.mark.parametrize("script", ["train.py", "play.py"])
@pytest.mark.parametrize("viewer", ["none", "newton", "invalid_viewer"])
def test_final_env_receives_launcher_selection_before_construction(
    monkeypatch: pytest.MonkeyPatch,
    script: str,
    viewer: str,
) -> None:
    """Execute the script's env-construction block without booting Kit or training."""
    app = pytest.importorskip("isaaclab.app")
    import gymnasium as gym
    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import NewtonCfg

    from dex_rl.utils import env as env_module
    from dex_rl.utils.dex_rl_cfg import apply_overrides, merge_task_overrides

    for name in ("LIVESTREAM", "XR", "ENABLE_CAMERAS"):
        monkeypatch.setenv(name, "0")
    cfg = SimpleNamespace(sim=SimulationCfg(physics=NewtonCfg(), device="cpu"))
    cfg.sim.physics.solver_cfg.iterations = 7
    groups = {"obs": ["policy"]}

    def finalize(obs_groups: dict[str, list[str]]) -> None:
        cfg.obs_groups = obs_groups
        # Finalization may rebuild the sim cfg, and a rebuilt one holds no launcher selection:
        # launch validation must follow it. ``replace`` would carry the selection across.
        cfg.sim = SimulationCfg(physics=cfg.sim.physics, device=cfg.sim.device, dt=0.02)

    cfg.finalize = finalize
    exp = SimpleNamespace(
        task="Example-Task",
        device="cpu",
        num_envs=2,
        seed=17,
        task_overrides=[],
        env=None,
        obs_groups=groups,
    )
    args = Namespace(
        device="cpu",
        visualizer=[viewer],
        max_visible_envs=2,
        livestream=0,
        xr=False,
        enable_cameras=False,
        require_kit=True,
    )
    made = []

    def make_env(task: str, *, cfg: SimpleNamespace) -> SimpleNamespace:
        assert task == "Example-Task"
        assert cfg.sim.dt == 0.02
        assert cfg.sim.device == "cpu"
        assert cfg.sim.physics.solver_cfg.iterations == 7
        if viewer == "none":
            assert cfg.sim.visualizer_cfgs == []
        elif viewer == "newton":
            assert len(cfg.sim.visualizer_cfgs) == 1
            assert cfg.sim.visualizer_cfgs[0].backend.__class__.__name__ == "NewtonGLBackendCfg"
            assert cfg.sim.visualizer_cfgs[0].max_visible_envs == 2
        else:
            pytest.fail("Invalid viewer reached environment construction")
        made.append(cfg)
        return SimpleNamespace(unwrapped=SimpleNamespace(cfg=cfg))

    monkeypatch.setattr(gym, "make", make_env)
    monkeypatch.setitem(sys.modules, "isaaclab_tasks", ModuleType("isaaclab_tasks"))
    monkeypatch.setattr(env_module, "parse_isaac_env_cfg", lambda *a, **kw: cfg)
    monkeypatch.setattr(env_module, "_print_engine", lambda env: None)
    tree = ast.parse((SCRIPTS / script).read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    if script == "train.py":
        block = [
            node
            for node in main.body
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "make_isaac_env"
        ]
        assert len(block) == 1
    else:
        start = next(
            i
            for i, node in enumerate(main.body)
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "env_cfg"
        )
        end = next(
            i
            for i, node in enumerate(main.body)
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "env"
        )
        block = main.body[start : end + 1]
    namespace = dict(
        exp=exp,
        extra_args=[],
        args_cli=args,
        partial=partial,
        validate_launch=app.validate_launch,
        make_isaac_env=env_module.make_isaac_env,
        parse_isaac_env_cfg=env_module.parse_isaac_env_cfg,
        task_id=exp.task,
        device="cpu",
        num_envs=2,
        run_cfg={},
        task_tokens=[],
        merge_task_overrides=merge_task_overrides,
        apply_env_block=env_module.apply_env_block,
        apply_overrides=apply_overrides,
        obs_groups=groups,
        gym=gym,
    )
    code = compile(ast.Module(body=block, type_ignores=[]), str(SCRIPTS / script), "exec")
    if viewer == "invalid_viewer":
        with pytest.raises(ValueError, match="invalid_viewer"):
            exec(code, namespace)
        assert made == []
    else:
        exec(code, namespace)
        assert made == [cfg]
