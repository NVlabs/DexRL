"""Task config registration must not depend on the top-level ``configs`` name."""

from __future__ import annotations

import importlib
import importlib.machinery
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "scenario",
    ["namespace", "cached_namespace", "cached", "early_owned", "missing_tree", "overlap"],
)
def test_task_config_registration_isolated(tmp_path: Path, scenario: str) -> None:
    """Use a fresh interpreter so pytest's source-root imports cannot hide shadowing."""
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), scenario, str(tmp_path)],
        cwd=tmp_path,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _probe(scenario: str, workspace: Path) -> None:
    # PEP 660 finders run after PathFinder: a foreign namespace on sys.path
    # therefore wins over an editable distribution's regular configs package.
    sys.path[:] = [p for p in sys.path if Path(p).resolve() not in {REPO, REPO / "src"}]

    class EditablePackages:
        @classmethod
        def find_spec(
            cls,
            fullname: str,
            path: list[str] | None = None,
            target: ModuleType | None = None,
        ) -> importlib.machinery.ModuleSpec | None:
            if fullname in {"dex_rl", "neural_blocks"}:
                return importlib.machinery.PathFinder.find_spec(fullname, [str(REPO / "src")])
            return None

    finder_index = sys.meta_path.index(importlib.machinery.PathFinder) + 1
    sys.meta_path.insert(finder_index, EditablePackages)
    sys.path.insert(0, str(workspace))
    if scenario == "overlap":
        import gymnasium as gym

        from dex_rl import task_configs

        lab = ModuleType("isaaclab_tasks")
        lab.__path__ = []
        sys.modules["isaaclab_tasks"] = lab
        package_root = workspace / "owned_configs"
        for name in ("overlap_a", "overlap_b"):
            package = package_root / name
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("TASK_IDS = ('Overlap-Task',)\n")
            (package / "dex_rl_ppo_cfg.yaml").write_text("algorithm: ppo\n")
        task_configs.__path__.append(str(package_root))
        gym.register("Overlap-Task", entry_point="unused:Overlap", kwargs={"external_setting": 17})
        task_configs.register_task_configs()
        expected = {
            "external_setting": 17,
            "dex_rl_entry_point_cfg": "dex_rl.task_configs.overlap_b:dex_rl_ppo_cfg.yaml",
        }
        assert gym.spec("Overlap-Task").kwargs == expected
        task_configs.register_task_configs()
        assert gym.spec("Overlap-Task").kwargs == expected
        return
    if scenario == "missing_tree":
        from unittest.mock import patch

        import dex_rl

        missing = Path(dex_rl.__file__).resolve().parents[2] / "configs"
        is_dir = Path.is_dir
        with patch.object(Path, "is_dir", lambda path: False if path == missing else is_dir(path)):
            try:
                importlib.import_module("dex_rl.task_configs")
            except FileNotFoundError as exc:
                assert str(missing) in str(exc)
            else:
                raise AssertionError("Missing bundled configuration tree was silently accepted")
        return

    foreign = workspace / "configs"
    foreign.mkdir()
    (foreign / "sentinel.py").write_text("VALUE = 'external config data'\n")
    if scenario == "cached":
        (foreign / "__init__.py").write_text("OWNER = 'external package'\n")

    if scenario == "early_owned":
        importlib.import_module("dex_rl.task_configs")
        assert "isaaclab_tasks" not in sys.modules

    lab = ModuleType("isaaclab_tasks")
    lab.__path__ = []
    sys.modules["isaaclab_tasks"] = lab

    import gymnasium as gym

    foreign_modules = {}
    if scenario in {"cached", "cached_namespace"}:
        importlib.import_module("configs.sentinel")
        foreign_modules = {
            name: (sys.modules[name], dict(vars(sys.modules[name])))
            for name in ("configs", "configs.sentinel")
        }
        foreign_paths = list(sys.modules["configs"].__path__)
    elif scenario == "namespace":
        spec = importlib.util.find_spec("configs")
        assert spec.origin is None
        assert list(spec.submodule_search_locations) == [str(foreign)]

    from dex_rl.utils.launch import register_task

    # First registration happens before Ant exists; the second must retry even
    # though both the helper and config packages are already cached.
    register_task("Isaac-Ant-Direct", task_module="isaaclab_tasks")
    gym.register(
        "Isaac-Ant-Direct",
        entry_point="unused:Ant",
        kwargs={"env_cfg_entry_point": "external:AntCfg", "external_setting": 17},
    )
    gym.register(
        "External-Task",
        entry_point="unused:External",
        kwargs={"dex_rl_entry_point_cfg": "external.configs:policy.yaml"},
    )
    gym.register("IsaacContrib-Reorient-Cube-Shadow-OpenAI-FF-Direct", entry_point="unused:Depth")
    external_configs = {
        "External-Teacher": {"dex_rl_entry_point_cfg": "external.agents:teacher.yaml"},
        "External-Student": {"dex_rl_dagger_entry_point_cfg": "external.agents:student.yaml"},
    }
    for task_id, entries in external_configs.items():
        gym.register(task_id, entry_point="unused:External", kwargs=dict(entries))
    external_spec = gym.spec("External-Task")
    external_kwargs = dict(external_spec.kwargs)
    path_before = list(sys.path)
    register_task("Isaac-Ant-Direct", task_module="isaaclab_tasks")

    kwargs = gym.spec("Isaac-Ant-Direct").kwargs
    assert kwargs["dex_rl_entry_point_cfg"] == "dex_rl.task_configs.ant:dex_rl_ppo_cfg.yaml"
    assert kwargs["env_cfg_entry_point"] == "external:AntCfg"
    assert kwargs["external_setting"] == 17
    assert gym.spec("External-Task") is external_spec
    assert external_spec.kwargs == external_kwargs
    assert gym.spec("IsaacContrib-Reorient-Cube-Shadow-OpenAI-FF-Direct").kwargs[
        "dex_rl_entry_point_cfg"
    ] == "dex_rl.task_configs.shadow_hand_ff:dex_rl_ppo_cfg.yaml"
    registered = dict(kwargs)
    register_task("Isaac-Ant-Direct", task_module="isaaclab_tasks")
    assert gym.spec("Isaac-Ant-Direct").kwargs == registered
    for task_id, entries in external_configs.items():
        assert gym.spec(task_id).kwargs == entries
    assert sys.path == path_before

    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg, resolve_dex_rl_entry_point

    for algorithm in ("ppo", "sac", "td3"):
        expected = REPO / "configs" / "ant" / f"dex_rl_{algorithm}_cfg.yaml"
        assert Path(resolve_dex_rl_entry_point("Isaac-Ant-Direct", algorithm)) == expected
        cfg = load_dex_rl_cfg("Isaac-Ant-Direct", algorithm=algorithm)
        assert cfg["algorithm"] == algorithm
        assert "buffer" in cfg and "graph" in cfg["policy"]

    for name, (module, attributes) in foreign_modules.items():
        assert sys.modules[name] is module
        assert vars(module) == attributes
    if foreign_modules:
        assert list(sys.modules["configs"].__path__) == foreign_paths
    if scenario in {"namespace", "early_owned"}:
        assert "configs" not in sys.modules
    assert importlib.import_module("configs.sentinel").VALUE == "external config data"


if __name__ == "__main__":
    _probe(sys.argv[1], Path(sys.argv[2]))
