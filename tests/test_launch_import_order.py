"""Launch scripts must not import a task module before Kit starts.

Isaac Sim 6.0 ships its own USD under ``isaacsim/extscache/omni.usd.libs-*/pxr``
while ``usd-core`` puts a second one in ``site-packages/pxr``. Importing a task
module at module scope binds the site-packages copy, Kit then loads its own, and
the two USD/TBB runtimes abort startup with ``free(): invalid pointer``. The
import has to happen after ``AppLauncher`` returns.
"""

import ast
from pathlib import Path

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
