"""The exploration package is algorithm-agnostic: PPO and the off-policy family build the same
modules, so nothing under ``src/dex_rl/algos/exploration`` imports another algorithm package.

What a module needs from its learner reaches it through the ``IntrinsicRewardModule`` contract
(the bound optimizer step, the per-task diagnostics sink); shared machinery lives in
``dex_rl.core`` and ``dex_rl.utils``. The scan covers every import statement, nested ones
included: a deferred import inside a method is how such a dependency slips in.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "dex_rl" / "algos" / "exploration"
OWN_PACKAGE = "dex_rl.algos.exploration"


def _imported_modules(source: str) -> list[tuple[int, str]]:
    """Every absolute module an ``import`` / ``from ... import`` statement names, with its line."""
    modules: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
            modules.append((node.lineno, node.module))
    return modules


def _another_algorithm_package(module: str) -> bool:
    if module == OWN_PACKAGE or module.startswith(OWN_PACKAGE + "."):
        return False
    return module.startswith("dex_rl.algos.")


def test_exploration_imports_no_other_algorithm_package():
    scanned: set[str] = set()
    offenders: list[str] = []
    for path in sorted(PACKAGE.glob("*.py")):
        scanned.add(path.name)
        for line, module in _imported_modules(path.read_text()):
            if _another_algorithm_package(module):
                offenders.append(f"{path.relative_to(ROOT)}:{line}: {module}")
    assert {"base.py", "rnd.py"} <= scanned, scanned
    assert not offenders, "\n".join(offenders)
