"""neural_blocks imports nothing from dex_rl, so another project can depend on it alone."""

import ast
from pathlib import Path

import neural_blocks

PACKAGE = Path(neural_blocks.__file__).parent

# Calls that import by name: a dex_rl import spelled as a string literal is still one. A dotted
# path that arrives from a config at runtime is the config's choice, not a dependency of the code.
_IMPORT_CALLS = {"import_module", "__import__", "import_object"}


def _imported_roots(source: Path) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(source.read_text(), filename=str(source))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and _call_name(node) in _IMPORT_CALLS:
            arguments = node.args[:1] + [keyword.value for keyword in node.keywords]
            roots.update(
                argument.value.split(".")[0]
                for argument in arguments
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str)
            )
    return roots


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return None


def test_neural_blocks_imports_nothing_from_dex_rl():
    offenders = sorted(
        str(source.relative_to(PACKAGE))
        for source in PACKAGE.rglob("*.py")
        if "dex_rl" in _imported_roots(source)
    )
    assert not offenders, f"neural_blocks must not import dex_rl: {offenders}"
