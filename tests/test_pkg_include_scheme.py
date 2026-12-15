"""Tests for the ``pkg:`` path scheme registered by ``src/dex_rl/__init__.py``."""

from pathlib import Path

import pytest

import dex_rl
from neural_blocks.utils.yaml_load import resolve_path

DEX_RL_PKG_DIR = Path(dex_rl.__file__).parent.resolve()


def test_pkg_scheme_resolves_inside_the_package_dir():
    assert resolve_path("pkg:dex_rl/utils") == DEX_RL_PKG_DIR / "utils"
    assert resolve_path("pkg:dex_rl/utils/image_augmentation.py").is_file()


def test_pkg_scheme_rejects_unknown_package():
    with pytest.raises(ValueError, match="'no_such_package_xyz' is not an importable package"):
        resolve_path("pkg:no_such_package_xyz/assets")


def test_pkg_scheme_rejects_plain_module():
    # ``os`` imports but has no package directory to resolve into.
    with pytest.raises(ValueError, match="'os' is not an importable package"):
        resolve_path("pkg:os/assets")


def test_pkg_scheme_surfaces_a_broken_parent_package(tmp_path, monkeypatch):
    # ``find_spec`` on a dotted name imports the parent; a parent that fails to
    # import must surface that error, not read as an unknown package.
    pkg_dir = tmp_path / "brokenpkg_for_pkg_scheme"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("import not_a_real_dep_xyz\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    with pytest.raises(ValueError, match="importing the parent package of") as excinfo:
        resolve_path("pkg:brokenpkg_for_pkg_scheme.sub/assets")
    assert isinstance(excinfo.value.__cause__, ImportError)
    assert "not_a_real_dep_xyz" in str(excinfo.value.__cause__)


def test_pkg_scheme_rejects_a_dotdot_escape():
    with pytest.raises(
        ValueError, match=r"pkg:dex_rl/\.\./\.\./\.\./\.\./etc: .*inside the 'dex_rl' package"
    ):
        resolve_path("pkg:dex_rl/../../../../etc")


def test_pkg_scheme_rejects_an_absolute_relpath():
    # ``base / "/etc"`` drops the base: an absolute segment would resolve to
    # ``/etc`` outright.
    with pytest.raises(ValueError, match=r"pkg:dex_rl//etc: .*inside the 'dex_rl' package"):
        resolve_path("pkg:dex_rl//etc")
