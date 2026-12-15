"""config_root() reads the source checkout's configs/ and refuses dex_rl outside one."""

import importlib.util
import shutil
from pathlib import Path

import pytest

import dex_rl.config_data

SOURCE = Path(dex_rl.config_data.__file__)


def _config_root(package_dir: Path):
    """config_root of a copy of config_data placed as ``package_dir``/config_data.py."""
    package_dir.mkdir(parents=True, exist_ok=True)
    copy = package_dir / "config_data.py"
    shutil.copy(SOURCE, copy)
    spec = importlib.util.spec_from_file_location("config_data_copy", copy)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.config_root


def test_a_checkout_reads_the_configs_beside_src(tmp_path):
    (tmp_path / "repo" / "configs").mkdir(parents=True)
    root = _config_root(tmp_path / "repo" / "src" / "dex_rl")
    assert root() == tmp_path / "repo" / "configs"


def test_a_checkout_without_configs_is_refused(tmp_path):
    root = _config_root(tmp_path / "repo" / "src" / "dex_rl")
    with pytest.raises(FileNotFoundError, match="which this checkout does not have"):
        root()


def test_an_install_outside_a_checkout_ignores_a_configs_two_levels_up(tmp_path):
    # Installed into <app>/lib/dex_rl, not under src/: <app>/configs is someone else's.
    (tmp_path / "app" / "configs").mkdir(parents=True)
    root = _config_root(tmp_path / "app" / "lib" / "dex_rl")
    with pytest.raises(FileNotFoundError, match="install dex-rl from a checkout"):
        root()
