"""Tests for the `_include` + sibling-override YAML loader."""

import textwrap
from pathlib import Path

import pytest

from neural_blocks.utils.yaml_load import load_yaml, register_include_scheme


def _write(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(content).lstrip())
    return p


class TestLoadYaml:
    def test_plain_yaml(self, tmp_path):
        p = _write(tmp_path, "a.yaml", "k: 1\nv: hello")
        assert load_yaml(p) == {"k": 1, "v": "hello"}

    def test_include_pulls_in_file(self, tmp_path):
        _write(tmp_path, "preset.yaml", "type: Foo\ndim: 8")
        main = _write(tmp_path, "main.yaml", "_include: preset.yaml")
        assert load_yaml(main) == {"type": "Foo", "dim": 8}

    def test_sibling_keys_override_included(self, tmp_path):
        _write(tmp_path, "preset.yaml", "type: Foo\ndim: 8\nname: orig")
        main = _write(tmp_path, "main.yaml", "_include: preset.yaml\ndim: 16\nextra: 99")
        out = load_yaml(main)
        assert out == {"type": "Foo", "dim": 16, "name": "orig", "extra": 99}

    def test_relative_include_path(self, tmp_path):
        _write(tmp_path, "blocks/p.yaml", "kind: leaf")
        main = _write(tmp_path, "graphs/g.yaml", "_include: ../blocks/p.yaml\nkind: override")
        assert load_yaml(main) == {"kind": "override"}

    def test_nested_include_in_list(self, tmp_path):
        _write(tmp_path, "preset.yaml", "type: A\nval: 1")
        main = _write(tmp_path, "main.yaml", textwrap.dedent("""
            graph:
              - _include: preset.yaml
                val: 99
              - _include: preset.yaml
        """).strip())
        out = load_yaml(main)
        assert out == {"graph": [
            {"type": "A", "val": 99},
            {"type": "A", "val": 1},
        ]}

    def test_recursive_include(self, tmp_path):
        _write(tmp_path, "leaf.yaml", "leaf_val: 42")
        _write(tmp_path, "mid.yaml", "_include: leaf.yaml\nmid_val: 7")
        main = _write(tmp_path, "main.yaml", "_include: mid.yaml")
        assert load_yaml(main) == {"leaf_val": 42, "mid_val": 7}

    def test_include_in_nested_dict(self, tmp_path):
        _write(tmp_path, "inner.yaml", "type: Inner\nflag: true")
        main = _write(tmp_path, "main.yaml", textwrap.dedent("""
            outer:
              _include: inner.yaml
              flag: false
        """).strip())
        out = load_yaml(main)
        assert out == {"outer": {"type": "Inner", "flag": False}}

    def test_include_target_must_be_mapping(self, tmp_path):
        _write(tmp_path, "list.yaml", "- a\n- b")
        main = _write(tmp_path, "main.yaml", "_include: list.yaml")
        with pytest.raises(ValueError, match="must be a mapping"):
            load_yaml(main)


class TestRegisterIncludeScheme:

    def test_custom_scheme_resolves_to_registered_path(self, tmp_path):
        lib_dir = tmp_path / "lib"
        _write(lib_dir, "blocks/lstm.yaml", "type: LSTMBlock\nunits: 128")
        register_include_scheme("testlib", lambda p: lib_dir / p)

        main = _write(tmp_path, "main.yaml", "_include: testlib:blocks/lstm.yaml\nunits: 256")
        out = load_yaml(main)
        assert out == {"type": "LSTMBlock", "units": 256}

    def test_custom_scheme_in_list(self, tmp_path):
        lib_dir = tmp_path / "lib"
        _write(lib_dir, "blocks/mlp.yaml", "type: MLP\ndim: 64")
        register_include_scheme("testlib2", lambda p: lib_dir / p)

        main = _write(tmp_path, "main.yaml", textwrap.dedent("""
            graph:
              - _include: testlib2:blocks/mlp.yaml
                dim: 128
        """).strip())
        out = load_yaml(main)
        assert out == {"graph": [{"type": "MLP", "dim": 128}]}

    def test_unknown_scheme_falls_back_to_relative(self, tmp_path):
        _write(tmp_path, "preset.yaml", "x: 1")
        main = _write(tmp_path, "main.yaml", "_include: preset.yaml")
        assert load_yaml(main) == {"x": 1}

    def test_scheme_without_colon_treated_as_relative(self, tmp_path):
        _write(tmp_path, "nocolon.yaml", "y: 2")
        main = _write(tmp_path, "main.yaml", "_include: nocolon.yaml")
        assert load_yaml(main) == {"y": 2}
