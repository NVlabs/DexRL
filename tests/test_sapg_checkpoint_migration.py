"""Offline-only SAPG conversion; runtime loading is intentionally strict."""

import copy
import pytest
import torch

from scripts._migration.convert_sapg_checkpoint import (
    convert_checkpoint,
    convert_config,
    convert_state,
)
from sapg_fixtures import sapg_cfg
from test_sapg import make_algo


def test_config_conversion_is_idempotent_and_preserves_input():
    cfg = sapg_cfg()
    original = copy.deepcopy(cfg)
    assert convert_config(cfg) == cfg
    assert cfg == original
    assert cfg["policy"]["obs_specs"]["sapg_coefficient"]["dtype"] == "int64"
    assert "input_preparation" not in cfg["policy"]


def test_float_tables_convert_once_without_changing_rows():
    algo = make_algo()
    try:
        canonical = algo.policy.state_dict()
        legacy = {
            k.replace(
                ".table.weight",
                ".table.embedding" if "coefficient_embedding" in k else ".table.log_std",
            ): v.clone()
            for k, v in canonical.items()
        }
        legacy["blocks.coefficient_embedding.table.coefficient_ids"] = torch.linspace(50, 0, 32)
        before = {k: v.clone() for k, v in legacy.items()}
        converted = convert_state(legacy)
        algo.policy.load_state_dict(converted, strict=True)
        for k in canonical:
            torch.testing.assert_close(converted[k], canonical[k], rtol=0, atol=0)
        for k in before:
            torch.testing.assert_close(legacy[k], before[k], rtol=0, atol=0)
    finally:
        algo.close()


def test_converter_rejects_conflicting_layouts():
    with pytest.raises(ValueError, match="Conflicting"):
        convert_state({"x.table.weight": torch.ones(1), "x.table.embedding": torch.zeros(1)})


def test_export_preserves_normalizer_statistics_and_refuses_resume():
    algo = make_algo()
    try:
        state = algo.checkpoint_state()
        original = copy.deepcopy(state)
        exported = convert_checkpoint(state)
        assert exported["sapg_export"]["warm_start_only"]
        assert "sapg_contract" not in exported
        with pytest.raises(ValueError, match="contract"):
            algo.restore_checkpoint(exported)
        for k, v in state["policy"].items():
            torch.testing.assert_close(v, original["policy"][k], rtol=0, atol=0)
    finally:
        algo.close()


def test_converter_cli_writes_discoverable_validated_snapshot(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys
    import yaml
    from scripts._migration.convert_sapg_checkpoint import main
    from dex_rl.utils.checkpoint import load_run_config

    algo = make_algo()
    try:
        source = tmp_path / "source.pt"
        torch.save(algo.checkpoint_state(), source)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        config = tmp_path / "config.yaml"
        config.write_text(yaml.safe_dump(sapg_cfg(), sort_keys=False))
        output = tmp_path / "export"
        monkeypatch.setattr(sys, "argv", ["convert", str(source), str(config), str(output)])
        main()
        receipt = json.loads((output / "conversion.json").read_text())
        assert receipt["source_sha256"] == digest
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
        assert load_run_config(str(output / "nn/source.pt"))["pack_policy_obs"]
        with pytest.raises(FileExistsError):
            main()
    finally:
        algo.close()
