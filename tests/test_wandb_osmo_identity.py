"""W&B run identity follows the OSMO submission identity."""

from __future__ import annotations

import re
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest


class _FakeWandb(ModuleType):
    def __init__(self) -> None:
        super().__init__("wandb")
        self.init = MagicMock()
        self.define_metric = MagicMock()
        self.run = None


def _fake_wandb(monkeypatch: pytest.MonkeyPatch) -> _FakeWandb:
    wandb = _FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    return wandb


def test_osmo_workflow_id_takes_precedence_for_wandb_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dex_rl.utils.logger import WandbLogger

    workflow_id = "training-workflow-20260730-2"
    monkeypatch.setenv("OSMO_WORKFLOW_ID", workflow_id)
    wandb = _fake_wandb(monkeypatch)

    WandbLogger(
        project="dex_rl",
        entity="nvidia",
        name="caller-supplied-name",
    )

    kwargs = wandb.init.call_args.kwargs
    assert kwargs["name"] == workflow_id
    assert kwargs["id"] == workflow_id
    assert kwargs["resume"] == "allow"


def test_local_timestamped_name_is_preserved_without_forcing_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dex_rl.utils.logger import WandbLogger

    monkeypatch.delenv("OSMO_WORKFLOW_ID", raising=False)
    wandb = _fake_wandb(monkeypatch)
    run_name = "feature_test_20260730_190000_deadbee"

    WandbLogger(project="dex_rl", name=run_name)

    kwargs = wandb.init.call_args.kwargs
    assert kwargs["name"] == run_name
    assert "id" not in kwargs
    assert "resume" not in kwargs


def test_local_unstamped_name_keeps_wall_clock_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dex_rl.utils.logger import WandbLogger

    monkeypatch.delenv("OSMO_WORKFLOW_ID", raising=False)
    wandb = _fake_wandb(monkeypatch)

    WandbLogger(project="dex_rl", name="local-run")

    kwargs = wandb.init.call_args.kwargs
    assert re.fullmatch(r"local-run_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", kwargs["name"])
    assert "id" not in kwargs
    assert "resume" not in kwargs


def test_explicit_run_id_owns_identity_over_the_workflow_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dex_rl.utils.logger import WandbLogger

    monkeypatch.setenv("OSMO_WORKFLOW_ID", "workflow-1")
    wandb = _fake_wandb(monkeypatch)

    WandbLogger(project="dex_rl", name="caller-supplied-name",
                run_id="workflow-1-bc")

    kwargs = wandb.init.call_args.kwargs
    # id == name, so several runs inside one OSMO task stay distinct and the
    # UI name can never drift from the id a consumer resolves by.
    assert kwargs["id"] == kwargs["name"] == "workflow-1-bc"
    assert kwargs["resume"] == "allow"


def test_explicit_run_id_outside_osmo_is_the_name_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dex_rl.utils.logger import WandbLogger

    monkeypatch.delenv("OSMO_WORKFLOW_ID", raising=False)
    wandb = _fake_wandb(monkeypatch)

    WandbLogger(project="dex_rl", name="local-run", run_id="local-run-ppo")

    kwargs = wandb.init.call_args.kwargs
    assert kwargs["id"] == kwargs["name"] == "local-run-ppo"
    assert kwargs["resume"] == "allow"


def test_wandb_config_reads_run_id_and_tags_from_args() -> None:
    from types import SimpleNamespace

    from dex_rl.utils.logger import WandbConfig, parse_wandb_tags

    args = SimpleNamespace(wandb_enabled=True, wandb_project="p",
                           wandb_run_id="X-ppo", wandb_group="X",
                           wandb_tags="[adept, rs,fmb]")
    cfg = WandbConfig.from_args(args, {"tags": ["from-yaml"]})
    assert cfg.run_id == "X-ppo"
    assert cfg.group == "X"
    # The bracketed form is how the launcher renders a recipe list.
    assert cfg.tags == ["adept", "rs", "fmb"]

    yaml_only = WandbConfig.from_args(SimpleNamespace(wandb_enabled=True),
                                      {"tags": ["from-yaml"]})
    assert yaml_only.tags == ["from-yaml"]
    assert yaml_only.run_id is None
    assert parse_wandb_tags("a,b") == ["a", "b"]
    assert parse_wandb_tags(None) is None
    # An explicit empty flag clears YAML tags instead of falling back to them.
    assert parse_wandb_tags("") == []
    assert parse_wandb_tags("[]") == []
    cleared = WandbConfig.from_args(SimpleNamespace(wandb_enabled=True, wandb_tags="[]"),
                                    {"tags": ["from-yaml"]})
    assert cleared.tags == []


def test_wandb_config_rejects_run_id_in_yaml() -> None:
    from types import SimpleNamespace

    from dex_rl.utils.logger import WandbConfig

    with pytest.raises(ValueError, match="per-invocation"):
        WandbConfig.from_args(SimpleNamespace(wandb_enabled=True), {"run_id": "shared"})


def test_wandb_config_rejects_run_id_with_an_explicit_run_name() -> None:
    from types import SimpleNamespace

    from dex_rl.utils.logger import WandbConfig

    with pytest.raises(ValueError, match="wandb_run_name"):
        WandbConfig.from_args(
            SimpleNamespace(wandb_enabled=True, wandb_run_id="X-ppo", wandb_run_name="mine"))
    # A YAML run_name is a default the id may override; only the explicit pair clashes.
    cfg = WandbConfig.from_args(SimpleNamespace(wandb_enabled=True, wandb_run_id="X-ppo"),
                                {"run_name": "from-yaml"})
    assert cfg.run_id == "X-ppo" and cfg.run_name == "from-yaml"


def test_parse_wandb_tags_is_strict() -> None:
    from dex_rl.utils.logger import parse_wandb_tags

    assert parse_wandb_tags("[a, b]") == ["a", "b"]
    assert parse_wandb_tags("[]") == []
    assert parse_wandb_tags("  ") == []
    for malformed in ("['a','b']", "team[a]", "a,,b", "a,", '"a",b'):
        with pytest.raises(ValueError, match="cannot parse"):
            parse_wandb_tags(malformed)


def test_make_loggers_threads_run_id_and_tags_into_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import dex_rl.utils.logger as logger_mod
    from dex_rl.utils.logger import (
        PrintConfig,
        TensorboardConfig,
        WandbConfig,
        make_loggers,
    )

    monkeypatch.delenv("OSMO_WORKFLOW_ID", raising=False)
    monkeypatch.setattr(logger_mod, "build_wandb_run_config", lambda exp, sections=None: {})
    exp = SimpleNamespace(num_updates=3, experiment_name="chain_ppo", num_envs=4096)
    dist_ctx = SimpleNamespace(is_rank0=True, world_size=1)

    for cli_tags, expected_tags in (("[a,b]", ["a", "b"]), ("[]", [])):
        wandb = _fake_wandb(monkeypatch)
        wandb_cfg = WandbConfig.from_args(
            SimpleNamespace(wandb_enabled=True, wandb_project="p",
                            wandb_run_id="X-ppo", wandb_tags=cli_tags),
            {"tags": ["from-yaml"]})
        make_loggers(exp, "run_dir", dist_ctx, print_cfg=PrintConfig(enabled=False),
                     tb_cfg=TensorboardConfig(enabled=False), wandb_cfg=wandb_cfg)
        kwargs = wandb.init.call_args.kwargs
        assert kwargs["id"] == kwargs["name"] == "X-ppo"
        assert kwargs["tags"] == expected_tags
