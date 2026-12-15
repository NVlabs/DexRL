"""``DEXRL_PG_TIMEOUT_S`` reaches ``init_process_group`` on both backends.

dex-scale plumbs ``ExperimentConfig.pg_timeout`` into this variable. Failure
this pins: fast ranks killed by the default store timeout while slow nodes are
still building envs, because the value never reached the process group. Unset
must leave PyTorch's own per-backend default alone.
"""
from __future__ import annotations

from datetime import timedelta

import pytest


def _init_kwargs(monkeypatch, backend, pg_timeout_s):
    import torch
    import torch.distributed as dist
    from dex_rl.utils.distributed import DistributedContext

    seen = {}
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "init_process_group", lambda *a, **k: seen.update(k, backend=a[0]))
    monkeypatch.setattr(torch.cuda, "set_device", lambda *_: None)
    if backend == "gloo":
        monkeypatch.setenv("DEX_RL_LOCAL", "1")
    else:
        monkeypatch.delenv("DEX_RL_LOCAL", raising=False)
    if pg_timeout_s is None:
        monkeypatch.delenv("DEXRL_PG_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("DEXRL_PG_TIMEOUT_S", pg_timeout_s)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    DistributedContext.from_env(device="cuda:0")
    assert seen["backend"] == backend
    return seen


@pytest.mark.parametrize("backend", ["gloo", "nccl"])
def test_pg_timeout_env_reaches_init_process_group(monkeypatch, backend):
    assert _init_kwargs(monkeypatch, backend, "1234.5")["timeout"] == timedelta(seconds=1234.5)


@pytest.mark.parametrize("backend", ["gloo", "nccl"])
@pytest.mark.parametrize("pg_timeout_s", [None, ""])
def test_unset_pg_timeout_keeps_torchs_default(monkeypatch, backend, pg_timeout_s):
    assert "timeout" not in _init_kwargs(monkeypatch, backend, pg_timeout_s)
