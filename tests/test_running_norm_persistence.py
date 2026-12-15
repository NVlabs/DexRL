"""Regression tests for RunningNorm's state_dict surface.

Two bugs we hit when the delta-snapshot Welford merge landed:
1. ``_synced_*`` were ``persistent=True`` → leaked into every checkpoint
   and broke loading old (pre-merge) checkpoints under ``strict=True``
   (DAgger teacher loads exploded with "Missing key(s)").
2. After flipping to ``persistent=False``, ``named_buffers()`` still
   includes them — anyone enumerating buffers via ``named_buffers()``
   and pairing with ``load_state_dict(strict=True)`` (e.g. IPC publish)
   sees "Unexpected key(s)" on the receiver.

These tests pin the contract: ``state_dict()`` contains exactly
``{mean, var, count}`` per default ``RunningNorm`` instance, and round-tripping
through ``state_dict`` is lossless.
"""
import pytest
import torch

from dex_rl.utils.running_norm import RunningNorm, RunningNormDict


def test_running_norm_state_dict_excludes_synced_buffers():
    n = RunningNorm((4,), clip=5.0)
    n.update(torch.randn(64, 4))
    keys = set(n.state_dict().keys())
    assert keys == {"mean", "var", "count"}, keys
    # And they really are buffers (not skipped from named_buffers entirely)
    all_buffer_names = {bn for bn, _ in n.named_buffers()}
    assert {"_synced_n", "_synced_sum_x", "_synced_sum_xsq"} <= all_buffer_names


def test_running_norm_dict_state_dict_excludes_synced_buffers():
    d = RunningNormDict({"a": (3,), "b": (2,)}, eps=1e-5, clip=5.0)
    d.update({"a": torch.randn(8, 3), "b": torch.randn(8, 2)})
    keys = set(d.state_dict().keys())
    expected = {f"norms.{k}.{f}" for k in ("a", "b") for f in ("mean", "var", "count")}
    assert keys == expected, keys


def test_running_norm_state_dict_roundtrip_strict():
    src = RunningNorm((4,), clip=5.0)
    src.update(torch.randn(100, 4) + 3.0)
    sd = src.state_dict()
    dst = RunningNorm((4,), clip=5.0)
    # Must NOT raise on strict=True (no Unexpected, no Missing).
    missing, unexpected = dst.load_state_dict(sd, strict=True)
    assert missing == [] and unexpected == []
    assert torch.allclose(dst.mean, src.mean)
    assert torch.allclose(dst.var, src.var)
    assert torch.allclose(dst.count, src.count)


def test_running_norm_loads_pre_merge_state_dict_strict():
    """Old checkpoints saved before the merge work had no ``_synced_*``
    keys. They must still load under ``strict=True`` (DAgger teacher
    cached .pth path)."""
    legacy_sd = {
        "mean":  torch.full((4,), 1.5, dtype=torch.float64),
        "var":   torch.full((4,), 2.0, dtype=torch.float64),
        "count": torch.tensor([42.0], dtype=torch.float64),
    }
    dst = RunningNorm((4,), clip=5.0)
    missing, unexpected = dst.load_state_dict(legacy_sd, strict=True)
    assert missing == [] and unexpected == []
    # Snapshot must be backfilled from the loaded (mean, var, count) —
    # otherwise the first ``merge_across_ranks`` would compute a giant
    # delta and inflate ``count`` after the all-reduce.
    assert torch.allclose(dst._synced_n, dst.count)
    assert torch.allclose(dst._synced_sum_x, dst.mean * dst.count)
    assert torch.allclose(
        dst._synced_sum_xsq, (dst.var + dst.mean * dst.mean) * dst.count)


def test_running_norm_dict_loads_pre_merge_state_dict_strict():
    legacy_sd = {
        "norms.a.mean":  torch.full((3,), 0.5, dtype=torch.float64),
        "norms.a.var":   torch.full((3,), 1.0, dtype=torch.float64),
        "norms.a.count": torch.tensor([10.0], dtype=torch.float64),
    }
    dst = RunningNormDict({"a": (3,)}, eps=1e-5, clip=5.0)
    missing, unexpected = dst.load_state_dict(legacy_sd, strict=True)
    assert missing == [] and unexpected == []
    a = dst.norms["a"]
    assert torch.allclose(a._synced_n, a.count)
    assert torch.allclose(a._synced_sum_x, a.mean * a.count)
