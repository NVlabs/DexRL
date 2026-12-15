import logging
import os
import re
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_rl.utils.normalization import RETURN_STD_EPS
from dex_rl.utils.reward_norm import RewardNormalizer


def _from_config(cfg: dict, **kwargs) -> RewardNormalizer:
    """``RewardNormalizer.from_config`` for the extrinsic block, which these tests hold fixed."""
    return RewardNormalizer.from_config(cfg, where="normalization.reward", **kwargs)


def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        RewardNormalizer(1, mode="bogus")


def test_scalar_mode_scales():
    rn = RewardNormalizer(2, mode="scalar", scale=0.1)
    assert torch.allclose(rn.normalize(torch.ones(2)), torch.full((2,), 0.1))


def test_scalar_one_is_identity_object():
    rn = RewardNormalizer(2, mode="scalar", scale=1.0)
    r = torch.randn(2)
    assert rn.normalize(r) is r


def test_non_running_modes_have_no_state():
    for m in ("scalar",):
        rn = RewardNormalizer(2, mode=m)
        assert "G" not in dict(rn.named_buffers())
        assert rn._rms is None


def test_accumulator_recurrence_reset_and_stats():
    rn = RewardNormalizer(1, mode="return_std", gamma=0.9)
    rn.update_stats(torch.tensor([1.0]), torch.tensor([0.0]))
    # The step moves G and the statistics in place: the second and third steps allocate no
    # tensor of the normalizer's own, so every held storage keeps its address.
    held = {name: buffer.data_ptr() for name, buffer in rn.named_buffers()}
    for r, d in [(1.0, 1.0), (1.0, 0.0)]:
        rn.update_stats(torch.tensor([r]), torch.tensor([d]))
    assert {name: buffer.data_ptr() for name, buffer in rn.named_buffers()} == held
    # post-reset accumulators: 1.0 -> 0.0 (done) -> 1.0
    assert abs(rn.G.item() - 1.0) < 1e-9
    assert rn._rms.count.item() == 3
    # pre-reset values folded into stats were [1.0, 1.9, 1.0]; mean = 1.3
    assert abs(rn._rms.mean.item() - 1.3) < 1e-9


#: one steady-state pooled ``return_std`` step on dex-rl develop 2a0f05ef (six envs, the host
#: flag already set by a first step): the two casts, the in-place recurrence on ``G``, the pooled
#: Welford update with its device-side finite guard, the ``G_max`` mark and the in-place reset
DEVELOP_POOLED_STEP_OPS = [
    "aten.detach", "aten._to_copy", "aten.view", "aten.detach", "aten._to_copy", "aten.view",
    "aten.mul_", "aten.add_",
    "aten.unsqueeze", "aten.detach", "aten.view", "aten.mean", "aten.var",
    "aten.abs", "aten.ne", "aten.eq", "aten.mul", "aten.all",
    "aten.abs", "aten.ne", "aten.eq", "aten.mul", "aten.all", "aten.bitwise_and",
    "aten.add", "aten.sub", "aten.reciprocal", "aten.mul", "aten.mul", "aten.add",
    "aten.mul", "aten.mul", "aten.add", "aten.pow", "aten.mul", "aten.mul", "aten.div", "aten.add",
    "aten.div", "aten.where", "aten.copy_", "aten.clamp", "aten.where", "aten.copy_",
    "aten.where", "aten.copy_", "aten.bitwise_not", "aten._to_copy", "aten.add_",
    "aten.abs", "aten.max", "aten.maximum", "aten.copy_",
    "aten.rsub", "aten.mul_",
]


def test_pooled_return_filter_step_launches_develops_kernels():
    """The pooled return filter (the default path's extrinsic ``return_std``) advances in place
    on its ``(num_envs,)`` accumulator with exactly develop's kernels. The statistic it
    leaves is the recurrence from first principles, bit for bit."""
    from dex_rl.utils.running_norm import RunningNorm
    from tests.test_nonfinite_hardening import _op_census

    torch.manual_seed(0)
    rn = RewardNormalizer(6, mode="return_std", gamma=0.99, g_max=10.0)
    stream = [(torch.rand(6), (torch.rand(6) < 0.2).float()) for _ in range(4)]
    rn.update_stats(*stream[0])  # the first step sets the host flag
    assert _op_census(lambda: rn.update_stats(*stream[1])) == DEVELOP_POOLED_STEP_OPS
    for r, d in stream[2:]:
        rn.update_stats(r, d)
    g = torch.zeros(6, dtype=torch.float64)
    reference = RunningNorm((1,), eps=rn.eps, initial_count=0.0)
    for r, d in stream:
        g = g * 0.99 + r.double()
        reference.update(g.unsqueeze(-1))
        g = g * (1.0 - d.double())
    assert torch.equal(rn.G, g)
    assert torch.equal(rn._rms.mean, reference.mean) and torch.equal(rn._rms.var, reference.var)
    assert torch.equal(rn._rms.count, reference.count)


def test_reset_accumulator_preserves_running_statistics():
    normalizer = RewardNormalizer(2, mode="return_std", gamma=0.9)
    normalizer.update_stats(torch.ones(2), torch.zeros(2))
    count = normalizer._rms.count.clone()
    mean = normalizer._rms.mean.clone()

    normalizer.reset_accumulator()

    assert torch.count_nonzero(normalizer.G) == 0
    assert torch.equal(normalizer._rms.count, count)
    assert torch.equal(normalizer._rms.mean, mean)


def test_return_std_divides_by_running_std_no_mean_shift():
    rn = RewardNormalizer(4, mode="return_std", gamma=0.0, g_max=1e9)
    torch.manual_seed(0)
    for _ in range(50):
        rn.update_stats(torch.randn(4) * 3.0 + 5.0, torch.zeros(4))
    r = torch.ones(4)
    std = torch.sqrt(rn._rms.var + rn.eps).to(r.dtype)
    assert torch.allclose(rn.normalize(r), r / std)
    assert (rn.normalize(torch.ones(4)) > 0).all()


def test_return_std_normalize_before_stats_raises():
    # No update_stats() yet ⇒ the running norm's variance is still its 1.0 seed and the
    # divisor a plausible ~1; normalize() must fail loud instead of looking normalized.
    rn = RewardNormalizer(2, mode="return_std", g_max=1e9)
    with pytest.raises(RuntimeError):
        rn.normalize(torch.ones(2))


def test_g_max_floor_caps_denominator():
    rn = RewardNormalizer(1, mode="return_std", gamma=0.0, g_max=10.0)
    for _ in range(20):
        rn.update_stats(torch.tensor([2.0]), torch.tensor([0.0]))
    # constant reward -> var ~ 0; floor = G_max / g_max = 2.0 / 10 = 0.2
    assert abs(rn.normalize(torch.tensor([2.0])).item() - 10.0) < 1e-3


def test_clip_caps_output():
    rn = RewardNormalizer(1, mode="return_std", gamma=0.0, g_max=1e9, clip=1.0)
    for _ in range(20):
        rn.update_stats(torch.tensor([0.01]), torch.tensor([0.0]))
    assert rn.normalize(torch.tensor([100.0])).item() == 1.0


def test_forward_updates_and_normalizes():
    rn = RewardNormalizer(2, mode="scalar", scale=2.0)
    assert torch.allclose(rn.forward(torch.ones(2), torch.zeros(2)), torch.full((2,), 2.0))
    rs = RewardNormalizer(2, mode="return_std", gamma=0.5)
    rs.forward(torch.ones(2), torch.zeros(2))
    assert rs._rms.count.item() == 2


def test_checkpoint_roundtrip():
    rn = RewardNormalizer(3, mode="return_std", gamma=0.9)
    torch.manual_seed(0)
    for _ in range(10):
        rn.update_stats(torch.randn(3), (torch.rand(3) < 0.2).float())
    r = torch.randn(3)
    before = rn.normalize(r).clone()
    rn2 = RewardNormalizer(3, mode="return_std", gamma=0.9)
    rn2.load_state_dict(rn.state_dict())
    assert torch.equal(rn2.G, rn.G)
    assert torch.equal(rn2.G_max, rn.G_max)
    assert torch.allclose(rn2.normalize(r), before)


def test_from_config_inherits_gamma():
    rn = _from_config({"enabled": True, "mode": "return_std", "g_max": 10.0},
                      num_envs=2, gamma=0.97)
    assert rn.mode == "return_std" and rn.gamma == 0.97
    rn2 = _from_config({"enabled": True, "mode": "scalar", "scale": 0.5}, num_envs=2, gamma=0.99)
    assert rn2.mode == "scalar" and rn2.scale == 0.5


def test_from_config_disabled_is_identity():
    # enabled defaults False (and explicit False) ⇒ scalar identity (scale 1.0).
    for cfg in ({}, {"enabled": False, "mode": "scalar", "scale": 0.5}):
        rn = _from_config(cfg, num_envs=1, gamma=0.99)
        assert rn.mode == "scalar" and rn.scale == 1.0
        r = torch.randn(1)
        assert rn.normalize(r) is r


def test_from_config_requires_params_and_rejects_removed_fields():
    # enabled=true requires an explicit mode (not defaulted to scalar).
    with pytest.raises(ValueError):
        _from_config({"enabled": True}, num_envs=1, gamma=0.99)
    # 'none' is no longer a valid config mode (use enabled=false).
    with pytest.raises(ValueError):
        _from_config({"enabled": True, "mode": "none"}, num_envs=1, gamma=0.99)
    # Mode-specific behaviour params are required — no silent default.
    with pytest.raises(ValueError):
        _from_config({"enabled": True, "mode": "scalar"}, num_envs=1, gamma=0.99)
    with pytest.raises(ValueError):
        _from_config({"enabled": True, "mode": "return_std"}, num_envs=1, gamma=0.99)
    # gamma now comes from the algo discount and eps is fixed — both rejected in cfg.
    with pytest.raises(ValueError):
        _from_config({"enabled": True, "mode": "scalar", "scale": 1.0, "gamma": 0.9},
                     num_envs=1, gamma=0.99)
    # The message names the eps the code uses, so the config's value can be checked against it.
    eps_message = re.escape(f"'eps' is a fixed constant ({RETURN_STD_EPS})")
    with pytest.raises(ValueError, match=eps_message):
        _from_config({"enabled": True, "mode": "return_std", "g_max": 5.0, "eps": 1e-7},
                     num_envs=1, gamma=0.99)


def test_merge_single_rank_noop():
    rn = RewardNormalizer(2, mode="return_std")
    rn.update_stats(torch.ones(2), torch.zeros(2))
    rn.merge_across_ranks()
    assert rn._rms.count.item() == 2


def test_return_std_masks_padding_and_resets_only_valid_rows() -> None:
    normalizer = RewardNormalizer(3, mode="return_std", gamma=0.5)
    normalizer.update_stats(torch.tensor([2.0, 4.0, 6.0]), torch.zeros(3))
    normalizer.update_stats(
        torch.tensor([3.0, 1000.0, 2.0]),
        torch.ones(3),
        valid=torch.tensor([True, False, True]),
    )
    torch.testing.assert_close(normalizer.G, torch.tensor([0.0, 4.0, 0.0], dtype=torch.float64))
    assert normalizer.G_max == 6
    assert normalizer._rms.count == 5
    torch.testing.assert_close(normalizer._rms.mean, torch.tensor([4.2], dtype=torch.float64))
    previous = {key: value.clone() for key, value in normalizer.state_dict().items()}
    normalizer.update_stats(
        torch.full((3,), 1000.0), torch.ones(3), valid=torch.zeros(3, dtype=torch.bool)
    )
    for key, value in normalizer.state_dict().items():
        torch.testing.assert_close(value, previous[key])


def test_scale_invariance():
    torch.manual_seed(0)
    a = RewardNormalizer(4, mode="return_std", gamma=0.9, g_max=1e9)
    b = RewardNormalizer(4, mode="return_std", gamma=0.9, g_max=1e9)
    done = torch.zeros(4)
    for _ in range(60):
        s = torch.randn(4)
        a.update_stats(s, done)
        b.update_stats(s * 100.0, done)
    x = torch.randn(4)
    assert torch.allclose(a.normalize(x), b.normalize(x * 100.0), atol=1e-4)


def test_reward_std_divides_by_the_running_std_of_rewards():
    rn = RewardNormalizer(4, mode="reward_std")
    torch.manual_seed(0)
    xs = torch.randn(50, 4) * 3.0 + 5.0
    for x in xs:
        rn.update_stats(x, torch.zeros(4))
    expected = torch.sqrt(xs.reshape(-1).double().var(unbiased=False) + rn.eps)
    torch.testing.assert_close(rn.denominator().double().reshape(()), expected, rtol=1e-6, atol=1e-9)
    r = torch.ones(4)
    torch.testing.assert_close(rn.normalize(r), r / rn.denominator().float())
    assert rn.return_mean() is None
    assert "G" not in dict(rn.named_buffers())


def test_reward_std_ignores_done_and_accepts_flat_batches():
    """No accumulator, so a sampled (B,) batch of any size advances it and
    episode ends change nothing."""
    a = RewardNormalizer(2, mode="reward_std")
    b = RewardNormalizer(2, mode="reward_std")
    torch.manual_seed(1)
    x = torch.randn(64)
    a.update_stats(x, torch.zeros(64))
    b.update_stats(x, torch.ones(64))
    assert torch.equal(a.denominator(), b.denominator())
    assert a._rms.count.item() == 64


def test_reward_std_from_config():
    rn = _from_config({"enabled": True, "mode": "reward_std", "clip": 5.0}, num_envs=2, gamma=0.99)
    assert rn.mode == "reward_std" and rn.clip == 5.0
    assert "reward_std" in rn.summary()
    # g_max belongs to return_std; naming it here is a misconfiguration.
    with pytest.raises(ValueError, match="g_max"):
        _from_config({"enabled": True, "mode": "reward_std", "g_max": 10.0}, num_envs=2, gamma=0.99)


def test_from_config_rejects_scale_under_running_std_modes():
    # scale belongs to scalar mode; a running-std mode would silently drop it.
    for cfg in ({"enabled": True, "mode": "reward_std", "scale": 0.1},
                {"enabled": True, "mode": "return_std", "g_max": 10.0, "scale": 0.1}):
        with pytest.raises(ValueError, match=rf"{cfg['mode']}.*'scale'"):
            _from_config(cfg, num_envs=2, gamma=0.99)


@pytest.mark.parametrize("cfg, key", [
    ({"enabled": True, "mode": "return_std", "g_max": 10.0, "clipp": 5.0}, "clipp"),
    # a misspelled switch would build the identity
    ({"enabeld": True, "mode": "scalar", "scale": 0.1}, "enabeld"),
    ({"enabled": False, "mod": "scalar"}, "mod"),
])
def test_from_config_rejects_unknown_keys_enabled_or_not(cfg, key):
    with pytest.raises(ValueError, match=rf"^normalization\.reward has unknown key\(s\) \['{key}'\]"):
        _from_config(cfg, num_envs=2, gamma=0.99)


@pytest.mark.parametrize("cfg, message", [
    ({"enabled": True, "mode": "return_std", "g_max": 10.0, "gamma": 0.9}, " has removed field(s)"),
    ({"enabled": True, "mode": "reward_std", "clipp": 5.0}, " has unknown key(s) ['clipp']"),
    ({"enabled": True}, ".enabled=true requires an explicit 'mode'"),
    ({"enabled": True, "mode": "bogus"}, ".mode must be one of"),
    ({"enabled": True, "mode": "reward_std", "scale": 0.1}, ".mode='reward_std' does not apply a scale"),
    ({"enabled": True, "mode": "scalar", "scale": 1.0, "clip": 5.0}, ".mode='scalar' applies only a scale"),
    ({"enabled": True, "mode": "scalar"}, ".mode='scalar' requires an explicit 'scale'"),
    ({"enabled": True, "mode": "return_std"}, ".mode='return_std' requires an explicit 'g_max'"),
    ({"enabled": True, "mode": "reward_std", "g_max": 10.0}, ".mode='reward_std' has no denominator floor"),
])
def test_from_config_messages_name_the_block_they_were_given(cfg, message):
    where = "algo_cfg.exploration.reward_normalization"
    with pytest.raises(ValueError, match="^" + re.escape(where + message)):
        RewardNormalizer.from_config(cfg, num_envs=2, gamma=0.99, where=where)


def test_from_config_rejects_clip_and_g_max_under_scalar():
    # scalar applies only a scale; a clip or g_max there would be dropped silently.
    for extra in ({"clip": 5.0}, {"g_max": 3.0}):
        with pytest.raises(ValueError, match=r"mode='scalar'.*" + next(iter(extra))):
            _from_config({"enabled": True, "mode": "scalar", "scale": 2.0, **extra},
                         num_envs=2, gamma=0.99)


def test_running_std_guard_stays_up_until_a_finite_batch_is_counted():
    """A first batch skipped as non-finite leaves the count at 0, and the call-order flag
    attests only a counted batch: normalize() keeps raising (as the merge base did) instead of
    dividing by the poisoned divisor, which stays NaN on the device as the last line of
    defense for a state that reaches it with nothing counted."""
    for mode, kw in (("reward_std", {}), ("return_std", {"g_max": 10.0})):
        rn = RewardNormalizer(4, mode=mode, **kw)
        rn.update_stats(torch.tensor([1.0, float("nan"), 2.0, 3.0]), torch.zeros(4))
        assert not rn._stats_recorded and rn._rms.count.item() == 0.0
        assert torch.isnan(rn.denominator()).all()
        with pytest.raises(RuntimeError, match="non-finite"):
            rn.normalize(torch.ones(4))
        rn.reset_accumulator()
        rn.update_stats(torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.zeros(4))
        assert rn._rms.count.item() == 4.0
        if mode == "reward_std":  # return_std keeps the NaN it accumulated into G / G_max
            assert torch.isfinite(rn.denominator()).all()
            assert torch.isfinite(rn.normalize(torch.ones(4))).all()


@pytest.mark.parametrize("mode", ["reward_std", "return_std"])
def test_clip_does_not_launder_non_finite_rewards(mode):
    """With ``clip`` set, ``normalize`` bounds the finite rewards and keeps a poisoned one non-finite
    (``update_stats`` already skipped its statistics without a warning), so the loss it feeds
    fails loud instead of training on a plausible ±clip."""
    kwargs = {"g_max": float("inf")} if mode == "return_std" else {}
    rn = RewardNormalizer(4, mode=mode, clip=5.0, **kwargs)
    rn.update_stats(torch.tensor([0.5, -0.5, 1.0, -1.0]), torch.zeros(4))
    out = rn.normalize(torch.tensor([float("inf"), float("-inf"), float("nan"), 1e9]))
    assert torch.isinf(out[0]) and out[0] > 0 and torch.isinf(out[1]) and out[1] < 0
    assert torch.isnan(out[2]) and out[3].item() == 5.0
    finite = rn.normalize(torch.tensor([1.0, -1.0]))
    assert torch.isfinite(finite).all() and finite.abs().max() <= 5.0


@pytest.mark.parametrize("mode,kwargs,running", [
    ("scalar", {"scale": 0.5}, False),
    ("return_std", {"g_max": 10.0}, True),
    ("reward_std", {}, True),
])
def test_has_running_stats_is_the_one_predicate_for_merge_and_the_collection_gate(mode, kwargs, running):
    """Both running-std modes advance only through ordered per-step ``update_stats`` calls, so they
    have deltas to merge across ranks and cannot ride an external collector that shares raw rewards
    alone; the external-collection gate names the configured mode. ``scalar`` has neither."""
    norm = RewardNormalizer(num_envs=2, mode=mode, gamma=0.99, **kwargs)
    assert norm.has_running_stats is running
    if running:
        with pytest.raises(ValueError, match=f"mode='{mode}' is not supported with external collection"):
            norm.validate_external_collection()
    else:
        norm.validate_external_collection()


def test_reward_std_one_flat_update_matches_per_row_updates():
    """``reward_std`` is a statistic of the rewards themselves, so T per-row Welford updates
    and one update over the T·N rows agree — RND's ``_advance`` now issues the one call."""
    torch.manual_seed(0)
    rows = torch.randn(7, 3, dtype=torch.float64)
    per_row, flat = RewardNormalizer(3, mode="reward_std"), RewardNormalizer(3, mode="reward_std")
    for t in range(rows.shape[0]):
        per_row.update_stats(rows[t], torch.zeros(3))
    flat.update_stats(rows, torch.zeros_like(rows))
    assert torch.equal(per_row._rms.count, flat._rms.count)
    assert torch.allclose(per_row.denominator(), flat.denominator(), rtol=1e-12, atol=0.0)
    assert per_row._stats_recorded and flat._stats_recorded


# ── cross-rank merge: a rank that counted nothing itself (gloo, 2 ranks) ────────────────────


def test_reward_std_excludes_invalid_chunk_padding() -> None:
    normalizer = RewardNormalizer(3, mode="reward_std")
    normalizer.update_stats(
        torch.tensor([1.0, 1000.0, 3.0]),
        torch.zeros(3),
        valid=torch.tensor([True, False, True]),
    )
    torch.testing.assert_close(normalizer._rms.count, torch.tensor([2.0], dtype=torch.float64))
    torch.testing.assert_close(normalizer._rms.mean, torch.tensor([2.0], dtype=torch.float64))
    before = normalizer.denominator().clone()
    normalizer.update_stats(torch.full((3,), 1000.0), torch.ones(3), valid=torch.zeros(3).bool())
    torch.testing.assert_close(normalizer.denominator(), before)
    torch.testing.assert_close(normalizer._rms.count, torch.tensor([2.0], dtype=torch.float64))


_WORLD = 2


def _merge_flag_worker(rank: int, init_file: str, out_tmpl: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}",
                            rank=rank, world_size=_WORLD)
    rn = RewardNormalizer(2, mode="reward_std")
    if rank == 0:                                   # only rank 0 ever counts a batch
        torch.manual_seed(0)
        rn.update_stats(torch.randn(6), torch.zeros(6))
    rn.merge_across_ranks()
    out = rn.normalize(torch.ones(3))              # must not raise on the rank that counted nothing
    torch.save({"recorded": bool(rn._stats_recorded), "count": rn._rms.count.clone(),
                "finite": bool(torch.isfinite(out).all())}, out_tmpl.format(rank))
    dist.barrier()
    dist.destroy_process_group()


def test_merge_across_ranks_records_statistics_a_rank_received_from_its_peers():
    """A rank whose own batches never counted ends the merge with its peers' count and a
    finite divisor; ``normalize()`` must accept that, or the rank raises alone mid-collective
    and the others hang. The guard is therefore re-derived from the merged count."""
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "rendezvous")
        out_tmpl = os.path.join(tmp, "out_{}.pt")
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_merge_flag_worker, args=(r, init_file, out_tmpl))
                 for r in range(_WORLD)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=120)
        assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
        outs = [torch.load(out_tmpl.format(r), weights_only=True) for r in range(_WORLD)]
    for r, out in enumerate(outs):
        assert out["recorded"], f"rank {r}: merged statistics not attested"
        assert out["finite"], f"rank {r}: normalize returned a non-finite value"
        assert float(out["count"]) == 6.0, (r, out["count"])


def _run_return_std(num_envs: int, steps: int = 5) -> RewardNormalizer:
    norm = RewardNormalizer(num_envs, mode="return_std", gamma=0.9, g_max=10.0)
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        norm.update_stats(torch.randn(num_envs, generator=g), torch.zeros(num_envs, dtype=torch.bool))
    return norm


def test_restore_across_a_collector_size_change_keeps_fresh_per_env_returns(caplog):
    source = _run_return_std(4)
    state = source.state_dict()
    target = RewardNormalizer(8, mode="return_std", gamma=0.9, g_max=10.0)
    with caplog.at_level(logging.WARNING, logger="dex_rl.utils.reward_norm"):
        target.load_state_dict(state)
    assert tuple(target.G.shape) == (8,) and torch.all(target.G == 0)
    torch.testing.assert_close(target.G_max, source.G_max)
    torch.testing.assert_close(target._rms.count, source._rms.count)
    torch.testing.assert_close(target._rms.mean, source._rms.mean)
    assert "keeping this run's fresh per-env" in caplog.text
    # The same size restores exactly, including the per-env accumulator.
    same = RewardNormalizer(4, mode="return_std", gamma=0.9, g_max=10.0)
    same.load_state_dict(state)
    torch.testing.assert_close(same.G, source.G)


def test_restore_without_the_per_env_return_buffer_is_strict():
    """Only another collector count is tolerated for ``G``: a checkpoint that carries no ``G`` at all
    is not a ``return_std`` normalizer's state, and the restore must raise like any other missing key
    instead of continuing on a freshly filled accumulator."""
    state = _run_return_std(4).state_dict()
    del state["G"]
    with pytest.raises(RuntimeError, match="Missing key"):
        RewardNormalizer(4, mode="return_std", gamma=0.9, g_max=10.0).load_state_dict(state)


def test_restore_stays_strict_for_every_other_mismatch():
    state = _run_return_std(4).state_dict()
    state["G_max"] = torch.zeros(2, dtype=torch.float64)
    with pytest.raises(RuntimeError):
        RewardNormalizer(4, mode="return_std", gamma=0.9, g_max=10.0).load_state_dict(state)


@pytest.mark.parametrize("mode,kwargs", [
    ("return_std", {"g_max": 10.0}),
    ("reward_std", {}),
])
def test_normalize_before_any_statistics_is_refused_by_name_in_every_running_mode(mode, kwargs):
    """``normalize`` before ``update_stats`` counted a batch raises naming the normalizer, its
    mode and the call that must come first, decided by a host flag the first counted update
    sets (and a non-finite first batch, skipped by the running norm, does not set). The flag
    follows the statistics through a checkpoint: a restored normalizer that holds a counted
    batch normalizes at once."""
    rn = RewardNormalizer(4, mode=mode, **kwargs)
    refused = r"RewardNormalizer\.normalize\(\) called in " + mode + " mode before update_stats\\(\\) counted a batch"
    with pytest.raises(RuntimeError, match=refused):
        rn.normalize(torch.ones(4))
    rn.update_stats(torch.full((4,), float("nan")), torch.zeros(4))
    with pytest.raises(RuntimeError, match="non-finite and skipped"):   # a skipped batch sets no flag
        rn.normalize(torch.ones(4))
    counted = RewardNormalizer(4, mode=mode, **kwargs)
    counted.update_stats(torch.tensor([1.0, 3.0, 5.0, 7.0]), torch.zeros(4))
    out = counted.normalize(torch.ones(4))
    assert torch.isfinite(out).all()
    restored = RewardNormalizer(4, mode=mode, **kwargs)
    with pytest.raises(RuntimeError, match="before update_stats"):
        restored.normalize(torch.ones(4))
    restored.load_state_dict(counted.state_dict())
    torch.testing.assert_close(restored.normalize(torch.ones(4)), out)


