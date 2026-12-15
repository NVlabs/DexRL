"""Tests for the ``compute_gae`` implementation dispatcher.

``dex_rl.utils.returns.compute_gae`` selects a GAE implementation via the
keyword-only ``gae_impl`` argument: ``"torch"`` (the eager
``compute_gae_torch`` loop) or a fused CUDA kernel. Kernels are CUDA-only by
contract — the dispatcher *raises* rather than silently falling back when a
kernel can't run, so a misconfiguration fails loudly.

These tests assert that contract:
- ``gae_impl="torch"`` is bit-identical to ``compute_gae_torch``.
- An unknown name raises ``ValueError``.
- A kernel impl on CPU tensors raises ``RuntimeError`` (CUDA-only contract).
- On CUDA, each kernel matches the eager baseline within tolerance.
- The config field reaches the algo and a kernel ``gae_impl`` drives
  ``PPO.update()`` (CUDA) or fails loudly (CPU).
"""
from __future__ import annotations

import pytest
import torch

from dex_rl.utils.returns import compute_gae, compute_gae_torch, GAE_IMPLS

GAMMA = 0.99
LAM = 0.95
ATOL = 1e-5
RTOL = 1e-4

KERNEL_IMPLS = list(GAE_IMPLS)  # triton, triton_scalar, warp, warp_tiled, scan


def _make_batch(T, N, dtype, device, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    values = torch.randn(T, N, dtype=dtype, device=device, generator=g)
    rewards = torch.randn(T, N, dtype=dtype, device=device, generator=g)
    dones = (torch.rand(T, N, device=device, generator=g) < 1.0 / T).to(dtype)
    truncated = (torch.rand(T, N, device=device, generator=g) < 0.5 / T).to(dtype)
    terminal_value = torch.randn(N, dtype=dtype, device=device, generator=g)
    terminal_done = (torch.rand(N, device=device, generator=g) < 1.0 / T).to(dtype)
    return values, rewards, dones, truncated, terminal_value, terminal_done


# ── CPU: contract tests (no kernel required) ─────────────────────────────


@pytest.mark.parametrize("use_truncated", [False, True])
def test_dispatch_torch_identity(use_truncated):
    """gae_impl='torch' is identical to the eager compute_gae_torch loop."""
    v, r, d, trunc, tv, td = _make_batch(16, 8, torch.float32, torch.device("cpu"))
    trunc = trunc if use_truncated else None
    kw = dict(values=v, rewards=r, dones=d, terminal_value=tv,
              terminal_done=td, gamma=GAMMA, lam=LAM, truncated=trunc)

    adv_ref, ret_ref = compute_gae_torch(**kw)
    adv, ret = compute_gae(gae_impl="torch", **kw)
    assert torch.equal(adv, adv_ref)
    assert torch.equal(ret, ret_ref)

    # The bare default also routes to the eager torch loop.
    adv0, ret0 = compute_gae(**kw)
    assert torch.equal(adv0, adv_ref)
    assert torch.equal(ret0, ret_ref)


def test_dispatch_unknown_raises():
    """An unrecognized gae_impl name raises ValueError listing the choices."""
    v, r, d, _, tv, td = _make_batch(8, 4, torch.float32, torch.device("cpu"))
    with pytest.raises(ValueError, match="unknown gae_impl"):
        compute_gae(v, r, d, tv, td, GAMMA, LAM, gae_impl="bogus")


@pytest.mark.parametrize("impl", KERNEL_IMPLS)
def test_dispatch_cpu_raises(impl):
    """Selecting a kernel impl on CPU tensors raises (CUDA-only contract)."""
    v, r, d, _, tv, td = _make_batch(8, 4, torch.float32, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="requires CUDA tensors"):
        compute_gae(v, r, d, tv, td, GAMMA, LAM, gae_impl=impl)


# ── CUDA: each kernel matches the eager baseline ─────────────────────────


@pytest.mark.gpu
@pytest.mark.parametrize("impl", KERNEL_IMPLS)
@pytest.mark.parametrize("T,N", [(16, 300), (128, 257)])
def test_dispatch_kernel_matches_baseline(impl, T, N):
    """On CUDA, compute_gae(gae_impl=<kernel>) matches the eager baseline."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device("cuda")
    v, r, d, trunc, tv, td = _make_batch(T, N, torch.float32, device)
    kw = dict(values=v, rewards=r, dones=d, terminal_value=tv,
              terminal_done=td, gamma=GAMMA, lam=LAM, truncated=trunc)

    adv_ref, ret_ref = compute_gae_torch(**kw)
    try:
        adv, ret = compute_gae(gae_impl=impl, **kw)
    except ImportError as exc:
        pytest.skip(f"{impl} unavailable: {exc}")

    torch.testing.assert_close(adv, adv_ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(ret, ret_ref, atol=ATOL, rtol=RTOL)


# ── End-to-end through PPO config ────────────────────────────────────────


def test_ppo_gae_impl_reaches_algo():
    """gae_impl flows through PPOConfig.asdict -> _parse_cfg onto the algo."""
    from tests.fixtures import make_ppo

    algo, _, _ = make_ppo(4, 2, num_envs=2, horizon=4, gae_impl="triton")
    assert algo.gae_impl == "triton"

    default_algo, _, _ = make_ppo(4, 2, num_envs=2, horizon=4)
    assert default_algo.gae_impl == "torch"


def test_ppo_update_kernel_impl_cpu_raises():
    """A kernel gae_impl drives PPO.update() end-to-end and, on the CPU
    buffer, fails loudly (strict contract) instead of running the slow path."""
    from tests.fixtures import make_ppo
    from tests.helpers import end_rollout, rollout_step

    obs_dim, N, T = 4, 2, 4
    algo, _, _ = make_ppo(obs_dim, 2, num_envs=N, horizon=T,
                          hidden_dims=[8], gae_impl="triton")
    obs = {"obs": torch.randn(N, obs_dim)}
    for _ in range(T):
        rollout_step(algo, obs, torch.randn(N) * 0.5, torch.zeros(N, dtype=torch.bool))
        obs = {"obs": torch.randn(N, obs_dim)}
    end_rollout(algo, obs)

    with pytest.raises(RuntimeError, match="requires CUDA tensors"):
        algo.update()


def test_ppo_update_torch_default_runs():
    """The default gae_impl='torch' drives a full CPU PPO.update()."""
    from tests.fixtures import make_ppo
    from tests.helpers import end_rollout, rollout_step

    obs_dim, N, T = 4, 2, 4
    algo, _, _ = make_ppo(obs_dim, 2, num_envs=N, horizon=T, hidden_dims=[8])
    obs = {"obs": torch.randn(N, obs_dim)}
    for _ in range(T):
        rollout_step(algo, obs, torch.randn(N) * 0.5, torch.zeros(N, dtype=torch.bool))
        obs = {"obs": torch.randn(N, obs_dim)}
    end_rollout(algo, obs)

    logs = algo.update()
    assert "policy_loss" in logs and "value_loss" in logs
    for k, v in logs.items():
        assert torch.isfinite(torch.tensor(v)), f"{k} not finite: {v}"
