"""RND sampling resumes exactly within a backend and portably across backends."""

import copy
import io

import pytest
import torch

from dex_rl.algos.exploration import RND, build_exploration_module
from tests.test_rnd import N, T, _algo_cfg, _data, _expl_cfg, _train


def _module(device: str, seed: int) -> RND:
    torch.manual_seed(seed)
    return build_exploration_module(
        _expl_cfg(update_proportion=0.5),
        algo_cfg=_algo_cfg(),
        num_envs=N,
        gamma=0.99,
        device=device,
    )


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    ("source_device", "destination_device"),
    [("cpu", "cpu"), ("cpu", "cuda"), ("cuda", "cpu"), ("cuda", "cuda")],
)
def test_rng_checkpoint_resume_across_devices(
    source_device: str, destination_device: str, legacy: bool
) -> None:
    if "cuda" in (source_device, destination_device) and not torch.cuda.is_available():
        pytest.skip("requires CUDA for the real backend transition")
    src = _module(source_device, seed=31)
    src.score_rollout({key: value.to(source_device) for key, value in _data(1).items()})
    _train(src, torch.arange(T * N, device=source_device))
    state = copy.deepcopy(src.state_dict())
    if legacy:
        state.pop("mask_rng_backend", None)
    archive = io.BytesIO()
    torch.save(state, archive)
    archive.seek(0)
    restored_state = torch.load(archive, map_location=destination_device, weights_only=False)

    dst = _module(destination_device, seed=91)
    dst.load_state_dict(restored_state)
    if source_device == destination_device:
        expected = torch.rand(128, device=source_device, generator=src._mask_rng)
    else:
        # A backend transition starts a deterministic native stream, independent
        # of the new process's initialization seed, without changing global RNG.
        second = _module(destination_device, seed=92)
        global_state = torch.get_rng_state().clone()
        second.load_state_dict(restored_state)
        assert torch.equal(torch.get_rng_state(), global_state)
        expected = torch.rand(128, device=destination_device, generator=second._mask_rng)
    actual = torch.rand(128, device=destination_device, generator=dst._mask_rng)
    assert torch.equal(actual, expected)
    for network in ("target", "predictor", "obs_normalizer"):
        for key, value in getattr(src, network).state_dict().items():
            torch.testing.assert_close(value.cpu(), getattr(dst, network).state_dict()[key].cpu())
    # The restored model remains usable for predictor training on the new device.
    dst.score_rollout({key: value.to(destination_device) for key, value in _data(2).items()})
    loss = _train(dst, torch.arange(T * N, device=destination_device))
    assert torch.isfinite(loss)


@pytest.mark.parametrize("legacy", [False, True])
def test_cuda_rng_checkpoint_can_load_without_a_cuda_runtime(legacy: bool) -> None:
    src = _module("cpu", seed=31)
    state = copy.deepcopy(src.state_dict())
    # Captured from a real CUDA generator: seed 37, Philox offset 4 after rand(19).
    state["mask_rng"] = torch.tensor(
        [37, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0], dtype=torch.uint8
    )
    if legacy:
        state.pop("mask_rng_backend", None)
    else:
        state["mask_rng_backend"] = "cuda"
    dst = _module("cpu", seed=91)
    global_state = torch.get_rng_state().clone()
    dst.load_state_dict(state)
    assert torch.equal(torch.get_rng_state(), global_state)
    first = torch.rand(128, generator=dst._mask_rng)
    dst.load_state_dict(state)
    assert torch.equal(first, torch.rand(128, generator=dst._mask_rng))
    # Different saved stream positions must not replay one shared seed after migration.
    state["mask_rng"][8] = 8
    dst.load_state_dict(state)
    assert not torch.equal(first, torch.rand(128, generator=dst._mask_rng))


@pytest.mark.parametrize("backend", [None, "cpu", "cuda", "unknown"])
def test_corrupt_or_unknown_rng_state_is_not_silently_reseeded(backend: str | None) -> None:
    module = _module("cpu", seed=31)
    state = copy.deepcopy(module.state_dict())
    state["mask_rng"] = torch.zeros(3, dtype=torch.uint8)
    if backend is None:
        state.pop("mask_rng_backend", None)
    else:
        state["mask_rng_backend"] = backend
    with pytest.raises((ValueError, RuntimeError)):
        module.load_state_dict(state)
