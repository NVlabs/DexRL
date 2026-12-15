import torch
from dex_rl.utils.running_norm import RunningNormDict


def test_dict_normalizer_per_key_stats():
    """Each key gets independent mean/var tracking."""
    norm = RunningNormDict(
        shapes={"a": (3,), "b": (2,)},
        clip=5.0, initial_count=1.0,
    )
    obs = {"a": torch.full((4, 3), 10.0), "b": torch.full((4, 2), -5.0)}
    norm.train()
    norm(obs, update_stats=True)

    assert torch.allclose(norm.norms["a"].mean, torch.full((3,), 10.0 * 4 / 5, dtype=torch.float64), atol=1e-6)
    assert torch.allclose(norm.norms["b"].mean, torch.full((2,), -5.0 * 4 / 5, dtype=torch.float64), atol=1e-6)


def test_dict_normalizer_ignore_keys():
    """Ignored keys are passed through without normalization."""
    norm = RunningNormDict(
        shapes={"obs": (4,), "goal": (3,)},
        ignore_keys=["goal"],
        clip=5.0,
    )
    assert "obs" in norm.norms
    assert "goal" not in norm.norms

    raw = {"obs": torch.randn(2, 4), "goal": torch.full((2, 3), 99.0)}
    norm.eval()
    out = norm(raw)
    # goal should pass through unchanged
    assert torch.equal(out["goal"], raw["goal"])
    # obs should be normalized (not identical to raw)
    assert not torch.equal(out["obs"], raw["obs"])


def test_dict_normalizer_update_skips_ignored():
    """Updating stats doesn't create normalizers for ignored keys."""
    norm = RunningNormDict(
        shapes={"x": (2,), "y": (3,)},
        ignore_keys=["y"],
        initial_count=1.0,
    )
    norm.train()
    norm({"x": torch.ones(5, 2), "y": torch.ones(5, 3)}, update_stats=True)
    assert float(norm.norms["x"].count.item()) == 6.0
    assert "y" not in norm.norms


def test_dict_normalizer_denorm_roundtrip():
    """Normalize then denormalize should approximate identity."""
    norm = RunningNormDict(shapes={"a": (4,)}, clip=5.0, initial_count=1.0)
    norm.train()
    data = {"a": torch.randn(100, 4)}
    norm(data, update_stats=True)
    norm.eval()
    normed = norm.normalize(data)
    recovered = norm.denormalize(normed)
    assert torch.allclose(recovered["a"], data["a"], atol=1e-4)
