"""A checkpoint normalizer meeting a wider observation names the key, at no per-step cost."""

import pytest
import torch

from dex_rl.utils.running_norm import RunningNormDict


def test_width_mismatch_names_the_key():
    d = RunningNormDict({"obs": (47,), "img": (3, 8, 8)}, clip=5.0)
    with pytest.raises(ValueError, match=r"observation 'obs' has feature shape \(51,\) but the normalizer was trained on \(47,\)"):
        d.normalize({"obs": torch.zeros(16, 51), "img": torch.zeros(16, 3, 8, 8)})


def test_matching_shapes_pass_through():
    d = RunningNormDict({"obs": (47,)}, clip=5.0)
    out = d.normalize({"obs": torch.zeros(16, 47), "extra": torch.ones(2)})
    assert out["obs"].shape == (16, 47) and torch.equal(out["extra"], torch.ones(2))
