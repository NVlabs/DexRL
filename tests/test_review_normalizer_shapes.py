import pytest
import torch

from dex_rl.utils.running_norm import RunningNorm, RunningNormDict


@pytest.mark.parametrize("shape", [(4, 1), (1,), ()])
@pytest.mark.parametrize("op", ["normalize", "update", "denormalize"])
def test_broadcastable_wrong_features_are_refused(shape, op):
    norm = RunningNormDict({"obs": (3,)})
    with pytest.raises(ValueError, match="observation 'obs'"):
        getattr(norm, op)({"obs": torch.zeros(shape)})


def test_under_ranked_matrix_features_are_refused():
    norm = RunningNorm((2, 3))
    with pytest.raises(ValueError, match="feature shape"):
        norm.update(torch.zeros(6))


def test_unrelated_runtime_errors_keep_their_type(monkeypatch):
    norm = RunningNormDict({"obs": (3,)})
    def oom(x):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(norm.norms["obs"], "normalize", oom)
    with pytest.raises(RuntimeError, match="out of memory"):
        norm.normalize({"obs": torch.zeros(2, 3)})
