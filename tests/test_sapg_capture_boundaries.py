"""Composition checks before SAPG starts collecting or recording updates."""

import pytest
import torch
from test_sapg import make_algo

from dex_rl.algos.exploration.base import IntrinsicRewardModule
from dex_rl.algos.exploration.rnd import RND
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.utils.running_norm import RunningNorm


@pytest.mark.parametrize("owner", ["actor", "critic"])
def test_capture_validates_donor_augmented_windows(owner: str) -> None:
    algo = make_algo()
    try:
        algo.minibatch_size = 1056
        algo.critic.minibatch_size = 1056
        if owner == "actor":
            algo.minibatch_size = 128
        else:
            algo.critic.minibatch_size = 128
        with pytest.raises(ValueError, match="66.*windows"):
            algo._refuse_shorter_last_minibatch(algo.buffer)
    finally:
        algo.close()


@pytest.mark.parametrize("minibatch", [528, 544, 1056, 2048])
def test_capture_accepts_uniform_augmented_or_single_tail_batch(minibatch: int) -> None:
    algo = make_algo()
    try:
        algo.minibatch_size = algo.critic.minibatch_size = minibatch
        algo._refuse_shorter_last_minibatch(algo.buffer)
    finally:
        algo.close()


def test_exploration_adaptation_is_required_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RND, "prepare_training_batch", IntrinsicRewardModule.prepare_training_batch)
    with pytest.raises(ValueError, match="RND.*prepare_training_batch"):
        make_algo(rnd_weight=0.01)


def test_a_task_block_is_refused_at_construction() -> None:
    """``algo_cfg.task`` is recorded at ``null`` only; a block is refused by name before any
    collection."""
    with pytest.raises(ValueError, match=r"algo_cfg\.task: .* not in this release"):
        make_algo(task={"index_key": "context", "num_tasks": 2, "cross_rank": False})




def test_synchronized_count_uses_device_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    norm = RunningNorm((2,), synchronize_on_update=True)
    rows = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda value: value.mul_(2))

    def forbid_host_copy(*args: object, **kwargs: object) -> None:
        raise AssertionError("host scalar copy in synchronized update")

    monkeypatch.setattr(torch, "tensor", forbid_host_copy)
    norm.update(rows)
    assert torch.isfinite(norm.mean).all()
    assert norm.count.item() == pytest.approx(8)


def test_capture_shape_guard_runs_during_buffer_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    from dex_rl.core.step_runner import StepRunner

    # Exercise the capture admission path without initializing a CUDA recorder.
    monkeypatch.setattr(StepRunner, "records", property(lambda self: True))
    with pytest.raises(ValueError, match="donor-augmented 66 windows"):
        make_algo()
