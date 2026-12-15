"""A restore that reads nothing from the checkpoint is refused by the base ``restore_checkpoint``.

The algorithms guard every checkpoint key with a presence test, so a checkpoint in an unknown
layout would otherwise restore nothing while the run reports a resume. The base class hands the
state to ``restore_training_state`` as a ``TrackedCheckpoint`` and refuses when no key was read.
A key the file carries that nobody read is warned about by name unless the algorithm declares
it as one written for another reader (``checkpoint_keys_without_reader``).
"""
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from dex_rl.core.algorithm import Algorithm
from dex_rl.utils.checkpoint import (
    REWARD_METRIC_KEY,
    TRAIN_LOOP_STATE_KEY,
    CheckpointManager,
    TrackedCheckpoint,
    restore_checkpoint_state,
)
from tests.fixtures import make_ppo
from tests.training_fixtures import _FakeAlgorithm


class _ReadsNothing(_FakeAlgorithm):
    def restore_training_state(self, state) -> None:
        if "policy" in state:  # presence tests do not count as reads
            raise AssertionError("not reached: the checkpoint has no policy")


class _ReadsOneKey(_FakeAlgorithm):
    def __init__(self) -> None:
        super().__init__()
        self.restored = None

    def restore_training_state(self, state) -> None:
        if "update_count" in state:
            self.restored = state["update_count"]


def test_restore_reading_nothing_is_refused_by_name() -> None:
    algo = _ReadsNothing()
    with pytest.raises(RuntimeError, match=r"_ReadsNothing\.restore_checkpoint read none of the checkpoint keys \['model', 'step'\]"):
        algo.restore_checkpoint({"model": {}, "step": 3})


def test_restore_reading_a_key_passes_and_restores() -> None:
    algo = _ReadsOneKey()
    algo.restore_checkpoint({"update_count": 7, "unrelated": 1})
    assert algo.restored == 7


def test_base_hook_is_abstract() -> None:
    with pytest.raises(NotImplementedError, match="_FakeAlgorithm does not support checkpoints"):
        _FakeAlgorithm().restore_checkpoint({"policy": {}})


def test_an_undeclared_unread_key_is_warned_about_by_name(caplog) -> None:
    algo = _ReadsOneKey()
    with caplog.at_level(logging.WARNING, logger="dex_rl.core.algorithm"):
        algo.restore_checkpoint({"update_count": 7, "update": 3, "foo": 1})
    assert algo.restored == 7
    assert [record.getMessage() for record in caplog.records] == [
        "_ReadsOneKey.restore_checkpoint left checkpoint keys unread: ['foo'] "
        "(present in the file, no reader in _ReadsOneKey)"]


def test_only_declared_keys_left_unread_does_not_warn(caplog) -> None:
    algo = _ReadsOneKey()
    assert algo.checkpoint_keys_without_reader() == frozenset({"update"})
    with caplog.at_level(logging.WARNING, logger="dex_rl.core.algorithm"):
        algo.restore_checkpoint({"update_count": 7, "update": 3})
    assert algo.restored == 7 and caplog.records == []


def test_ppo_declares_the_hosts_update_and_its_own_lr_as_readerless() -> None:
    algo, _, _ = make_ppo(3, 2, num_envs=2, horizon=2)
    assert algo.checkpoint_keys_without_reader() == frozenset({"update", "lr"})


def test_a_ppo_round_trip_through_a_saved_checkpoint_leaves_no_undeclared_key_unread(
    tmp_path: Path, caplog
) -> None:
    """The file ``CheckpointManager`` writes adds the host's ``update``, the loop's state under
    ``train_loop`` (never empty under a coordinator: the transition counter rides there) and, with
    an lr scheduler, PPO's ``lr`` goes unread too. The restore pops the two host-owned keys and
    PPO declares ``lr``, so a plain resume is silent."""
    linear = {"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler"}
    source, _, _ = make_ppo(3, 2, num_envs=2, horizon=2, lr_scheduler=dict(linear), num_updates=10)
    target, _, _ = make_ppo(3, 2, num_envs=2, horizon=2, lr_scheduler=dict(linear), num_updates=10)
    manager = CheckpointManager(str(tmp_path), "exp", save_interval=1, save_best=False,
                                logger=MagicMock())
    manager.step(4, {REWARD_METRIC_KEY: 1.0}, source,
                 train_loop_state={"training_transitions": 4096, "early_stop": {"gate_open": True}})
    path = next(tmp_path.glob("last_exp_*.pth"))
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved[TRAIN_LOOP_STATE_KEY]["training_transitions"] == 4096 and saved["update"] == 5

    with caplog.at_level(logging.WARNING, logger="dex_rl.core.algorithm"):
        assert restore_checkpoint_state(saved, target) == 5

    assert caplog.records == []
    assert target.checkpoint_state()["update_count"] == source.checkpoint_state()["update_count"]


def test_tracked_checkpoint_records_reads_not_presence_tests() -> None:
    state = TrackedCheckpoint({"a": 1, "b": 2, "c": 3})
    assert "a" in state and "zz" not in state
    assert state.get("zz") is None and state.get("zz", 0) == 0
    assert state.read_keys == set()
    assert state["a"] == 1
    assert state.get("b") == 2
    assert state.pop("c") == 3
    assert state.pop("zz", None) is None
    assert state.read_keys == {"a", "b", "c"}
    assert dict(state) == {"a": 1, "b": 2}


def test_algorithm_implementations_override_the_hook_not_the_template() -> None:
    from dex_rl.algos.dagger.algo import DAgger
    from dex_rl.algos.off_policy.algo import OffPolicy
    from dex_rl.algos.ppo.algo import PPO
    from dex_rl.algos.sapg.algo import SAPG

    for cls in (PPO, DAgger, SAPG, OffPolicy):
        assert "restore_training_state" in vars(cls), cls.__name__
        assert "restore_checkpoint" not in vars(cls), cls.__name__
    assert "restore_checkpoint" in vars(Algorithm)
