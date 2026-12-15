"""``save_interval_transitions`` on a shipped algorithm: an algorithm without ``global_transitions`` uses the
loop-owned :class:`TrainingTransitionCounter`. A real PPO runs through ``run_sync_training`` with the real ``CheckpointManager``:
periodic saves fire at the threshold crossings, every checkpoint carries the count, a resume with a cold buffer (and a different
per-update sample count) continues from the persisted count, evaluation segments are excluded, an algorithm-owned counter keeps
precedence, and a malformed or missing count is refused."""

from __future__ import annotations

import glob
import os
import re
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.local import LocalCollector
from dex_rl.config import EvaluationConfig, TrainingRunConfig
from dex_rl.core.algorithm import Algorithm
from dex_rl.utils import checkpoint, logger, training
from dex_rl.utils.checkpoint import (
    CKPT_SCHEDULE_KEY,
    TRAINING_TRANSITIONS_KEY,
    CheckpointManager,
    TrainingTransitionCounter,
)
from dex_rl.utils.distributed import DistributedContext
from tests.fixtures import make_policy
from tests.training_fixtures import (
    _FakeAlgorithm,
    _FakeCheckpointManager,
    _FakeDistributedContext,
    _FakeEvaluationRunner,
    _FakeLogger,
    _FakeTrainingCollector,
    _run_config,
)

OBS, ACT, T = 3, 2, 4
INTERVAL = 40  # save_interval_transitions


class _ReachEnv:
    """Dict-obs toy env (no simulator): reward = -|action|^2, fixed-length episodes."""

    def __init__(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.observation_space = None
        self.action_space = None
        self._t = torch.zeros(num_envs)

    def reset(self):
        self._t.zero_()
        return {"obs": torch.randn(self.num_envs, OBS)}, {}

    def step(self, action):
        self._t += 1
        done = self._t >= 6
        self._t[done] = 0
        return (
            {"obs": torch.randn(self.num_envs, OBS)},
            -(action**2).sum(-1),
            done,
            torch.zeros(self.num_envs, dtype=torch.bool),
            {},
        )

    def close(self):
        pass


def _ppo(num_envs: int):
    policy = make_policy(OBS, ACT, hidden_dims=[8])
    cfg = {
        "obs_shape": (OBS,),
        "action_shape": (ACT,),
        "num_envs": num_envs,
        "device": "cpu",
        "minibatch_size": num_envs * T,
        "num_epochs": 1,
        "num_updates": 100,
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
    }
    buffer = SlotBuffer(horizon=T, slots_per_round=num_envs, device="cpu")
    algo = PPO(policy, buffer, cfg)
    env = _ReachEnv(num_envs)
    collector = LocalCollector(
        env, policy=algo.rollout_policy, buffer=buffer, rollout_horizon=T, num_envs=num_envs
    )
    return env, algo, collector


def _train(tmp_path, name: str, *, num_envs: int, num_updates: int, resume=None):
    env, algo, collector = _ppo(num_envs)
    exp = TrainingRunConfig(
        experiment_name="tcount",
        device="cpu",
        num_envs=num_envs,
        num_updates=num_updates,
        save_interval=10**6,
        save_interval_transitions=INTERVAL,
        save_keep_last=0,
        evaluation=EvaluationConfig(enabled=False),
    )
    loop = training.default_train_loop
    seen = {}

    def spy(*a, **kw):
        seen["counter"] = kw.get("transition_counter")
        seen["ckpt_mgr"] = a[7]
        return loop(*a, **kw)

    with (
        patch.object(logger, "make_loggers", Mock(return_value=(None, logger.CompositeLogger([])))),
        patch.object(checkpoint.CheckpointManager, "save_metadata", Mock()),
        patch.object(training, "write_wandb_run_sidecar", Mock(return_value=None)),
        patch.object(training, "default_train_loop", spy),
    ):
        training.run_sync_training(
            env=env,
            algo=algo,
            collector=collector,
            exp=exp,
            dist_ctx=DistributedContext(device="cpu"),
            args=SimpleNamespace(resume=None if resume is None else str(resume)),
            log_dir_root=str(tmp_path / name),
            print_arch=False,
        )
    nn_dir = glob.glob(str(tmp_path / name / "**" / "nn"), recursive=True)[0]
    files = {
        int(re.search(r"_ep_(\d+)_", os.path.basename(p)).group(1)): p
        for p in glob.glob(os.path.join(nn_dir, "last_*.pth"))
    }
    return seen, files, nn_dir


def _loop_state(path):
    return CheckpointManager.load_train_loop_state(path)


def test_ppo_threshold_saves_carry_the_count_and_resume_continues_it(tmp_path):
    torch.manual_seed(0)
    seen, files, nn_dir = _train(
        tmp_path, "a", num_envs=4, num_updates=6
    )  # 16 transitions per update: T = 16 u
    assert (
        isinstance(seen["counter"], TrainingTransitionCounter)
        and seen["ckpt_mgr"]._transitions_provider is seen["counter"]
    )
    assert sorted(files) == [3, 5, 6]  # crossings k=1 at u=3 (T=48), k=2 at u=5 (T=80); 6 = final
    for ep, path in files.items():
        st = _loop_state(path)
        assert st[TRAINING_TRANSITIONS_KEY] == 16 * ep and st[CKPT_SCHEDULE_KEY]["T"] == 16 * ep
    assert _loop_state(files[5])[CKPT_SCHEDULE_KEY]["last_completed_k"] == 2
    assert os.path.isfile(os.path.join(nn_dir, "final_checkpoint.txt"))

    # resume from update 5 (T=80, k=2) with a fresh learner and an EMPTY replay, at a different sample count (8 envs: 32 per update)
    torch.manual_seed(1)
    seen2, files2, _ = _train(tmp_path, "b", num_envs=8, num_updates=9, resume=files[5])
    assert seen2["counter"]() == 80 + 32 * 4  # persisted 80 + four more updates at the new size
    assert sorted(files2) == [
        7,
        8,
        9,
    ]  # T=112 at u=6 is still k=2: no save; 144/176/208 cross k=3/4/5
    expected = {7: 144, 8: 176, 9: 208}
    for ep, path in files2.items():
        assert _loop_state(path)[TRAINING_TRANSITIONS_KEY] == expected[ep]
    ks = {ep: _loop_state(p)[CKPT_SCHEDULE_KEY]["last_completed_k"] for ep, p in files2.items()}
    assert ks == {7: 3, 8: 4, 9: 5}


def test_evaluation_segments_do_not_advance_the_count():
    counter = TrainingTransitionCounter()
    runner = _FakeEvaluationRunner()
    ckpt = _FakeCheckpointManager()
    training.default_train_loop(
        collector=_FakeTrainingCollector(),
        algo=_FakeAlgorithm(),
        dist_ctx=_FakeDistributedContext(),
        exp=_run_config(num_updates=5),
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=ckpt,
        evaluation_runner=runner,
        transition_counter=counter,
    )
    assert runner.max_env_steps  # evaluation ran
    assert counter() == 5 * 2 * 2  # 5 updates x horizon 2 x 2 envs, evaluation excluded
    assert (
        ckpt.last_train_loop_state[TRAINING_TRANSITIONS_KEY] == 20
    )  # the final checkpoint carries it, beside early_stop's slot


class _OwnCountAlgo(Algorithm):
    policy = torch.nn.Linear(1, 1)
    critic = None
    aux_heads = None
    device = "cpu"

    def global_transitions(self) -> int:
        return 0

    def update(self) -> dict:
        return {}

    def close(self):
        pass


def test_an_algorithm_owned_count_keeps_precedence(tmp_path):
    loop = Mock()
    algo = _OwnCountAlgo()
    exp = TrainingRunConfig(
        experiment_name="own",
        device="cpu",
        num_envs=2,
        num_updates=3,
        save_interval_transitions=INTERVAL,
        evaluation=EvaluationConfig(enabled=False),
    )
    with (
        patch.object(logger, "make_loggers", Mock(return_value=(None, logger.CompositeLogger([])))),
        patch.object(checkpoint.CheckpointManager, "save_metadata", Mock()),
        patch.object(training, "write_wandb_run_sidecar", Mock(return_value=None)),
        patch.object(training, "default_train_loop", loop),
    ):
        training.run_sync_training(
            env=SimpleNamespace(close=Mock()),
            algo=algo,
            collector=SimpleNamespace(num_envs=2),
            exp=exp,
            dist_ctx=DistributedContext(device="cpu"),
            args=SimpleNamespace(resume=None),
            log_dir_root=str(tmp_path),
            print_arch=False,
        )
    assert loop.call_args.kwargs["transition_counter"] is None
    assert loop.call_args.args[7]._transitions_provider == algo.global_transitions


def test_legacy_cadence_has_no_counter_and_writes_no_count(tmp_path):
    torch.manual_seed(0)
    env, algo, collector = _ppo(2)
    exp = TrainingRunConfig(
        experiment_name="legacy",
        device="cpu",
        num_envs=2,
        num_updates=2,
        save_interval=1,
        evaluation=EvaluationConfig(enabled=False),
    )
    with (
        patch.object(logger, "make_loggers", Mock(return_value=(None, logger.CompositeLogger([])))),
        patch.object(checkpoint.CheckpointManager, "save_metadata", Mock()),
        patch.object(training, "write_wandb_run_sidecar", Mock(return_value=None)),
    ):
        training.run_sync_training(
            env=env,
            algo=algo,
            collector=collector,
            exp=exp,
            dist_ctx=DistributedContext(device="cpu"),
            args=SimpleNamespace(resume=None),
            log_dir_root=str(tmp_path),
            print_arch=False,
        )
    for p in glob.glob(str(tmp_path / "**" / "last_*.pth"), recursive=True):
        assert TRAINING_TRANSITIONS_KEY not in (_loop_state(p) or {})


@pytest.mark.parametrize(
    "state,start_update,match",
    [
        ({}, 3, "carries no 'training_transitions' count"),
        (None, 3, "carries no 'training_transitions' count"),
        ({TRAINING_TRANSITIONS_KEY: None}, 0, "must be a non-negative int"),
        ({TRAINING_TRANSITIONS_KEY: None}, 3, "must be a non-negative int"),
        ({TRAINING_TRANSITIONS_KEY: -1}, 3, "must be a non-negative int"),
        ({TRAINING_TRANSITIONS_KEY: True}, 3, "must be a non-negative int"),
        ({TRAINING_TRANSITIONS_KEY: 4.0}, 3, "must be a non-negative int"),
        ({TRAINING_TRANSITIONS_KEY: "48"}, 3, "must be a non-negative int"),
    ],
)
def test_restore_refuses_a_missing_or_malformed_count(state, start_update, match):
    with pytest.raises(ValueError, match=match):
        TrainingTransitionCounter().restore(state, start_update=start_update)


def test_restore_accepts_a_fresh_start_and_a_saved_count():
    c = TrainingTransitionCounter()
    c.restore({}, start_update=0)
    assert c() == 0
    c.restore({TRAINING_TRANSITIONS_KEY: 48}, start_update=3)
    assert c() == 48
    with pytest.raises(ValueError, match="advance by a non-negative int"):
        c.advance(-1)
