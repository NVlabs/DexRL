"""CheckpointCoordinator with a real CheckpointManager and a recording two-rank context (no process group).

Covered: in threshold mode the committed cursor travels only when the periodic gate was due (a best-gate save
broadcasts nothing), a peer adopts rank 0's cursor and does not advance it after a failed save; the update cadence
adds no coordinator collective; a shard writer's rank layout is recorded and a different world size is refused
before anything is restored; a removed opt-in on resume is reported once on rank 0; the group must hold the
context's ranks and cannot be combined with a host backend.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from dex_rl.utils.checkpoint import REWARD_METRIC_KEY, CheckpointManager
from dex_rl.utils.checkpoint_coordinator import RANK_LAYOUT_KEY, CheckpointCoordinator
from dex_rl.utils.distributed import DistributedContext, PhaseOutcome, PhaseStatus
from tests.training_fixtures import (
    _FakeAlgorithm,
    _FakeCheckpointManager,
    _FakeDistributedContext,
    _FakeLogger,
    _FakeTrainingCollector,
    _run_config,
)

INTERVAL = 100


class _Algo(_FakeAlgorithm):
    def __init__(self, *, shards: bool = False) -> None:
        super().__init__()
        self.writes_rank_shards = shards
        self.restored = 0

    def checkpoint_state(self) -> dict:
        return {"w": 1}

    def restore_checkpoint(self, state) -> None:
        self.restored += 1

    def rank_shard_checkpoint(self, generation, shared_path) -> None:
        pass

    def prune_rank_shards(self, kept_generations) -> None:
        pass


class _Ctx:
    """Two ranks seen from one of them: every object collective is recorded; rank 0's envelope is scripted for a peer."""

    def __init__(self, rank: int, envelope=None, world_size: int = 2) -> None:
        self.global_rank, self.world_size, self.backend = rank, world_size, None
        self.calls: list[str] = []
        self.envelope = envelope

    @property
    def is_rank0(self) -> bool:
        return self.global_rank == 0

    def broadcast_object(self, value, src=0, *, group=None):
        self.calls.append("broadcast_object")
        return value if self.is_rank0 else self.envelope

    def all_gather_object(self, value, *, group=None):
        self.calls.append("all_gather_object")
        return [value] * self.world_size

    def agree_phase_status(self, status, detail="", *, group=None):
        self.calls.append("agree_phase_status")
        return PhaseOutcome(
            statuses=[PhaseStatus(status)] * self.world_size, details=[detail] * self.world_size
        )

    def any_bool(self, value):
        self.calls.append("any_bool")
        return bool(value)


class _T:
    def __init__(self) -> None:
        self.value = 0

    def __call__(self) -> int:
        return self.value


def _mgr(path: Path, t=None, **kw) -> CheckpointManager:
    if t is not None:
        kw.update(save_interval_transitions=INTERVAL, transitions_provider=t)
    return CheckpointManager(
        str(path), "exp", logger=MagicMock(), save_interval=kw.pop("save_interval", 10**9), **kw
    )


def test_threshold_cursor_travels_only_when_the_periodic_gate_was_due(tmp_path: Path) -> None:
    t = _T()
    mgr = _mgr(tmp_path, t, save_best=True, save_best_after=0)
    ctx = _Ctx(0)
    coordinator = CheckpointCoordinator(mgr, _Algo(), ctx)
    t.value = 50  # best gate open, no threshold crossed
    assert mgr.prepare_step(0, {REWARD_METRIC_KEY: 1.0})
    coordinator.periodic(0, {REWARD_METRIC_KEY: 1.0})
    assert ctx.calls == []  # a best-only save moves no cursor and broadcasts nothing
    t.value = 120  # k = 1 crossed
    coordinator.periodic(1, {REWARD_METRIC_KEY: 0.5})
    assert ctx.calls == ["broadcast_object"] and mgr.committed_cursor == 1


def test_a_peer_adopts_rank0_cursor_and_keeps_it_after_a_failed_save(tmp_path: Path) -> None:
    t = _T()
    t.value = 120
    peer = _mgr(tmp_path, t)
    coordinator = CheckpointCoordinator(peer, _Algo(), _Ctx(1, envelope=(False, None, 1)))
    coordinator.periodic(0, {})
    assert peer.committed_cursor == 1 and not peer.periodic_due(1)
    t.value = 220
    failed = CheckpointCoordinator(
        peer, _Algo(), _Ctx(1, envelope=(True, None, 1))
    )  # rank 0's write failed
    failed.periodic(1, {})
    assert peer.committed_cursor == 1 and peer.periodic_due(2)


def test_the_update_cadence_adds_no_coordinator_collective(tmp_path: Path) -> None:
    ctx = _Ctx(0)
    mgr = _mgr(tmp_path, save_interval=1)
    coordinator = CheckpointCoordinator(mgr, _Algo(), ctx)
    for update in range(3):
        coordinator.settle()
        coordinator.periodic(update, {REWARD_METRIC_KEY: 0.0})
    assert ctx.calls == [
        "any_bool",
        "any_bool",
    ]  # only the deferred save agreements the loop always had
    coordinator.agree_startup()
    assert ctx.calls[-1] == "all_gather_object" and ctx.calls.count("all_gather_object") == 1


def test_a_shard_writer_records_its_rank_layout(tmp_path: Path) -> None:
    mgr = _mgr(tmp_path, save_interval=1, prune_on_save=False)
    coordinator = CheckpointCoordinator(mgr, _Algo(shards=True), DistributedContext(device="cpu"))
    coordinator.periodic(0, {REWARD_METRIC_KEY: 0.0})
    path = next(tmp_path.glob("last_exp_*.pth"))
    assert CheckpointManager.load_train_loop_state(str(path))[RANK_LAYOUT_KEY] == {"world_size": 1}
    legacy = _mgr(tmp_path / "legacy", save_interval=1)
    CheckpointCoordinator(legacy, _Algo(), DistributedContext(device="cpu")).periodic(
        0, {REWARD_METRIC_KEY: 0.0}
    )
    assert (
        CheckpointManager.load_train_loop_state(str(next((tmp_path / "legacy").glob("last_*.pth"))))
        == {}
    )


def test_a_different_world_size_is_refused_before_anything_is_restored(tmp_path: Path) -> None:
    path = tmp_path / "ckpt.pth"
    torch.save({"w": 1, "update": 3, "train_loop": {RANK_LAYOUT_KEY: {"world_size": 4}}}, path)
    algo = _Algo(shards=True)
    coordinator = CheckpointCoordinator(
        _mgr(tmp_path / "run", prune_on_save=False), algo, DistributedContext(device="cpu")
    )
    with pytest.raises(ValueError, match="written by 4 rank\\(s\\) and this run has 1"):
        coordinator.resume(str(path))
    assert algo.restored == 0
    # a checkpoint of a non-shard algorithm is not checked
    plain = CheckpointCoordinator(
        _mgr(tmp_path / "plain"), _Algo(), DistributedContext(device="cpu")
    )
    assert plain.resume(str(path)).start_update == 3


def test_a_removed_opt_in_is_reported_once_on_rank0(tmp_path: Path, capsys) -> None:
    t = _T()
    t.value = 120
    saving = _mgr(tmp_path / "saved", t)
    CheckpointCoordinator(saving, _Algo(), DistributedContext(device="cpu")).periodic(0, {})
    path = next((tmp_path / "saved").glob("last_*.pth"))
    resumed = CheckpointCoordinator(
        _mgr(tmp_path / "off"), _Algo(), DistributedContext(device="cpu")
    )
    assert resumed.resume(str(path)).start_update == 1
    assert capsys.readouterr().out.count("saved cadence cursor is ignored") == 1


def test_group_validation(tmp_path: Path, monkeypatch) -> None:
    import torch.distributed as dist

    mgr = _mgr(tmp_path)
    with_backend = SimpleNamespace(backend=object(), world_size=2, global_rank=0)
    with pytest.raises(ValueError, match="owns its transport"):
        CheckpointCoordinator(mgr, _Algo(), with_backend, group=object())
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 3)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    with pytest.raises(ValueError, match="same numbering"):
        CheckpointCoordinator(
            mgr, _Algo(), SimpleNamespace(backend=None, world_size=2, global_rank=0), group=object()
        )
    ctx = DistributedContext(device="cpu", world_size=2)
    ctx.backend = object()
    with pytest.raises(ValueError, match="owns its transport"):
        ctx.broadcast_object(1, group=object())


def test_a_host_loop_drives_the_protocol_around_its_own_manager(tmp_path: Path) -> None:
    """The call sequence of a host with its own loop: the host builds the manager (with its own extra state),
    passes no training-loop state, checks its extra state locally on resume, and marks completion only when its
    iteration budget finished."""
    task_slots = {"reach": 0, "lift": 1}

    def build_manager(path: Path) -> CheckpointManager:
        return CheckpointManager(
            str(path),
            "host",
            save_interval=2,
            keep_last=1,
            logger=MagicMock(),
            extra_state_provider=lambda: {"task_slots": dict(task_slots)},
        )

    ctx = DistributedContext(device="cpu")
    first = CheckpointCoordinator(build_manager(tmp_path / "a"), _Algo(), ctx)
    first.agree_startup()
    for iteration in range(3):
        first.settle()
        if first.ckpt_mgr.prepare_step(iteration, {REWARD_METRIC_KEY: 1.0}):
            first.periodic(iteration, {REWARD_METRIC_KEY: 1.0}, None)
    first.settle()
    interrupted = first.final(3, None, completed=False)
    assert interrupted is not None and not (tmp_path / "a" / "final_checkpoint.txt").exists()

    seen = []
    algo = _Algo()
    second = CheckpointCoordinator(build_manager(tmp_path / "b"), algo, ctx)
    resumed = second.resume(interrupted, extra_state_restorer=seen.append)
    assert resumed.start_update == 3 and algo.restored == 1
    assert seen == [
        {"task_slots": task_slots}
    ]  # the host's local check ran inside the learner restore
    assert resumed.train_loop_state == {}
    second.agree_startup()
    final = second.final(4, None, completed=True)
    assert (tmp_path / "b" / "final_checkpoint.txt").read_text().strip() == Path(final).name


@pytest.mark.parametrize(
    "peer_ckpt",
    [
        None,  # the peer has the cadence off
        {"interval": 2 * INTERVAL, "last_completed_k": 0},  # another interval
        {"interval": INTERVAL, "last_completed_k": 1},  # another cursor
    ],
)
def test_startup_refuses_a_peer_with_other_schedule_state(tmp_path: Path, peer_ckpt) -> None:
    ctx = _Ctx(0)
    ctx.all_gather_object = lambda value, *, group=None: [value, {**value, "ckpt": peer_ckpt}]
    coordinator = CheckpointCoordinator(_mgr(tmp_path, _T()), _Algo(), ctx)
    with pytest.raises(RuntimeError, match="schedule state differs across ranks"):
        coordinator.agree_startup()


def test_the_group_reaches_torch_only_when_given(monkeypatch) -> None:
    import torch.distributed as dist

    seen = []

    def broadcast_object_list(payload, src, **kwargs):
        seen.append(("broadcast", kwargs))

    def all_gather_object(gathered, value, **kwargs):
        seen.append(("all_gather", kwargs))
        gathered[:] = [value, value]

    monkeypatch.setattr(dist, "broadcast_object_list", broadcast_object_list)
    monkeypatch.setattr(dist, "all_gather_object", all_gather_object)
    ctx = DistributedContext(device="cpu", world_size=2)
    group = object()
    ctx.broadcast_object(1)
    ctx.broadcast_object(1, group=group)
    ctx.agree_phase_status(PhaseStatus.OK)
    ctx.agree_phase_status(PhaseStatus.OK, group=group)
    assert seen == [
        ("broadcast", {}),
        ("broadcast", {"group": group}),
        ("all_gather", {}),
        ("all_gather", {"group": group}),
    ]


@pytest.mark.parametrize("supplied", [False, True])
def test_the_loop_agrees_startup_once_only_for_a_coordinator_it_builds(
    supplied: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dex_rl.config import EvaluationConfig
    from dex_rl.utils import training

    agreed: list = []
    monkeypatch.setattr(CheckpointCoordinator, "agree_startup", lambda self: agreed.append(self))
    exp = _run_config(num_updates=2)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    algo, ckpt, ctx = _FakeAlgorithm(), _FakeCheckpointManager(), _FakeDistributedContext()
    host = CheckpointCoordinator(ckpt, algo, ctx) if supplied else None
    training.default_train_loop(
        collector=_FakeTrainingCollector(),
        algo=algo,
        dist_ctx=ctx,
        exp=exp,
        start_update=0,
        print_logger=None,
        logger=_FakeLogger(),
        ckpt_mgr=ckpt,
        checkpoint_coordinator=host,
    )
    assert len(agreed) == (0 if supplied else 1)
