"""``run_sync_training`` resume order through the REAL ``CheckpointManager`` -- the learner (and with it the persisted
transition count T) is restored BEFORE the checkpoint-cadence cursor is validated/adopted; the controller's host restore + update rebase
run under the resume condition for world 1 AND world 2; a fresh two-rank start with a controller does not touch checkpoint state."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from dex_rl.config import EvaluationConfig, TrainingRunConfig
from dex_rl.core.algorithm import Algorithm
from dex_rl.utils import checkpoint, logger, training
from dex_rl.utils.checkpoint import CKPT_SCHEDULE_KEY, REWARD_METRIC_KEY, CheckpointManager
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.training_control import ControlResult, TrainingController

INTERVAL = 20  # save_interval_transitions; C = 4 transitions per update -> k=1 at update 5 (T=20), k=2 at update 10


class _TAlgo(Algorithm):
    """A learner whose checkpoint carries the persisted transition count: restore_checkpoint sets T (what FB does)."""

    policy = torch.nn.Linear(1, 1)
    critic = None
    aux_heads = None
    device = "cpu"

    def __init__(self) -> None:
        self.T = 0
        self.restored = []

    def global_transitions(self) -> int:
        return int(self.T)

    def checkpoint_state(self) -> dict:
        return {"T": int(self.T)}

    def restore_checkpoint(self, state: dict) -> None:
        self.T = int(state["T"])
        self.restored.append(dict(state))

    def update(self) -> dict:
        return {}

    def close(self) -> None:
        pass


class _Host(TrainingController):
    def __init__(self, rebase_to: int | None = None) -> None:
        self.restored = []
        self.rebase_to = rebase_to
        self.started = []

    def after_rollout(self, rollout):
        return ControlResult()

    def start(self, run_dir):
        self.started.append(run_dir)

    def checkpoint_extra_state(self):
        return {"host": 1}

    def restore_checkpoint_extra_state(self, state):
        self.restored.append(state)

    def resume_update(self, checkpoint_update):
        return checkpoint_update if self.rebase_to is None else self.rebase_to


def _exp(num_updates=12, *, threshold=True):
    kw = dict(
        experiment_name="resume_order",
        device="cpu",
        num_envs=2,
        num_updates=num_updates,
        save_interval=10**6,
        evaluation=EvaluationConfig(enabled=False),
    )
    if threshold:
        kw["save_interval_transitions"] = INTERVAL
    return TrainingRunConfig(**kw)


def _write_checkpoint(tmp_path: Path, *, update: int, T: int, threshold=True, extra=None) -> Path:
    """A checkpoint written by the REAL manager in threshold mode (so it carries the cadence cursor) at a given update / T."""
    algo = _TAlgo()
    algo.T = T
    mgr = CheckpointManager(
        str(tmp_path / "src"),
        "resume_order",
        save_interval=10**6,
        save_best=False,
        save_interval_transitions=INTERVAL if threshold else None,
        transitions_provider=algo.global_transitions if threshold else None,
        extra_state_provider=(lambda: extra) if extra is not None else None,
    )
    path = mgr.step(update - 1, {REWARD_METRIC_KEY: 0.0}, algo) if threshold else None
    if (
        path is None
    ):  # legacy mode or a T that is not a crossing: save through the final-save path (carries the committed cursor)
        path = mgr.save_final(update, algo)
    return Path(path)


def _run(
    tmp_path: Path,
    *,
    ctx,
    resume: Path | None,
    controller=None,
    threshold=True,
    num_updates=12,
    algo=None,
):
    algo = algo or _TAlgo()
    loop = Mock()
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
            exp=_exp(num_updates, threshold=threshold),
            dist_ctx=ctx,
            args=SimpleNamespace(resume=None if resume is None else str(resume)),
            log_dir_root=str(tmp_path / f"runs-{ctx.global_rank}"),
            training_controller=controller,
            print_arch=False,
        )
    assert loop.called
    a = loop.call_args.args
    return {"algo": algo, "start_update": a[4], "ckpt_mgr": a[7]}


def test_threshold_resume_restores_the_learner_before_validating_the_cursor(tmp_path):
    ckpt = _write_checkpoint(tmp_path, update=7, T=28)  # saved at T=28 with cursor k=1
    assert CheckpointManager.load_train_loop_state(str(ckpt))[CKPT_SCHEDULE_KEY] == {
        "interval": INTERVAL,
        "last_completed_k": 1,
        "T": 28,
    }
    r = _run(
        tmp_path, ctx=DistributedContext(device="cpu"), resume=ckpt
    )  # the fresh learner has T=0 before the restore
    assert r["algo"].T == 28 and r["start_update"] == 7
    assert (
        r["ckpt_mgr"]._ckpt_schedule_last_completed_k == 1
        and r["ckpt_mgr"].periodic_due(7) is False
    )  # k=2 is at T=40, not yet
    # strict mismatch refusal preserved: a checkpoint whose saved T disagrees with the restored learner T is refused
    bad = torch.load(ckpt, map_location="cpu")
    bad["T"] = 27
    p = ckpt.with_name("tampered.pth")
    torch.save(bad, p)
    with pytest.raises(ValueError, match="differs from the restored algorithm T=27"):
        _run(tmp_path, ctx=DistributedContext(device="cpu"), resume=p)


def test_already_final_resume_enters_the_loop_at_num_updates_with_the_cursor_adopted(tmp_path):
    ckpt = _write_checkpoint(
        tmp_path, update=12, T=48
    )  # final save at num_updates (cursor k=2 committed by the final path)
    r = _run(tmp_path, ctx=DistributedContext(device="cpu"), resume=ckpt, num_updates=12)
    assert (
        r["start_update"] == 12
        and r["algo"].T == 48
        and r["ckpt_mgr"]._ckpt_schedule_last_completed_k == 2
    )


def test_world1_legacy_resume_runs_the_controller_host_restore_and_rebase(tmp_path):
    ckpt = _write_checkpoint(tmp_path, update=7, T=28, threshold=False, extra={"host": 1})
    host = _Host(rebase_to=3)
    r = _run(
        tmp_path,
        ctx=DistributedContext(device="cpu"),
        resume=ckpt,
        controller=host,
        threshold=False,
    )
    assert (
        host.restored == [{"host": 1}] and r["start_update"] == 3 and host.started
    )  # host restored and the update rebased on world 1
    # a fresh world-1 start with a controller never touches checkpoint state
    host2 = _Host()
    r2 = _run(
        tmp_path,
        ctx=DistributedContext(device="cpu"),
        resume=None,
        controller=host2,
        threshold=False,
    )
    assert host2.restored == [] and r2["start_update"] == 0


def _two_rank_worker(rank: int, init_file: str, out_dir: str, scenario: str, ckpt: str) -> None:
    import torch.distributed as dist

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    ctx = DistributedContext(device="cpu", local_rank=rank, global_rank=rank, world_size=2)
    host = _Host(rebase_to=None)
    res = {"rank": rank, "error": None}
    try:
        r = _run(
            Path(out_dir),
            ctx=ctx,
            resume=None if scenario == "fresh" else Path(ckpt),
            controller=host,
        )
        res.update(
            start_update=r["start_update"],
            T=r["algo"].T,
            cursor=r["ckpt_mgr"]._ckpt_schedule_last_completed_k,
            host_restored=host.restored,
        )
    except BaseException as exc:  # noqa: BLE001
        res["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(res, default=str))
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("scenario", ["fresh", "resume"])
def test_two_rank_controller_fresh_and_resume(tmp_path, scenario):
    import torch.multiprocessing as mp

    ckpt = _write_checkpoint(tmp_path, update=7, T=28, extra={"host": 1})
    out = tmp_path / scenario
    out.mkdir()
    init = tmp_path / f"rdv-{scenario}"
    procs = [
        mp.get_context("spawn").Process(
            target=_two_rank_worker, args=(r, str(init), str(out), scenario, str(ckpt))
        )
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=10)
            pytest.fail("a rank hung")
    r0, r1 = [json.loads((out / f"rank{r}.json").read_text()) for r in range(2)]
    assert r0["error"] is None and r1["error"] is None, (
        r0,
        r1,
    )  # fresh distributed start with a controller: no UnboundLocalError
    if scenario == "fresh":
        assert (
            r0["start_update"] == r1["start_update"] == 0
            and r0["host_restored"] == r1["host_restored"] == []
            and r0["cursor"] == r1["cursor"] == 0
        )
    else:
        assert r0["start_update"] == r1["start_update"] == 7 and r0["T"] == r1["T"] == 28
        assert (
            r0["host_restored"] == r1["host_restored"] == [{"host": 1}]
        )  # host restored on BOTH ranks under resume
        assert (
            r0["cursor"] == r1["cursor"] == 1
        )  # cursor adopted after the learner restore, agreed across ranks


class _ShardTAlgo(_TAlgo):
    """A shard writer that records the resume hooks in call order; ``refuse_rank`` refuses in preflight."""

    writes_rank_shards = True

    def __init__(self, refuse_rank: int | None = None, rank: int = 0) -> None:
        super().__init__()
        self.calls = []
        self.refuse = refuse_rank == rank

    def restore_checkpoint(self, state: dict) -> None:
        self.calls.append("restore_checkpoint")
        super().restore_checkpoint(state)

    def preflight_rank_shard(self, resume_path, state, start_update) -> None:
        self.calls.append(("preflight_rank_shard", start_update, int(state["T"])))
        if self.refuse:
            raise ValueError("shard sha mismatch")

    def restore_rank_shard(self, resume_path, start_update) -> None:
        self.calls.append(("restore_rank_shard", start_update))


def test_shard_resume_preflights_before_the_learner_restore(tmp_path):
    ckpt = _write_checkpoint(tmp_path, update=7, T=28)
    algo = _ShardTAlgo()
    r = _run(tmp_path, ctx=DistributedContext(device="cpu"), resume=ckpt, algo=algo)
    assert algo.calls == [
        ("preflight_rank_shard", 7, 28),
        "restore_checkpoint",
        ("restore_rank_shard", 7),
    ]
    assert r["algo"].T == 28 and r["start_update"] == 7


def test_fresh_shard_start_runs_no_resume_hook(tmp_path):
    algo = _ShardTAlgo()
    _run(tmp_path, ctx=DistributedContext(device="cpu"), resume=None, algo=algo)
    assert algo.calls == []


def test_shard_preflight_refusal_leaves_the_learner_untouched(tmp_path):
    ckpt = _write_checkpoint(tmp_path, update=7, T=28)
    algo = _ShardTAlgo(refuse_rank=0)
    with pytest.raises(ValueError, match="shard sha mismatch"):
        _run(tmp_path, ctx=DistributedContext(device="cpu"), resume=ckpt, algo=algo)
    assert algo.calls == [("preflight_rank_shard", 7, 28)] and algo.T == 0 and algo.restored == []


def _preflight_refusal_worker(rank: int, init_file: str, out_dir: str, ckpt: str) -> None:
    import torch.distributed as dist

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    ctx = DistributedContext(device="cpu", local_rank=rank, global_rank=rank, world_size=2)
    algo = _ShardTAlgo(refuse_rank=1, rank=rank)
    res = {"rank": rank, "error": None}
    try:
        _run(Path(out_dir), ctx=ctx, resume=Path(ckpt), algo=algo)
    except BaseException as exc:  # noqa: BLE001
        res["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        res.update(calls=[list(c) if isinstance(c, tuple) else c for c in algo.calls], T=algo.T)
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(res))
        if dist.is_initialized():
            dist.destroy_process_group()


def test_two_rank_peer_preflight_refusal_stops_both_ranks_before_any_restore(tmp_path):
    import torch.multiprocessing as mp

    ckpt = _write_checkpoint(tmp_path, update=7, T=28)
    out = tmp_path / "out"
    out.mkdir()
    procs = [
        mp.get_context("spawn").Process(
            target=_preflight_refusal_worker, args=(r, str(tmp_path / "rdv"), str(out), str(ckpt))
        )
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=10)
            pytest.fail("a rank hung")
    r0, r1 = [json.loads((out / f"rank{r}.json").read_text()) for r in range(2)]
    assert r1["error"] == "ValueError: shard sha mismatch"
    assert r0["error"] is not None and "rank shard preflight" in r0["error"], r0
    for r in (r0, r1):
        assert r["calls"] == [["preflight_rank_shard", 7, 28]] and r["T"] == 0, r
