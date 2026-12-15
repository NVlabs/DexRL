"""The REAL default_train_loop over two gloo ranks: the periodic-save outcome is agreed before the matched
rank-shard hook (a rank-0 save failure skips the hook on every rank and surfaces as the same error on both), two saves run the hook
with identical generations on both ranks, every rank receives the same kept generations after each committed save, and the completion marker is
published only after the final shard hook. A loop that builds its own coordinator refuses ranks whose schedule digests
differ before the first rollout; a coordinator the host supplies is the host's to agree."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

from tests.training_fixtures import (
    _FakeAlgorithm,
    _FakeCheckpointManager,
    _FakeTrainingCollector,
    _run_config,
)


class _ShardAlgo(_FakeAlgorithm):
    """Records the hook calls in order; the hook's collectives mirror FB's (broadcast of the shared path, one all-gather)."""

    writes_rank_shards = True

    def __init__(self, ctx, fail_final_on_rank: int | None = None) -> None:
        super().__init__()
        self.ctx = ctx
        self.events: list = []
        self.kept: list = []
        self.fail_final_on_rank = fail_final_on_rank

    def rank_shard_checkpoint(self, generation: int, shared_path):
        path = self.ctx.broadcast_object(shared_path)
        self.events.append(("hook", generation, path))
        self.ctx.all_gather_object(("staged", generation))
        if generation == 5 and self.ctx.global_rank == self.fail_final_on_rank:
            raise OSError(
                "injected final shard failure after the hook's last collective"
            )  # the peer has already returned
        return "shards"

    def prune_rank_shards(self, kept_generations):
        self.kept.append(list(kept_generations))


class _Mgr(_FakeCheckpointManager):
    def __init__(self, fail_at: set[int], log: list, digest_extra: int | None = None) -> None:
        super().__init__()
        self.fail_at = fail_at
        self.log = log
        self.digest_extra = digest_extra
        self.periodic_path = "last_fake.pth"

    def prepare_step(self, update, metrics):
        return update in (1, 3)  # two periodic saves (rounds 1 and 3)

    def step(self, update, metrics, algo, train_loop_state=None):
        if update in self.fail_at:
            raise OSError(f"injected save failure at update {update}")
        self.log.append(("step", update))
        return super().step(update, metrics, algo, train_loop_state)

    def save_final(self, update, algo, train_loop_state=None):
        self.log.append(("final", update))
        return super().save_final(update, algo, train_loop_state)

    def mark_complete(self, path):
        self.log.append(("mark_complete", path))
        super().mark_complete(path)

    def schedule_digest(self):
        return {"n": len(self.log), "extra": self.digest_extra}


def _worker(rank: int, init_file: str, out_dir: str, scenario: str) -> None:
    import torch.distributed as dist

    from dex_rl.config import EvaluationConfig
    from dex_rl.utils import training
    from dex_rl.utils.checkpoint_coordinator import CheckpointCoordinator
    from dex_rl.utils.distributed import DistributedContext

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    ctx = DistributedContext(device="cpu", local_rank=rank, global_rank=rank, world_size=2)
    algo = _ShardAlgo(ctx, fail_final_on_rank=(1 if scenario == "fail_final_shard_rank1" else None))
    log: list = []
    mismatch = scenario.startswith("digest_mismatch")
    mgr = _Mgr(
        fail_at=({3} if scenario == "fail_second_save" else set()),
        log=log,
        digest_extra=(rank if mismatch else None),
    )
    supplied = (
        CheckpointCoordinator(mgr, algo, ctx) if scenario == "digest_mismatch_supplied" else None
    )
    exp = _run_config(num_updates=5)
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    result = {"rank": rank, "error": None}
    try:
        training.default_train_loop(
            collector=_FakeTrainingCollector(),
            algo=algo,
            dist_ctx=ctx,
            exp=exp,
            start_update=0,
            print_logger=None,
            logger=_FakeLoggerLike(),
            ckpt_mgr=mgr,
            checkpoint_coordinator=supplied,
        )
    except BaseException as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result.update(
            events=[list(e) for e in algo.events], log=[list(x) for x in log], kept=algo.kept
        )
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(result, default=str))
        if dist.is_initialized():
            dist.destroy_process_group()


class _FakeLoggerLike:
    def log(self, metrics, update):
        pass

    def close(self):
        pass


def _run(tmp_path, scenario):
    import torch.multiprocessing as mp

    out = tmp_path / scenario
    out.mkdir()
    init = tmp_path / f"rdv-{scenario}"
    procs = [
        mp.get_context("spawn").Process(target=_worker, args=(r, str(init), str(out), scenario))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=120)
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=10)
            pytest.fail("a rank hung")
    assert [p.exitcode for p in procs] == [0, 0]  # no hidden abort after a rank wrote its result
    return [json.loads((out / f"rank{r}.json").read_text()) for r in range(2)]


def test_two_saves_run_the_hook_identically_and_completion_is_published_last(tmp_path):
    r0, r1 = _run(tmp_path, "ok")
    assert r0["error"] is None and r1["error"] is None
    hooks0 = [e for e in r0["events"] if e[0] == "hook"]
    hooks1 = [e for e in r1["events"] if e[0] == "hook"]
    assert (
        [h[1] for h in hooks0] == [h[1] for h in hooks1] == [2, 4, 5]
    )  # saves at rounds 1 and 3 -> generations 2 and 4; final 5
    assert all(
        h[2] is not None for h in hooks1
    )  # rank 1 received rank 0's shared path through the hook's broadcast
    kinds0 = [x[0] for x in r0["log"]]
    assert kinds0 == [
        "step",
        "step",
        "final",
        "mark_complete",
    ]  # completion marker published AFTER the final hook (hook runs between final and mark)
    # rank 0's kept generations reached both ranks after each committed save (the fake manager keeps the newest)
    assert r0["kept"] == r1["kept"] == [[2], [4], [5]]


def test_rank0_save_failure_skips_the_hook_everywhere_and_surfaces_on_both_ranks(tmp_path):
    r0, r1 = _run(tmp_path, "fail_second_save")
    assert r0["error"] and "injected save failure at update 3" in r0["error"]
    assert r1["error"] and "checkpoint step 3 failed on another rank" in r1["error"]
    hooks0 = [e[1] for e in r0["events"] if e[0] == "hook"]
    hooks1 = [e[1] for e in r1["events"] if e[0] == "hook"]
    assert (
        hooks0 == hooks1 == [2]
    )  # the failed save's generation never reached the hook on either rank


def test_a_peer_final_shard_failure_after_its_last_collective_blocks_the_completion_marker(
    tmp_path,
):
    """Rank 1's final shard hook fails after its last collective while rank 0's returns; the marker must not be
    published (it would point at a checkpoint missing rank 1's shard) and both ranks must fail."""
    r0, r1 = _run(tmp_path, "fail_final_shard_rank1")
    assert [x[0] for x in r0["log"]] == ["step", "step", "final"]  # no mark_complete on rank 0
    assert r1["error"] and "injected final shard failure" in r1["error"]
    assert (
        r0["error"]
        and "rank shard checkpoint generation 5" in r0["error"]
        and "injected final shard failure" in r0["error"]
    )
    assert not any(x[0] == "mark_complete" for x in r1["log"])
    assert (
        [e[1] for e in r0["events"] if e[0] == "hook"]
        == [e[1] for e in r1["events"] if e[0] == "hook"]
        == [2, 4, 5]
    )


def test_a_loop_built_coordinator_refuses_differing_schedule_digests_before_the_first_rollout(
    tmp_path,
):
    r0, r1 = _run(tmp_path, "digest_mismatch")
    for r in (r0, r1):
        assert r["error"] and "schedule state differs across ranks" in r["error"]
        assert r["events"] == [] and r["log"] == []  # nothing saved, no hook


def test_a_supplied_coordinator_is_not_agreed_again_by_the_loop(tmp_path):
    r0, r1 = _run(tmp_path, "digest_mismatch_supplied")
    assert r0["error"] is None and r1["error"] is None  # the host owns the agreement
    assert [x[0] for x in r0["log"]] == ["step", "step", "final", "mark_complete"]
