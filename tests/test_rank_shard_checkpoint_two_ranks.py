"""The rank-shard hook on the REAL default_train_loop and a REAL CheckpointManager over two gloo ranks.

The hook mirrors FB's collectives (broadcast of the shared path, one all-gather, a typed status vote). Covered: a
final save off and on a save boundary, a peer failure after its last hook collective, which must leave the
previous generation's file in place and fail both ranks, and retention: every rank prunes its own shard files to the
generations whose shared file survived, with shards in one shared directory or in a directory per rank (node-local
storage), and with the coordinator's collectives on a separate Gloo group. (save_best with rank shards is refused at
loop start.)
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import pytest

from tests.training_fixtures import _FakeAlgorithm, _FakeTrainingCollector, _run_config


class _ShardAlgo(_FakeAlgorithm):
    writes_rank_shards = True

    def __init__(self, ctx, shard_dir: Path, fail_on_rank1_at: int | None = None) -> None:
        super().__init__()
        self.ctx = ctx
        self.shard_dir = shard_dir
        self.hooks: list = []
        self.kept: list = []
        self.fail_on_rank1_at = fail_on_rank1_at

    def checkpoint_state(self) -> dict:
        return {"w": 0}

    def rank_shard_checkpoint(self, generation: int, shared_path):
        from dex_rl.utils.distributed import PhaseStatus

        path = self.ctx.broadcast_object(shared_path)
        self.ctx.all_gather_object(("staged", generation))
        self.ctx.agree_phase_status(PhaseStatus.OK).raise_if_failed(f"fake shards {generation}")
        self.hooks.append([generation, Path(path).name.split("_rew_")[0]])
        if generation == self.fail_on_rank1_at and self.ctx.global_rank == 1:
            raise OSError(f"injected shard failure after the last collective at {generation}")
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        (self.shard_dir / f"gen{generation}_rank{self.ctx.global_rank}.shard").write_text("x")

    def own_shards(self) -> list[int]:
        return sorted(int(p.name[3:].split("_")[0]) for p in self.shard_dir.glob(f"gen*_rank{self.ctx.global_rank}.shard"))

    def prune_rank_shards(self, kept_generations: list[int]) -> None:
        self.kept.append(list(kept_generations))
        for generation in self.own_shards():
            if generation not in kept_generations:
                (self.shard_dir / f"gen{generation}_rank{self.ctx.global_rank}.shard").unlink()


class _RewardCollector(_FakeTrainingCollector):
    """Mean episode reward follows a fixed schedule, one value per update."""

    def __init__(self, rewards) -> None:
        super().__init__()
        self.rewards = list(rewards)

    def __iter__(self):
        for reward in self.rewards:
            self.train_epochs += 1
            self.mean_episode_reward = float(reward)
            yield


class _Logger:
    def log(self, metrics, update):
        pass

    def close(self):
        pass


SCENARIOS = {
    # name: (rewards per update, CheckpointManager kwargs, rank-1 failure generation, shard layout, control group)
    "final_off_boundary": ([1] * 5, dict(save_interval=2, keep_last=1), None, "shared", False),
    "final_on_boundary": ([1] * 4, dict(save_interval=2, keep_last=1), None, "shared", False),
    "peer_fails_at_4": ([1] * 6, dict(save_interval=2, keep_last=1), 4, "shared", False),
    "node_local_keep_2": ([1] * 6, dict(save_interval=2, keep_last=2), None, "per_rank", False),
    "control_group": ([1] * 6, dict(save_interval=2, keep_last=1), None, "per_rank", True),
    "paused_retention": ([1] * 5, dict(save_interval=2, keep_last=1), None, "per_rank", False),
}


def _worker(rank: int, init_file: str, out_dir: str, scenario: str) -> None:
    import torch.distributed as dist

    from dex_rl.config import EvaluationConfig
    from dex_rl.utils import training
    from dex_rl.utils.checkpoint import CheckpointManager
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
    rewards, ckpt_kw, fail_at, layout, use_group = SCENARIOS[scenario]
    shard_dir = Path(out_dir, "shards" if layout == "shared" else f"node{rank}-shards")
    algo = _ShardAlgo(ctx, shard_dir, fail_on_rank1_at=fail_at)
    nn_dir = Path(out_dir, "nn")
    paused = scenario == "paused_retention"

    @contextmanager
    def pruning_guard() -> Iterator[bool]:
        yield not paused

    ckpt = CheckpointManager(
        str(nn_dir), "exp", prune_on_save=False, pruning_guard=pruning_guard, **ckpt_kw
    )
    group = dist.new_group(backend="gloo") if use_group else None
    coordinator = CheckpointCoordinator(ckpt, algo, ctx, group=group) if use_group else None
    if use_group:
        # the coordinator's own exchanges ride the group; record which ones reach the default group
        seen = []
        for name in ("broadcast_object", "agree_phase_status", "all_gather_object"):
            real = getattr(ctx, name)

            def spy(*args, _real=real, _name=name, **kwargs):
                seen.append([_name, kwargs.get("group") is group])
                return _real(*args, **kwargs)

            setattr(ctx, name, spy)
    exp = _run_config(num_updates=len(rewards))
    exp.evaluation = EvaluationConfig(enabled=False)
    exp.evaluation_schedule = None
    result = {"rank": rank, "error": None}
    try:
        if scenario == "paused_retention":
            coordinator = CheckpointCoordinator(ckpt, algo, ctx)
            coordinator.periodic(1, {})
            coordinator.settle()
            coordinator.periodic(3, {})
            coordinator.settle()
            coordinator.final(5, completed=False)
            result["paused_shards"] = algo.own_shards()
            paused = False
            coordinator.periodic(5, {})
            coordinator.settle()
        else:
            training.default_train_loop(
                collector=_RewardCollector(rewards),
                algo=algo,
                dist_ctx=ctx,
                exp=exp,
                start_update=0,
                print_logger=None,
                logger=_Logger(),
                ckpt_mgr=ckpt,
                checkpoint_coordinator=coordinator,
            )
    except BaseException as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:  # the loop's teardown has destroyed the process group; only rank 0's own file listing is asserted
        result["hooks"] = algo.hooks
        result["kept"] = algo.kept
        result["own_shards"] = algo.own_shards()
        result["exchanges"] = seen if use_group else None
        result["lasts"] = sorted(p.name.split("_rew_")[0] for p in nn_dir.glob("last_exp_ep_*.pth"))
        result["bests"] = sorted(p.name for p in nn_dir.glob("best_*.pth"))
        marker = nn_dir / "final_checkpoint.txt"
        result["marker"] = marker.read_text().strip().split("_rew_")[0] if marker.exists() else None
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(result, default=str))
        if dist.is_initialized():
            dist.destroy_process_group()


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
    assert [p.exitcode for p in procs] == [0, 0]
    return [json.loads((out / f"rank{r}.json").read_text()) for r in range(2)]


def test_a_final_save_off_the_boundary_is_hooked_and_on_the_boundary_is_not_repeated(tmp_path):
    r0, r1 = _run(tmp_path, "final_off_boundary")
    assert r0["error"] is None and r1["error"] is None
    assert [h[0] for h in r0["hooks"]] == [h[0] for h in r1["hooks"]] == [2, 4, 5]
    assert r0["lasts"] == ["last_exp_ep_5"] and r0["marker"] == "last_exp_ep_5"
    r0, r1 = _run(tmp_path, "final_on_boundary")
    assert r0["error"] is None and r1["error"] is None
    assert [h[0] for h in r0["hooks"]] == [h[0] for h in r1["hooks"]] == [2, 4]
    assert r0["lasts"] == ["last_exp_ep_4"] and r0["marker"] == "last_exp_ep_4"


def test_a_peer_failure_after_its_last_hook_collective_keeps_the_previous_generation(tmp_path):
    r0, r1 = _run(tmp_path, "peer_fails_at_4")
    assert r1["error"] and "injected shard failure" in r1["error"]
    assert r0["error"] and "rank shard checkpoint generation 4" in r0["error"]
    assert r0["lasts"] == ["last_exp_ep_2", "last_exp_ep_4"]  # generation 2 was not pruned
    assert r0["marker"] is None
    assert r0["kept"] == r1["kept"] == [[2]]  # no retention for the failed generation
    assert r0["own_shards"] == [2, 4]  # rank 0's staged generation-4 shard is not pruned, nor generation 2's


def test_every_rank_prunes_its_own_shards_to_the_surviving_generations(tmp_path):
    r0, r1 = _run(tmp_path, "final_off_boundary")  # one shared shard directory
    assert r0["kept"] == r1["kept"] == [[2], [4], [5]]
    assert r0["own_shards"] == r1["own_shards"] == [5]
    r0, r1 = _run(tmp_path, "node_local_keep_2")  # a directory per rank, two generations kept
    assert r0["error"] is None and r1["error"] is None
    assert r0["kept"] == r1["kept"] == [[2], [2, 4], [4, 6]]
    assert r0["own_shards"] == r1["own_shards"] == [4, 6]
    assert r0["lasts"] == ["last_exp_ep_4", "last_exp_ep_6"]


def test_pruning_guard_keeps_every_ranks_shards_until_retention_resumes(tmp_path: Path) -> None:
    r0, r1 = _run(tmp_path, "paused_retention")
    for result in (r0, r1):
        assert result["error"] is None
        assert result["paused_shards"] == [2, 4, 5]
        assert result["kept"] == [[2], [2, 4], [2, 4, 5], [6]]
        assert result["own_shards"] == [6]
        assert result["marker"] is None
    assert r0["lasts"] == ["last_exp_ep_6"]


def test_the_coordinator_runs_its_exchanges_on_the_given_group(tmp_path):
    r0, r1 = _run(tmp_path, "control_group")
    assert r0["error"] is None and r1["error"] is None
    assert r0["kept"] == r1["kept"] == [[2], [4], [6]]
    assert r0["own_shards"] == r1["own_shards"] == [6]
    for result in (r0, r1):
        # the algorithm's own hook collectives use the default group; every coordinator exchange used the group
        coordinator_calls = [e for e in result["exchanges"] if e[1]]
        assert coordinator_calls, "no exchange reached the control group"
        hook_calls = [e for e in result["exchanges"] if not e[1]]
        # three hook calls x (broadcast, all-gather, status vote = one more all-gather inside) on the default group
        assert len(hook_calls) == 3 * 4
