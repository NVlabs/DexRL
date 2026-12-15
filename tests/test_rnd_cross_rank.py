"""Under DDP each rank decides freshness from its own shard, so ranks can hold a
different fresh/replayed mix in the same update. RND must still issue the same
collectives on every rank: one merge per batch, never one per fresh round."""
import os
import signal
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.replay_buffer

WORLD = 2
T, N, D = 6, 3, 4


def _graph_cfg(hidden_dims):
    return {"embed": {"type": "MLPHeadBlock", "input_dim": D, "output_dim": 8, "hidden_dims": list(hidden_dims),
                      "activation": "elu", "inputs": {"emb": "obs"}, "outputs": {"prediction": "rnd_emb"}}}


REWARD_NORM = {"return_std": {"enabled": True, "mode": "return_std", "g_max": float("inf"), "clip": None},
               "reward_std": {"enabled": True, "mode": "reward_std", "clip": None}}


def _module(mode: str = "return_std"):
    """Same recipe as tests/test_rnd.py, inlined so the spawned rank can build it without pytest's sys.path."""
    from dex_rl.algos.exploration import build_exploration_module
    from dex_rl.utils.distributed import DistributedContext
    expl = {"type": "dex_rl.algos.exploration.rnd.RND", "weight": 1.0, "obs_specs": {"obs": "???"},
            "obs_clip": 5.0, "reward_normalization": REWARD_NORM[mode],
            "update_proportion": 1.0, "predictor_update": "first_epoch",
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
            "target_graph": _graph_cfg([32]), "predictor_graph": _graph_cfg([32, 32])}
    algo_cfg = {"obs_shape": (D,), "action_shape": (2,), "critic_obs_shape": None,
                "obs_keys_shapes": {"obs": (D,)}, "num_envs": N}
    torch.manual_seed(0)
    module = build_exploration_module(expl, algo_cfg=algo_cfg, num_envs=N, gamma=0.99, device="cpu",
                                      dist_ctx=DistributedContext.from_initialized("cpu"))
    # The off-policy step is an OptimizerStep the owning algorithm binds; a bare module binds it itself.
    import math

    from dex_rl.core.optimizer_step import bind_optimizer_steps
    from dex_rl.core.step_runner import StepRunner

    runner = StepRunner(
        compile_mode=None,
        cuda_graph=False,
        amp=False,
        amp_dtype=torch.float16,
        device="cpu",
        dist=module.dist,
        networks=module.networks,
    )
    bind_optimizer_steps(module, runner, max_grad_norm=math.inf)
    return module


def _rounds(seed: int, rounds: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"obs": torch.randn(T, rounds * N, D, generator=g),
            "terminal_obs": torch.randn(rounds * N, D, generator=g)}


def _mask(*fresh: bool) -> torch.Tensor:
    return torch.cat([torch.full((T, N), f, dtype=torch.bool) for f in fresh], dim=1)


def _worker(rank: int, init_file: str, out_tmpl: str, mode: str = "return_std", case: str = "mixed"):
    import faulthandler
    import traceback
    faulthandler.enable(file=open(out_tmpl.format(rank) + ".crash", "w"), all_threads=True)
    torch.set_num_threads(1)                            # two ranks on one host: no thread pools to collide
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    try:
        dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
        rnd = _module(mode)
        data = _rounds(100 + rank, 2)
        if case == "advance_skew":
            # The off-policy update on a sharded host: only rank 0's shard published this
            # update, so only rank 0 advances; both ranks merge once, then score a batch.
            if rank == 0:
                rnd.advance_stats({"obs": data["obs"][:, :N]})
            rnd.merge_across_ranks()
            obs = {"obs": torch.randn(16, D, generator=torch.Generator().manual_seed(500 + rank))}
            rnd.score_batch(obs)
            extra = {}
        elif case in ("mixed", "score_batch"):
            # rank 0: both rounds fresh; rank 1: one fresh, one replayed -> different advance counts
            fresh = _mask(True, True) if rank == 0 else _mask(True, False)
        else:
            # "replayed_rank": rank 1's whole first batch is replayed -- its statistics arrive
            # through the merge alone, and score() must accept them on that rank too.
            fresh = _mask(True, True) if rank == 0 else _mask(False, False)
        if case != "advance_skew":
            rnd.score_rollout(data, fresh=fresh)
            extra = {}
        if case == "score_batch":
            # The off-policy entry on a rank-specific sampled batch: the divisor it divides by is
            # the merged one, so the bonus recomputed with the post-call statistics matches.
            obs = {"obs": torch.randn(16, D, generator=torch.Generator().manual_seed(500 + rank))}
            bonus, _ = rnd.score_batch(obs)
            flat, _ = rnd._flatten(obs)
            err = rnd._error(rnd.obs_normalizer.normalize(flat))
            extra["bonus_matches_merged_divisor"] = bool(
                torch.allclose(bonus, rnd.reward_normalizer.normalize(err)))
        scored = rnd.score({"obs": torch.randn(5, D)}).shape == (5,)
        norm = next(iter(rnd.obs_normalizer.norms.values()))
        rms = rnd.reward_normalizer._rms
        torch.save({"mean": norm.mean.clone(), "count": norm.count.clone(), "scored": scored,
                    "reward_count": rms.count.clone(), "reward_mean": rms.mean.clone(),
                    "denominator": rnd.reward_normalizer.denominator().detach().clone(), **extra},
                   out_tmpl.format(rank))
        dist.barrier()
        dist.destroy_process_group()
    except BaseException:                 # a crash or mismatch must surface as a verdict, not a timeout
        torch.save({"error": traceback.format_exc()}, out_tmpl.format(rank))
        raise


def _run_ranks(mode: str, case: str) -> list:
    """Spawn the two gloo ranks and return their verdict dicts (or fail on a hang / crash)."""
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "rendezvous")
        out_tmpl = os.path.join(tmp, "stats_{}.pt")
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_worker, args=(r, init_file, out_tmpl, mode, case)) for r in range(WORLD)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=90)
        for p in procs:
            if p.is_alive():
                p.kill()
                pytest.fail("a rank hung: the collective counts differ between ranks")
        ranks = [torch.load(out_tmpl.format(r), weights_only=False) if os.path.exists(out_tmpl.format(r)) else {}
                 for r in range(WORLD)]
        if all(p.exitcode == -signal.SIGSEGV for p in procs) and not any(ranks):
            # Both ranks died inside torch before writing anything (gloo init on some CI
            # pods): a host fault, not the contract under test. Skip with the frames.
            frames = {r: open(out_tmpl.format(r) + ".crash").read()[:400] for r in range(WORLD)
                      if os.path.exists(out_tmpl.format(r) + ".crash")}
            pytest.skip(f"both ranks segfaulted before the rendezvous; frames {frames}")
        for p, r in zip(procs, ranks):
            assert p.exitcode == 0, f"worker exited with {p.exitcode}: {r.get('error', 'no verdict written')}"
    return ranks


@pytest.mark.parametrize("mode", ["return_std", "reward_std"])
def test_ranks_with_different_fresh_mixes_merge_once_and_agree(mode):
    """Obs statistics AND the reward divisor: `score_rollout` advances both locally per fresh
    row and merges once per batch; a merge that covered only `return_std` left the
    `reward_std` divisor per-rank, so both running-std modes are pinned."""
    ranks = _run_ranks(mode, "mixed")
    for r in ranks:
        assert "error" not in r, r
    assert torch.equal(ranks[0]["count"], ranks[1]["count"])
    assert torch.allclose(ranks[0]["mean"], ranks[1]["mean"])
    # The merged count is exactly the three fresh rounds (T*N rows each) seen across both ranks.
    assert float(ranks[0]["count"]) == 3 * T * N
    # The reward divisor is one statistic across ranks too: same count, same mean, same denominator.
    assert torch.equal(ranks[0]["reward_count"], ranks[1]["reward_count"])
    assert float(ranks[0]["reward_count"]) == 3 * T * N
    assert torch.allclose(ranks[0]["reward_mean"], ranks[1]["reward_mean"])
    assert torch.allclose(ranks[0]["denominator"], ranks[1]["denominator"])


@pytest.mark.parametrize("mode", ["return_std", "reward_std"])
def test_a_shard_that_published_nothing_still_joins_the_off_policy_merge(mode):
    """On the shared host ``fresh`` is per shard: rank 1 had no rows this update and never
    called ``advance_stats``. ``merge_across_ranks`` runs on every rank regardless, so the
    collectives match (a mismatch hangs the ranks, which the harness turns into a failure),
    rank 1 receives rank 0's statistics and both score the same divisor afterwards."""
    ranks = _run_ranks(mode, "advance_skew")
    for r in ranks:
        assert "error" not in r, r
    assert torch.equal(ranks[0]["count"], ranks[1]["count"])
    assert torch.allclose(ranks[0]["mean"], ranks[1]["mean"])
    assert all(r["scored"] for r in ranks), "rank 1 learns from the merge that statistics exist"
    assert torch.equal(ranks[0]["reward_count"], ranks[1]["reward_count"])
    assert torch.allclose(ranks[0]["denominator"], ranks[1]["denominator"])


def test_score_batch_divides_every_rank_by_the_merged_reward_std():
    """The off-policy entry advances ``reward_std`` from each rank's own sampled batch; the
    divisor every rank then divides by is the merged one, so the intrinsic reward -- and the
    critic target built from it -- carries one scale across ranks within an update. The
    counts pin the merge: three fresh rounds from the rollouts plus both ranks' 16
    scored rows, on both ranks."""
    ranks = _run_ranks("reward_std", "score_batch")
    for r in ranks:
        assert "error" not in r, r
    assert torch.equal(ranks[0]["reward_count"], ranks[1]["reward_count"])
    assert float(ranks[0]["reward_count"]) == 3 * T * N + 2 * 16
    assert torch.allclose(ranks[0]["denominator"], ranks[1]["denominator"])
    assert all(r["bonus_matches_merged_divisor"] for r in ranks)


def test_a_rank_whose_first_batch_was_all_replayed_can_score_after_the_merge():
    """Rank 1's first ``score_rollout`` holds no fresh round: its obs statistics arrive through
    the batch's merge alone. ``score()``'s guard follows the merged count (``_attest_stats`` after
    the merge), so that rank scores like its peer instead of raising alone."""
    ranks = _run_ranks("return_std", "replayed_rank")
    for r in ranks:
        assert "error" not in r, r
    assert torch.equal(ranks[0]["count"], ranks[1]["count"]) and float(ranks[1]["count"]) == 2 * T * N
    assert ranks[0]["scored"] and ranks[1]["scored"]
