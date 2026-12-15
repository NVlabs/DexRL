"""Two gloo ranks standardize advantages by the GROUP's moments: every rank's output equals the
single-process standardization of the concatenated data, under a common offset large enough
that the input precision cannot carry the variance."""

import os
import signal
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 2
#: per-rank float32 rows: values with a spread of 0.01 at an offset of 100, and ordinary ones
RANK_ROWS = {
    0: torch.tensor([100.0, 100.01, 7.0, 100.03]),
    1: torch.tensor([100.02, 1.0, 2.0, 100.04, 3.0]),
}
#: an offset of 1e8 with a spread of 8 (both exactly representable in float32)
RANK_ROWS_1E8 = {
    0: torch.tensor([1e8, 1e8 + 8.0, 1e8 + 16.0]),
    1: torch.tensor([1e8 + 8.0, 1e8 + 24.0]),
}


def _oracle(values: torch.Tensor) -> torch.Tensor:
    x = values.double()
    return (x - x.mean()) / x.std(unbiased=False)


def _worker(rank: int, init_file: str, out_tmpl: str) -> None:
    import traceback

    from dex_rl.utils.returns import normalize_advantages

    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    try:
        dist.init_process_group(
            backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD
        )
        pooled = normalize_advantages(RANK_ROWS[rank], cross_rank=True)
        pooled8 = normalize_advantages(RANK_ROWS_1E8[rank], cross_rank=True)
        torch.save({"pooled": pooled, "pooled_1e8": pooled8}, out_tmpl.format(rank))
        dist.barrier()
        dist.destroy_process_group()
    except BaseException:
        torch.save({"error": traceback.format_exc()}, out_tmpl.format(rank))
        raise


def test_two_ranks_standardize_by_the_concatenated_moments():
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "rendezvous")
        out_tmpl = os.path.join(tmp, "out_{}.pt")
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_worker, args=(r, init_file, out_tmpl)) for r in range(WORLD)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=90)
        for p in procs:
            if p.is_alive():
                p.kill()
                pytest.fail("a rank hung: the collective counts differ between ranks")
        ranks = [
            torch.load(out_tmpl.format(r), weights_only=False)
            if os.path.exists(out_tmpl.format(r))
            else {}
            for r in range(WORLD)
        ]
        if all(p.exitcode == -signal.SIGSEGV for p in procs) and not any(ranks):
            pytest.skip("both ranks segfaulted before the rendezvous (gloo init on this host)")
        for p, r in zip(procs, ranks):
            assert p.exitcode == 0, (
                f"worker exited with {p.exitcode}: {r.get('error', 'no verdict written')}"
            )
    for rows, suffix in ((RANK_ROWS, ""), (RANK_ROWS_1E8, "_1e8")):
        pooled_ref = _oracle(torch.cat([rows[r] for r in range(WORLD)]))
        start = 0
        for r in range(WORLD):
            n = rows[r].numel()
            torch.testing.assert_close(
                ranks[r]["pooled" + suffix].double(),
                pooled_ref[start : start + n],
                atol=1e-5,
                rtol=0,
            )
            start += n
