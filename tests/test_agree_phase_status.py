"""``DistributedContext.agree_phase_status``: an explicit enum status exchange that ends an
ordered phase. It is one object all-gather, never a
boolean MIN: OK is OK only when every rank said OK or SKIPPED; failing ranks are named; every
rank raises the same error text."""

from __future__ import annotations

import pytest

from dex_rl.utils.distributed import DistributedContext, PhaseOutcome, PhaseStatus


def test_single_rank_outcome_is_local_status():
    ctx = DistributedContext(device="cpu")
    out = ctx.agree_phase_status(PhaseStatus.OK, "done")
    assert out.ok and out.worst == PhaseStatus.OK and out.details == ["done"]
    bad = ctx.agree_phase_status(PhaseStatus.ERROR, "ValueError: x")
    assert not bad.ok and bad.failing_ranks() == [0]
    with pytest.raises(RuntimeError, match=r"phase 'eval' failed on rank 0: ERROR ValueError: x"):
        bad.raise_if_failed("eval")


def test_status_codes_are_not_coerced_like_a_boolean_min():
    # all_ranks(2) and all_ranks(-1) are both True; the enum path keeps the code.
    ctx = DistributedContext(device="cpu")
    assert ctx.all_ranks(2) is True and ctx.all_ranks(-1) is True
    assert not ctx.agree_phase_status(PhaseStatus.REFUSED).ok
    assert ctx.agree_phase_status(PhaseStatus.SKIPPED).ok  # a protocol no-op is a valid vote
    with pytest.raises(ValueError):
        PhaseStatus(7)


def test_outcome_worst_and_failing_ranks():
    out = PhaseOutcome(
        statuses=[PhaseStatus.OK, PhaseStatus.TIMEOUT, PhaseStatus.SKIPPED, PhaseStatus.ERROR],
        details=["", "deadline 5s", "", "boom"],
    )
    assert out.worst == PhaseStatus.TIMEOUT and out.failing_ranks() == [1, 3] and not out.ok
    with pytest.raises(RuntimeError, match=r"rank 1: TIMEOUT deadline 5s; rank 3: ERROR boom"):
        out.raise_if_failed("p")


def _worker(rank: int, init_file: str, out_template: str, scenario: str) -> None:
    import torch.distributed as dist

    dist.init_process_group(
        backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    ctx = DistributedContext(device="cpu", local_rank=rank, global_rank=rank, world_size=2)
    try:
        if scenario == "ok":
            local = (PhaseStatus.OK, "wrote history") if rank == 0 else (PhaseStatus.SKIPPED, "")
        elif scenario == "rank0_error":
            local = (
                (PhaseStatus.ERROR, "RuntimeError: evaluator failed")
                if rank == 0
                else (PhaseStatus.SKIPPED, "")
            )
        else:
            local = (PhaseStatus.OK, "") if rank == 0 else (PhaseStatus.REFUSED, "world mismatch")
        out = ctx.agree_phase_status(*local)
        try:
            out.raise_if_failed("eval_phase k=3")
            text = "OK " + ",".join(s.name for s in out.statuses)
        except RuntimeError as exc:
            text = "RAISED " + str(exc)
        with open(out_template.format(rank), "w", encoding="utf-8") as fh:
            fh.write(text)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("scenario", ["ok", "rank0_error", "rank1_refused"])
def test_two_real_gloo_ranks_agree_identically(tmp_path, scenario):
    import torch.multiprocessing as mp

    init_file = tmp_path / f"rendezvous-{scenario}"
    out_template = str(tmp_path / (scenario + "-rank-{}.txt"))
    procs = [
        mp.get_context("spawn").Process(
            target=_worker, args=(r, str(init_file), out_template, scenario)
        )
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
        assert p.exitcode == 0
    texts = [open(out_template.format(r), encoding="utf-8").read() for r in range(2)]
    assert texts[0] == texts[1], texts  # the SAME outcome text on every rank
    if scenario == "ok":
        assert texts[0] == "OK OK,SKIPPED"
    elif scenario == "rank0_error":
        assert (
            texts[0]
            == "RAISED distributed phase 'eval_phase k=3' failed on rank 0: ERROR RuntimeError: evaluator failed"
        )
    else:
        assert (
            texts[0]
            == "RAISED distributed phase 'eval_phase k=3' failed on rank 1: REFUSED world mismatch"
        )
