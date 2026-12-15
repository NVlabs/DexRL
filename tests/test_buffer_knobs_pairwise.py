"""How the buffer knobs interact: one data table of pairings, each row a
config, a scripted operation sequence and the observable it must produce.

``PAIRS`` is importable (dex_scale's buffer simulator mirrors it): every row is
plain data. Legal rows run the script against a tiny SlotBuffer (or, for the
copy_out read mode the single-process buffer does not have, against a
SlotTable); refused rows assert that ``check_composition`` raises naming the fix.
Together the rows are the knob-interaction contract.

The table, its row shape and op vocabulary live in tests/buffer_knob_table.py — test
scaffolding outside the shipped package; dex_scale loads the same file by path.
"""
from pathlib import Path

import numpy as np
import pytest
import torch
from buffer_knob_table import PAIRS, N, T

from dex_rl.buffers import (
    ReplayRules,
    SlotBuffer,
    build_strategy,
    check_composition,
)
from dex_rl.buffers.slot_table import SlotTable
from dex_rl.core.buffer import NotEnoughUnits
from dex_rl.core.types import TensorSpec

pytestmark = pytest.mark.replay_buffer

SPECS = [TensorSpec("obs", (2,)), TensorSpec("action", (1,)), TensorSpec("reward", ()),
         TensorSpec("done", (), dtype="bool"), TensorSpec("terminated", (), dtype="bool"),
         TensorSpec("truncated", (), dtype="bool"), TensorSpec("terminal_value", (), per_timestep=False),
         TensorSpec("terminal_obs", (2,), per_timestep=False)]

# ── the interpreter ─────────────────────────────────────────────────────────

def _fill(buf, version):
    h = buf.begin_rollout(policy_version=version)
    for t in range(T):
        buf.add_timestep(h, obs=torch.full((N, 2), float(version)), action=torch.zeros(N, 1),
                         reward=torch.zeros(N), done=torch.zeros(N, dtype=torch.bool),
                         terminated=torch.zeros(N, dtype=torch.bool), truncated=torch.zeros(N, dtype=torch.bool))
    buf.set_batch_tensor(h, "terminal_value", torch.full((N,), float(version)))
    buf.set_batch_tensor(h, "terminal_obs", torch.full((N, 2), float(version)))
    buf.end_rollout(h)


def _complete_versions(buf):
    view = buf.metadata()
    return sorted(set(view.version[view.complete].tolist()))


def _run_buffer(r, strategy, policy):
    buf = SlotBuffer(T, N, capacity_slots=r["rounds"] * N, min_complete_slots=r["min_complete_slots"],
                     replay_rules=policy, batch_slots=2 * N if any(op[0].startswith("read2") for op in r["script"]) else None)
    buf.create_from_specs(SPECS)
    if policy.flow.gates_learner or policy.flow.writer_backpressure_is_contract or strategy.requirements.gates_learner:
        # The distributed host still executes these scripts. A serial host
        # refuses them at bind instead of letting NotEnoughUnits escape later.
        with pytest.raises(ValueError, match="single-process SlotBuffer.*independently scheduled"):
            buf.check_composition(strategy, r["consumer"], min_draw_span=2, staleness_tolerant=r["tolerant"])
        return
    buf.check_composition(strategy, r["consumer"], min_draw_span=2, staleness_tolerant=r["tolerant"])
    seen = []
    for op, *args in r["script"]:
        if op == "fill":
            _fill(buf, args[0])
        elif op == "fill_raises":
            with pytest.raises(NotEnoughUnits):
                buf.begin_rollout(policy_version=99)
        elif op == "read":
            with buf.acquire() as b:
                got = sorted(b.data["_version"].unique().tolist())
            seen.append(got)
            if args[0] is not None:
                assert got == args[0], (r["name"], seen)
        elif op == "read2":
            with buf.acquire() as b:
                assert sorted(b.data["_version"].unique().tolist()) == args[0], r["name"]
        elif op == "read2_has":
            with buf.acquire() as b:
                assert args[0] in b.data["_version"].unique().tolist(), r["name"]
        elif op == "complete_versions":
            assert _complete_versions(buf) == args[0], (r["name"], _complete_versions(buf))
        elif op == "complete_rounds":
            assert len(_complete_versions(buf)) == args[0], (r["name"], _complete_versions(buf))
        elif op == "empty_rounds":
            for rd in args[0]:
                assert (buf.table.status[rd * N:(rd + 1) * N] == 0).all(), r["name"]
        elif op == "draw_cols_within":
            _, cols = buf.draw_anchors(strategy, 200, span=2)
            allowed = {s for rd in args[0] for s in range(rd * N, (rd + 1) * N)}
            frac = np.mean([c in allowed for c in cols.tolist()])
            assert frac > (0.9 if len(args[0]) < r["rounds"] else 0.99), (r["name"], frac)
        elif op == "prioritize_round":
            buf.write_priorities(np.arange(args[0] * N, (args[0] + 1) * N), np.full(N, 1000.0))
        elif op == "set_priority":
            buf.write_priorities(np.arange(args[0] * N, (args[0] + 1) * N), np.full(N, float(args[1])))
        elif op == "ready":
            assert buf.ready_to_draw() is args[0], r["name"]
        elif op == "rows_are":
            assert buf.total_writes == args[0] * T and buf.size == args[0] * T, (
                r["name"], buf.total_writes, buf.size, args[0] * T)
        elif op == "boundary_reads_sT":
            _, cols = buf.draw_anchors(strategy, 200, span=2)
            boundary = buf.gather_boundary(cols, [args[0]])[args[0]]
            buf.end_draw()
            for c, b in zip(cols.tolist(), boundary):
                assert float(b.flatten()[0]) == float(c // N), (r["name"], c, float(b.flatten()[0]))
        else:
            raise AssertionError(f"unknown buffer op {op!r}")


def _run_table(r, strategy, policy):
    tab = SlotTable(r["rounds"] * N, horizon=T, replay_rules=policy, round_slots=N, learner_read=r["learner_read"])
    tab.bind_strategy(strategy)
    slots = lambda b: np.arange(b * N, (b + 1) * N)  # noqa: E731
    handed_out = None            # block the last "claimable" op already took from the allocator
    for op, *args in r["script"]:
        if op == "claim":
            # Honest claim: the flow gate and the allocator are consulted exactly
            # as a host's writer does, so a row can only say what a host can do.
            assert tab.writer_may_claim(N * T), (r["name"], "flow control refuses this claim")
            if handed_out != args[0]:
                assert tab.claimable_block(N) == args[0], (r["name"], "allocator names another block")
            handed_out = None
            tab.claim(slots(args[0]), args[1])
            tab.complete(slots(args[0]))
        elif op == "draw":
            tab.account_draw(slots(args[0]), T)
        elif op == "claimable":
            assert tab.claimable_block(N) == args[0], r["name"]
            handed_out = args[0]
        elif op == "claimable_raises":
            with pytest.raises(NotEnoughUnits):
                tab.claimable_block(N)
        elif op == "learner_may_draw":
            assert tab.learner_may_draw(1) is args[0], r["name"]
        elif op == "consume_frees":
            tab.acquire(slots(args[0]))
            freed = sorted({int(s) // N for s in tab.consume(slots(args[0])).tolist()})
            assert freed == args[1], (r["name"], freed)
        elif op == "discarded_unread":
            assert tab.counters.discarded_unread == args[0], (r["name"], tab.counters.discarded_unread)
        elif op == "select_excludes":
            pick = strategy.select(tab.view(), N, np.random.default_rng(0))
            assert not set(pick.tolist()) & set(slots(args[0]).tolist()), r["name"]
        elif op == "select_includes":
            seen = set()
            for seed in range(20):
                seen |= set(strategy.select(tab.view(), N, np.random.default_rng(seed)).tolist())
            assert seen & set(slots(args[0]).tolist()), r["name"]
        elif op == "acquire":
            tab.acquire(slots(args[0]))              # an in-flight read holds the block's lease
        elif op == "release":
            tab.release(slots(args[0]))
        else:
            raise AssertionError(f"unknown table op {op!r}")


@pytest.mark.parametrize("r", PAIRS, ids=[p["name"] for p in PAIRS])
def test_knob_pair(r):
    replay_rules = ReplayRules.from_config({k: v for k, v in r["replay"].items() if k in ("retention", "flow_control")})
    tolerant = r["tolerant"]
    if r["refused"]:
        with pytest.raises(ValueError, match=r["refused"]):
            strategy = build_strategy(r["replay"]["sampling"], granularity=r["consumer"])
            if r["consumer"] == "window" and r["min_complete_slots"] is None and "min_complete_slots" in r["refused"]:
                SlotBuffer(T, N, capacity_slots=r["rounds"] * N, replay_rules=replay_rules).check_composition(
                    strategy, "window")
            elif "whole-horizon" in r["refused"]:
                SlotBuffer(T, N, capacity_slots=r["rounds"] * N, min_complete_slots=N,
                           replay_rules=replay_rules).check_composition(strategy, "slot")
            else:
                check_composition(strategy=strategy, replay_rules=replay_rules, learner_read=r["learner_read"],
                                  consumer_granularity=r["consumer"], staleness_tolerant=tolerant)
        return
    strategy = build_strategy(r["replay"]["sampling"], granularity=r["consumer"])
    check_composition(strategy=strategy, replay_rules=replay_rules, learner_read=r["learner_read"],
                      consumer_granularity=r["consumer"], staleness_tolerant=tolerant)
    if r["level"] == "table":
        _run_table(r, strategy, replay_rules)
    else:
        _run_buffer(r, strategy, replay_rules)


def test_table_covers_every_shipped_retention_and_flow_and_both_read_modes():
    names = " ".join(p["name"] for p in PAIRS)
    for knob in ("FreeAfterUse", "KeepKUses", "KeepUntilStale", "RecycleOldest", "ReplayRatio",
                 "MinFreshFraction", "OldestFirst", "LeastTrainedFirst", "UniformReplay", "MixedFreshReplay",
                 "VersionWindow", "UniformWindows", "PrioritizedWindows", "copy_out"):
        assert knob in names, knob
    assert any(p["refused"] for p in PAIRS) and any(not p["refused"] for p in PAIRS)


def test_the_knob_table_is_not_in_the_shipped_package():
    """Test scaffolding stays out of the wheel: no dex_rl.buffers.testing, and
    setuptools' package discovery (as setup.py configures it) never sees tests/."""
    import importlib.util

    import setuptools
    assert importlib.util.find_spec("dex_rl.buffers.testing") is None
    src = Path(__file__).resolve().parents[1] / "src"
    found = setuptools.find_packages(where=str(src), include=["dex_rl", "dex_rl.*"])
    assert "dex_rl.buffers" in found  # discovery is not vacuous
    assert not any(p == "tests" or p.startswith("tests.") for p in found)
    assert "dex_rl.buffers.testing" not in found
