"""Adversarial parity: mixed window depths, non-power-of-two blocks, a reader
index that is not the writer's (journal catch-up, overflow rebuild, reset), and
CUDA gathers over duplicate anchors at different depths."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dex_rl.buffers.sampling import UniformWindows
from dex_rl.buffers.slot_table import COLUMNS, ReplayRules, SlotTable, Status
from dex_rl.core.buffer import NotEnoughUnits
from tests import test_logical_draw_parity as parity
from tests._frozen import logical_windows_pretrim as frozen

pytestmark = pytest.mark.replay_buffer


# Starts 0..3 at horizon 4 / span 6 need depth 1 (starts 0-2) or depth 2 (start 3):
# duplicate anchors on one slot then use different depths.
@pytest.mark.parametrize("horizon, span, stride, learner_read", [
    (4, 6, 1, "zero_copy"), (4, 7, 1, "copy_out"), (3, 5, 1, "zero_copy"), (2, 4, 1, "zero_copy"),
])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_mixed_depth_parity(horizon, span, stride, learner_read, seed, monkeypatch):
    old, new = parity.make_pair(n_slots=64, horizon=horizon, learner_read=learner_read)
    mixed = []
    original = parity.assert_same_plan

    def counting(old_plan, new_plan, n_slots):
        original(old_plan, new_plan, n_slots)
        if new_plan is not None:
            depth = (new_plan.starts + new_plan.span - 1) // new_plan.horizon
            mixed.append(any(np.unique(depth[new_plan.anchor_slots == s]).size > 1
                             for s in np.unique(new_plan.anchor_slots)))

    monkeypatch.setattr(parity, "assert_same_plan", counting)
    rng = np.random.default_rng(seed)
    draws = parity.run_script(old, new, rng, 700, span=span, stride=stride, count=48)
    assert draws >= 10
    assert any(mixed), "script did not exercise duplicate anchors at different depths"


@pytest.mark.parametrize("seed", [0, 1])
def test_non_power_of_two_block_parity(monkeypatch, seed):
    monkeypatch.setattr(parity, "FRAGMENT_SLOTS", 6)
    old, new = parity.make_pair(n_slots=120, horizon=4, learner_read="zero_copy")
    rng = np.random.default_rng(seed)
    draws = parity.run_script(old, new, rng, 600, span=6, stride=1, count=40)
    assert draws >= 10


class Split:
    """Writer table/index plus a separate reader index over the same columns and words."""

    def __init__(self, module, n_slots, horizon, fragment, min_complete=8):
        rules = ReplayRules.from_config({"retention": "RecycleOldest"})
        self.writer = SlotTable(n_slots, horizon, rules, round_slots=fragment)
        self.words = torch.zeros(module.LogicalStorage.word_count(n_slots, fragment), dtype=torch.int64)
        self.writer.logical = module.LogicalWindowIndex(
            self.writer, storage=module.LogicalStorage(self.words, n_slots, fragment), min_complete_slots=min_complete)
        self.reader = SlotTable.over(self.writer._columns, self.writer.counters, horizon, rules, round_slots=fragment)
        self.reader.logical = module.LogicalWindowIndex(
            self.reader, storage=module.LogicalStorage(self.words, n_slots, fragment), min_complete_slots=min_complete)
        self.pending: dict[int, tuple[np.ndarray, int]] = {}
        self.plans: list = []


def _same(old: Split, new: Split) -> None:
    for name in COLUMNS:
        np.testing.assert_array_equal(getattr(old.writer, name), getattr(new.writer, name), err_msg=name)
    torch.testing.assert_close(old.words, new.words)
    assert int(old.words[2]) == int(new.words[2])


def _plan_same(a, b, n_slots):
    parity.assert_same_plan(a, b, n_slots)


@pytest.mark.parametrize("horizon, span, fragment, n_slots", [(1, 4, 4, 128), (4, 6, 4, 128), (4, 6, 6, 120)])
@pytest.mark.parametrize("seed", [0, 1])
def test_separate_reader_index_draws_identically(horizon, span, fragment, n_slots, seed):
    old = Split(frozen, n_slots, horizon, fragment)
    new = Split(__import__("dex_rl.buffers.logical_windows", fromlist=["x"]), n_slots, horizon, fragment)
    rng = np.random.default_rng(seed)
    draws = 0
    steps = 0
    for phase in range(3):
        # Phase 1: a long writer-only burst overflows the reader's journal (capacity 4096
        # entries at these block counts) so its next draw takes the rebuild path.
        writer_only = 2600 if phase == 1 else 0
        for step in range(900 + writer_only):
            steps += 1
            ops = ["claim", "complete", "abandon", "free", "reset"] if step < writer_only else \
                  ["claim", "complete", "abandon", "draw", "release", "free", "reset"]
            p = [0.45, 0.45, 0.04, 0.05, 0.01] if step < writer_only else [0.28, 0.3, 0.03, 0.2, 0.12, 0.05, 0.02]
            op = rng.choice(ops, p=p)
            if op == "claim":
                worker = int(rng.integers(3))
                blocks = (1, 2, 4)[worker]
                outcomes = []
                for s in (old, new):
                    try:
                        slots, _ = s.writer.claim_block(blocks * fragment, steps, worker_id=worker)
                        s.pending[len(s.pending)] = (slots, worker)
                        outcomes.append(True)
                    except NotEnoughUnits:
                        outcomes.append(False)
                assert outcomes[0] == outcomes[1]
            elif op == "complete" and old.pending:
                key = list(old.pending)[int(rng.integers(len(old.pending)))]
                for s in (old, new):
                    slots, _ = s.pending.pop(key)
                    s.writer.complete(slots, steps)
            elif op == "abandon" and old.pending:
                key = list(old.pending)[int(rng.integers(len(old.pending)))]
                for s in (old, new):
                    slots, _ = s.pending.pop(key)
                    s.writer.abandon(slots)
            elif op == "draw" and len(old.plans) < 3:
                seed2 = int(rng.integers(2**31))
                strategy = UniformWindows() if rng.random() < 0.5 else None
                plans = [s.reader.logical.draw(48, span, 1, strategy, np.random.default_rng(seed2)) for s in (old, new)]
                _plan_same(plans[0], plans[1], n_slots)
                if plans[0] is not None:
                    draws += 1
                    for s, plan in zip((old, new), plans):
                        s.plans.append(plan)
            elif op == "release" and old.plans:
                which = int(rng.integers(len(old.plans)))
                for s in (old, new):
                    plan = s.plans.pop(which)
                    s.reader.logical.account(plan)
                    s.reader.logical.release(plan)
            elif op == "free":
                t = old.writer
                blocks_ok = ((t.status.reshape(-1, fragment) == Status.COMPLETE).all(1)
                             & (t.lease.reshape(-1, fragment) == 0).all(1))
                cands = np.flatnonzero(blocks_ok)
                if cands.size:
                    b = int(cands[int(rng.integers(cands.size))])
                    for s in (old, new):
                        s.writer.free(np.arange(b * fragment, (b + 1) * fragment))
            elif op == "reset" and not old.plans:
                for s in (old, new):
                    s.writer.reset()
            _same(old, new)
            assert old.reader.logical.ready(span, 1) == new.reader.logical.ready(span, 1)
    assert draws >= 5
    for s in (old, new):
        for plan in s.plans:
            s.reader.logical.account(plan)
            s.reader.logical.release(plan)
        assert not s.writer.lease.any()
    _same(old, new)


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))])
def test_gather_mixed_depth_duplicates(device):
    from tests.test_logical_windows import fill, make_buffer

    buf = make_buffer(4, device=device)
    fill(buf, 0, 8)
    for _ in range(6):
        starts, slots = buf.draw_anchors(UniformWindows(), 512, span=6)
        plan = buf._logical_draw
        depth = (plan.starts + plan.span - 1) // plan.horizon
        rows = starts[:, None] + torch.arange(6, device=device)
        direct = buf.gather(rows, slots, ["obs", "reward"])
        searched = buf.gather(rows, slots.clone(), ["obs", "reward"])
        one_d = buf.gather(starts, slots, ["obs"])["obs"]
        perm = torch.randperm(512, device=device)
        permuted = buf.gather(rows[perm], slots[perm], ["obs"])["obs"]
        exp_rows, exp_cols = torch.from_numpy(plan.rows).to(device), torch.from_numpy(plan.columns).to(device)
        expected = buf._tensors["obs"][exp_rows, exp_cols]
        buf.end_draw()
        torch.testing.assert_close(direct["obs"], expected)
        torch.testing.assert_close(searched["obs"], expected)
        torch.testing.assert_close(one_d, expected[:, 0])
        torch.testing.assert_close(permuted, expected[perm])
        # The searched table must expose every depth any duplicate of a slot uses.
        unique, table = plan.unique_tables
        for slot in np.unique(plan.anchor_slots):
            deepest = depth[plan.anchor_slots == slot].max()
            row = table[np.searchsorted(unique, slot)]
            assert (row[: deepest + 1] < buf.table.n_slots).all()
            assert (row[deepest + 1:] == buf.table.n_slots).all()
        assert np.unique(depth).size > 1, "draw did not mix depths"
        assert np.unique(plan.anchor_slots).size < plan.anchor_slots.size, "no duplicate anchors"
