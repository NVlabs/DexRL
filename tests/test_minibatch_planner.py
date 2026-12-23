"""The minibatch planner seam: default composition is byte-identical to the
loop it replaced, the stratified planner keeps every minibatch's version mix
proportional, and misconfiguration fails at construction.
"""
import pytest
import torch

from dex_rl.algos.batch_samplers import VersionStratifiedBatchSampler
from dex_rl.core.buffer import META_COLUMNS
from dex_rl.core.planner import (
    EpochPermutation,
    MinibatchPlanner,
    build_planner,
)

pytestmark = pytest.mark.replay_buffer

# ── oracle: the composition logic exactly as the minibatch loop had it ─────

def _legacy_plan(total, chunk, num_epochs, *, shuffle, device, can_slice):
    for ep in range(num_epochs):
        order = (torch.randperm(total, device=device) if shuffle
                 else torch.arange(total, device=device))
        for start in range(0, total, chunk):
            end = min(start + chunk, total)
            yield ep, (slice(start, end) if can_slice else order[start:end])


def _materialize(plan):
    """(epoch, idx) -> (epoch, list[int]) so slices and tensors compare alike."""
    out = []
    for ep, idx in plan:
        if isinstance(idx, slice):
            out.append((ep, list(range(idx.start, idx.stop))))
        else:
            out.append((ep, idx.tolist()))
    return out


def _is_permutation(indices, total):
    return sorted(indices) == list(range(total))


# ── default planner: byte-identical to the old loop ───────────────────────

@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("total,chunk", [(96, 32), (100, 32), (7, 3), (5, 8)])
def test_epoch_permutation_matches_the_loop_it_replaced(shuffle, total, chunk):
    dev = torch.device("cpu")
    can_slice = not shuffle            # flat mode, exactly as the algo derives it
    torch.manual_seed(1234)
    old = _materialize(_legacy_plan(total, chunk, 3, shuffle=shuffle,
                                    device=dev, can_slice=can_slice))
    torch.manual_seed(1234)
    new = _materialize(EpochPermutation(shuffle=shuffle).plan(
        total, chunk, 3, device=dev, can_slice=can_slice, meta={}))
    assert new == old


def test_epoch_permutation_yields_slices_only_on_the_fast_path():
    plan_slice = list(EpochPermutation(shuffle=False).plan(
        10, 4, 1, device=torch.device("cpu"), can_slice=True, meta={}))
    assert all(isinstance(idx, slice) for _, idx in plan_slice)
    assert [(s.start, s.stop) for _, s in plan_slice] == [(0, 4), (4, 8), (8, 10)]

    plan_tensor = list(EpochPermutation(shuffle=False).plan(
        10, 4, 1, device=torch.device("cpu"), can_slice=False, meta={}))
    assert all(isinstance(idx, torch.Tensor) for _, idx in plan_tensor)


def test_epoch_permutation_covers_every_sample_once_per_epoch():
    plan = _materialize(EpochPermutation(shuffle=True).plan(
        50, 8, 4, device=torch.device("cpu"), can_slice=False, meta={}))
    for ep in range(4):
        visited = sum((idx for e, idx in plan if e == ep), [])
        assert _is_permutation(visited, 50)
    assert EpochPermutation.covers_all_once is True


# ── stratified planner ────────────────────────────────────────────────────

def _versions(counts, device="cpu"):
    """A _version column with the given per-version counts, interleaved so
    a plain arange would NOT already be stratified."""
    v = torch.cat([torch.full((n,), i, dtype=torch.int64) for i, n in enumerate(counts)])
    g = torch.Generator().manual_seed(7)
    return v[torch.randperm(v.numel(), generator=g)].to(device)


def _max_deviation_from_proportional(counts, chunk, *, shuffle, seed):
    """Worst |count_g - chunk*share_g| over every minibatch of one epoch, per group."""
    version = _versions(counts)
    total = sum(counts)
    torch.manual_seed(seed)
    plan = list(VersionStratifiedBatchSampler(shuffle=shuffle).plan(
        total, chunk, 1, device=version.device, can_slice=False,
        meta={"_version": version}))
    assert len(plan) == -(-total // chunk)
    worst = [0.0] * len(counts)
    for _, idx in plan:
        hist = torch.bincount(version[idx], minlength=len(counts)).tolist()
        for g, (got, n_g) in enumerate(zip(hist, counts)):
            worst[g] = max(worst[g], abs(got - len(idx) * n_g / total))
    return worst


@pytest.mark.parametrize("shuffle", [True, False])
def test_stratified_keeps_each_minibatch_proportional(shuffle):
    # The easy case: three versions, chunk divides everything. 20 samples at
    # 60/30/10 -> 12 / 6 / 2, within one sample each, across many seeds.
    for seed in range(30):
        worst = _max_deviation_from_proportional((60, 30, 10), 20, shuffle=shuffle, seed=seed)
        assert max(worst) <= 1, (seed, worst)


@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("counts,chunk", [
    ((60, 30, 10), 20),
    ((7, 11, 13, 17, 19, 23), 16),      # many versions, nothing divides
    ((1, 1, 1, 1, 96), 25),             # one dominant version, four singletons
    ((50, 50), 7),                      # ragged last chunk
    ((3, 200, 5, 40), 32),
])
def test_stratified_deviation_is_bounded_by_the_version_count_not_the_batch(
        shuffle, counts, chunk):
    # The provable guarantee of systematic sampling with one offset per group:
    # each version's count in a chunk is within 1 + G*share of proportional
    # (G = distinct versions). NOT "within one sample per version" — the chunk
    # boundary is a count, not a key, and the error grows with G. The
    # docstring and docs/design_record.md claim exactly this bound and no more.
    G, total = len(counts), sum(counts)
    for seed in range(30):
        worst = _max_deviation_from_proportional(counts, chunk, shuffle=shuffle, seed=seed)
        for g, n_g in enumerate(counts):
            assert worst[g] < 1 + G * n_g / total, (seed, g, worst)


def test_stratified_uses_one_offset_per_group_not_per_sample():
    # With a shared offset a group's sort keys form a regular grid, so any key
    # interval of length d holds d*group_size of its samples to within one.
    # Independent per-sample jitter loses that (the count in an interval
    # becomes binomial); this pins the grid directly on the internal order.
    version = _versions((64, 64))
    torch.manual_seed(1)
    order = VersionStratifiedBatchSampler()._stratified_order(version)
    pos = torch.empty_like(order)
    pos[order] = torch.arange(128)
    # Positions of group 0 in the final order, sorted: consecutive gaps of a
    # 50/50 grid interleave are 1 or 3 in position space (never 0, never 4+).
    p0 = pos[version == 0].sort().values
    gaps = (p0[1:] - p0[:-1]).tolist()
    assert set(gaps) <= {1, 2, 3}, gaps


def test_stratified_is_still_a_permutation():
    version = _versions((40, 25, 15, 20))
    torch.manual_seed(3)
    plan = _materialize(VersionStratifiedBatchSampler().plan(
        100, 16, 2, device=version.device, can_slice=False,
        meta={"_version": version}))
    for ep in range(2):
        assert _is_permutation(sum((i for e, i in plan if e == ep), []), 100)
    assert VersionStratifiedBatchSampler.covers_all_once is True


def test_stratified_with_one_version_is_a_plain_permutation_not_an_error():
    version = torch.full((30,), 7, dtype=torch.int64)
    plan = _materialize(VersionStratifiedBatchSampler().plan(
        30, 10, 1, device=version.device, can_slice=False,
        meta={"_version": version}))
    assert _is_permutation(sum((i for _, i in plan), []), 30)


def test_stratified_without_shuffle_is_deterministic():
    version = _versions((10, 10))
    a = _materialize(VersionStratifiedBatchSampler(shuffle=False).plan(
        20, 5, 1, device=version.device, can_slice=False, meta={"_version": version}))
    b = _materialize(VersionStratifiedBatchSampler(shuffle=False).plan(
        20, 5, 1, device=version.device, can_slice=False, meta={"_version": version}))
    assert a == b


def test_stratified_names_the_missing_column_and_its_source():
    with pytest.raises(ValueError) as e:
        list(VersionStratifiedBatchSampler().plan(
            10, 5, 1, device=torch.device("cpu"), can_slice=False, meta={}))
    msg = str(e.value)
    assert "_version" in msg and "VersionStratifiedBatchSampler" in msg
    assert "SlotBuffer" in msg and "dex_rl.core.buffer" in msg   # where columns come from


def test_stratified_rejects_a_column_of_the_wrong_length():
    with pytest.raises(ValueError, match="one value per sample"):
        list(VersionStratifiedBatchSampler().plan(
            10, 5, 1, device=torch.device("cpu"), can_slice=False,
            meta={"_version": torch.zeros(7, dtype=torch.int64)}))


def test_planner_reads_the_schema_the_base_buffer_owns():
    # One owner: the planner imports META_COLUMNS from dex_rl.core.buffer and
    # declares nothing of its own. The dtype pin is exact; what _usage means
    # (a normalized fraction, not a raw count) is documented at the owner.
    import dex_rl.core.buffer as buffer
    import dex_rl.core.planner as planner
    assert planner.META_COLUMNS is buffer.META_COLUMNS
    assert META_COLUMNS == {"_version": "int64", "_times_trained": "int64", "_usage": "float32"}


# ── construction ──────────────────────────────────────────────────────────

class _NonCovering(MinibatchPlanner):
    """Test double: a legal planner that does not promise a permutation."""
    covers_all_once = False

    def __init__(self, keep: int = 4) -> None:
        self.keep = keep

    def plan(self, total, chunk, num_epochs, *, device, can_slice, meta):
        for ep in range(num_epochs):
            yield ep, torch.arange(min(self.keep, total), device=device)


def test_absent_block_is_the_default_permutation_following_shuffle():
    p = build_planner(None, shuffle=True)
    assert isinstance(p, EpochPermutation) and p.shuffle is True
    p = build_planner({}, shuffle=False)
    assert isinstance(p, EpochPermutation) and p.shuffle is False


def test_block_resolves_a_dotted_path_and_forwards_agreeing_kwargs():
    p = build_planner({"type": "dex_rl.algos.batch_samplers.VersionStratifiedBatchSampler",
                       "shuffle": True}, shuffle=True)
    assert isinstance(p, VersionStratifiedBatchSampler) and p.shuffle is True


@pytest.mark.parametrize("planner", ["EpochPermutation", "VersionStratifiedBatchSampler"])
@pytest.mark.parametrize("shuffle_data", [False, True])
def test_shuffle_follows_shuffle_data_for_every_planner(planner, shuffle_data):
    # The sampler's own default is shuffle=True; under a config it must not win
    # over shuffle_data, and a disagreeing restatement names the planner.
    assert build_planner({"type": planner}, shuffle=shuffle_data).shuffle is shuffle_data
    with pytest.raises(ValueError, match=f"{planner} shuffle=.*disagrees with algo_cfg.shuffle_data"):
        build_planner({"type": planner, "shuffle": not shuffle_data}, shuffle=shuffle_data)


def test_block_without_type_raises():
    with pytest.raises(ValueError, match="mapping .type"):
        build_planner({"shuffle": True}, shuffle=True)


def test_block_naming_a_non_planner_class_raises_before_instantiation():
    # torch.nn.Linear would raise TypeError on construction with no args; the
    # subclass check must fire first, on the class object.
    with pytest.raises(ValueError):
        build_planner({"type": "torch.nn.Linear"}, shuffle=True)


def test_block_with_bad_kwargs_raises_naming_the_planner():
    with pytest.raises(ValueError, match="unexpected keyword"):
        build_planner({"type": "dex_rl.algos.batch_samplers.VersionStratifiedBatchSampler",
                       "bogus": 1}, shuffle=True)


# ── the coverage check on the algorithm ───────────────────────────────────

def test_ppo_refuses_a_non_covering_planner_and_names_the_features():
    from tests.fixtures import make_ppo
    with pytest.raises(ValueError) as e:
        make_ppo(4, 2, planner={"type": f"{__name__}._NonCovering"})
    msg = str(e.value)
    assert "covers_all_once=False" in msg
    # PPO always has dist-param writeback; the message must say so.
    assert "dist_param_writeback" in msg


def test_ppo_accepts_a_covering_planner_from_config():
    from tests.fixtures import make_ppo
    algo, _, _ = make_ppo(4, 2, planner={
        "type": "dex_rl.algos.batch_samplers.VersionStratifiedBatchSampler"})
    assert isinstance(algo.planner, VersionStratifiedBatchSampler)
    assert algo.requires_full_coverage >= {"dist_param_writeback"}


def test_stratified_under_local_collector_reduces_to_a_permutation():
    # One buffer everywhere: a locally collected round carries the metadata
    # columns too (one version for the whole round), so the stratified planner
    # runs and, with a single version present, is a plain permutation.
    from tests.fixtures import make_ppo
    from tests.helpers import end_rollout, rollout_step
    algo, _, _ = make_ppo(4, 2, horizon=2, planner={
        "type": "dex_rl.algos.batch_samplers.VersionStratifiedBatchSampler"})
    obs = {"obs": torch.randn(1, 4)}
    for _ in range(2):
        rollout_step(algo, obs, torch.zeros(1), torch.zeros(1, dtype=torch.bool))
        obs = {"obs": torch.randn(1, 4)}
    end_rollout(algo, obs)
    assert set(algo.buffer.peek().meta) == {"_version", "_times_trained", "_usage"}
    logs = algo.update()
    assert "policy_loss" in logs or len(logs) > 0


def test_ppo_default_planner_follows_shuffle_data():
    from tests.fixtures import make_ppo
    algo, _, _ = make_ppo(4, 2, shuffle_data=True)
    assert isinstance(algo.planner, EpochPermutation) and algo.planner.shuffle is True


# ── the loop hands the planner one metadata value per sample ──────────────

def _bare_ppo(flat_view, *, seq_length, minibatch_size, planner):
    """PPO with just enough state to plan and gather minibatches (init bypassed)."""
    from dex_rl.algos.ppo.algo import PPO
    from dex_rl.utils.distributed import DistributedContext
    ppo = PPO.__new__(PPO)
    n = next(iter(flat_view.values())).shape[0]
    ppo.buffer = type("B", (), {"T": n, "N": 1})()
    ppo.minibatch_size = minibatch_size
    ppo.seq_length = seq_length
    ppo.decision_seq_length = seq_length
    ppo.num_epochs = 1
    ppo.shuffle_data = True
    ppo._flat_view = flat_view
    ppo._rnn_initials = {}
    ppo.dist = DistributedContext(device="cpu")
    ppo.planner = planner
    return ppo


def test_loop_passes_flat_version_column_through_to_the_planner():
    version = _versions((12, 12))
    flat = {"obs": torch.randn(24, 3), "_version": version}
    ppo = _bare_ppo(flat, seq_length=1, minibatch_size=8,
                    planner=VersionStratifiedBatchSampler())
    torch.manual_seed(0)
    batches = [ppo._gather_minibatch(epoch, idx) for epoch, idx in ppo._iter_minibatch_plan()]
    assert len(batches) == 3
    for b in batches:
        assert "_batch_idx" in b and b["_epoch"] == 0
        # 8 samples at 50/50 -> 4/4, within one
        hist = torch.bincount(b["_version"], minlength=2).tolist()
        assert abs(hist[0] - 4) <= 1


def test_loop_reduces_seq_mode_metadata_to_one_value_per_window():
    # Sequence view: (num_windows, L, ...). Slot metadata is uniform across a
    # window's L steps, so the planner must receive (num_windows,), not (W*L,).
    W, L = 12, 4
    per_window = _versions((6, 6))                       # (W,)
    version_seq = per_window.unsqueeze(1).expand(W, L)   # (W, L), uniform per row
    flat = {"obs": torch.randn(W, L, 3), "_version": version_seq}

    seen = {}
    class _Spy(MinibatchPlanner):
        covers_all_once = True

        def plan(self, total, chunk, num_epochs, *, device, can_slice, meta):
            seen["total"], seen["chunk"], seen["meta"] = total, chunk, meta
            yield 0, torch.arange(total)

    ppo = _bare_ppo(flat, seq_length=L, minibatch_size=8, planner=_Spy())
    list(ppo._iter_minibatch_plan())
    assert seen["total"] == W and seen["chunk"] == 8 // L
    assert seen["meta"]["_version"].shape == (W,)
    assert torch.equal(seen["meta"]["_version"], per_window)


# ── per-epoch work keys on _epoch, the loop enforces only epoch order ──────

class _UnevenEpochs(MinibatchPlanner):
    """Covering planner that cuts epoch 0 into one minibatch and later epochs
    into two — legal, since the count per epoch is the planner's."""
    covers_all_once = True

    def plan(self, total, chunk, num_epochs, *, device, can_slice, meta):
        yield 0, torch.arange(total, device=device)
        for ep in range(1, num_epochs):
            half = total // 2
            yield ep, torch.arange(0, half, device=device)
            yield ep, torch.arange(half, total, device=device)


def test_ppo_epoch_work_fires_once_per_epoch_whatever_the_minibatch_count():
    # 3 epochs, chunk 1: the old count-based loop would have expected 2
    # minibatches per epoch and mis-fired the per-epoch LR step and the
    # end-of-epoch-0 normalizer merge under this plan. Keyed on _epoch, the
    # standard adaptive schedule steps exactly once per epoch and the merge
    # exactly once.
    from tests.fixtures import make_ppo
    from tests.helpers import end_rollout, rollout_step
    algo, _, _ = make_ppo(4, 2, horizon=2, minibatch_size=1, num_epochs=3,
                          kl_threshold=0.01, schedule_type="standard",
                          planner={"type": f"{__name__}._UnevenEpochs"})
    obs = {"obs": torch.randn(1, 4)}
    for _ in range(2):
        rollout_step(algo, obs, torch.zeros(1), torch.zeros(1, dtype=torch.bool))
        obs = {"obs": torch.randn(1, 4)}
    end_rollout(algo, obs)
    steps, merges = [], []
    orig_step = algo.lr_scheduler.step
    algo.lr_scheduler.step = lambda kl: steps.append(float(kl)) or orig_step(kl)
    algo._merge_normalizers_across_ranks = lambda: merges.append(1)
    algo.update()
    assert len(steps) == 3 and len(merges) == 1


class _OutOfOrder(MinibatchPlanner):
    covers_all_once = True

    def plan(self, total, chunk, num_epochs, *, device, can_slice, meta):
        yield 1, torch.arange(total)
        yield 0, torch.arange(total)


def test_loop_rejects_out_of_order_epochs():
    ppo = _bare_ppo({"obs": torch.zeros(4, 1)}, seq_length=1, minibatch_size=4,
                    planner=_OutOfOrder())
    ppo.num_epochs = 2
    with pytest.raises(RuntimeError, match="in order"):
        list(ppo._iter_minibatch_plan())


def test_loop_rejects_a_metadata_column_that_varies_within_a_window():
    W, L = 4, 3
    version_seq = torch.arange(W * L, dtype=torch.int64).reshape(W, L)   # not uniform per row
    flat = {"obs": torch.randn(W, L, 2), "_version": version_seq}
    ppo = _bare_ppo(flat, seq_length=L, minibatch_size=6, planner=VersionStratifiedBatchSampler())
    with pytest.raises(ValueError, match="varies within a sequence window") as failure:
        list(ppo._iter_minibatch_plan())
    assert "column_shape=(4, 3), planner_units=4" in str(failure.value)
    assert "first_field='obs', first_shape=(4, 3, 2)" in str(failure.value)


class _RaisesInsideInit(MinibatchPlanner):
    covers_all_once = True

    def __init__(self):
        raise TypeError("a real bug in the constructor body")

    def plan(self, total, chunk, num_epochs, *, device, can_slice, meta):
        yield 0, torch.arange(total)


def test_build_planner_does_not_relabel_a_constructor_body_type_error():
    # Only a kwargs mismatch is a config mistake; a TypeError raised by the
    # constructor itself propagates as what it is.
    with pytest.raises(TypeError, match="constructor body"):
        build_planner({"type": f"{__name__}._RaisesInsideInit"}, shuffle=True)


# ── the contract cannot be violated by omission ───────────────────────────

def test_a_planner_that_forgets_covers_all_once_fails_at_class_definition():
    # Inheriting a default would let a FilterRefill author skip the attribute,
    # pass the construction-time check, and corrupt the target snapshot at
    # runtime. So there is no default: the class itself refuses to exist.
    with pytest.raises(TypeError, match=r"must declare \['covers_all_once'\]"):
        class _Forgetful(MinibatchPlanner):
            def plan(self, total, chunk, num_epochs, *, device, can_slice, meta):
                yield 0, torch.arange(total)


def test_an_abstract_intermediate_may_defer_the_declaration():
    # Only instantiable planners are held to it; a mixin with abstract
    # methods left over can leave it to its concrete children.
    class _Partial(MinibatchPlanner):
        pass                                   # plan() still abstract -> allowed

    class _Concrete(_Partial):
        covers_all_once = True

        def plan(self, total, chunk, num_epochs, *, device, can_slice, meta):
            yield 0, torch.arange(total)

    assert _Concrete().covers_all_once is True


def test_minibatch_plan_without_init_planner_names_the_fix():
    from dex_rl.algos.ppo.algo import PPO
    ppo = PPO.__new__(PPO)                      # __init__ bypassed: no planner
    ppo._flat_view = {"obs": torch.zeros(4, 1)}
    ppo.seq_length = 1
    ppo.decision_seq_length = 1
    with pytest.raises(RuntimeError, match="_init_planner"):
        next(ppo._iter_minibatch_plan())
