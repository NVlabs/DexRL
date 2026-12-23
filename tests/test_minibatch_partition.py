"""Verify PPO's minibatch schedule (``_iter_minibatch_plan``, then ``_gather_minibatch``)
after the Phase C sharded-buffer redesign.

Phase C removes the strided minibatch partition (mb_idx % ws != rank) that was
added in Task 9. With the env-sharded buffer, each DDP rank holds its own
1/world_size slice of the rollout data — the partition was double-partitioning
data that is already partitioned, giving each rank only (1/ws)^2 of the total.

Post-Phase-C contract:
  - world_size=1: all minibatches are yielded (unchanged).
  - world_size=N: every rank yields ALL its minibatches; data parallelism
    comes from the env-sharded buffer, not from striding over minibatches.
  - shuffle_data=True: each rank shuffles independently (no shared seed needed
    because each rank's data is independent; they come from different envs).
"""

import pytest
import torch

pytestmark = pytest.mark.replay_buffer


class _FakeBuffer:
    """Minimal Buffer stand-in to drive the minibatch schedule."""
    def __init__(self, T, N):
        self.T = T
        self.N = N

    def get_data(self):
        return {'obs': torch.zeros(self.T, self.N, 4)}


def _build_ppo_for_iter_only(num_envs, T, minibatch_size, seq_length, world_size, global_rank):
    """Build a barely-instantiated PPO with just enough state to plan and gather minibatches."""
    from dex_rl.algos.ppo.algo import PPO
    from dex_rl.utils.distributed import DistributedContext

    ppo = PPO.__new__(PPO)  # bypass __init__
    ppo.buffer = _FakeBuffer(T=T, N=num_envs)
    ppo.minibatch_size = minibatch_size
    ppo.seq_length = seq_length
    ppo.decision_seq_length = seq_length
    ppo.num_epochs = 1
    ppo.shuffle_data = False
    ppo._flat_view = {'obs': torch.arange(T * num_envs).view(T * num_envs, 1).float()}
    ppo._rnn_initials = {}
    # __init__ is bypassed, so build what _init_planner would have: the default
    # epoch permutation, following shuffle_data.
    from dex_rl.core.planner import EpochPermutation
    ppo.planner = EpochPermutation(shuffle=ppo.shuffle_data)

    ctx = DistributedContext(device="cpu", world_size=world_size, global_rank=global_rank)
    ppo.dist = ctx
    return ppo


def _minibatches(ppo):
    """The update's minibatches as the schedule builds them: planned, then gathered."""
    return [ppo._gather_minibatch(epoch, idx) for epoch, idx in ppo._iter_minibatch_plan()]


def test_chunk_minibatch_uses_all_acquired_rounds() -> None:
    ppo = _build_ppo_for_iter_only(2, 2, 6, 1, 1, 0)
    ppo.action_chunk_size = 4
    # Three acquired rounds, although the buffer metadata describes one round.
    ppo._flat_view = {"obs": torch.arange(12).float().reshape(12, 1)}
    batches = _minibatches(ppo)
    assert len(batches) == 2
    torch.testing.assert_close(
        torch.cat([batch["obs"] for batch in batches]), ppo._flat_view["obs"]
    )
    ppo.minibatch_size = 13
    with pytest.raises(ValueError, match="13.*12 decision rows"):
        list(ppo._iter_minibatch_plan())


def test_minibatches_all_batches_per_rank_world_size_2():
    """With world_size=2 and env-sharded buffer, each rank iterates ALL its
    minibatches (not a subset). Data parallelism comes from the sharded buffer,
    not from striding over minibatches.

    T*N = 32, minibatch_size=8 → 4 minibatches total. Both rank 0 and rank 1
    yield all 4 minibatches.
    """
    ppo_rank0 = _build_ppo_for_iter_only(num_envs=8, T=4, minibatch_size=8, seq_length=1,
                                          world_size=2, global_rank=0)
    ppo_rank1 = _build_ppo_for_iter_only(num_envs=8, T=4, minibatch_size=8, seq_length=1,
                                          world_size=2, global_rank=1)

    batches_r0 = _minibatches(ppo_rank0)
    batches_r1 = _minibatches(ppo_rank1)

    # Phase C: both ranks yield ALL 4 minibatches
    assert len(batches_r0) == 4, f"rank0 expected 4 minibatches, got {len(batches_r0)}"
    assert len(batches_r1) == 4, f"rank1 expected 4 minibatches, got {len(batches_r1)}"

    # Both ranks see the same data (they share the same flat_view in this test)
    r0_obs = torch.cat([b['obs'].flatten() for b in batches_r0])
    r1_obs = torch.cat([b['obs'].flatten() for b in batches_r1])
    assert r0_obs.shape == r1_obs.shape
    assert torch.equal(r0_obs, r1_obs), (
        "Both ranks must see all the same minibatches — "
        "data parallelism comes from the env-sharded buffer, not from partition"
    )

    # Both ranks cover all 32 samples
    all_obs = r0_obs.sort().values
    assert torch.equal(all_obs, torch.arange(32).float())


def test_minibatches_single_rank_unchanged():
    """world_size=1 produces all minibatches (back-compat for single-learner)."""
    ppo = _build_ppo_for_iter_only(num_envs=8, T=4, minibatch_size=8, seq_length=1,
                                    world_size=1, global_rank=0)
    batches = _minibatches(ppo)
    assert len(batches) == 4    # 32 samples / minibatch_size 8


def test_minibatches_shuffled_independent_per_rank():
    """With shuffle_data=True and world_size=2, each rank shuffles independently.

    Post-Phase-C: no shared-seed coordination needed because each rank's data
    comes from its own env slice. Ranks may produce different orderings, and
    that's correct — they're processing independent data.
    """
    torch.manual_seed(100)  # rank 0 base
    ppo_rank0 = _build_ppo_for_iter_only(num_envs=8, T=4, minibatch_size=8, seq_length=1,
                                          world_size=2, global_rank=0)
    ppo_rank0.shuffle_data = True
    ppo_rank0.planner.shuffle = True   # the planner owns the shuffle decision

    torch.manual_seed(101)  # rank 1 has a DIFFERENT base RNG (mimics rank_offset)
    ppo_rank1 = _build_ppo_for_iter_only(num_envs=8, T=4, minibatch_size=8, seq_length=1,
                                          world_size=2, global_rank=1)
    ppo_rank1.shuffle_data = True
    ppo_rank1.planner.shuffle = True   # the planner owns the shuffle decision

    batches_r0 = _minibatches(ppo_rank0)
    batches_r1 = _minibatches(ppo_rank1)

    # Both ranks yield all 4 minibatches (no partition)
    assert len(batches_r0) == 4
    assert len(batches_r1) == 4

    # Each rank covers all 32 samples (complete coverage from its own data)
    r0_all = torch.cat([b['obs'].flatten() for b in batches_r0]).sort().values
    r1_all = torch.cat([b['obs'].flatten() for b in batches_r1]).sort().values
    assert torch.equal(r0_all, torch.arange(32).float()), "rank0 must cover all samples"
    assert torch.equal(r1_all, torch.arange(32).float()), "rank1 must cover all samples"


# ---------------------------------------------------------------------------
# The plan is sized from the training view, not from one round of the buffer
# ---------------------------------------------------------------------------

def test_minibatch_plan_sizes_the_flat_plan_from_the_view_not_one_round():
    """A multi-round acquire hands over T*N*batch_rounds rows; the plan must
    cover the view, not buffer.T * buffer.N (one round)."""
    T, N = 4, 8
    ppo = _build_ppo_for_iter_only(num_envs=N, T=T, minibatch_size=8, seq_length=1,
                                    world_size=1, global_rank=0)
    rows = T * 2 * N
    ppo._flat_view = {'obs': torch.arange(rows).view(rows, 1).float()}
    batches = _minibatches(ppo)
    assert len(batches) == rows // 8
    idx = torch.cat([torch.arange(rows)[b['_batch_idx']] for b in batches])
    assert torch.equal(idx.sort().values, torch.arange(rows))


def _two_round_slot_buffer(T, N):
    from dex_rl.buffers import KeepKUses, ReplayRules, SlotBuffer
    from dex_rl.core.types import TensorSpec
    buf = SlotBuffer(T, N, capacity_slots=2 * N, batch_slots=2 * N,
                     replay_rules=ReplayRules(retention=KeepKUses(k=2)))
    buf.create_from_specs([TensorSpec('obs', (1,))])
    for r in range(2):
        h = buf.begin_rollout(policy_version=r)
        for t in range(T):
            buf.add_timestep(h, obs=torch.full((N, 1), float(r * T + t)))
        buf.end_rollout(h)
    return buf


def test_minibatches_cover_every_row_of_a_two_round_slot_buffer_batch():
    """batch_slots=2N: SlotBuffer hands over both rounds and Batch.flat exposes
    T*2N rows; each is planned exactly once per epoch, so the rows the consume
    accounts as trained were all gathered (shared by PPO and DAgger)."""
    T, N = 8, 3
    buf = _two_round_slot_buffer(T, N)
    ppo = _build_ppo_for_iter_only(num_envs=N, T=T, minibatch_size=8, seq_length=1,
                                    world_size=1, global_rank=0)
    ppo.buffer = buf
    with buf.acquire() as batch:
        assert batch.N == 2 * N
        ppo._flat_view, ppo._rnn_initials = batch.flat()
        rows = ppo._flat_view['obs'].shape[0]
        assert rows == T * 2 * N
        batches = _minibatches(ppo)
    idx = torch.cat([torch.arange(rows)[b['_batch_idx']] for b in batches])
    assert torch.equal(idx.sort().values, torch.arange(rows))
    obs = torch.cat([b['obs'].flatten() for b in batches])
    assert set(obs.tolist()) == {float(v) for v in range(2 * T)}   # both rounds reached
    assert buf.table.times_trained.tolist() == [1] * (2 * N)
