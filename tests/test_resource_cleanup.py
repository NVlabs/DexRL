"""Test that close() releases resources properly.

Verifies that after training and calling close(), GPU/CPU memory held by
the algorithm, buffer, and policy is freed — critical for dex_scale where
training runs are created and torn down within a single process.
"""
import gc

import torch

from tests.fixtures import fill_replay, make_off_policy, make_ppo, make_rnd_cfg
from tests.helpers import end_rollout, read, rollout_step


def _count_live_tensors() -> int:
    """Count all live torch tensors tracked by the garbage collector."""
    gc.collect()
    return sum(1 for obj in gc.get_objects()
               if isinstance(obj, torch.Tensor))


def test_close_releases_buffer_tensors():
    """Buffer.close() clears all stored tensors."""
    algo, policy, buffer = make_ppo(obs_dim=8, action_dim=2, num_envs=4, horizon=8)

    obs = {"obs": torch.randn(4, 8)}
    for _ in range(8):
        rollout_step(algo, obs, torch.zeros(4), torch.zeros(4, dtype=torch.bool))
    end_rollout(algo, obs)

    # Buffer should have tensors
    assert "obs" in read(buffer)
    assert "value" in read(buffer)

    buffer.close()

    # Buffer should be empty
    assert not buffer._tensors
    assert not buffer._batch_tensors


def test_close_releases_algo_references():
    """PPO.close() nils out all heavy references for GC."""
    algo, policy, buffer = make_ppo(obs_dim=8, action_dim=2, num_envs=4, horizon=8)

    obs = {"obs": torch.randn(4, 8)}
    for _ in range(8):
        rollout_step(algo, obs, torch.zeros(4), torch.zeros(4, dtype=torch.bool))
    end_rollout(algo, obs)
    algo.update()

    # Before close: algo holds references
    assert algo.policy is not None
    assert algo.optimizer is not None
    assert algo.rollout_policy is not None

    algo.close()

    # After close: references cleared
    assert algo.policy is None
    assert algo.optimizer is None
    assert algo.rollout_policy is None
    assert algo.critic is None


def test_off_policy_close_drops_the_optimizer_steps():
    """OffPolicy.close() drops the bound optimizer steps, the runner's registrations, the LR
    schedulers and the temperature's optimizer too: a step holds the parameters, the optimizer
    (Adam's moments) and a bound method of the algorithm, and a scheduler holds its optimizer, so
    nulling ``policy`` / ``optimizer`` alone would leave all of it rooted while the caller still
    holds the closed algorithm. RND is on so the runner's ``extra_state`` (the reward
    normalizer) and ``generators`` (the keep-mask RNG) are populated before the close, and a
    joint shared trunk so the trunk's step exists to be dropped; the recorders are CUDA-only and
    pinned in ``tests/test_off_policy_cuda_graph.py``."""
    algo, _, buffer = make_off_policy(
        8,
        2,
        4,
        lr_scheduler={"type": "torch.optim.lr_scheduler.CosineAnnealingLR", "T_max": 100},
        num_updates=100,
        exploration=make_rnd_cfg(8, predictor_update=None),
        obs_keys_shapes={"obs": (8,)},
        shared_trunk=False,
    )
    fill_replay(buffer, 4, 8, 2, rows=32)
    algo.update()
    runner = algo.step_runner
    assert algo.critic_opt_step is not None and algo.actor_opt_step is not None
    assert algo.temperature_opt_step is not None and algo.exploration.rnd_opt_step is not None
    assert algo.trunk_opt_step is not None
    assert len(runner.optimizer_steps) == 5 and runner.extra_state and runner.generators
    assert algo.lr_scheduler is not None and algo.alpha_optimizer is not None
    exploration = algo.exploration

    algo.close()

    assert (
        algo.critic_opt_step is None
        and algo.actor_opt_step is None
        and algo.temperature_opt_step is None
    )
    assert algo.trunk_opt_step is None and algo.optimizer_steps == {}
    assert exploration.rnd_opt_step is None and algo.exploration is None
    assert runner.optimizer_steps == [] and runner.extra_state == [] and runner.generators == []
    assert algo.lr_scheduler is None and algo._scaler is None
    assert (
        algo.log_alpha is None and algo.alpha_optimizer is None and algo.alpha_lr_scheduler is None
    )


def test_full_lifecycle_reduces_tensor_count():
    """Full train → close lifecycle reduces live tensor count."""
    baseline = _count_live_tensors()

    # Create and train
    algo, policy, buffer = make_ppo(
        obs_dim=16, action_dim=4, num_envs=8, horizon=16,
        hidden_dims=[64, 64])

    obs = {"obs": torch.randn(8, 16)}
    for _ in range(16):
        rollout_step(algo, obs, torch.zeros(8), torch.zeros(8, dtype=torch.bool))
    end_rollout(algo, obs)
    algo.update()

    during_training = _count_live_tensors()
    assert during_training > baseline, "training should create tensors"

    # Cleanup
    algo.close()
    del algo, policy, buffer
    gc.collect()

    after_cleanup = _count_live_tensors()
    freed = during_training - after_cleanup
    assert freed > 0, f"close + del should free tensors, but freed={freed}"


def test_distributed_context_close():
    """DistributedContext.close() is safe on non-distributed context."""
    from dex_rl.utils.distributed import DistributedContext
    ctx = DistributedContext()
    assert not ctx.is_distributed
    ctx.close()  # should not raise
