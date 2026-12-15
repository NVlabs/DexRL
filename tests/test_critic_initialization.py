import copy
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing.spawn import spawn

from dex_rl.algos.ppo import PPO
from dex_rl.algos.registry import assemble_algorithm, assemble_buffer
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.checkpoint import policy_weight_scope
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.env import EnvInfo
from tests.fixtures import make_critic_cfg, make_policy_cfg
from tests.helpers import end_rollout, rollout_step


def make_algo(
    seed: int = 0,
    *,
    policy_path: Path | str | None = None,
    normalize_value: bool = True,
    dist_ctx: DistributedContext | None = None,
    init_critic: bool = False,
    init_components: tuple[str, ...] = ("policy", "critic", "value_normalizer"),
) -> tuple[PPO, TrainingRunConfig]:
    torch.manual_seed(seed)
    critic = make_critic_cfg(7)
    critic.update(
        optimizer={"type": "torch.optim.Adam", "lr": 1e-4},
        num_epochs=1,
        minibatch_size=8,
        normalize_input=True,
        clip_value=True,
        obs_specs={"critic_obs": {"shape": [7], "dtype": "float32"}},
    )
    cfg = {
        "algorithm": "ppo",
        "rollout_horizon": 2,
        "policy": make_policy_cfg(5, 2, hidden_dims=[16, 8]),
        "algo_cfg": {
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
            "clip_eps": 0.1,
            "num_epochs": 1,
            "minibatch_size": 8,
            "num_updates": 10,
            "normalization": {
                "obs": {"enabled": True, "clip": 5.0},
                "value": {
                    "enabled": normalize_value,
                    "mode": "running",
                    "clip": 5.0,
                    "update_from": "values_and_returns",
                },
            },
        },
        "critic": critic,
        "init_components": list(init_components) if init_critic else None,
    }
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg,
        task_id="critic-init-test",
        algorithm="ppo",
        num_envs=4,
        device="cpu",
        init_policy_ckpt=str(policy_path) if policy_path is not None else None,
    )
    exp.set_env_info(
        EnvInfo(obs_dim=5, action_dim=2, critic_obs_dim=7, obs_space_shapes={"obs": (5,)})
    )
    exp.resolve_env_info()
    algo = assemble_algorithm(
        "ppo",
        exp=exp,
        dist_ctx=dist_ctx or DistributedContext(device="cpu"),
        buffer=assemble_buffer("ppo", exp=exp, device="cpu"),
    )
    return algo, exp


def parent_checkpoint(tmp_path: Path, normalize_value: bool = True) -> tuple[PPO, Path]:
    source, _ = make_algo(seed=1, normalize_value=normalize_value)
    for _ in range(2):
        rollout_step(
            source,
            {"obs": torch.randn(4, 5) + 2},
            torch.ones(4),
            torch.zeros(4, dtype=torch.bool),
            critic_obs=torch.randn(4, 7) + 3,
        )
    end_rollout(source, {"obs": torch.randn(4, 5)}, torch.randn(4, 7))
    source.update()
    state = source.checkpoint_state()
    assert state["optimizer"]["state"] and state["priv_critic_optimizer"]["state"]
    assert state["update_count"] > 0
    path = tmp_path / "parent.pth"
    torch.save(state, path)
    return source, path


def assert_equal(left: Mapping[str, torch.Tensor], right: Mapping[str, torch.Tensor]) -> None:
    assert set(left) == set(right)
    for key in left:
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)


def test_finetuning_restores_critic_and_normalizers_when_requested(tmp_path: Path) -> None:
    source, path = parent_checkpoint(tmp_path)
    target, exp = make_algo(seed=2, policy_path=path, init_critic=True)
    assert_equal(source.policy.state_dict(), target.policy.state_dict())
    assert_equal(source.critic.graph.state_dict(), target.critic.graph.state_dict())
    assert not target.optimizer.state and not target.critic.optimizer.state
    assert target.checkpoint_state()["update_count"] == 0
    source.close()
    target.close()


def test_policy_parent_keeps_critic_and_value_normalizer_fresh_by_default(tmp_path: Path) -> None:
    source, path = parent_checkpoint(tmp_path)
    fresh, _ = make_algo(seed=2)
    target, _ = make_algo(seed=2, policy_path=path)
    assert_equal(fresh.critic.graph.state_dict(), target.critic.graph.state_dict())
    assert_equal(fresh.value_normalizer.state_dict(), target.value_normalizer.state_dict())
    assert_equal(
        policy_weight_scope(target.policy, source.policy.state_dict()),
        policy_weight_scope(target.policy, target.policy.state_dict()),
    )
    source.close()
    fresh.close()
    target.close()


def test_opt_in_initialization_reads_the_parent_once(tmp_path: Path) -> None:
    source, path = parent_checkpoint(tmp_path)
    with patch("torch.load", wraps=torch.load) as load:
        target, _ = make_algo(seed=2, policy_path=path, init_critic=True)
    assert load.call_count == 1
    source.close()
    target.close()


def test_critic_opt_in_requires_a_policy_parent() -> None:
    with pytest.raises(ValueError, match="init_components.*init_policy_ckpt"):
        make_algo(init_critic=True)


def test_incompatible_parent_critic_names_the_source_and_opt_in(tmp_path: Path) -> None:
    source, path = parent_checkpoint(tmp_path)
    state = source.checkpoint_state()
    state["priv_critic"] = {
        "incompatible." + key: value for key, value in state["priv_critic"].items()
    }
    torch.save(state, path)
    with pytest.raises(ValueError, match="parent.pth.*critic"):
        make_algo(seed=2, policy_path=path, init_critic=True)
    target, _ = make_algo(seed=2, policy_path=path)
    source.close()
    target.close()


def test_scratch_default_does_not_restore_any_checkpoint() -> None:
    first, _ = make_algo(seed=7)
    second, _ = make_algo(seed=7)
    assert_equal(first.policy.state_dict(), second.policy.state_dict())
    assert_equal(first.critic.graph.state_dict(), second.critic.graph.state_dict())
    assert not first.optimizer.state and not first.critic.optimizer.state
    first.close()
    second.close()


def test_actor_only_parent_leaves_critic_fresh_by_default(tmp_path: Path) -> None:
    source, path = parent_checkpoint(tmp_path)
    state = source.checkpoint_state()
    del state["priv_critic"]
    state["policy"] = policy_weight_scope(source.policy, state["policy"])
    torch.save(state, path)
    fresh, _ = make_algo(seed=2)
    target, _ = make_algo(seed=2, policy_path=path)
    with pytest.raises(ValueError, match="priv_critic"):
        make_algo(seed=2, policy_path=path, init_critic=True)
    assert_equal(fresh.critic.graph.state_dict(), target.critic.graph.state_dict())
    assert_equal(fresh.value_normalizer.state_dict(), target.value_normalizer.state_dict())
    assert not target.optimizer.state and not target.critic.optimizer.state
    source.close()
    fresh.close()
    target.close()


def test_finetuning_keeps_fresh_optimizers_and_schedule(tmp_path: Path) -> None:
    source, path = parent_checkpoint(tmp_path)
    target, exp = make_algo(seed=2, policy_path=path, init_critic=True)
    assert_equal(source.policy.state_dict(), target.policy.state_dict())
    assert_equal(source.critic.graph.state_dict(), target.critic.graph.state_dict())
    assert not target.optimizer.state and not target.critic.optimizer.state
    assert target.checkpoint_state()["update_count"] == 0
    assert target.optimizer.param_groups[0]["lr"] == 1e-4
    assert target.critic.optimizer.param_groups[0]["lr"] == 1e-4
    source.close()
    target.close()


def test_opt_in_initialization_preserves_rng_and_fresh_optimizers(tmp_path: Path) -> None:
    from dex_rl.utils.checkpoint import warm_start_from_checkpoint

    source, path = parent_checkpoint(tmp_path)
    target, _ = make_algo(seed=2)
    before = {
        key: value.clone()
        for key, value in policy_weight_scope(target.policy, source.policy.state_dict()).items()
    }
    rng = torch.get_rng_state().clone()
    warm_start_from_checkpoint(target, str(path), DistributedContext(device="cpu"), components=("policy", "critic", "value_normalizer"))
    after = policy_weight_scope(target.policy, target.policy.state_dict())
    assert_equal(before, after)
    assert torch.equal(rng, torch.get_rng_state())
    assert_equal(source.critic.graph.state_dict(), target.critic.graph.state_dict())
    assert_equal(source.value_normalizer.state_dict(), target.value_normalizer.state_dict())
    assert not target.optimizer.state and not target.critic.optimizer.state
    source.close()
    target.close()


def test_parent_with_critic_but_no_value_normalizer_rejected(tmp_path: Path) -> None:
    source, path = parent_checkpoint(tmp_path)
    state = copy.deepcopy(source.checkpoint_state())
    state["policy"] = policy_weight_scope(source.policy, state["policy"])
    torch.save(state, path)
    with pytest.raises(ValueError, match="value_normalizer.*missing"):
        make_algo(seed=2, policy_path=path, init_critic=True)
    source.close()


def test_value_normalizer_contract_cannot_be_silently_dropped(tmp_path: Path) -> None:
    source, path = parent_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="value normalizer"):
        make_algo(seed=2, policy_path=path, normalize_value=False, init_critic=True)
    source.close()


def test_critic_restore_without_value_normalization_on_both_sides(tmp_path: Path) -> None:
    source, path = parent_checkpoint(tmp_path, normalize_value=False)
    # A policy without value statistics has nothing for ``value_normalizer`` to initialize;
    # selecting it is refused by name rather than skipped.
    with pytest.raises(ValueError, match="value_normalizer.*no value statistics"):
        make_algo(seed=2, policy_path=path, normalize_value=False, init_critic=True)
    target, _ = make_algo(seed=2, policy_path=path, normalize_value=False, init_critic=True,
                          init_components=("policy", "critic"))
    assert target.value_normalizer is None
    assert_equal(source.critic.graph.state_dict(), target.critic.graph.state_dict())
    source.close()
    target.close()


def distributed_restore_worker(rank: int, parent_path: str, rendezvous: str) -> None:
    from dex_rl.utils.distributed import unwrap_ddp

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        context = DistributedContext(device="cpu", world_size=2, global_rank=rank, local_rank=rank)
        algo, _ = make_algo(
            seed=rank + 3, policy_path=parent_path, dist_ctx=context, init_critic=True
        )
        parent = torch.load(parent_path, map_location="cpu", weights_only=True)
        assert_equal(parent["policy"], unwrap_ddp(algo.policy).state_dict())
        assert_equal(parent["priv_critic"], algo.critic.graph.state_dict())
        assert algo.clip_eps == algo.critic.clip_eps == 0.1
        assert not algo.optimizer.state and not algo.critic.optimizer.state
        assert algo.checkpoint_state()["update_count"] == 0
        algo.close()
    finally:
        dist.destroy_process_group()


def test_two_rank_critic_restore(tmp_path: Path) -> None:
    source, path = parent_checkpoint(tmp_path)
    source.close()
    spawn(
        distributed_restore_worker,
        args=(str(path), f"file://{tmp_path / 'rendezvous'}"),
        nprocs=2,
        join=True,
    )
