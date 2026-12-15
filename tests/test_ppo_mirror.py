"""Reflection contracts, PPO sample ownership and distributed gradient parity."""

import copy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_rl.algos.losses import MirrorLoss
from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.core.symmetry import PolicyReflection, SignedPermutation
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.distributed import DistributedContext
from tests.fixtures import make_policy, make_policy_cfg
from tests.helpers import end_rollout, rollout_step


class ToyReflection(PolicyReflection):
    def __init__(self, *, device: str | torch.device) -> None:
        super().__init__(
            {"obs": SignedPermutation([1, 0, 2], [1, 1, -1], device=device)},
            SignedPermutation([1, 0], [-1, -1], device=device),
        )


def algo_cfg() -> dict:
    return {
        "obs_shape": (3,),
        "action_shape": (2,),
        "num_envs": 4,
        "device": "cpu",
        "minibatch_size": 8,
        "num_epochs": 2,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "mirror_loss": {"type": "tests.test_ppo_mirror.ToyReflection", "weight": 0.2},
        "normalization": {"obs": {"enabled": False}, "advantage": {"enabled": False}},
    }


def make_algo(cfg: dict) -> PPO:
    return PPO(make_policy(3, 2), SlotBuffer(horizon=4, slots_per_round=4, device="cpu"), cfg)


def batch_data(count: int) -> dict[str, torch.Tensor]:
    return {
        "obs": torch.randn(count, 3),
        "action": torch.randn(count, 2),
        "log_prob": torch.randn(count),
        "advantage": torch.randn(count),
        "return": torch.randn(count),
        "old_value": torch.randn(count),
    }


@pytest.mark.parametrize(
    "indices,signs",
    [
        ([], []),
        ([0, 0], [1, 1]),
        ([0.0, 1], [1, 1]),
        ([0, 1], [1, 0]),
        ([1, 0], [1, -1]),
        ([1, 2, 0], [1, 1, 1]),
        ([0, 1], [1]),
    ],
)
def test_invalid_reflections_raise(indices: list[int], signs: list[float]) -> None:
    with pytest.raises(ValueError):
        SignedPermutation(indices, signs, device="cpu")


def test_reflection_values_involution_and_gradients() -> None:
    reflection = ToyReflection(device="cpu")
    action = torch.tensor([[2.0, -3.0]], requires_grad=True)
    mirrored = reflection.actions(action)
    torch.testing.assert_close(mirrored, torch.tensor([[3.0, -2.0]]))
    torch.testing.assert_close(reflection.actions(mirrored), action)
    mirrored.sum().backward()
    torch.testing.assert_close(action.grad, -torch.ones_like(action))
    with pytest.raises(ValueError, match="observation keys"):
        reflection.validate({"missing": (3,)}, (2,))
    with pytest.raises(ValueError, match="observation shape"):
        reflection.validate({"obs": (4,)}, (2,))
    with pytest.raises(ValueError, match="action shape"):
        reflection.validate({"obs": (3,)}, (3,))


def test_mirror_loss_does_not_train_teacher_target() -> None:
    predicted = torch.tensor([[1.0, 2.0]], requires_grad=True)
    teacher = torch.tensor([[3.0, 4.0]], requires_grad=True)
    loss, _ = MirrorLoss("mirror").compute(predicted, teacher)
    loss.backward()
    assert teacher.grad is None
    torch.testing.assert_close(predicted.grad, torch.tensor([[-2.0, -2.0]]))


def test_reflect_before_normalizing_and_keep_original_ppo_samples() -> None:
    cfg = algo_cfg()
    cfg["normalization"]["obs"] = {"enabled": True, "clip": 5.0}
    algo = make_algo(cfg)
    policy = algo.policy
    policy.obs_normalizer.update({"obs": torch.randn(32, 3) + torch.tensor([2.0, -3.0, 1.0])})
    policy.obs_normalizer.eval()
    stats = copy.deepcopy(policy.obs_normalizer.state_dict())
    reflection = ToyReflection(device="cpu")
    batch = batch_data(8)
    sizes = []
    hook = policy.register_forward_pre_hook(
        lambda _module, args: sizes.append(args[0]["obs"].shape[0])
    )
    ctx = algo.build_loss_context(batch, {"obs": batch["obs"]})
    hook.remove()
    assert sizes == [16]
    ordinary = policy({"obs": batch["obs"], "action": batch["action"]})
    reflected = policy(
        {
            "obs": reflection.observations["obs"](batch["obs"]),
            "action": reflection.actions(batch["action"]),
        }
    )
    torch.testing.assert_close(ctx["mirrored_mean"], reflected["loc"])
    torch.testing.assert_close(ctx["mirror_target"], reflection.actions(ordinary["loc"]))
    assert not ctx["mirror_target"].requires_grad
    for key, expected_key in (
        ("log_prob_new", "log_prob"),
        ("entropy", "entropy"),
        ("value_new", "value"),
        ("emb", "emb"),
    ):
        torch.testing.assert_close(ctx[key], ordinary[expected_key])
        assert ctx[key].shape[0] == 8
    for key, expected in stats.items():
        torch.testing.assert_close(
            policy.obs_normalizer.state_dict()[key], expected, rtol=0, atol=0
        )
    wrong = reflection.observations["obs"](policy.normalize_obs({"obs": batch["obs"]})["obs"])
    correct = policy.normalize_obs({"obs": reflection.observations["obs"](batch["obs"])})["obs"]
    assert not torch.allclose(wrong, correct)


def test_disabled_path_preserves_forward_and_checkpoint_keys() -> None:
    cfg = algo_cfg()
    cfg["mirror_loss"] = None
    algo = make_algo(cfg)
    batch = batch_data(8)
    ordinary = algo.policy({"obs": batch["obs"], "action": batch["action"]})
    ctx = algo.build_loss_context(batch, {"obs": batch["obs"]})
    torch.testing.assert_close(ctx["log_prob_new"], ordinary["log_prob"], rtol=0, atol=0)
    assert "mirror_loss" not in algo.losses
    assert "mirrored_mean" not in ctx
    enabled = make_algo(algo_cfg())
    assert enabled.policy.state_dict().keys() == algo.policy.state_dict().keys()
    enabled.policy.load_state_dict(algo.policy.state_dict(), strict=True)


@pytest.mark.parametrize(
    "mirror",
    [
        {},
        {"type": "tests.test_ppo_mirror.ToyReflection"},
        {"type": "tests.test_ppo_mirror.ToyReflection", "weight": -1},
        {"type": "tests.test_ppo_mirror.ToyReflection", "weight": float("nan")},
        {"type": "torch.nn.Linear", "weight": 1},
    ],
)
def test_bad_mirror_configs_fail_at_construction(mirror: dict) -> None:
    cfg = algo_cfg()
    cfg["mirror_loss"] = mirror
    with pytest.raises(ValueError):
        make_algo(cfg)


def test_squashed_gaussian_rejected() -> None:
    policy = make_policy(3, 2, squash="tanh", action_bounds=[-1.0, 1.0])
    with pytest.raises(ValueError, match="unsquashed"):
        PPO(policy, None, algo_cfg(), rollout_horizon=4)


def test_mean_output_routing_is_respected() -> None:
    config = make_policy_cfg(3, 2)
    config["graph"]["action_head"]["outputs"]["loc"] = "renamed_mean"
    algo = PPO(ComposedPolicy(config), None, algo_cfg(), rollout_horizon=4)
    batch = batch_data(8)
    ctx = algo.build_loss_context(batch, {"obs": batch["obs"]})
    assert ctx["mirrored_mean"].shape == (8, 2)


def test_real_rollout_and_repeated_ppo_updates() -> None:
    algo = make_algo(algo_cfg())
    for _ in range(3):
        for _ in range(4):
            rollout_step(
                algo, {"obs": torch.randn(4, 3)}, torch.randn(4), torch.zeros(4, dtype=torch.bool)
            )
        end_rollout(algo, {"obs": torch.randn(4, 3)})
        logs = algo.update()
        assert logs["mirror_loss"] > 0
        assert all(torch.isfinite(torch.as_tensor(value)).all() for value in logs.values())


def _ddp_rank(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        torch.manual_seed(81)
        policy = make_policy(3, 2)
        reference = PPO(
            copy.deepcopy(policy),
            None,
            algo_cfg(),
            rollout_horizon=4,
            dist_ctx=DistributedContext(device="cpu", global_rank=0, world_size=1),
        )
        context = DistributedContext(device="cpu", global_rank=rank, world_size=2)
        distributed = PPO(policy, None, algo_cfg(), rollout_horizon=4, dist_ctx=context)
        full = batch_data(16)
        local = {key: value[rank * 8 : (rank + 1) * 8] for key, value in full.items()}
        for _ in range(3):
            for algo, batch in ((reference, full), (distributed, local)):
                losses = algo.build_loss_context(batch, {"obs": batch["obs"]})
                loss, _ = algo.losses.compute_all(**losses)
                algo.dist.backward_step(
                    loss, algo.optimizer, algo.policy.parameters(), max_grad_norm=0.5
                )
            for actual, expected in zip(
                distributed.policy.parameters(), reference.policy.parameters(), strict=True
            ):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    finally:
        dist.destroy_process_group()


def test_mirror_ppo_ddp_gradient_matches_single_rank(tmp_path) -> None:
    mp.spawn(_ddp_rank, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True)


def test_dagger_refuses_the_ppo_only_mirror_loss():
    from dex_rl.algos.dagger import DAgger
    from tests.fixtures import make_policy

    with pytest.raises(ValueError, match="mirror_loss"):
        DAgger(
            make_policy(3, 2, hidden_dims=[8]),
            SlotBuffer(horizon=4, slots_per_round=8, device="cpu"),
            {"num_envs": 8, "device": "cpu", "actor_coef": 1.0,
             "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
             "mirror_loss": {"type": "tests.test_ppo_mirror.ToyReflection", "weight": 0.1}},
            dist_ctx=DistributedContext(device="cpu"),
        )


@pytest.mark.parametrize("recurrent,sequence,critic,critic_obs", [
    (True, 1, None, False), (False, 1, object(), False), (False, 1, None, True)])
def test_mirror_refuses_unsupported_policy_shapes(recurrent, sequence, critic, critic_obs):
    from types import SimpleNamespace
    inputs = {"x": "_critic_obs" if critic_obs else "obs"}
    blocks = {"encoder": SimpleNamespace(cfg=SimpleNamespace(inputs=inputs))}
    owner = SimpleNamespace(_cfg=algo_cfg(), policy=SimpleNamespace(is_recurrent=recurrent, blocks=blocks),
                            seq_length=sequence, critic=critic)
    with pytest.raises(ValueError, match="recurrent|separate critic|_critic_obs"):
        PPO._init_mirror_loss(owner)
