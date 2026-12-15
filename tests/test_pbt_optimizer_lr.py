"""PBT mutations must preserve the LR tensor consumed by captured optimizers."""

import pytest
import torch

from dex_rl.utils.lr_scheduler import LinearLRScheduler, reapply_configured_optimizer_lr
from dex_rl.utils.optim import build_optimizer, tensorize_lr


def test_all_optimizer_roles_skip_optimizerless_exploration() -> None:
    from types import SimpleNamespace

    from dex_rl.algos.exploration.base import IntrinsicRewardModule
    from tests.test_ppo_rnd import _make_algo

    algo = _make_algo()
    exploration = SimpleNamespace(optimizer=None)
    exploration.reapply_configured_optimizer_lr = (
        lambda: IntrinsicRewardModule.reapply_configured_optimizer_lr(exploration)
    )
    exploration.validate_configured_optimizer_lr = (
        lambda: IntrinsicRewardModule.validate_configured_optimizer_lr(exploration)
    )
    algo.exploration = exploration

    assert algo.reapply_configured_optimizer_lrs() == {"policy": pytest.approx(3e-4)}
    with pytest.raises(ValueError, match="no trainable optimizer LR"):
        algo.reapply_configured_optimizer_lrs({"exploration"})


@pytest.mark.parametrize("role", ["critic", "rnd"])
def test_missing_optimizer_lr_reports_config_error(role: str) -> None:
    from dex_rl.models.critics.critic import Critic
    from tests.fixtures import make_critic, make_critic_cfg
    from tests.test_rnd import _build

    with pytest.raises(ValueError, match="optimizer 'torch.optim.Adam' requires 'lr'"):
        if role == "critic":
            cfg = make_critic_cfg(6)
            cfg["optimizer"] = {"type": "torch.optim.Adam"}
            Critic(make_critic(6), cfg, device="cpu")
        else:
            _build(optimizer={"type": "torch.optim.Adam"})


@pytest.mark.parametrize("scheduler_kind", ["none", "linear"])
def test_pbt_reapplies_capturable_lr_in_place(scheduler_kind: str) -> None:
    optimizer = build_optimizer(
        [torch.nn.Parameter(torch.randn(2))],
        {"type": "torch.optim.Adam", "lr": 1e-3, "capturable": True},
    )
    tensorize_lr(optimizer)
    lr_tensor = optimizer.param_groups[0]["lr"]
    if scheduler_kind == "linear":
        scheduler = LinearLRScheduler(optimizer, num_updates=4)
    else:
        scheduler = None

    assert reapply_configured_optimizer_lr(optimizer, scheduler, 2e-4) == 2e-4
    assert optimizer.param_groups[0]["lr"] is lr_tensor
    assert lr_tensor.item() == pytest.approx(2e-4)


def test_pbt_stock_scheduler_rejected_without_mutating_state() -> None:
    from copy import deepcopy

    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.Adam([parameter], lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)
    parameter.sum().backward()
    optimizer.step()
    scheduler.step()
    optimizer_state = deepcopy(optimizer.state_dict())
    scheduler_state = deepcopy(scheduler.state_dict())

    with pytest.raises(TypeError, match="PBT LR reapplication.*CosineAnnealingLR"):
        reapply_configured_optimizer_lr(optimizer, scheduler, 2e-4)

    torch.testing.assert_close(optimizer.state_dict(), optimizer_state, rtol=0, atol=0)
    assert scheduler.state_dict() == scheduler_state


def test_all_roles_reject_stock_critic_scheduler_before_policy_mutation() -> None:
    from copy import deepcopy

    from dex_rl.utils.optim import set_lr
    from tests.test_ppo_rnd import _fill_rollout, _make_algo

    algo = _make_algo(critic=True)
    algo.critic.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        algo.critic.optimizer, T_max=4,
    )
    _fill_rollout(algo, seed=3, critic=True)
    algo.update()
    set_lr(algo.optimizer, 1e-3)
    before = deepcopy(algo.checkpoint_state())
    reported_lr = algo.lr

    with pytest.raises(TypeError, match="PBT LR reapplication.*CosineAnnealingLR"):
        algo.reapply_configured_optimizer_lrs()

    torch.testing.assert_close(algo.checkpoint_state(), before, rtol=0, atol=0)
    assert algo.lr == reported_lr


def test_missing_role_rejected_before_policy_mutation() -> None:
    from copy import deepcopy

    from dex_rl.utils.optim import set_lr
    from tests.test_ppo_rnd import _make_algo

    algo = _make_algo()
    set_lr(algo.optimizer, 1e-3)
    before = deepcopy(algo.checkpoint_state())

    with pytest.raises(ValueError, match="without a critic"):
        algo.reapply_configured_optimizer_lrs({"policy", "critic"})

    torch.testing.assert_close(algo.checkpoint_state(), before, rtol=0, atol=0)


@pytest.mark.parametrize("lr", [-1e-3, float("inf"), float("nan")])
@pytest.mark.parametrize("scheduled", [False, True])
def test_invalid_configured_lr_rejected_before_mutation(lr: float, scheduled: bool) -> None:
    from copy import deepcopy

    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.ones(2))], lr=1e-3)
    scheduler = LinearLRScheduler(optimizer, num_updates=4) if scheduled else None
    before = deepcopy(optimizer.state_dict())
    scheduler_before = deepcopy(scheduler.state_dict()) if scheduler is not None else None

    with pytest.raises(ValueError, match="LR must be finite and nonnegative"):
        reapply_configured_optimizer_lr(optimizer, scheduler, lr)

    torch.testing.assert_close(optimizer.state_dict(), before, rtol=0, atol=0)
    if scheduler is not None:
        assert scheduler.state_dict() == scheduler_before


@pytest.mark.parametrize("role", ["critic", "exploration"])
def test_all_roles_validate_nonpolicy_lr_before_policy_mutation(role: str) -> None:
    from copy import deepcopy

    from dex_rl.utils.optim import set_lr
    from tests.test_ppo_rnd import _expl_cfg, _make_algo

    if role == "critic":
        algo = _make_algo(critic=True, critic_optimizer_lr=float("inf"))
    else:
        exploration_cfg = _expl_cfg()
        exploration_cfg["optimizer"]["lr"] = float("inf")
        algo = _make_algo(exploration_cfg)
    set_lr(algo.optimizer, 1e-3)
    before = deepcopy(algo.checkpoint_state())

    with pytest.raises(ValueError, match="LR must be finite and nonnegative"):
        algo.reapply_configured_optimizer_lrs()

    after = algo.checkpoint_state()
    if role == "exploration":
        assert after["exploration"].pop("mask_rng_backend") == before["exploration"].pop(
            "mask_rng_backend",
        )
    torch.testing.assert_close(after, before, rtol=0, atol=0)
