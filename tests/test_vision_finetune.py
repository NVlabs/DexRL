"""ResNet18 fine-tune package for the vision lanes: BatchNorm held in eval while the backbone trains (rollout /
learner parity), per-block lr scales through the optimizer + the lr schedulers, and the fine-tune config that
turns them on (tests/stereo_actor_cfg.py)."""
from __future__ import annotations
import pytest
import torch

from dex_rl.algos.ppo import PPO
from dex_rl.buffers.slot_buffer import SlotBuffer
from dex_rl.nn.blocks import ImageEncoderBlock, ImageEncoderConfig
from dex_rl.utils.lr_scheduler import AdaptiveLRScheduler
from dex_rl.utils.optim import build_optimizer, build_param_groups
from tests.stereo_actor_cfg import stereo_ppo_raw


def _block(**kw):
    kw.setdefault("bn_running_stats", "update")
    blk = ImageEncoderBlock(ImageEncoderConfig(
        inputs=["img_left", "img_right"], outputs=["l", "r"], model="resnet18", embed_dim=16, pretrained=False, **kw))
    blk._init_weights()
    return blk


def _bns(blk):
    return [m for m in blk._encoder.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]


def test_bn_running_stats_frozen_keeps_batchnorm_fixed_while_the_backbone_trains():
    """Unfrozen + bn_running_stats frozen: conv weights get gradients, every BatchNorm stays in eval (running stats
    untouched, batch composition does not change the function); the preset default (update) still flips BN to train."""
    blk = _block(bn_running_stats="frozen")
    blk.train()
    assert not blk.is_frozen and all(not bn.training for bn in _bns(blk))
    stats = [bn.running_mean.clone() for bn in _bns(blk)]
    x = torch.rand(6, 3, 64, 64)
    out_big = blk.forward({"img_left": x, "img_right": x})["l"]
    out_big.sum().backward()
    assert blk._encoder.backbone.conv1.weight.grad is not None          # the weights train
    assert all(torch.equal(bn.running_mean, s) for bn, s in zip(_bns(blk), stats))   # ...the normalization does not move
    out_small = blk.forward({"img_left": x[:2], "img_right": x[:2]})["l"]
    assert torch.allclose(out_big[:2].detach(), out_small.detach(), atol=1e-5)
    # the mode rule survives the freeze pass's train(mode) re-sync and an eval()/train() round trip
    blk.eval()
    blk.train()
    assert all(not bn.training for bn in _bns(blk))
    plain = _block()
    plain.train()
    assert all(bn.training for bn in _bns(plain))                       # the long-standing behaviour under update
    # frozen + frozen BatchNorm: the normalization layers stay in eval, whatever the block's mode
    frozen = _block(freeze=True, bn_running_stats="frozen")
    frozen.train()
    assert frozen.is_frozen and all(not bn.training for bn in _bns(frozen))


class _Blocks(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleDict({"enc": torch.nn.Linear(4, 4), "head": torch.nn.Linear(4, 2)})


def test_block_lr_scales_build_param_groups_and_the_scheduler_keeps_the_ratio():
    m = _Blocks()
    groups, cfg = build_param_groups(m, {"type": "torch.optim.Adam", "lr": 1e-4, "block_lr_scales": {"enc": 0.2}})
    assert "block_lr_scales" not in cfg
    assert [g["lr_scale"] for g in groups] == [1.0, 0.2]
    assert {id(p) for p in groups[0]["params"]} == {id(p) for p in m.blocks["head"].parameters()}
    assert {id(p) for p in groups[1]["params"]} == {id(p) for p in m.blocks["enc"].parameters()}
    opt = build_optimizer(groups, cfg)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4) and opt.param_groups[1]["lr"] == pytest.approx(2e-5)
    sched = AdaptiveLRScheduler(opt, kl_threshold=0.008, lr_min=1e-6, lr_max=1e-4, schedule_type="standard")
    sched.step(0.05)                                                     # cut
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4 / 1.5) and opt.param_groups[1]["lr"] == pytest.approx(2e-5 / 1.5)
    sched.step(0.001)                                                    # raise back to the cap
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4) and opt.param_groups[1]["lr"] == pytest.approx(2e-5)
    sched.load_state_dict({"last_lr": 5e-5})
    assert opt.param_groups[1]["lr"] == pytest.approx(1e-5)
    # plain path untouched
    params, cfg2 = build_param_groups(m, {"type": "torch.optim.Adam", "lr": 1e-4})
    assert list(params) and cfg2 == {"type": "torch.optim.Adam", "lr": 1e-4}
    with pytest.raises(KeyError, match="unknown blocks"):
        build_param_groups(m, {"type": "torch.optim.Adam", "lr": 1e-4, "block_lr_scales": {"nope": 0.5}})
    with pytest.raises(ValueError, match="named blocks"):
        build_param_groups(torch.nn.Linear(2, 2), {"type": "torch.optim.Adam", "lr": 1e-4, "block_lr_scales": {"x": 1}})
    for bad in (float("nan"), float("inf"), -0.1, "abc"):
        with pytest.raises(ValueError, match="block_lr_scales"):
            build_param_groups(m, {"type": "torch.optim.Adam", "lr": 1e-4, "block_lr_scales": {"enc": bad}})


def test_linear_scheduler_and_full_restore_keep_the_block_lr_ratio():
    from dex_rl.utils.lr_scheduler import LinearLRScheduler
    m = _Blocks()
    groups, cfg = build_param_groups(m, {"type": "torch.optim.Adam", "lr": 1e-4, "block_lr_scales": {"enc": 0.25}})
    opt = build_optimizer(groups, cfg)
    sched = LinearLRScheduler(opt, num_updates=4, lr_min=0.0)
    sched.step()
    sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-5) and opt.param_groups[1]["lr"] == pytest.approx(1.25e-5)
    # full restore: optimizer + scheduler state into a freshly built two-group optimizer keeps the ratio
    state = {"optimizer": opt.state_dict(), "sched": sched.state_dict()}
    groups2, cfg2 = build_param_groups(m, {"type": "torch.optim.Adam", "lr": 1e-4, "block_lr_scales": {"enc": 0.25}})
    opt2 = build_optimizer(groups2, cfg2)
    sched2 = LinearLRScheduler(opt2, num_updates=4, lr_min=0.0)
    opt2.load_state_dict(state["optimizer"])
    sched2.load_state_dict(state["sched"])
    assert opt2.param_groups[0]["lr"] == pytest.approx(5e-5) and opt2.param_groups[1]["lr"] == pytest.approx(1.25e-5)
    assert opt2.param_groups[1]["lr_scale"] == 0.25


def test_aux_and_ppo_gradient_paths_reach_the_trainable_backbone_separately():
    """With the trunk detached from the aux concat: the aux loss alone reaches the backbone (through the fusion)
    and the PPO loss alone reaches it (through the trunk); the aux loss alone does NOT reach the trunk."""
    from dex_rl.config import TrainingRunConfig
    from dex_rl.models.factory import build_policy
    from dex_rl.utils.env import EnvInfo
    H, W = 48, 64
    student = {"img_left": (3, H, W), "img_right": (3, H, W), "proprio": (76,), "fabric_states": (69,), "last_actions": (23,),
               "goal_pos": (3,), "goal_quat": (4,), "arm_speed_scale": (1,)}
    exp = TrainingRunConfig.from_yaml(stereo_ppo_raw(finetune=True))
    exp.set_env_info(EnvInfo(obs_dim=176, action_dim=23, critic_obs_dim=443,
                             obs_groups={"obs": list(student), "states": ["critic"], "curiosity": ["curiosity"]},
                             obs_space_shapes={**student, "critic": (443,), "curiosity": (51,)}))
    exp.resolve_env_info()
    exp.policy["graph"]["stereo_resnet"]["pretrained"] = False
    N = 2
    policy = build_policy(exp.policy, num_envs=N, device="cpu")
    enc = policy.blocks["stereo_resnet"]
    enc.unfreeze()
    policy.train()
    obs = {k: torch.rand(N, *s) for k, s in student.items()}
    bb = enc._encoder.backbone.layer4[1].conv2.weight
    trunk = next(p for p in policy.blocks["encoder"].parameters() if p.requires_grad)
    # aux path only
    bus = policy.predict(obs)
    bus["pred_object_pos"].square().sum().backward()
    assert bb.grad is not None and bb.grad.abs().sum() > 0
    assert trunk.grad is None or trunk.grad.abs().sum() == 0             # detach_inputs [emb]: no aux gradient into the trunk
    policy.zero_grad(set_to_none=True)
    # PPO path only (action mean)
    bus = policy.predict(obs)
    bus["loc"].square().sum().backward()
    assert bb.grad is not None and bb.grad.abs().sum() > 0 and trunk.grad is not None and trunk.grad.abs().sum() > 0


def test_ppo_builds_scaled_groups_and_reports_the_base_lr():
    from tests.fixtures import make_policy
    obs_dim, act_dim, N, T = 6, 2, 4, 4
    policy = make_policy(obs_dim, act_dim)
    cfg = {"obs_shape": (obs_dim,), "action_shape": (act_dim,), "num_envs": N, "device": "cpu",
           "minibatch_size": N * T, "num_epochs": 1,
           "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4, "block_lr_scales": {"encoder": 0.5}},
           "lr_scheduler": {"type": "dex_rl.utils.lr_scheduler.AdaptiveLRScheduler", "kl_threshold": 0.008,
                            "schedule_type": "standard", "lr_min": 1e-6, "lr_max": 3e-4}}
    algo = PPO(policy, SlotBuffer(horizon=T, slots_per_round=N, device="cpu"), cfg)
    pgs = algo.optimizer.param_groups
    assert len(pgs) == 2 and pgs[0]["lr_scale"] == 1.0 and pgs[1]["lr_scale"] == 0.5
    enc_ids = {id(p) for p in algo.policy.blocks["encoder"].parameters()}
    assert {id(p) for p in pgs[1]["params"]} == enc_ids
    assert pgs[1]["lr"] == pytest.approx(1.5e-4) and algo.lr_scheduler.get_last_lr() == pytest.approx(3e-4)
    # a scheduler move keeps the ratio on the live optimizer
    algo.lr_scheduler.step(0.05)
    assert pgs[0]["lr"] == pytest.approx(3e-4 / 1.5) and pgs[1]["lr"] == pytest.approx(1.5e-4 / 1.5)


def test_finetune_cfg_builds_and_the_schedule_unfreezes_the_backbone_with_bn_in_eval():
    """The fine-tune config builds the actor; the optimizer carries the scaled backbone group; at update 100 the
    freeze pass makes the backbone trainable and BatchNorm stays in eval."""
    from dex_rl.config import TrainingRunConfig
    from dex_rl.models.factory import build_policy
    from dex_rl.utils.env import EnvInfo
    H, W = 120, 160
    student = {"img_left": (3, H, W), "img_right": (3, H, W), "proprio": (76,), "fabric_states": (69,), "last_actions": (23,),
               "goal_pos": (3,), "goal_quat": (4,), "arm_speed_scale": (1,)}
    exp = TrainingRunConfig.from_yaml(stereo_ppo_raw(finetune=True))
    keys = list(student)
    assert exp.obs_groups["obs"] == keys
    exp.set_env_info(EnvInfo(obs_dim=176, action_dim=23, critic_obs_dim=443,
                             obs_groups={"obs": keys, "states": ["critic"], "curiosity": ["curiosity"]},
                             obs_space_shapes={**student, "critic": (443,), "curiosity": (51,)}))
    exp.resolve_env_info()
    exp.policy["graph"]["stereo_resnet"]["pretrained"] = False
    N, T = 2, 4
    policy = build_policy(exp.policy, num_envs=N, device="cpu")
    enc = policy.blocks["stereo_resnet"]
    assert enc.is_frozen and enc.cfg.bn_running_stats == "frozen"
    assert all(not m.training for m in enc._encoder.modules() if isinstance(m, torch.nn.BatchNorm2d))
    algo_cfg = dict(exp.algo_cfg)
    algo_cfg.update({"obs_shape": (176,), "action_shape": (23,), "num_envs": N, "device": "cpu", "minibatch_size": N * T,
                     "seq_length": T})
    algo = PPO(policy, SlotBuffer(horizon=T, slots_per_round=N, device="cpu"), algo_cfg)
    assert algo._warmup_schedule == {"stereo_resnet": 100}
    pgs = algo.optimizer.param_groups
    assert len(pgs) == 2 and pgs[1]["lr_scale"] == 0.2 and pgs[1]["lr"] == pytest.approx(1e-5)
    assert {id(p) for p in pgs[1]["params"]} == {id(p) for p in enc.parameters()}
    dcfg = algo.distributed_config("policy")
    algo._apply_distributed_freeze(algo.policy, dcfg, iter_count=99)
    assert enc.is_frozen
    algo._apply_distributed_freeze(algo.policy, dcfg, iter_count=100)
    assert not enc.is_frozen                                               # trainable: tokens recomputed with grad
    assert all(not bn.training for bn in _bns(enc)) and enc.training       # BN fixed, block in train mode
    # a learner-style forward with grad reaches the backbone through the fusion (aux path) and the trunk (PPO path)
    obs = {k: torch.rand(N, *s) for k, s in student.items()}
    bus = policy.predict(obs)
    assert tuple(bus["stereo_emb"].shape) == (N, 64) and bus["stereo_emb"].requires_grad
    (bus["stereo_emb"].square().sum() + bus["loc"].square().sum()).backward()
    assert enc._encoder.backbone.layer4[1].conv2.weight.grad is not None


def test_follow_freeze_needs_the_block_frozen_by_its_own_config():
    """``follow_freeze`` pins BatchNorm while the parameters are frozen, read from the live requires_grad
    state. A block its config leaves trainable and a later freeze pass (``algo_cfg.warmup``) freezes is
    pinned on the learner's module but not on a copy of the policy taken before that pass (a lagged
    behaviour policy keeps BatchNorm in train mode), so the pairing is refused at construction: the
    pinned state is in the block's own config from the start."""
    with pytest.raises(ValueError, match="freeze: true"):
        _block(bn_running_stats="follow_freeze")
    blk = _block(freeze=True, bn_running_stats="follow_freeze")
    assert blk.is_frozen and all(not bn.training for bn in _bns(blk))
