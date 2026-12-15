"""Tests for --init_policy_ckpt — weights-only policy warm-start.

``warm_start_from_checkpoint`` seeds the policy (weights and obs-normalizer
statistics) from a checkpoint while the value normalizer, optimizer, LR
schedule, critics and update counter stay fresh. ``TrainingRunConfig.init_policy_ckpt`` carries the
source and ``assemble_algorithm`` applies it, so every host that assembles an
algorithm gets the warm-start; ``validate_train_args`` accepts --init_policy_ckpt
alongside --resume, and the host's full-state resume, which runs after
assembly, wins by ordering.
"""
import argparse
import math
from types import SimpleNamespace

import pytest
import torch
import yaml

from dex_rl.algos.dagger import DAgger
from dex_rl.algos.ppo import PPO
from dex_rl.algos.registry import all_variant_keys, assemble_algorithm
from dex_rl.buffers import SlotBuffer
from dex_rl.config import TrainingRunConfig
from dex_rl.core.policy import VALUE_NORMALIZER_MODULE
from dex_rl.utils.checkpoint import (
    CheckpointManager,
    policy_weight_scope,
    value_statistics_keys,
    warm_start_from_checkpoint,
)
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.env import EnvInfo
from dex_rl.utils.launch import (
    add_distributed_args,
    add_logger_args,
    add_run_args,
    build_train_parser,
    validate_train_args,
)
from tests.fixtures import make_off_policy, make_policy, make_policy_cfg

OBS_DIM = 5
ACTION_DIM = 2
NUM_ENVS = 4


def _make_algo(seed: int, **extra) -> PPO:
    torch.manual_seed(seed)
    policy = make_policy(OBS_DIM, ACTION_DIM, hidden_dims=[16, 16])
    cfg = {
        "obs_shape": (OBS_DIM,),
        "action_shape": (ACTION_DIM,),
        "num_envs": NUM_ENVS,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "normalization": {"obs": {"enabled": True, "clip": 5.0}},
    }
    cfg.update(extra)
    buffer = SlotBuffer(horizon=2, slots_per_round=NUM_ENVS, device="cpu")
    return PPO(policy, buffer, cfg)


def _cpu_ctx() -> DistributedContext:
    return DistributedContext(device="cpu")


def test_init_policy_ckpt_loads_policy_weights_only(tmp_path):
    source = _make_algo(seed=0)
    target = _make_algo(seed=1)
    src_state = source.policy.state_dict()
    assert not all(torch.equal(src_state[k], target.policy.state_dict()[k])
                   for k in src_state)

    ckpt = tmp_path / "last_test_ep_10.pth"
    torch.save({"policy": src_state, "optimizer": source.optimizer.state_dict(),
                "update_count": 10}, ckpt)

    warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx())

    tgt_state = target.policy.state_dict()
    assert all(torch.equal(src_state[k], tgt_state[k]) for k in src_state)
    # Training state stays fresh: no optimizer state, update counter at 0.
    assert not target.optimizer.state
    assert target._update_count == 0


def test_init_policy_ckpt_accepts_bare_state_dict(tmp_path):
    source = _make_algo(seed=2)
    target = _make_algo(seed=3)
    ckpt = tmp_path / "bare.pth"
    torch.save(source.policy.state_dict(), ckpt)

    warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx())
    src_state = source.policy.state_dict()
    tgt_state = target.policy.state_dict()
    assert all(torch.equal(src_state[k], tgt_state[k]) for k in src_state)


def test_init_policy_ckpt_hard_snaps_target_policy(tmp_path):
    source = _make_algo(seed=6)
    surrogate = {
        "policy_surrogate": "ppo_with_target",
        "target_tau": 0.05,
        "target_update_freq": 1,
        "surrogate_clip": "standard",
        "target_ratio_clip": 2.0,
    }
    target_algo = _make_algo(seed=7, **surrogate)
    ckpt = tmp_path / "warm.pth"
    torch.save({"policy": source.policy.state_dict()}, ckpt)

    warm_start_from_checkpoint(target_algo, str(ckpt), _cpu_ctx())

    # The EMA target must anchor to the warm-started weights, not the
    # construction-time random init.
    policy_state = target_algo.policy.state_dict()
    target_state = target_algo.target_policy.state_dict()
    assert all(torch.equal(policy_state[k], target_state[k])
               for k in target_state)


def _make_dagger(seed: int) -> DAgger:
    # Distributed learners construct DAgger with teacher_policy=None; it holds
    # no target actor, so the warm-start reads the Algorithm class default.
    torch.manual_seed(seed)
    student = make_policy(OBS_DIM, ACTION_DIM, hidden_dims=[16, 16])
    cfg = {
        "obs_shape": (OBS_DIM,),
        "action_shape": (ACTION_DIM,),
        "num_envs": NUM_ENVS,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
        "actor_coef": 0.0,
    }
    buffer = SlotBuffer(horizon=2, slots_per_round=NUM_ENVS, device="cpu")
    return DAgger(student, buffer, cfg, teacher_policy=None)


def test_init_policy_ckpt_on_an_algorithm_without_a_target_actor(tmp_path):
    source = _make_dagger(seed=8)
    target = _make_dagger(seed=9)
    assert target.target_policy is None
    ckpt = tmp_path / "bc.pth"
    torch.save({"policy": source.policy.state_dict()}, ckpt)

    warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx())

    src_state = source.policy.state_dict()
    tgt_state = target.policy.state_dict()
    assert all(torch.equal(src_state[k], tgt_state[k]) for k in src_state)


def _make_off_policy(seed: int, policy_loss: str):
    torch.manual_seed(seed)
    algo, _, _ = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss=policy_loss)
    return algo


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_init_policy_ckpt_on_off_policy_seeds_the_actor_only(tmp_path, policy_loss):
    # The same run_sync_training guard serves SAC/TD3: the actor (and, under
    # target.policy_source=lagged, its Polyak copy) takes the checkpoint's
    # weights; the Q critics, their targets and the optimizers start fresh.
    source = _make_off_policy(seed=10, policy_loss=policy_loss)
    target = _make_off_policy(seed=11, policy_loss=policy_loss)
    src_state = source.policy.state_dict()
    assert not all(torch.equal(src_state[k], target.policy.state_dict()[k])
                   for k in src_state)
    critic_nets = [*target.q_critic.graphs, *target.q_critic.targets]
    critic_before = [{k: v.clone() for k, v in net.state_dict().items()}
                     for net in critic_nets]
    ckpt = tmp_path / f"{policy_loss}_actor.pth"
    torch.save({"policy": src_state}, ckpt)

    warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx())

    tgt_state = target.policy.state_dict()
    assert all(torch.equal(src_state[k], tgt_state[k]) for k in src_state)
    if policy_loss == "td3":
        target_state = target.target_policy.state_dict()
        assert all(torch.equal(tgt_state[k], target_state[k]) for k in target_state)
    else:
        assert target.target_policy is None
    for net, before in zip(critic_nets, critic_before):
        after = net.state_dict()
        assert all(torch.equal(before[k], after[k]) for k in before)
    assert not target.optimizer.state
    assert not target.q_critic.optimizer.state
    assert target._update_count == 0


def test_init_policy_ckpt_is_strict_on_mismatched_policy(tmp_path):
    torch.manual_seed(4)
    other = make_policy(OBS_DIM + 1, ACTION_DIM, hidden_dims=[16, 16])
    ckpt = tmp_path / "mismatch.pth"
    torch.save({"policy": other.state_dict()}, ckpt)

    target = _make_algo(seed=5)
    # A shape mismatch is torch's error; a key mismatch is ours.
    with pytest.raises(RuntimeError, match="size mismatch"):
        warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx())

    stray = {**_make_algo(seed=5).policy.state_dict(), "_graph.stray": torch.zeros(1)}
    torch.save({"policy": stray}, ckpt)
    with pytest.raises(RuntimeError, match="does not match the policy"):
        warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx())


def test_resume_alongside_init_policy_ckpt_passes_validation():
    # Cluster retries append --resume to a command that still carries the
    # launch-time --init_policy_ckpt; the full-state resume runs after the warm
    # start and wins, so validation must accept both.
    parser = build_train_parser()
    args, extra = parser.parse_known_args(
        ["--task", "Some-Task", "--resume", "a.pth", "--init_policy_ckpt", "b.pth"])
    validate_train_args(args, extra, parser)


def test_init_policy_ckpt_alone_passes_validation():
    parser = build_train_parser()
    args, extra = parser.parse_known_args(
        ["--task", "Some-Task", "--init_policy_ckpt", "b.pth"])
    validate_train_args(args, extra, parser)


def test_unknown_flag_with_a_value_is_rejected():
    # A misspelled flag with a value would otherwise leave parse_known_args as
    # an extra that the override pass skips — a warm start that never happens.
    parser = build_train_parser()
    args, extra = parser.parse_known_args(
        ["--task", "Some-Task", "--init_frm=b.pth"])
    with pytest.raises(SystemExit):
        validate_train_args(args, extra, parser)


# ── The run-level route: TrainingRunConfig.init_policy_ckpt → assemble_algorithm ──

_RUN_CFG = {
    "algorithm": "ppo",
    "policy": make_policy_cfg(OBS_DIM, ACTION_DIM, hidden_dims=[16, 16]),
    "algo_cfg": {
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "minibatch_size": NUM_ENVS * 2,
        "num_epochs": 1,
        "num_updates": 10,
    },
}


def _assemble(seed: int, init_policy_ckpt: str | None = None) -> PPO:
    # The path dex_scale's learner takes: build the run config from a dex-rl
    # cfg dict, resolve env dims, assemble — no train-script argparse involved.
    torch.manual_seed(seed)
    exp = TrainingRunConfig.from_dex_rl_cfg(
        _RUN_CFG, task_id="Test-Task", algorithm="ppo", num_envs=NUM_ENVS,
        device="cpu", init_policy_ckpt=init_policy_ckpt)
    exp.set_env_info(EnvInfo(
        obs_dim=OBS_DIM, action_dim=ACTION_DIM,
        obs_groups={"obs": ["obs"]}, obs_space_shapes={"obs": (OBS_DIM,)},
    )).resolve_env_info()
    buffer = SlotBuffer(horizon=exp.rollout_horizon, slots_per_round=NUM_ENVS,
                        device="cpu")
    return assemble_algorithm("ppo", exp=exp, dist_ctx=_cpu_ctx(), buffer=buffer)


def test_assemble_algorithm_applies_the_run_config_init_policy_ckpt(tmp_path):
    source = _assemble(seed=20)
    ckpt = tmp_path / "warm.pth"
    torch.save({"policy": source.policy.state_dict()}, ckpt)

    target = _assemble(seed=21, init_policy_ckpt=str(ckpt))

    src_state = source.policy.state_dict()
    tgt_state = target.policy.state_dict()
    assert all(torch.equal(src_state[k], tgt_state[k]) for k in src_state)
    assert not target.optimizer.state
    assert target._update_count == 0


def test_assemble_algorithm_without_init_policy_ckpt_keeps_its_own_init():
    a = _assemble(seed=22)
    b = _assemble(seed=23)
    a_state = a.policy.state_dict()
    assert not all(torch.equal(a_state[k], b.policy.state_dict()[k]) for k in a_state)


def test_init_policy_ckpt_is_a_run_level_variant_key():
    # dex_scale lifts ``init_policy_ckpt=<ckpt>`` out of config_overrides onto its
    # job config through this set, like dagger's teacher_ckpt.
    assert "init_policy_ckpt" in all_variant_keys()


def _from_args(tmp_path, *, resume: str | None, init_policy_ckpt: str | None) -> TrainingRunConfig:
    cfg_path = tmp_path / "dex_rl_ppo_cfg.yaml"
    with cfg_path.open("w") as stream:
        yaml.safe_dump(_RUN_CFG, stream)
    args = SimpleNamespace(
        task="Test-Task", algorithm="ppo", config_path=str(cfg_path), num_envs=NUM_ENVS,
        device="cpu", seed=1, experiment_name=None, amp=False, teacher_ckpt=None,
        resume=resume, init_policy_ckpt=init_policy_ckpt, init_policy_perturb=None,
    )
    return TrainingRunConfig.from_args(args, [])


def test_from_args_carries_init_policy_ckpt(tmp_path):
    assert _from_args(tmp_path, resume=None, init_policy_ckpt="warm.pth").init_policy_ckpt == "warm.pth"


def test_from_args_keeps_init_policy_ckpt_under_resume(tmp_path):
    # Cluster retries re-run the launch command (still carrying
    # --init_policy_ckpt) with --resume added. The run config keeps recording
    # the seed source; the full-state resume wins by running after assembly.
    exp = _from_args(tmp_path, resume="own.pth", init_policy_ckpt="warm.pth")
    assert exp.init_policy_ckpt == "warm.pth"


def test_full_state_resume_after_the_warm_start_wins(tmp_path):
    # The order every host follows: assemble (warm start applied), then the
    # host's own full-state resume, which overwrites policy and state alike.
    warm = _assemble(seed=30)
    warm_ckpt = tmp_path / "warm.pth"
    torch.save({"policy": warm.policy.state_dict()}, warm_ckpt)
    own = _assemble(seed=31)
    own_state = own.checkpoint_state()
    own_state["update"] = 7
    own_ckpt = tmp_path / "last_own_ep_7.pth"
    torch.save(own_state, own_ckpt)

    target = _assemble(seed=32, init_policy_ckpt=str(warm_ckpt))
    warm_state = warm.policy.state_dict()
    assert all(torch.equal(v, target.policy.state_dict()[k]) for k, v in warm_state.items())

    start_update = CheckpointManager.load(str(own_ckpt), target)

    assert start_update == 7
    own_policy = own.policy.state_dict()
    assert all(torch.equal(v, target.policy.state_dict()[k]) for k, v in own_policy.items())


def test_init_policy_ckpt_is_an_algo_arg_not_a_run_arg():
    # A host that composes only the run / distributed / logger groups
    # never sees the flag, so a launch command carrying
    # one is refused instead of parsing and training from scratch; hosts on
    # build_train_parser (dex-rl, dextrah) accept it.
    host = argparse.ArgumentParser()
    add_run_args(host)
    add_distributed_args(host)
    add_logger_args(host)
    with pytest.raises(SystemExit):
        host.parse_args(["--init_policy_ckpt=x.pth"])

    args, extra = build_train_parser().parse_known_args(
        ["--task", "Some-Task", "--init_policy_ckpt=x.pth"])
    assert args.init_policy_ckpt == "x.pth" and extra == []


_VALUE_NORM = {
    "obs": {"enabled": True, "clip": 5.0},
    "value": {"enabled": True, "mode": "running", "clip": 5.0,
              "update_from": "values_and_returns"},
}


def _graph_keys(policy, state: dict) -> list[str]:
    return list(policy_weight_scope(policy, state))


def test_init_policy_ckpt_leaves_the_value_normalizer_fresh(tmp_path):
    # The value normalizer belongs to the value function, which starts fresh
    # with the critic; a warm start must not carry another run's return scale.
    source = _make_algo(seed=40, normalization=_VALUE_NORM)
    source.policy.value_normalizer.update(torch.full((64, 1), 7.0) + torch.randn(64, 1))
    target = _make_algo(seed=41, normalization=_VALUE_NORM)
    before = {k: v.clone() for k, v in target.policy.value_normalizer.state_dict().items()}
    ckpt = tmp_path / "warm.pth"
    torch.save({"policy": source.policy.state_dict()}, ckpt)

    warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx())

    src_state, tgt_state = source.policy.state_dict(), target.policy.state_dict()
    # Under the pooled normalizer the value statistics are exactly its keys.
    assert value_statistics_keys(target.policy, src_state) == [
        k for k in src_state if k.startswith(f"{VALUE_NORMALIZER_MODULE}.")]
    assert all(torch.equal(src_state[k], tgt_state[k]) for k in _graph_keys(target.policy, src_state))
    after = target.policy.value_normalizer.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert not torch.equal(source.policy.value_normalizer.mean, after["mean"])


def test_init_policy_ckpt_bridges_a_missing_value_normalizer(tmp_path):
    # A pure-BC policy has no value normalizer; the PPO policy it seeds does,
    # and the other way round for a checkpoint whose value function is dropped.
    bc_like = _make_algo(seed=42)
    assert bc_like.policy.value_normalizer is None
    ppo_like = _make_algo(seed=43, normalization=_VALUE_NORM)
    for source, target in ((bc_like, ppo_like), (ppo_like, _make_algo(seed=44))):
        ckpt = tmp_path / "bridge.pth"
        torch.save({"policy": source.policy.state_dict()}, ckpt)
        warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx())
        src_state, tgt_state = source.policy.state_dict(), target.policy.state_dict()
        assert all(torch.equal(src_state[k], tgt_state[k]) for k in _graph_keys(target.policy, src_state))


def test_value_normalizer_component_refuses_a_policy_without_value_statistics(tmp_path):
    # No pooled value normalizer: there is nothing the component could initialize, so selecting
    # it is a configuration error, not a no-op.
    source = _make_algo(seed=65)
    target = _make_algo(seed=66)
    assert target.policy.value_normalizer is None
    ckpt = tmp_path / "plain.pth"
    torch.save({"policy": source.policy.state_dict()}, ckpt)
    before = {k: v.clone() for k, v in target.policy.state_dict().items()}
    with pytest.raises(ValueError, match="value_normalizer.*no value statistics"):
        warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx(), components=("policy", "value_normalizer"))
    assert all(torch.equal(before[k], v) for k, v in target.policy.state_dict().items())


# ── init_policy_perturb: plasticity lever on a warm start ─────────────────────

from dex_rl.utils.checkpoint import PERTURB_UNPIN_MARGIN, perturb_policy  # noqa: E402


def _free_log_std_head(policy):
    for mod in policy.modules():
        if isinstance(getattr(mod, "log_std", None), torch.nn.Parameter):
            return mod
    return None


def test_perturb_shrinks_and_adds_seeded_noise_outside_normalizers(tmp_path):
    source = _make_algo(seed=10)
    target = _make_algo(seed=11)
    ckpt = tmp_path / "src.pth"
    torch.save({"policy": source.policy.state_dict()}, ckpt)
    warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx(),
                                perturb={"shrink": 0.5, "noise_std": 0.0, "seed": 3})
    src = source.policy.state_dict()
    for name, param in target.policy.named_parameters():
        if "norm_module" in name or name.endswith("log_std"):
            assert torch.equal(param, src[name]), name  # normalizers + free sigma untouched
        else:
            assert torch.allclose(param, 0.5 * src[name]), name
    # Noise is drawn from one seeded generator: two targets perturbed with the
    # same seed agree exactly (what keeps DDP ranks identical), another seed differs.
    a = _make_algo(seed=11)
    b = _make_algo(seed=11)
    c = _make_algo(seed=11)
    for algo, seed in ((a, 7), (b, 7), (c, 8)):
        warm_start_from_checkpoint(algo, str(ckpt), _cpu_ctx(), perturb={"noise_std": 0.1, "seed": seed})
    sa, sb, sc = (x.policy.state_dict() for x in (a, b, c))
    weight_keys = [k for k, _ in a.policy.named_parameters() if "norm_module" not in k and not k.endswith("log_std")]  # buffers (log-sigma space marker) are not perturbed
    assert weight_keys
    assert all(torch.equal(sa[k], sb[k]) for k in weight_keys)
    assert any(not torch.equal(sa[k], sc[k]) for k in weight_keys)
    assert all(not torch.equal(sa[k], src[k]) for k in weight_keys)


def test_perturb_modules_filter_and_validation(tmp_path):
    source = _make_algo(seed=20)
    ckpt = tmp_path / "src.pth"
    torch.save({"policy": source.policy.state_dict()}, ckpt)
    target = _make_algo(seed=21)
    names = [n for n, _ in target.policy.named_parameters() if "norm_module" not in n and not n.endswith("log_std")]
    token = names[-1].rsplit(".", 2)[0]  # one block's name prefix
    warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx(),
                                perturb={"shrink": 0.5, "modules": [token], "seed": 0})
    src = source.policy.state_dict()
    touched = [n for n, p in target.policy.named_parameters() if n in names and not torch.equal(p, src[n])]
    assert touched and all(token in n for n in touched)
    for bad in ({"shrink": 0.0}, {"shrink": 1.5}, {"noise_std": -1}, {"modules": "action_head"}, {"bogus": 1}):
        with pytest.raises(ValueError):
            perturb_policy(target.policy, bad)


def test_perturb_unpins_capped_free_log_std():
    policy = make_policy(OBS_DIM, ACTION_DIM, hidden_dims=[8], log_std_bounds=(-5.0, -1.2), log_std_init=-2.0)
    head = _free_log_std_head(policy)
    assert head is not None and math.isfinite(head._log_std_min) and math.isfinite(head._log_std_max)
    lo, hi = head._log_std_min, head._log_std_max
    # Finite bounds hold the free vector with tanh: a saturated raw value sits on a bound with ~0 gradient.
    with torch.no_grad():
        head.log_std.copy_(torch.tensor([8.0, -8.0, 0.0][:ACTION_DIM]))
    before = head._bound_log_std(head.log_std, "tanh").detach().clone()
    assert torch.allclose(before[:2], torch.tensor([hi, lo]), atol=1e-3)
    head._bound_log_std(head.log_std, "tanh").exp().sum().backward()
    grad_pinned = head.log_std.grad.detach().abs().clone()
    head.log_std.grad = None  # saturated tanh: ~0
    stats = perturb_policy(policy, {"unpin_log_std": True})
    assert stats["unpinned"] == 2 and stats["perturbed"] == 0
    after = head._bound_log_std(head.log_std, "tanh")
    assert torch.allclose(after[:2].detach(), torch.tensor([hi - PERTURB_UNPIN_MARGIN, lo + PERTURB_UNPIN_MARGIN]), atol=1e-5)
    assert torch.allclose(after[2:].detach(), before[2:])  # an entry inside the band is untouched
    # the bounded sigma's gradient returns on the unpinned entries (it was saturated to ~0)
    sigma = after.exp().sum()
    sigma.backward()
    grad = head.log_std.grad.detach().abs()
    assert torch.all(grad_pinned[:2] < 1e-5) and torch.all(grad[:2] > 100 * grad_pinned[:2])


def test_perturb_without_init_policy_ckpt_applies_on_resume(tmp_path):
    """A perturb spec with no warm start rides the full checkpoint resume: the restored policy is
    shrunk, the restored Adam moments stay, and the spec is consumed."""
    from dex_rl.algos.registry import RUN_VARIANT_KEYS
    assert "init_policy_perturb" not in RUN_VARIANT_KEYS and "init_policy_perturb" not in all_variant_keys()
    source = _make_algo(seed=40)
    for prm in source.policy.parameters():  # one Adam step so the checkpoint carries moments
        prm.grad = torch.ones_like(prm)
    source.optimizer.step()
    source.optimizer.zero_grad()
    state = source.checkpoint_state()
    target = _make_algo(seed=41)
    target.resume_perturb = {"shrink": 0.5, "noise_std": 0.0}
    target.restore_checkpoint(state)
    # Pure loads (live restore / elastic admission) must not consume the startup lever.
    for name, value in source.policy.state_dict().items():
        torch.testing.assert_close(target.policy.state_dict()[name], value)
    assert target.resume_perturb is not None
    target.apply_startup_modifications()
    src = source.policy.state_dict()
    for name, param in target.policy.named_parameters():
        if "norm_module" in name or name.endswith("log_std"):
            assert torch.equal(param, src[name]), name
        else:
            assert torch.allclose(param, 0.5 * src[name]), name
    moments = [v for v in target.optimizer.state.values() if "exp_avg" in v]
    assert moments and any(m["exp_avg"].abs().sum() > 0 for m in moments), "optimizer moments must be restored"
    assert target.resume_perturb is None


# ── init_critic: warm value side, fresh optimizers ───────────────────────────

from tests.fixtures import make_critic  # noqa: E402


def _make_critic_algo(seed: int) -> PPO:
    torch.manual_seed(seed)
    cfg = {
        "obs_shape": (OBS_DIM,), "action_shape": (ACTION_DIM,), "critic_obs_shape": (5,),
        "obs_keys_shapes": {"obs": (OBS_DIM,)}, "num_envs": NUM_ENVS, "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4}, "num_epochs": 1, "minibatch_size": 8,
        "normalization": {**_VALUE_NORM, "reward": {"enabled": False}},
    }
    critic_cfg = {"optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
                  "obs_specs": {"critic_obs": {"shape": [5], "dtype": "float32"}}}
    buffer = SlotBuffer(horizon=2, slots_per_round=NUM_ENVS, device="cpu")
    return PPO(make_policy(OBS_DIM, ACTION_DIM, hidden_dims=[16, 16], num_envs=NUM_ENVS), buffer, cfg,
               rollout_horizon=2, critic=make_critic(5), critic_cfg=critic_cfg)


def _value_statistics_keys(policy):
    return value_statistics_keys(policy, policy.state_dict())


def test_init_critic_loads_value_normalizer_and_priv_critic_but_not_optimizers(tmp_path):
    source = _make_critic_algo(seed=30)
    target = _make_critic_algo(seed=31)
    vkeys = _value_statistics_keys(source.policy)
    assert vkeys, "fixture policy has no value normalizer to test"
    with torch.no_grad():  # give the source value normalizer non-default statistics
        for k in vkeys:
            t = source.policy.state_dict()[k]
            if t.dtype.is_floating_point and t.numel() > 0:
                t.fill_(3.5)
    ckpt = tmp_path / "src.pth"
    torch.save({"policy": source.policy.state_dict(), "priv_critic": source.critic.graph.state_dict(),
                "priv_critic_optimizer": {"state": {}, "param_groups": []}, "priv_critic_update_count": 77}, ckpt)
    src_pol = source.policy.state_dict()
    src_cr = source.critic.graph.state_dict()
    assert any(not torch.equal(src_cr[k], target.critic.graph.state_dict()[k]) for k in src_cr)

    # default: fresh value side
    warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx())
    tgt = target.policy.state_dict()
    assert any(not torch.equal(tgt[k], src_pol[k]) for k in vkeys)
    assert any(not torch.equal(src_cr[k], target.critic.graph.state_dict()[k]) for k in src_cr)

    # init_critic: value normalizer + critic graph loaded, optimizer/update count untouched
    target = _make_critic_algo(seed=32)
    warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx(), components=("policy", "critic", "value_normalizer"))
    tgt = target.policy.state_dict()
    assert all(torch.equal(tgt[k], src_pol[k]) for k in src_pol)
    assert all(torch.equal(src_cr[k], target.critic.graph.state_dict()[k]) for k in src_cr)
    assert not target.critic.optimizer.state
    assert target.critic._update_count == 0 and target._update_count == 0


def test_init_critic_requires_priv_critic_state_when_the_run_has_a_critic(tmp_path):
    source = _make_algo(seed=40)  # internal value head only, no priv_critic in its checkpoint
    target = _make_critic_algo(seed=41)
    ckpt = tmp_path / "src.pth"
    torch.save({"policy": source.policy.state_dict()}, ckpt)
    with pytest.raises(ValueError, match="priv_critic"):
        warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx(), components=("policy", "critic", "value_normalizer"))


def test_components_require_init_policy_ckpt():
    exp = SimpleNamespace(critic=None, init_components=["policy", "value_normalizer"], init_policy_ckpt=None)
    with pytest.raises(ValueError, match="init_components requires init_policy_ckpt"):
        assemble_algorithm("ppo", exp=exp)


def test_init_critic_loads_internal_value_normalizer(tmp_path):
    norm = {"obs": {"enabled": True, "clip": 5.0}, "value": {"enabled": True, "mode": "running", "clip": None, "update_from": "returns"}}
    source = _make_algo(seed=50, normalization=norm)
    target = _make_algo(seed=51, normalization=norm)
    vkeys = _value_statistics_keys(source.policy)
    assert vkeys, "fixture policy has no value normalizer to test"
    with torch.no_grad():
        for k in vkeys:
            t = source.policy.state_dict()[k]
            if t.dtype.is_floating_point and t.numel() > 0:
                t.fill_(2.5)
    ckpt = tmp_path / "src.pth"
    torch.save({"policy": source.policy.state_dict()}, ckpt)
    src = source.policy.state_dict()
    warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx())
    assert any(not torch.equal(target.policy.state_dict()[k], src[k]) for k in vkeys)
    target = _make_algo(seed=52, normalization=norm)
    warm_start_from_checkpoint(target, str(ckpt), _cpu_ctx(), components=("policy", "value_normalizer"))
    assert all(torch.equal(target.policy.state_dict()[k], src[k]) for k in src)
    assert not target.optimizer.state and target._update_count == 0


def test_perturb_skips_a_bare_predicted_sigma_layer():
    """The sigma-layer rule matches without a parent prefix, like the ``log_std`` rule."""
    from collections import OrderedDict

    from dex_rl.utils.checkpoint import perturb_policy

    module = torch.nn.Sequential(OrderedDict(sigma_layer=torch.nn.Linear(2, 2), body=torch.nn.Linear(2, 2)))
    before = {name: param.clone() for name, param in module.named_parameters()}
    stats = perturb_policy(module, {"shrink": 0.5})
    assert stats["skipped"] == 2 and stats["perturbed"] == 2
    for name, param in module.named_parameters():
        expected = before[name] if name.startswith("sigma_layer.") else 0.5 * before[name]
        assert torch.allclose(param, expected), name


def test_respelled_perturb_spec_is_the_same_intervention(tmp_path, capsys):
    """Filled defaults or a reordered ``modules`` list on a retry do not perturb a second time."""
    from dex_rl.utils.checkpoint import canonical_policy_perturb

    assert canonical_policy_perturb({"shrink": 0.5}) == canonical_policy_perturb(
        {"shrink": 0.5, "noise_std": 0.0, "seed": 0, "unpin_log_std": False})
    assert canonical_policy_perturb({"shrink": 0.5, "modules": ["b", "a"]})["modules"] == ["a", "b"]
    source = _make_algo(seed=40)
    state = source.checkpoint_state()
    first = _make_algo(seed=41)
    first.resume_perturb = {"shrink": 0.5}
    first.restore_checkpoint(state)
    first.apply_startup_modifications()
    perturbed = first.checkpoint_state()
    assert perturbed["applied_resume_perturb"] == canonical_policy_perturb({"shrink": 0.5})
    retry = _make_algo(seed=42)
    retry.resume_perturb = {"shrink": 0.5, "noise_std": 0.0, "seed": 0}
    retry.restore_checkpoint(perturbed)
    retry.apply_startup_modifications()
    assert "already applied" in capsys.readouterr().out
    for name, value in first.policy.state_dict().items():
        torch.testing.assert_close(retry.policy.state_dict()[name], value)
    assert retry.resume_perturb is None
