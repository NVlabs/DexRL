"""Membership is shared by DDP, control values, advantages and normalizers."""

from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.core.algorithm import Algorithm
from dex_rl.utils.collectives import gradient_hook
from dex_rl.utils.distributed import DistributedConfig, DistributedContext, TrainableModule
from dex_rl.utils.returns import normalize_advantages
from dex_rl.utils.running_norm import RunningNorm, merge_running_norms_across_ranks
from tests.fixtures import (
    make_critic,
    make_critic_cfg,
    make_off_policy,
    make_policy,
    make_ppo,
    make_rnd_cfg,
)


@pytest.mark.parametrize(
    "index,last,overlap", [(0, True, False), (0, False, True), (1, True, True)]
)
def test_gradient_hook_returns_the_backend_future_without_waiting(
    index: int, last: bool, overlap: bool
) -> None:
    bucket = Mock(
        buffer=Mock(return_value=torch.ones(8)),
        index=Mock(return_value=index),
        is_last=Mock(return_value=last),
    )
    backend = Mock()
    future = gradient_hook(backend, bucket)
    assert future is backend.reduce_gradients.return_value
    backend.reduce_gradients.assert_called_once_with(bucket.buffer(), overlap=overlap)
    backend.all_reduce.assert_not_called()
    future.wait.assert_not_called()


def _ppo_with_critic() -> PPO:
    critic_cfg = make_critic_cfg(5)
    critic_cfg.update(
        {
            "num_epochs": 1,
            "minibatch_size": 16,
            "lr_scheduler": {
                "type": "dex_rl.utils.lr_scheduler.LinearLRScheduler",
                "num_updates": 20,
            },
        }
    )
    return PPO(
        make_policy(4, 2),
        SlotBuffer(horizon=4, slots_per_round=4, device="cpu"),
        {
            "obs_shape": (4,),
            "action_shape": (2,),
            "critic_obs_shape": (5,),
            "num_envs": 4,
            "device": "cpu",
            "num_epochs": 1,
            "minibatch_size": 16,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        },
        critic=make_critic(5),
        critic_cfg=critic_cfg,
    )


@pytest.mark.parametrize("algorithm", ["ppo", "sac", "td3"])
def test_joining_checkpoint_restores_each_loss_scaler(algorithm, monkeypatch):
    scalers = []
    scaler_type = torch.amp.GradScaler

    def cpu_scaler(device, **kwargs):
        scaler = scaler_type("cpu", init_scale=32.0, growth_interval=2, enabled=True)
        scalers.append(scaler)
        return scaler

    monkeypatch.setattr(torch.amp, "GradScaler", cpu_scaler)

    def build():
        if algorithm == "ppo":
            return _ppo_with_critic()
        return make_off_policy(4, 2, policy_loss=algorithm)[0]

    source = build()
    source_scalers = tuple(scalers)
    assert len(source_scalers) == 2
    for scaler in source_scalers:
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(parameter.square()).backward()
            scaler.step(optimizer)
            scaler.update()
    checkpoint = source.checkpoint_state()
    joining = build()
    joining_scalers = scalers[len(source_scalers) :]
    joining.restore_checkpoint(checkpoint)
    for original, restored in zip(source_scalers, joining_scalers, strict=True):
        assert restored.state_dict() == original.state_dict()


def test_joining_critic_continues_its_learning_rate_schedule() -> None:
    source = _ppo_with_critic()
    for _ in range(3):
        source.critic.optimizer.step()
        source.critic.lr_scheduler.step()
    joining = _ppo_with_critic()
    joining.restore_checkpoint(source.checkpoint_state())
    assert joining.critic.lr_scheduler.state_dict() == source.critic.lr_scheduler.state_dict()
    for algorithm in (source, joining):
        algorithm.critic.optimizer.step()
        algorithm.critic.lr_scheduler.step()
    assert (
        joining.critic.optimizer.param_groups[0]["lr"]
        == source.critic.optimizer.param_groups[0]["lr"]
    )


def test_detaching_a_policy_block_keeps_values_and_head_gradients() -> None:
    policy = make_policy(4, 2)
    inputs = {"obs": torch.randn(8, 4), "action": torch.randn(8, 2)}
    ordinary = policy(inputs)
    detached = policy(inputs, detach_block="encoder")
    for key in ordinary:
        torch.testing.assert_close(detached[key], ordinary[key])
    assert set(inputs) == {"obs", "action"}
    detached["loc"].square().sum().backward()
    assert all(parameter.grad is None for parameter in policy.blocks["encoder"].parameters())
    assert policy.action_head.mean_layer.weight.grad.abs().sum() > 0
    policy.zero_grad(set_to_none=True)
    policy(inputs)["loc"].square().sum().backward()
    assert any(
        parameter.grad.abs().sum() > 0 for parameter in policy.blocks["encoder"].parameters()
    )
    with pytest.raises(ValueError, match="Unknown block"):
        policy(inputs, detach_block="misspelled")


class IdenticalPeers:
    """A deterministic collective oracle: all peers contribute the same data."""

    def __init__(self) -> None:
        self.rank = 0
        self.size = 1
        self.reductions = 0

    def all_reduce(self, tensor: torch.Tensor, op: dist.ReduceOp) -> None:
        self.reductions += 1
        if op == dist.ReduceOp.SUM:
            tensor.mul_(self.size)

    def broadcast(self, tensor: torch.Tensor, source: int) -> None:
        assert source == 0


def test_rebase_counts_history_once_across_one_two_one():
    peers = IdenticalPeers()
    ctx = DistributedContext(device="cpu", backend=peers)
    norm = RunningNorm(2)
    reference = RunningNorm(2)
    historical = torch.arange(20).reshape(10, 2)
    norm.update(historical)
    reference.update(historical)
    norm.rebase_merge_snapshot()
    peers.size = 2
    fresh = torch.tensor([[30.0, 31.0], [40.0, 41.0]])
    norm.update(fresh)
    reference.update(fresh.repeat(2, 1))
    merge_running_norms_across_ranks([norm], dist_ctx=ctx)
    for key in ("mean", "var", "count"):
        torch.testing.assert_close(getattr(norm, key), getattr(reference, key))
    assert float(norm.count) == 14
    peers.size = 1
    norm.rebase_merge_snapshot()
    norm.update(fresh)
    reference.update(fresh)
    merge_running_norms_across_ranks([norm], dist_ctx=ctx)
    torch.testing.assert_close(norm.count, reference.count)
    assert peers.reductions == 1


def test_an_explicit_singleton_never_uses_a_stale_default_group(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Touched the default group")

    monkeypatch.setattr(dist, "all_reduce", forbidden)
    monkeypatch.setattr(dist, "get_world_size", forbidden)
    peers = IdenticalPeers()
    ctx = DistributedContext(device="cpu", backend=peers)
    values = torch.tensor([1.0, 2.0, 5.0])
    expected = normalize_advantages(values)
    torch.testing.assert_close(
        normalize_advantages(values, cross_rank=True, dist_ctx=ctx), expected
    )
    peers.size = 2
    torch.testing.assert_close(
        normalize_advantages(values, cross_rank=True, dist_ctx=ctx), expected
    )
    assert ctx.mean_scalar(7.0) == 7.0
    assert ctx.all_ranks(True)
    peers.rank = 1
    assert ctx.global_rank == 1 and not ctx.is_rank0
    assert ctx.world_size == 2


@pytest.mark.parametrize("build", [make_ppo, make_off_policy])
def test_membership_hooks_preserve_parameters_and_optimizer_storage(build, monkeypatch):
    algo, _, _ = build(4, 2, num_envs=4)
    optimizers = algo.optimizers()
    for optimizer in optimizers.values():
        for group in optimizer.param_groups:
            for param in group["params"]:
                param.grad = torch.ones_like(param)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    parameters = [
        (id(param), param.data_ptr())
        for optimizer in optimizers.values()
        for group in optimizer.param_groups
        for param in group["params"]
    ]
    state_ptrs = [
        value.data_ptr()
        for optimizer in optimizers.values()
        for state in optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    ]
    calls = []
    original = algo.dist.wrap_for_training

    def wrap(module, cfg, *, name="module"):
        calls.append(name)
        return original(module, cfg, name=name)

    monkeypatch.setattr(algo.dist, "wrap_for_training", wrap)
    algo.prepare_membership_change(2)
    algo.finish_membership_change()
    assert "policy" in calls
    if build is make_off_policy:
        assert "q_critic_0" in calls and "q_critic_1" in calls
    assert parameters == [
        (id(param), param.data_ptr())
        for optimizer in optimizers.values()
        for group in optimizer.param_groups
        for param in group["params"]
    ]
    assert state_ptrs == [
        value.data_ptr()
        for optimizer in optimizers.values()
        for state in optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    ]


def test_alignment_failure_is_not_swallowed_at_a_membership_boundary():
    algo, _, _ = make_ppo(4, 2)

    def reject(attr, iteration):
        raise RuntimeError("IPC alignment lost")

    algo.add_post_rewrap_hook(reject)
    with pytest.raises(RuntimeError, match="IPC alignment lost"):
        algo.finish_membership_change()


@pytest.mark.parametrize("already_synced", [False, True])
@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_off_policy_members_agree_on_target_readiness_after_resize(
    already_synced, policy_loss, monkeypatch
):
    algo, _, _ = make_off_policy(4, 2, shared_trunk=True, policy_loss=policy_loss)
    algo._targets_synced = already_synced
    synchronized = []
    monkeypatch.setattr(
        algo.dist, "broadcast_weights", lambda *modules: synchronized.extend(modules)
    )
    algo.finish_membership_change()
    # update() conditionally synchronizes targets. A freshly restored joiner
    # must not take that collective while a trained survivor skips it.
    assert algo._targets_synced
    assert algo._target_trunk in synchronized
    assert all(target in synchronized for target in algo.q_critic.targets)
    assert len(synchronized) == len({id(module) for module in synchronized})
    if algo.target_policy is not None:
        assert algo.target_policy in synchronized


class UnadmittedBackend:
    @property
    def rank(self) -> int:
        raise AssertionError("membership read before admission")

    @property
    def size(self) -> int:
        raise AssertionError("membership read before admission")


@pytest.mark.parametrize("algorithm", ["ppo", "sac", "td3"])
@pytest.mark.parametrize("merges", [0, 3, 12])
def test_rnd_joiner_restores_before_admission(algorithm: str, merges: int) -> None:
    exploration = make_rnd_cfg(4, predictor_update="first_epoch" if algorithm == "ppo" else None)
    exploration["reward_normalization"] = {"enabled": True, "mode": "reward_std", "clip": None}

    def build() -> Algorithm:
        kwargs = dict(exploration=exploration, obs_keys_shapes={"obs": (4,)}, num_envs=4)
        if algorithm == "ppo":
            return make_ppo(4, 2, **kwargs)[0]
        return make_off_policy(4, 2, policy_loss=algorithm, **kwargs)[0]

    torch.manual_seed(13)
    donor = build()
    for _ in range(merges):
        donor.exploration.advance_stats({"obs": torch.randn(2, 4, 4)})
        donor.exploration.merge_across_ranks()
    torch.manual_seed(29)
    joining = build()
    seed_state = joining.exploration.state_dict()["mask_rng"].clone()
    assert not torch.equal(seed_state, donor.exploration.state_dict()["mask_rng"])
    joining.dist.backend = UnadmittedBackend()
    joining.restore_checkpoint(donor.checkpoint_state())
    restored = joining.exploration.state_dict()
    assert restored["constant_obs_checks_remaining"] == max(10 - merges, 0)
    torch.testing.assert_close(restored["mask_rng"], seed_state)


@pytest.mark.parametrize("algorithm", ["sac", "td3"])
def test_elastic_external_reward_statistics_fail_before_default_group_use(
    algorithm: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_collector_reward_statistics import Source

    algo, _, _ = make_off_policy(
        4, 2, policy_loss=algorithm,
        normalization={"obs": {"enabled": False},
                       "reward": {"enabled": True, "mode": "reward_std", "clip": None}},
    )
    algo.dist.backend = UnadmittedBackend()
    monkeypatch.setattr(dist, "is_initialized", Mock(side_effect=AssertionError("default group")))
    with pytest.raises(ValueError, match="collector reward statistics"):
        algo.bind_reward_statistics(Source())
    algo.dist.backend = None
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    algo.bind_reward_statistics(Source())
    with pytest.raises(ValueError, match="collector reward statistics"):
        algo.validate_membership_change(2)


@pytest.mark.parametrize("compile_mode,cuda_graph", [("default", False), (None, True)])
def test_host_membership_refuses_non_eager_execution_at_runner_setup(
    compile_mode: str | None, cuda_graph: bool
) -> None:
    algo, _, _ = make_ppo(4, 2)
    algo.dist.backend = UnadmittedBackend()
    with pytest.raises(ValueError, match="eager execution"):
        algo._init_step_runner(
            compile_mode=compile_mode, cuda_graph=cuda_graph,
            amp=False, amp_dtype=torch.float32, device="cpu",
        )


@pytest.mark.parametrize("device", ["cpu", "cuda:3"])
def test_host_close_fences_device_work_before_communicator_teardown(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = []
    backend = Mock(close=lambda: events.append("close"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append(device))
    DistributedContext(device=device, backend=backend).close()
    assert events == ([device, "close"] if device.startswith("cuda") else ["close"])


@pytest.mark.parametrize("algorithm", ["sac", "td3"])
def test_off_policy_reports_disabled_checkpoint_scalers(algorithm: str) -> None:
    algo, _, _ = make_off_policy(4, 2, policy_loss=algorithm)
    state = algo.checkpoint_state()
    scaler = torch.amp.GradScaler("cpu").state_dict()
    state["scaler"] = scaler
    state["q_critic"]["scaler"] = scaler
    with pytest.warns(UserWarning, match="gradient scaling is disabled") as warnings:
        algo.restore_checkpoint(state)
    assert len(warnings) == 2


def test_joining_reducer_uses_the_restored_freeze_schedule(monkeypatch):
    algo, policy, _ = make_ppo(4, 2)
    monkeypatch.setattr(
        algo,
        "distributed_config",
        lambda attr: DistributedConfig(
            trainable_modules=[TrainableModule(policy, finetune_after=5)]
        ),
    )
    policy.requires_grad_(False)
    algo.restore_checkpoint({"update_count": 10})
    algo.finish_membership_change()
    assert all(parameter.requires_grad for parameter in policy.parameters())


def test_rnd_reducer_is_owned_by_the_same_membership(monkeypatch):
    exploration = make_rnd_cfg(4)
    exploration["reward_normalization"] = {"enabled": True, "mode": "reward_std", "clip": None}
    algo, _, _ = make_ppo(4, 2, exploration=exploration, obs_keys_shapes={"obs": (4,)})
    assert algo.exploration.dist is algo.dist
    predictor = algo.exploration.predictor
    optimizer = algo.exploration.optimizer
    calls = []
    original = algo.dist.wrap_for_training

    def wrap(module, cfg, *, name="module"):
        calls.append(name)
        return original(module, cfg, name=name)

    monkeypatch.setattr(algo.dist, "wrap_for_training", wrap)
    algo.prepare_membership_change(2)
    algo.finish_membership_change()
    assert "rnd_predictor" in calls
    assert algo.exploration.predictor is predictor
    assert algo.exploration.optimizer is optimizer


@pytest.mark.parametrize("algorithm", ["ppo", "sac", "td3"])
@pytest.mark.parametrize("records,compile_mode", [(True, None), (False, "default")])
def test_non_eager_execution_refuses_membership_change(
    algorithm: str, records: bool, compile_mode: str | None
) -> None:
    algo = (
        make_ppo(4, 2)[0] if algorithm == "ppo" else make_off_policy(4, 2, policy_loss=algorithm)[0]
    )
    algo.step_runner = Mock(records=records, compile_mode=compile_mode)
    with pytest.raises(ValueError, match="without CUDA graphs"):
        algo.validate_membership_change(2)


def test_return_accumulator_needs_a_separate_stream_migration_contract():
    algo, _, _ = make_ppo(
        4, 2, reward={"enabled": True, "mode": "return_std", "g_max": 10.0, "clip": None}
    )
    with pytest.raises(ValueError, match="per-stream accumulator migration"):
        algo.validate_membership_change(2)


def test_ddp_wrap_requests_host_group_and_no_buffer_broadcast(monkeypatch):
    backend = Mock()
    backend.size, backend.rank = 2, 0
    backend.ddp_group.size.return_value = 2
    backend.ddp_group.rank.return_value = 0
    backend.all_gather_bytes.side_effect = lambda value: [value, value]
    wrapper = Mock()
    monkeypatch.setattr("dex_rl.utils.distributed._PolicyDDP", wrapper)
    module = torch.nn.Linear(2, 2)
    DistributedContext(device="cpu", backend=backend).wrap_ddp(module)
    assert wrapper.call_args.kwargs["process_group"] is backend.ddp_group
    assert not wrapper.call_args.kwargs["broadcast_buffers"]


@pytest.mark.parametrize("rank,size", [(0, 1), (1, 2)])
def test_ddp_cannot_use_a_different_membership_for_its_internal_collectives(rank, size):
    backend = Mock()
    backend.size, backend.rank = 2, 0
    backend.ddp_group.size.return_value = size
    backend.ddp_group.rank.return_value = rank
    ctx = DistributedContext(device="cpu", backend=backend)
    with pytest.raises(ValueError, match="must match"):
        ctx.wrap_ddp(torch.nn.Linear(2, 2))


@pytest.mark.parametrize(
    "method,args,collective",
    [
        ("broadcast_bool", (True,), "broadcast"),
        ("any_bool", (True,), "all_reduce"),
        ("max_int", (2,), "all_reduce"),
    ],
)
def test_control_scalars_use_host_membership(
    method: str, args: tuple[bool | int], collective: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = Mock(rank=0, size=2)
    context = DistributedContext(device="cpu", backend=backend)
    monkeypatch.setattr(dist, collective, Mock(side_effect=AssertionError("default group used")))
    getattr(context, method)(*args)
    getattr(backend, collective).assert_called_once()


@pytest.mark.parametrize(
    "method,args,collective",
    [
        ("broadcast_object", ({"ready": True},), "broadcast_object_list"),
        ("gather_object", ({"ready": True},), "gather_object"),
        ("all_gather_object", ({"ready": True},), "all_gather_object"),
    ],
)
def test_control_objects_use_host_group(
    method: str, args: tuple[dict[str, bool]], collective: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = Mock(rank=0, size=2)
    context = DistributedContext(device="cpu", backend=backend)
    import pickle

    backend.all_gather_bytes.return_value = [pickle.dumps(args[0])] * 2
    call = Mock(side_effect=AssertionError("default group used"))
    monkeypatch.setattr(dist, collective, call)
    result = getattr(context, method)(*args)
    assert result == (args[0] if method == "broadcast_object" else [args[0]] * 2)
    backend.all_gather_bytes.assert_called_once()


def test_late_backend_cannot_read_collector_reward_statistics():
    algo = make_off_policy(4, 2, policy_loss="sac")[0]
    algo._reward_statistics_source = Mock()
    algo.dist.backend = Mock()
    with pytest.raises(ValueError, match="collector reward statistics"):
        algo._advance_external_reward_statistics()
    algo._reward_statistics_source.read.assert_not_called()


def test_missing_distribution_output_names_the_required_parameter():
    algo = make_off_policy(4, 2, policy_loss="sac")[0]
    del algo.policy.action_head.outputs["scale"]
    with pytest.raises(ValueError, match="missing.*scale"):
        algo._validate_policy()


@pytest.mark.parametrize("algorithm", ["ppo", "sac", "td3"])
def test_ordinary_rnd_resume_rearms_wiring_validation(algorithm: str) -> None:
    exploration = make_rnd_cfg(4, predictor_update="first_epoch" if algorithm == "ppo" else None)
    kwargs = dict(exploration=exploration, obs_keys_shapes={"obs": (4,)}, num_envs=4)
    if algorithm == "ppo":
        algo = make_ppo(4, 2, **kwargs)[0]
    else:
        algo = make_off_policy(4, 2, policy_loss=algorithm, **kwargs)[0]
    for _ in range(12):
        algo.exploration.advance_stats({"obs": torch.randn(2, 4, 4)})
        algo.exploration.merge_across_ranks()
    state = algo.checkpoint_state()
    assert state["exploration"]["constant_obs_checks_remaining"] == 0
    algo.restore_checkpoint(state)
    with pytest.raises(ValueError, match="collector/data plane is not filling"):
        algo.exploration.advance_stats({"obs": torch.zeros(2, 4, 4)})


def test_sapg_refuses_membership_before_touching_cohort_state() -> None:
    from dex_rl.algos.sapg.algo import SAPG

    algo = SAPG.__new__(SAPG)
    with pytest.raises(ValueError, match="SAPG does not support membership changes"):
        algo.validate_membership_change(2)


@pytest.mark.parametrize("difference", ["trainable", "buffer"])
def test_ddp_rejects_peer_layout_before_constructing_reducer(monkeypatch, difference):
    import json

    backend = Mock()
    backend.size, backend.rank = 2, 0
    backend.ddp_group.size.return_value = 2
    backend.ddp_group.rank.return_value = 0
    def gather(signature):
        peer = json.loads(signature)
        if difference == "trainable":
            peer[0][-1] = not peer[0][-1]
        else:
            peer.append(["buffer", "extra", [1], [1], "torch.float32", False])
        return [signature, json.dumps(peer).encode()]
    backend.all_gather_bytes.side_effect = gather
    wrapper = Mock()
    monkeypatch.setattr("dex_rl.utils.distributed._PolicyDDP", wrapper)
    with pytest.raises(ValueError, match="disagree about DDP"):
        DistributedContext(device="cpu", backend=backend).wrap_ddp(torch.nn.Linear(2, 2))
    wrapper.assert_not_called()


@pytest.mark.parametrize("algorithm", ["ppo", "sac", "td3"])
def test_membership_boundaries_preserve_rnd_wiring_validation(algorithm: str) -> None:
    exploration = make_rnd_cfg(4, predictor_update="first_epoch" if algorithm == "ppo" else None)
    exploration["reward_normalization"] = {"enabled": True, "mode": "reward_std", "clip": None}
    kwargs = dict(exploration=exploration, obs_keys_shapes={"obs": (4,)}, num_envs=4)
    if algorithm == "ppo":
        algo = make_ppo(4, 2, **kwargs)[0]
    else:
        algo = make_off_policy(4, 2, policy_loss=algorithm, **kwargs)[0]
    try:
        algo.exploration.advance_stats({"obs": torch.randn(2, 4, 4)})
        algo.exploration.merge_across_ranks()
        for _ in range(12):
            algo.prepare_membership_change(1)
            algo.finish_membership_change()
        assert algo.exploration.state_dict()["constant_obs_checks_remaining"] == 9
        with pytest.raises(ValueError, match="collector/data plane is not filling"):
            algo.exploration.advance_stats({"obs": torch.zeros(2, 4, 4)})
    finally:
        algo.close()


def test_rnd_admission_requires_the_collective_phase_counter():
    exploration = make_rnd_cfg(4, predictor_update="first_epoch")
    algo = make_ppo(4, 2, exploration=exploration, obs_keys_shapes={"obs": (4,)})[0]
    state = algo.exploration.state_dict()
    del state["constant_obs_checks_remaining"]
    algo.dist.backend = UnadmittedBackend()
    with pytest.raises(KeyError, match="constant_obs_checks_remaining"):
        algo.exploration.load_state_dict(state)
    algo.dist.backend = None
    algo.exploration.load_state_dict(state)
    assert algo.exploration.state_dict()["constant_obs_checks_remaining"] == 10


