"""Tests for distributed training utilities and multi-GPU code paths.

These tests run on CPU with a non-distributed DistributedContext to verify
that the algorithm, asymmetric critic, and LR scheduler handle distributed
context correctly without requiring multiple GPUs.
"""
import pytest
import torch
import torch.nn as nn

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.lr_scheduler import AdaptiveLRScheduler, LinearLRScheduler
from tests.fixtures import apply_lr_cfg, make_critic, make_policy
from tests.helpers import end_rollout, rollout_step


def _make_ppo_with_ctx(dist_ctx, num_envs=4, horizon=4, obs_dim=4, action_dim=2,
                       critic=False, **cfg_overrides):
    """Create a PPO instance with an explicit DistributedContext."""
    policy = make_policy(obs_dim, action_dim, hidden_dims=[16])
    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs,
                            device=dist_ctx.device)

    cfg = {
        "obs_shape": (obs_dim,),
        "action_shape": (action_dim,),
        "num_envs": num_envs,
        "device": dist_ctx.device,
        "minibatch_size": max(num_envs * horizon, 1),
        "num_epochs": 1,
    }
    num_updates = apply_lr_cfg(cfg, cfg_overrides)
    cfg.update(cfg_overrides)

    pc_net = make_critic(5, device=dist_ctx.device) if critic else None
    pc_cfg = {"minibatch_size": 16, "num_epochs": 1, "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [5], "dtype": "float32"}}} if critic else None
    if critic:
        cfg["critic_obs_shape"] = (5,)

    algo = PPO(policy, buffer, cfg, num_updates=num_updates,
               critic=pc_net,
               critic_cfg=pc_cfg,
               dist_ctx=dist_ctx)
    return algo, policy, buffer


def test_ppo_accepts_distributed_context():
    """PPO stores and uses the provided DistributedContext."""
    ctx = DistributedContext(device="cpu")
    algo, _, _ = _make_ppo_with_ctx(ctx)

    assert algo.dist is ctx
    assert not algo.dist.is_distributed
    assert algo.dist.is_rank0


def test_ppo_default_context_when_none():
    """PPO creates a default non-distributed context when none provided."""
    policy = make_policy(4, 2, hidden_dims=[16])
    buffer = SlotBuffer(horizon=4, slots_per_round=1, device="cpu")
    algo = PPO(policy, buffer, {
        "obs_shape": (4,), "action_shape": (2,),
        "num_envs": 1, "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    })

    assert algo.dist is not None
    assert not algo.dist.is_distributed


def test_ppo_update_with_distributed_context():
    """Full rollout + update succeeds with explicit DistributedContext."""
    ctx = DistributedContext(device="cpu")
    algo, _, buffer = _make_ppo_with_ctx(ctx, num_envs=4, horizon=4)

    obs = {"obs": torch.randn(4, 4)}
    for _ in range(4):
        rollout_step(algo, obs, torch.zeros(4), torch.zeros(4, dtype=torch.bool))
    end_rollout(algo, obs)

    logs = algo.update()
    assert "policy_loss" in logs
    assert "value_loss" in logs
    assert torch.isfinite(torch.tensor(logs["policy_loss"]))


def test_ppo_with_critic_and_distributed_context():
    """PPO + asymmetric critic works with DistributedContext."""
    ctx = DistributedContext(device="cpu")
    algo, _, buffer = _make_ppo_with_ctx(ctx, critic=True)

    obs = {"obs": torch.randn(4, 4)}
    for _ in range(4):
        rollout_step(algo, obs, torch.zeros(4), torch.zeros(4, dtype=torch.bool),
                     critic_obs=torch.randn(4, 5))
    end_rollout(algo, obs, torch.randn(4, 5))

    logs = algo.update()
    assert "critic_loss" in logs


def test_lr_scheduler_with_distributed_context():
    """LR schedulers work with non-distributed context (broadcast is a no-op)."""
    ctx = DistributedContext(device="cpu")

    opt = torch.optim.Adam([torch.nn.Parameter(torch.randn(3))], lr=1e-3)
    adaptive = AdaptiveLRScheduler(opt, kl_threshold=0.01, dist_ctx=ctx)
    adaptive.step(0.05)                       # kl >> 2*threshold → lr decreases
    assert opt.param_groups[0]["lr"] < 1e-3
    prev = adaptive.get_last_lr()
    adaptive.step(0.001)                      # kl << 0.5*threshold → lr increases
    assert adaptive.get_last_lr() > prev

    opt2 = torch.optim.Adam([torch.nn.Parameter(torch.randn(3))], lr=1e-3)
    linear = LinearLRScheduler(opt2, num_updates=10, lr_min=0.0, dist_ctx=ctx)
    linear.step()
    assert opt2.param_groups[0]["lr"] < 1e-3


def test_distributed_context_backward_step():
    """backward_step handles the full gradient pipeline on CPU."""
    ctx = DistributedContext(device="cpu")
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x = torch.randn(8, 4)
    loss = model(x).sum()

    w_before = model.weight.clone()
    ctx.backward_step(loss, optimizer, model.parameters(), max_grad_norm=1.0)
    w_after = model.weight.clone()

    assert not torch.allclose(w_before, w_after), "weights should change after step"


def test_distributed_context_backward_step_with_scaler():
    """backward_step works with AMP GradScaler (disabled on CPU)."""
    ctx = DistributedContext(device="cpu")
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    x = torch.randn(8, 4)
    loss = model(x).sum()

    w_before = model.weight.clone()
    ctx.backward_step(loss, optimizer, model.parameters(),
                      scaler=scaler, max_grad_norm=1.0)
    w_after = model.weight.clone()

    assert not torch.allclose(w_before, w_after)


def test_distributed_context_properties():
    """DistributedContext properties are correct for non-distributed case."""
    ctx = DistributedContext(device="cpu", local_rank=0, global_rank=0, world_size=1)
    assert not ctx.is_distributed
    assert ctx.is_rank0
    assert ctx.device == "cpu"
    assert ctx.broadcast_lr(0.001) == 0.001  # passthrough when not distributed
    assert ctx.mean_scalar(2.5) == 2.5
    assert ctx.sum_scalar(2.5) == 2.5
    assert ctx.union_strings(["b", "a", "b"]) == ["a", "b"]
    assert ctx.broadcast_bool(True)
    assert ctx.broadcast_object({"decision": "keep"}) == {"decision": "keep"}
    assert not ctx.any_bool(False)
    assert ctx.gather_object({"rank": 0}) == [{"rank": 0}]
    assert ctx.all_gather_object([0.25, 0.5]) == [[0.25, 0.5]]
    assert ctx.max_int(12) == 12


def test_distributed_context_object_collectives(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = DistributedContext(device="cpu", global_rank=0, world_size=2)
    calls = []

    def broadcast(value: torch.Tensor, src: int) -> None:
        calls.append(("broadcast", src))
        value.fill_(1)

    def all_reduce(value: torch.Tensor, op) -> None:
        calls.append(("all_reduce", op))
        value.fill_(1)

    def broadcast_object_list(payload: list[object], src: int) -> None:
        calls.append(("broadcast_object", src))
        payload[0] = {"decision": "replace"}

    def gather_object(value, gathered, dst: int) -> None:
        calls.append(("gather", dst))
        gathered[:] = [value, {"rank": 1}]

    def all_gather_object(gathered, payload) -> None:
        calls.append(("all_gather", tuple(payload)))
        gathered[:] = [[1.0, 2.0], [3.0]]

    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", broadcast_object_list)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(torch.distributed, "gather_object", gather_object)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)

    assert ctx.broadcast_bool(False, src=1)
    assert ctx.broadcast_object(None, src=1) == {"decision": "replace"}
    assert ctx.any_bool(False)
    assert ctx.gather_object({"rank": 0}) == [{"rank": 0}, {"rank": 1}]
    assert ctx.all_gather_object([0.0]) == [[1.0, 2.0], [3.0]]
    assert calls == [
        ("broadcast", 1),
        ("broadcast_object", 1),
        ("all_reduce", torch.distributed.ReduceOp.MAX),
        ("gather", 0),
        ("all_gather", (0.0,)),
    ]


def _distributed_object_gather_worker(
    rank: int,
    init_file: str,
    result_template: str,
) -> None:
    import torch.distributed as dist

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    context = DistributedContext(
        device="cpu",
        local_rank=rank,
        global_rank=rank,
        world_size=2,
    )
    try:
        for rank_values in (
            ([0.25], [1.0, 2.0]),
            (("rank-zero", 0), ("rank-one", 1, True)),
            ({"score": 1.0}, {"score": 2.0, "complete": True}),
        ):
            assert context.all_gather_object(rank_values[rank]) == list(rank_values)
        assert context.max_int(-2 if rank == 0 else 7) == 7
        assert context.max_int(11 if rank == 0 else 5) == 11
        with open(result_template.format(rank), "w", encoding="utf-8") as stream:
            stream.write("ok")
    finally:
        dist.destroy_process_group()


def test_object_gather_and_max_int_on_real_gloo_ranks(tmp_path) -> None:
    import torch.multiprocessing as mp

    init_file = tmp_path / "object-gather-rendezvous"
    result_template = str(tmp_path / "object-gather-rank-{}.txt")
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_distributed_object_gather_worker,
            args=(rank, str(init_file), result_template),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=60)
    for process in processes:
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
        assert process.exitcode == 0
    for rank in range(2):
        assert (tmp_path / f"object-gather-rank-{rank}.txt").read_text() == "ok"


def test_distributed_context_unions_strings_across_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = DistributedContext(device="cpu", global_rank=0, world_size=2)

    def all_gather_object(output: list[list[str]], local_values: list[str]) -> None:
        assert local_values == ["local", "shared"]
        output[:] = [["local", "shared"], ["remote", "shared"]]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)

    assert ctx.union_strings(["shared", "local"]) == ["local", "remote", "shared"]
