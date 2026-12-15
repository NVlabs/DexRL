"""Target snapshots preserve the behavior sample's row and recurrent state."""

import json
import multiprocessing
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.local import LocalCollector
from dex_rl.core.step_runner import Step
from dex_rl.utils.distributed import DistributedContext, unwrap_ddp
from tests.fixtures import make_lstm_policy, make_policy


class _ObservationSequence:
    """Distinct per-environment rows, including resets inside BPTT windows."""

    def __init__(self, num_envs: int, obs_dim: int) -> None:
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.step_index = 0

    def _obs(self) -> dict[str, Tensor]:
        rows = torch.arange(self.num_envs * self.obs_dim).reshape(self.num_envs, self.obs_dim)
        return {"obs": torch.sin(rows.float() * 0.37 + self.step_index * 0.61)}

    def reset(self) -> tuple[dict[str, Tensor], dict]:
        self.step_index = 0
        return self._obs(), {}

    def step(self, action: Tensor) -> tuple[dict[str, Tensor], Tensor, Tensor, Tensor, dict]:
        self.step_index += 1
        done = (torch.arange(self.num_envs) + self.step_index) % 5 == 0
        return (
            self._obs(),
            -action.square().sum(-1),
            done,
            torch.zeros_like(done),
            {},
        )


def _identity_algorithm(
    *,
    recurrent: bool,
    seq_length: int,
    rounds: int,
    shuffle: bool,
    surrogate: str,
    target_tau: float,
    normalize_obs: bool,
    target_update_freq: int = 1,
    learning_rate: float = 0.0,
) -> tuple[PPO, LocalCollector]:
    num_envs, horizon, obs_dim, action_dim = 3, 8, 6, 3
    torch.manual_seed(721)
    if recurrent:
        policy = make_lstm_policy(
            obs_dim,
            action_dim,
            num_envs=num_envs,
            lstm_units=12,
            lstm_layers=2,
            mlp_units=[8],
            layer_norm=True,
        )
    else:
        policy = make_policy(obs_dim, action_dim, hidden_dims=[12, 8])
    buffer = SlotBuffer(
        horizon,
        num_envs,
        device="cpu",
        capacity_slots=num_envs * rounds,
        batch_slots=num_envs * rounds,
    )
    cfg = {
        "num_envs": num_envs,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": learning_rate},
        "minibatch_size": 8,
        "num_epochs": 3,
        "seq_length": seq_length,
        "shuffle_data": shuffle,
        "policy_surrogate": surrogate,
        "target_tau": target_tau,
        "target_update_freq": target_update_freq,
        "surrogate_clip": "standard",
        "normalization": {
            "obs": {"enabled": normalize_obs, "clip": 5.0},
            "value": {"enabled": False},
            "advantage": {"enabled": False},
        },
    }
    if surrogate == "ppo_with_target":
        cfg["target_ratio_clip"] = 1.0
    else:
        cfg["behave_weight_threshold"] = 2.0
    algo = PPO(policy, buffer, cfg)
    if normalize_obs:
        algo.policy.obs_normalizer.update(
            {"obs": torch.randn(128, obs_dim) * 2.0 + torch.arange(obs_dim)}
        )
    collector = LocalCollector(
        _ObservationSequence(num_envs, obs_dim),
        policy=algo.rollout_policy,
        buffer=buffer,
        rollout_horizon=horizon,
        num_envs=num_envs,
        seq_length=seq_length,
    )
    return algo, collector


@pytest.mark.parametrize("recurrent,seq_length", [(False, 1), (True, 1), (True, 4)])
@pytest.mark.parametrize("rounds", [1, 3])
@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("surrogate", ["ppo_with_target", "decoupled"])
@pytest.mark.parametrize("target_tau", [1.0, 0.5])
@pytest.mark.parametrize("normalize_obs", [False, True])
def test_local_target_snapshot_matches_behavior_per_sample(
    monkeypatch: pytest.MonkeyPatch,
    recurrent: bool,
    seq_length: int,
    rounds: int,
    shuffle: bool,
    surrogate: str,
    target_tau: float,
    normalize_obs: bool,
) -> None:
    """With fixed weights/stats, every target row equals its stored behavior row.

    The EMA path also starts equal, so it exercises the separate target actor's
    state loading. Multiple rounds give an acquired N different from collector N.
    Learning is disabled to pin identity across independently shuffled epochs.
    """
    algo, collector = _identity_algorithm(
        recurrent=recurrent,
        seq_length=seq_length,
        rounds=rounds,
        shuffle=shuffle,
        surrogate=surrogate,
        target_tau=target_tau,
        normalize_obs=normalize_obs,
    )
    if normalize_obs:
        # Isolate row/state identity from the learner's intended stats updates.
        monkeypatch.setattr(algo.policy.obs_normalizer, "update", lambda obs: None)
    collect = iter(collector)
    for _ in range(rounds):
        next(collect)
    observed_rows = [0, 0, 0]
    original_context = algo.build_loss_context
    original_before_step = algo._before_policy_step
    current_epoch = None

    def record_schedule(
        run: Callable[[Step, dict[str, torch.Tensor]], dict[str, torch.Tensor]],
        idx: torch.Tensor,
        epoch: int,
        inputs: dict[str, torch.Tensor],
    ) -> None:
        nonlocal current_epoch
        current_epoch = epoch
        original_before_step(run, idx, epoch, inputs)

    monkeypatch.setattr(algo, "_before_policy_step", record_schedule)

    def check_context(batch: dict, bus: dict) -> dict:
        assert current_epoch is not None
        ctx = original_context(batch, bus)
        target = ctx["log_prob_target"]
        behavior = ctx["log_prob_behavior"]
        torch.testing.assert_close(target.reshape(-1), behavior.reshape(-1), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(
            ctx["log_prob_new"].reshape(-1), behavior.reshape(-1), atol=2e-6, rtol=2e-6
        )
        observed_rows[current_epoch] += behavior.numel()
        return ctx

    monkeypatch.setattr(algo, "build_loss_context", check_context)
    try:
        result = algo.update()
        assert observed_rows == [rounds * 3 * 8] * 3
        assert result["clip_frac"] == pytest.approx(0.0)
        assert all(torch.isfinite(torch.as_tensor(value)) for value in result.values())
    finally:
        collect.close()
        algo.buffer.close()


@pytest.mark.parametrize("surrogate", ["ppo_with_target", "decoupled"])
@pytest.mark.parametrize("target_tau,target_update_freq", [(1.0, 1), (0.5, 1), (1.0, 2)])
def test_target_snapshot_stays_fixed_while_live_policy_learns(
    monkeypatch: pytest.MonkeyPatch,
    surrogate: str,
    target_tau: float,
    target_update_freq: int,
) -> None:
    """Optimizer steps and epoch permutations must not change a row's anchor."""
    algo, collector = _identity_algorithm(
        recurrent=True,
        seq_length=4,
        rounds=3,
        shuffle=True,
        surrogate=surrogate,
        target_tau=target_tau,
        normalize_obs=False,
        target_update_freq=target_update_freq,
        learning_rate=1e-3,
    )
    collect = iter(collector)
    for _ in range(3):
        next(collect)
    original_context = algo.build_loss_context
    original_before_step = algo._before_policy_step
    current_epoch = None
    current_indices = None

    def record_schedule(
        run: Callable[[Step, dict[str, torch.Tensor]], dict[str, torch.Tensor]],
        idx: torch.Tensor,
        epoch: int,
        inputs: dict[str, torch.Tensor],
    ) -> None:
        nonlocal current_epoch, current_indices
        current_epoch = epoch
        current_indices = idx
        original_before_step(run, idx, epoch, inputs)

    monkeypatch.setattr(algo, "_before_policy_step", record_schedule)
    epoch_indices: list[list[Tensor]] = [[], [], []]
    later_policy_errors: list[Tensor] = []
    before = [parameter.detach().clone() for parameter in algo.policy.parameters()]

    def check_context(batch: dict, bus: dict) -> dict:
        assert current_epoch is not None
        ctx = original_context(batch, bus)
        behavior = ctx["log_prob_behavior"].reshape(-1)
        torch.testing.assert_close(
            ctx["log_prob_target"].reshape(-1), behavior, atol=2e-6, rtol=2e-6
        )
        assert current_indices is not None
        epoch_indices[current_epoch].append(current_indices.clone())
        if current_epoch > 0:
            later_policy_errors.append((ctx["log_prob_new"].reshape(-1) - behavior).detach())
        return ctx

    monkeypatch.setattr(algo, "build_loss_context", check_context)
    try:
        algo.update()
        orders = [torch.cat(indices) for indices in epoch_indices]
        expected_windows = torch.arange(18)
        for order in orders:
            torch.testing.assert_close(order.sort().values, expected_windows)
        assert not torch.equal(orders[0], orders[1])
        assert torch.cat(later_policy_errors).abs().max() > 1e-4
        assert any(
            not torch.equal(initial, current)
            for initial, current in zip(before, algo.policy.parameters())
        )
    finally:
        collect.close()
        algo.buffer.close()


def _ddp_target_identity(rank: int, rendezvous: str, results: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(721 + rank)
        policy = make_policy(6, 3, hidden_dims=[12, 8])
        algo = PPO(
            policy,
            SlotBuffer(8, 3, device="cpu"),
            {
                "num_envs": 3,
                "device": "cpu",
                "minibatch_size": 8,
                "optimizer": {"type": "torch.optim.Adam", "lr": 0.0},
                "num_epochs": 1,
                "policy_surrogate": "ppo_with_target",
                "target_tau": 0.5,
                "target_update_freq": 1,
                "target_ratio_clip": 1.0,
                "surrogate_clip": "standard",
                "normalization": {"obs": {"enabled": False}},
            },
            dist_ctx=DistributedContext(
                device="cpu", local_rank=rank, global_rank=rank, world_size=2
            ),
        )
        live = unwrap_ddp(algo.policy)

        def max_parameter_difference() -> float:
            return max(
                float((target - current.detach()).abs().max())
                for target, current in zip(algo.target_policy.parameters(), live.parameters())
            )

        before = max_parameter_difference()
        algo._update_target()
        after = max_parameter_difference()
        with torch.no_grad():
            record = algo.rollout_policy.act({"obs": torch.randn(3, 6)})
            target_log_prob = algo._target_log_prob_step(
                {"obs": algo.rollout_policy.last_obs["obs"], "action": record.action}
            )["log_prob_target"]
        Path(results, f"rank{rank}.json").write_text(
            json.dumps(
                {
                    "parameter_error_before": before,
                    "parameter_error_after": after,
                    "log_prob_error": float((target_log_prob - record.log_prob).abs().max()),
                }
            )
        )
        algo.buffer.close()
    finally:
        dist.destroy_process_group()


def test_ddp_target_starts_from_the_broadcast_behavior_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rank-local random initialization must not survive in the EMA target."""
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    ctx = multiprocessing.get_context("spawn")
    processes = [
        ctx.Process(
            target=_ddp_target_identity,
            args=(rank, str(tmp_path / "rendezvous"), str(tmp_path)),
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=45)
        assert [process.exitcode for process in processes] == [0, 0]
        results = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(2)]
        for rank, result in enumerate(results):
            assert result["parameter_error_before"] == 0.0, (rank, results)
            assert result["parameter_error_after"] == 0.0, (rank, results)
            assert result["log_prob_error"] < 2e-6, (rank, results)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
