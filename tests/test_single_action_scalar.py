"""Generic single-action boundaries preserve scalar events and integer dtypes."""

import pytest
import torch

from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.action_chunks import ActionChunkExecutor
from dex_rl.collectors.local import LocalCollector
from dex_rl.core.policy import Policy
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.types import TensorSpec
from dex_rl.utils.policy_runtime import PolicyRuntime
from tests.test_action_chunking import _chunk_policy, _ChunkEnv


class ScalarPolicy(Policy):
    action_head = None

    def __init__(self) -> None:
        super().__init__()
        self.obs_specs = {"obs": TensorSpec("obs", (5,))}
        self.obs_keys = ["obs"]
        self.predict_bus_specs = {
            "action": TensorSpec("action", (), dtype="int64"),
            "log_prob": TensorSpec("log_prob", ()),
        }

    def forward(self, bus: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.predict(bus)

    def predict(self, bus: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        action = bus["obs"][:, 0].long()
        return {
            "action": action,
            "mode": action + 1,
            "log_prob": torch.zeros_like(action, dtype=torch.float32),
        }


@pytest.mark.parametrize("deterministic", [False, True])
def test_single_action_runtime_preserves_scalar_policy_output(deterministic: bool) -> None:
    runtime = PolicyRuntime(
        ScalarPolicy(),
        device="cpu",
        num_envs=2,
        clip_observations=None,
        clip_actions=None,
    )
    obs = {"obs": torch.tensor([[2.0] * 5, [3.0] * 5])}
    output = runtime.predict(obs, deterministic=deterministic)
    assert output.action is output.outputs["mode" if deterministic else "action"]
    assert output.action.shape == (2,)
    assert output.action.dtype == torch.int64
    expected = torch.tensor([2, 3]) + int(deterministic)
    torch.testing.assert_close(output.action, expected)
    torch.testing.assert_close(runtime.get_action(obs, deterministic=deterministic), expected)


def test_local_collector_passes_scalar_actions_through_executor_and_storage() -> None:
    policy = ScalarPolicy()
    rollout = RolloutPolicy(policy)
    buffer = SlotBuffer(3, slots_per_round=2)
    buffer.create_from_specs(
        [
            policy.obs_specs["obs"],
            policy.action_spec,
            TensorSpec("reward", ()),
            TensorSpec("done", (), dtype="bool"),
            policy.predict_bus_specs["log_prob"],
        ]
    )
    env = _ChunkEnv(num_envs=2, done_at=2, done_envs=(0,))
    collector = LocalCollector(env, rollout, buffer, 3, num_envs=2)

    next(iter(collector))

    assert len(env.actions) == 3
    for step, action in enumerate(env.actions):
        assert action.shape == (2,)
        assert action.dtype == torch.int64
        torch.testing.assert_close(action, torch.full((2,), step, dtype=torch.int64))
    with buffer.acquire() as batch:
        assert batch.data["action"].shape == (3, 2)
        assert batch.data["action"].dtype == torch.int64
        torch.testing.assert_close(batch.data["action"], torch.tensor([[0, 0], [1, 1], [2, 2]]))


@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 2, 3)])
def test_multi_action_boundaries_still_reject_wrong_chunk_geometry(
    shape: tuple[int, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = _chunk_policy(4)
    rollout = RolloutPolicy(policy)
    obs = {"obs": torch.zeros(2, 5)}
    record = rollout.act(obs)
    record.action = torch.zeros(shape)
    env = _ChunkEnv(num_envs=2)
    executor = ActionChunkExecutor(env, rollout, lambda obs: (obs, None), discount=0.9)
    with pytest.raises(ValueError, match="Expected rank 3.*chunk size 4"):
        executor.execute(record, lambda step: None)
    assert not env.actions
    runtime = PolicyRuntime(
        policy, device="cpu", num_envs=2, clip_observations=None, clip_actions=None
    )
    monkeypatch.setattr(policy, "predict", lambda obs: {"mode": record.action})
    with pytest.raises(RuntimeError, match="expected rank 3.*K=4"):
        runtime.predict(obs)
