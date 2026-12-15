"""Tests for the shared policy inference runtime and checkpoint player."""

from types import SimpleNamespace

import pytest
import torch

from dex_rl.models.factory import build_policy
from dex_rl.utils.policy_player import PolicyPlayer
from dex_rl.utils.policy_runtime import PolicyRuntime
from tests.fixtures import make_lstm_policy, make_policy, make_policy_cfg


def _runtime(
    policy: torch.nn.Module,
    *,
    num_envs: int = 4,
    clip_observations: float | None = None,
    clip_actions: float | None = None,
) -> PolicyRuntime:
    return PolicyRuntime(
        policy,
        device="cpu",
        num_envs=num_envs,
        clip_observations=clip_observations,
        clip_actions=clip_actions,
    )


def test_runtime_reads_bounded_mode_for_squashed_policy() -> None:
    policy = make_policy(6, 3, squash="tanh")
    obs = {"obs": torch.randn(4, 6)}

    action = _runtime(policy).step(obs)

    assert (action.abs() <= 1.0).all()
    assert torch.allclose(action, policy.predict(obs)["mode"])


def test_runtime_falls_back_to_loc_for_unsquashed_policy() -> None:
    policy = make_policy(6, 3, squash="none")
    obs = {"obs": torch.randn(4, 6)}
    outputs = policy.predict(obs)

    assert "mode" not in outputs
    assert torch.allclose(_runtime(policy).step(obs), outputs["loc"])


def test_runtime_selects_sampled_action_when_requested() -> None:
    policy = make_policy(6, 3, squash="none")
    obs = {"obs": torch.randn(4, 6)}
    torch.manual_seed(7)
    expected = policy.predict(obs)["action"]
    torch.manual_seed(7)

    actual = _runtime(policy).get_action(obs, deterministic=False)

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("shape", [(4, 3), (4, 2, 3)])
def test_runtime_refuses_misdeclared_chunk(shape: tuple[int, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = make_policy_cfg(6, 3)
    cfg["graph"]["action_head"]["action_chunk_size"] = 4
    policy = build_policy(cfg, num_envs=4, device="cpu")
    monkeypatch.setattr(policy, "predict", lambda obs: {"loc": torch.zeros(shape)})
    with pytest.raises(RuntimeError, match="expected rank 3 action with K=4"):
        _runtime(policy).step({"obs": torch.zeros(4, 6)})


def test_runtime_mode_change_requires_boundary_or_full_reset() -> None:
    cfg = make_policy_cfg(6, 3)
    cfg["graph"]["action_head"]["action_chunk_size"] = 4
    runtime = _runtime(build_policy(cfg, num_envs=4, device="cpu"))
    obs = {"obs": torch.zeros(4, 6)}
    runtime.get_action(obs, deterministic=True)
    with pytest.raises(ValueError, match="Changing deterministic mode"):
        runtime.get_action(obs, deterministic=False)
    for _ in range(3):
        runtime.get_action(obs, deterministic=True)
    runtime.get_action(obs, deterministic=False)
    runtime.reset()
    runtime.get_action(obs, deterministic=True)


@pytest.mark.parametrize("dones, message", [(torch.zeros(4), "bool dtype"), (torch.zeros(5, dtype=torch.bool), "must have shape")])
def test_runtime_refuses_invalid_reset_mask(dones: torch.Tensor, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _runtime(make_policy(6, 3)).reset(dones)


def test_runtime_exposes_named_policy_outputs() -> None:
    class _AuxPolicy(torch.nn.Module):
        is_recurrent = False
        action_head = None

        def predict(self, obs):
            return {
                "loc": torch.zeros(obs["obs"].shape[0], 3),
                "pred_object_pos": torch.ones(obs["obs"].shape[0], 3),
            }

    obs = {"obs": torch.randn(4, 6)}

    runtime = _runtime(_AuxPolicy())
    output = runtime.predict(obs)

    assert torch.allclose(output.action, output.outputs["loc"])
    assert torch.equal(output.outputs["pred_object_pos"], torch.ones(4, 3))


def test_runtime_clips_observations_and_actions() -> None:
    class _RecordingPolicy(torch.nn.Module):
        is_recurrent = False
        action_head = SimpleNamespace(action_chunk_size=1)

        def predict(self, obs):
            self.obs = obs
            return {"loc": torch.full((obs["obs"].shape[0], 1), 2.0)}

    policy = _RecordingPolicy()
    runtime = _runtime(policy, clip_observations=1.0, clip_actions=0.5)

    action = runtime.step({"obs": torch.tensor([[2.0, -3.0]])})

    assert torch.equal(policy.obs["obs"], torch.tensor([[1.0, -1.0]]))
    assert torch.equal(action, torch.tensor([[0.5]]))


def test_runtime_capture_safe_reset_preserves_recurrent_state_addresses() -> None:
    policy = make_lstm_policy(6, 3, num_envs=2)
    runtime = _runtime(policy, num_envs=2)
    obs = {"obs": torch.randn(2, 6)}
    runtime.predict(obs)
    state_before = policy.get_state()
    pointers_before = tuple(tensor.data_ptr() for tensor in state_before["encoder"])

    runtime.predict(obs)
    runtime.reset(torch.tensor([True, False]), preserve_state_addresses=True)

    state_after = policy.get_state()
    assert tuple(tensor.data_ptr() for tensor in state_after["encoder"]) == pointers_before
    for tensor in state_after["encoder"]:
        assert torch.count_nonzero(tensor[:, 0]) == 0
        assert torch.count_nonzero(tensor[:, 1]) > 0


def test_runtime_advances_through_cached_action_chunk_and_reset_restarts() -> None:
    policy_cfg = make_policy_cfg(2, 1, hidden_dims=[4])
    policy_cfg["graph"]["action_head"]["action_chunk_size"] = 3
    policy = build_policy(policy_cfg, num_envs=1, device="cpu")
    with torch.no_grad():
        policy.action_head.mean_layer.weight.zero_()
        policy.action_head.mean_layer.bias.copy_(torch.tensor([1.0, 2.0, 3.0]))
    runtime = _runtime(policy, num_envs=1)
    obs = {"obs": torch.zeros(1, 2)}

    predicted = runtime.predict(obs)
    actions = [runtime.step(obs) for _ in range(3)]

    assert predicted.action.shape == (1, 3, 1)
    assert [float(action.item()) for action in actions] == [1.0, 2.0, 3.0]
    assert float(runtime.step(obs).item()) == 1.0
    assert not runtime.needs_policy_observation
    runtime.reset()
    assert runtime.needs_policy_observation
    assert float(runtime.step(obs).item()) == 1.0


@pytest.mark.parametrize("reset_all", [False, True])
def test_runtime_masked_reset_preserves_shared_action_chunk_phase(reset_all: bool) -> None:
    policy_cfg = make_policy_cfg(2, 1, hidden_dims=[4])
    policy_cfg["graph"]["action_head"]["action_chunk_size"] = 3
    policy = build_policy(policy_cfg, num_envs=2, device="cpu")
    with torch.no_grad():
        policy.action_head.mean_layer.weight.zero_()
        policy.action_head.mean_layer.bias.copy_(torch.tensor([1.0, 2.0, 3.0]))
    runtime = _runtime(policy, num_envs=2)
    obs = {"obs": torch.zeros(2, 2)}

    torch.testing.assert_close(runtime.step(obs), torch.tensor([[1.0], [1.0]]))
    runtime.reset(torch.tensor([True, reset_all]))

    assert not runtime.needs_policy_observation
    torch.testing.assert_close(
        runtime.step(obs), torch.tensor([[0.0], [0.0 if reset_all else 2.0]])
    )
    torch.testing.assert_close(
        runtime.step(obs), torch.tensor([[0.0], [0.0 if reset_all else 3.0]])
    )
    assert runtime.needs_policy_observation
    torch.testing.assert_close(runtime.step(obs), torch.tensor([[1.0], [1.0]]))


def test_runtime_advances_through_cached_sampled_chunk() -> None:
    policy_cfg = make_policy_cfg(2, 1, hidden_dims=[4])
    policy_cfg["graph"]["action_head"]["action_chunk_size"] = 3
    policy = build_policy(policy_cfg, num_envs=1, device="cpu")
    runtime = _runtime(policy, num_envs=1)
    obs = {"obs": torch.zeros(1, 2)}
    torch.manual_seed(7)
    expected = runtime.predict(obs, deterministic=False).action
    torch.manual_seed(7)

    actions = [runtime.get_action(obs, deterministic=False) for _ in range(3)]

    assert all(action.shape == (1, 1) for action in actions)
    assert torch.equal(torch.stack(actions, dim=1), expected)


def test_runtime_capture_state_validation_accepts_in_place_lstm_state() -> None:
    policy = make_lstm_policy(6, 3, num_envs=2)
    runtime = _runtime(policy, num_envs=2)
    obs = {"obs": torch.randn(2, 6)}
    runtime.predict(obs)

    runtime.validate_capture_state_storage(obs)


def test_runtime_capture_state_validation_rejects_rebound_state() -> None:
    class _RebindingPolicy(torch.nn.Module):
        is_recurrent = True
        action_head = SimpleNamespace(action_chunk_size=1)

        def __init__(self) -> None:
            super().__init__()
            self.state = torch.zeros(1, 2)

        def predict(self, obs):
            self.state = self.state + 1
            return {"loc": torch.zeros(obs["obs"].shape[0], 1)}

        def get_state(self):
            return self.state

    runtime = _runtime(_RebindingPolicy(), num_envs=1)
    obs = {"obs": torch.randn(1, 2)}

    with pytest.raises(RuntimeError, match="rebound state storage"):
        runtime.validate_capture_state_storage(obs)


def test_policy_player_delegates_to_shared_runtime(tmp_path) -> None:
    policy_cfg = make_policy_cfg(6, 3, squash="tanh")
    checkpoint = str(tmp_path / "squash.pt")
    torch.save({"policy": build_policy(policy_cfg, num_envs=1, device="cpu").state_dict()}, checkpoint)
    player = PolicyPlayer(
        ckpt_path=checkpoint,
        cfg={
            "algorithm": "ppo",
            "policy": policy_cfg,
            "clip_actions": None,
            "algo_cfg": {},
        },
        device="cpu",
        num_envs=1,
    )
    obs = {"obs": torch.randn(4, 6)}

    action = player.step(obs)

    assert player.policy is player.runtime.policy
    assert (action.abs() <= 1.0).all()
    assert torch.allclose(action, player.runtime.step(obs))


def test_runtime_accepts_policy_without_sapg_conditioning_hooks() -> None:
    class UndeclaredPolicy(torch.nn.Module):
        is_recurrent = False

    _runtime(UndeclaredPolicy())




