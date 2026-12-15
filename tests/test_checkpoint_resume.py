"""Tests for checkpoint save/resume round-trip.

Verifies that:
1. checkpoint_state() captures all training state
2. restore_checkpoint() restores it exactly
3. Training continues from the correct update number
4. LR schedule position is preserved
5. Optimizer momentum/state is preserved
6. Policy weights match after restore
7. Asymmetric critic state is preserved
8. BC algo checkpoint round-trip works
"""
import os
import tempfile
from pathlib import Path

import pytest
import torch

from dex_rl.algos.dagger import DAgger
from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.local import LocalCollector
from dex_rl.utils.checkpoint import CheckpointManager
from tests.fixtures import make_critic

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

OBS_DIM = 8
ACT_DIM = 3
CRIT_DIM = 12
NUM_ENVS = 4
HORIZON = 4


def _make_policy(obs_dim=OBS_DIM, action_dim=ACT_DIM):
    from tests.fixtures import make_policy
    return make_policy(obs_dim, action_dim, hidden_dims=[16])


def _make_critic(critic_obs_dim=CRIT_DIM):
    return make_critic(critic_obs_dim, hidden_dims=[16])


class SimpleEnv:
    """Minimal env. No critic obs — for tests without asymmetric critic."""
    def __init__(self, num_envs=NUM_ENVS, obs_dim=OBS_DIM):
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self._steps = None
        self.critic_obs = None

    def reset(self):
        self._steps = torch.zeros(self.num_envs)
        return {"obs": torch.randn(self.num_envs, self.obs_dim)}, {}

    def step(self, action):
        self._steps += 1
        terminated = self._steps >= 20
        if terminated.any():
            self._steps[terminated] = 0
        return ({"obs": torch.randn(self.num_envs, self.obs_dim)},
                torch.randn(self.num_envs),
                terminated,
                torch.zeros(self.num_envs, dtype=torch.bool),
                {})

    def close(self):
        pass


class SimpleEnvWithCritic(SimpleEnv):
    """Env with _critic_obs attribute (matching TrainingEnv pattern)."""
    def __init__(self, num_envs=NUM_ENVS, obs_dim=OBS_DIM, critic_dim=CRIT_DIM):
        super().__init__(num_envs, obs_dim)
        self.critic_dim = critic_dim

    def reset(self):
        obs, info = super().reset()
        self.critic_obs = torch.randn(self.num_envs, self.critic_dim)
        return obs, info

    def step(self, action):
        result = super().step(action)
        self.critic_obs = torch.randn(self.num_envs, self.critic_dim)
        return result


def _run_updates(algo, collector, n_updates):
    """Run n updates and return logs from last."""
    logs = None
    for update, _ in enumerate(collector):
        logs = algo.update()
        if update >= n_updates - 1:
            break
    return logs


# ==================================================================
# PPO Checkpoint Tests
# ==================================================================

class TestPPOCheckpointResume:

    def _make_algo(self, with_critic=False):
        policy = _make_policy()
        critic = _make_critic() if with_critic else None
        buffer = SlotBuffer(horizon=HORIZON, slots_per_round=NUM_ENVS,
                                device="cpu")
        cfg = {
            "obs_shape": (OBS_DIM,), "action_shape": (ACT_DIM,),
            "critic_obs_shape": (CRIT_DIM,) if with_critic else None,
            "num_envs": NUM_ENVS, "device": "cpu",
            "minibatch_size": NUM_ENVS * HORIZON, "num_epochs": 2,
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
            "lr_scheduler": {"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler", "num_updates": 100, "lr_min": 1e-6},
        }
        pc_cfg = {"optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [CRIT_DIM], "dtype": "float32"}}} if with_critic else None
        algo = PPO(policy, buffer, cfg, critic=critic, critic_cfg=pc_cfg)
        env = SimpleEnvWithCritic() if with_critic else SimpleEnv()
        collector = LocalCollector(
            env, policy=algo.rollout_policy, buffer=buffer,
            rollout_horizon=algo.buffer.T, num_envs=NUM_ENVS)
        return algo, collector, buffer

    def test_checkpoint_state_has_all_keys(self):
        algo, _, _ = self._make_algo(with_critic=True)
        state = algo.checkpoint_state()

        assert "policy" in state
        assert "optimizer" in state
        assert "lr" in state
        assert "update_count" in state
        assert "priv_critic" in state
        assert "priv_critic_optimizer" in state

    def test_policy_weights_restored_exactly(self):
        algo, collector, _ = self._make_algo()

        # Train for a few updates
        _run_updates(algo, collector, 3)

        # Save via file (like real usage — serializes a copy)
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            save_path = f.name
        state = algo.checkpoint_state()
        torch.save(state, save_path)
        saved_weights = {k: v.clone() for k, v in algo.policy.state_dict().items()}

        # Train more (weights change)
        _run_updates(algo, collector, 3)
        current_weights = algo.policy.state_dict()
        changed = any(
            not torch.equal(current_weights[k], saved_weights[k])
            for k in saved_weights
        )
        assert changed, "Weights should have changed after more training"

        # Restore from file
        loaded = torch.load(save_path, map_location="cpu")
        algo.restore_checkpoint(loaded)
        restored_weights = algo.policy.state_dict()
        for k in saved_weights:
            assert torch.equal(restored_weights[k], saved_weights[k]), \
                f"Weight '{k}' not restored correctly"
        os.unlink(save_path)

    def test_lr_restored(self):
        algo, collector, _ = self._make_algo()

        # Train (LR decays linearly)
        _run_updates(algo, collector, 10)
        lr_after_10 = algo.lr_scheduler.get_last_lr()

        state = algo.checkpoint_state()
        assert state["lr"] == lr_after_10

        # Train more (LR decays further)
        _run_updates(algo, collector, 10)
        assert algo.lr_scheduler.get_last_lr() < lr_after_10

        # Restore
        algo.restore_checkpoint(state)
        assert algo.lr_scheduler.get_last_lr() == lr_after_10, \
            f"LR not restored: expected {lr_after_10}, got {algo.lr_scheduler.get_last_lr()}"

    def test_update_count_restored(self):
        algo, collector, _ = self._make_algo()

        _run_updates(algo, collector, 5)
        state = algo.checkpoint_state()
        assert state["update_count"] == 5

        _run_updates(algo, collector, 5)
        assert algo._update_count == 10

        algo.restore_checkpoint(state)
        assert algo._update_count == 5

    def test_optimizer_state_restored(self):
        algo, collector, _ = self._make_algo()

        _run_updates(algo, collector, 3)
        state = algo.checkpoint_state()

        # Extract a momentum buffer from optimizer state
        opt_state_before = {
            k: v.clone() if isinstance(v, torch.Tensor) else v
            for k, v in algo.optimizer.state_dict()["state"].items()
        }

        _run_updates(algo, collector, 3)

        # Restore
        algo.restore_checkpoint(state)
        opt_state_after = algo.optimizer.state_dict()["state"]

        # Optimizer state should match (step counts, exp_avg, etc.)
        for param_id in opt_state_before:
            for key in opt_state_before[param_id]:
                before = opt_state_before[param_id][key]
                after = opt_state_after[param_id][key]
                if isinstance(before, torch.Tensor):
                    assert torch.equal(before, after), \
                        f"Optimizer state[{param_id}][{key}] not restored"

    def test_critic_restored(self):
        algo, collector, _ = self._make_algo(with_critic=True)

        _run_updates(algo, collector, 3)

        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            save_path = f.name
        torch.save(algo.checkpoint_state(), save_path)
        saved_critic = {k: v.clone() for k, v in algo.critic.graph.state_dict().items()}

        _run_updates(algo, collector, 3)

        loaded = torch.load(save_path, map_location="cpu")
        algo.restore_checkpoint(loaded)
        restored_critic = algo.critic.graph.state_dict()
        for k in saved_critic:
            assert torch.equal(restored_critic[k], saved_critic[k]), \
                f"Asymmetric critic weight '{k}' not restored"
        os.unlink(save_path)

    def test_checkpoint_manager_save_load(self):
        """Full round-trip via CheckpointManager."""
        algo, collector, _ = self._make_algo()

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = CheckpointManager(tmpdir, "test", save_interval=5)

            _run_updates(algo, collector, 5)
            ckpt.step(4, 10.0, algo)  # triggers save at update 5

            # Find saved file
            saved = [f for f in os.listdir(tmpdir) if f.endswith(".pth")]
            assert len(saved) > 0, "No checkpoint saved"
            save_path = os.path.join(tmpdir, saved[0])

            # Save current state for comparison
            lr_saved = algo.lr_scheduler.get_last_lr()
            count_saved = algo._update_count

            # Train more
            _run_updates(algo, collector, 5)
            assert algo._update_count != count_saved

            # Restore via CheckpointManager
            start_update = ckpt.load(save_path, algo)
            assert start_update == 5
            assert algo._update_count == count_saved
            assert algo.lr_scheduler.get_last_lr() == lr_saved

    def test_training_continues_correctly_after_resume(self):
        """After resume, further training should produce valid gradients."""
        algo, collector, _ = self._make_algo()

        _run_updates(algo, collector, 3)
        state = algo.checkpoint_state()

        algo.restore_checkpoint(state)

        # Continue training — should not crash, losses should be finite
        logs = _run_updates(algo, collector, 2)
        assert logs is not None
        for k, v in logs.items():
            assert torch.isfinite(torch.tensor(v)), f"{k} not finite after resume"


# ==================================================================
# BC Checkpoint Tests
# ==================================================================

class TestBCCheckpointResume:

    def _make_bc(self, with_critic: bool = False) -> tuple[DAgger, LocalCollector]:
        student = _make_policy()
        teacher = _make_policy()
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        buffer = SlotBuffer(horizon=HORIZON, slots_per_round=NUM_ENVS,
                                device="cpu")
        cfg = {
            "obs_shape": (OBS_DIM,), "action_shape": (ACT_DIM,),
            "num_envs": NUM_ENVS, "device": "cpu",
            "minibatch_size": NUM_ENVS * HORIZON, "num_epochs": 1,
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
            "lr_scheduler": {"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler", "num_updates": 100, "lr_min": 1e-6},
        }
        critic = _make_critic() if with_critic else None
        critic_cfg = None
        if with_critic:
            cfg["critic_obs_shape"] = (CRIT_DIM,)
            critic_cfg = {
                "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4},
                "lr_scheduler": {
                    "type": "dex_rl.utils.lr_scheduler.LinearLRScheduler",
                    "num_updates": 100, "lr_min": 1e-6,
                },
                "minibatch_size": NUM_ENVS * HORIZON,
                "obs_specs": {"critic_obs": {"shape": [CRIT_DIM], "dtype": "float32"}},
            }
        algo = DAgger(
            student, buffer, cfg, teacher_policy=teacher,
            critic=critic, critic_cfg=critic_cfg)

        env = SimpleEnvWithCritic() if with_critic else SimpleEnv()
        collector = LocalCollector(
            env, policy=algo.rollout_policy, buffer=buffer,
            rollout_horizon=algo.buffer.T, num_envs=NUM_ENVS)
        return algo, collector

    @pytest.mark.parametrize("scaled", [False, True])
    def test_bc_critic_full_checkpoint_roundtrip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scaled: bool,
    ) -> None:
        if scaled:
            scaler_type = torch.amp.GradScaler
            monkeypatch.setattr(
                torch.amp, "GradScaler",
                lambda *args, **kwargs: scaler_type("cpu", init_scale=128.0, growth_interval=1),
            )
        donor, donor_collector = self._make_bc(with_critic=True)
        _run_updates(donor, donor_collector, 2)
        expected = donor.critic.checkpoint_state()
        assert expected["priv_critic_update_count"] == 2
        assert expected["priv_critic_optimizer"]["state"]
        assert expected["priv_critic_lr_scheduler"]["_step_count"] == 2
        assert ("priv_critic_grad_scaler" in expected) == scaled
        if scaled:
            assert expected["priv_critic_grad_scaler"]["scale"] > 128.0

        path = tmp_path / "dagger.pth"
        torch.save(donor.checkpoint_state(), path)
        checkpoint = torch.load(path, weights_only=True)
        assert expected.keys() <= checkpoint.keys()
        restored, restored_collector = self._make_bc(with_critic=True)
        restored.restore_checkpoint(checkpoint)
        torch.testing.assert_close(restored.critic.checkpoint_state(), expected, rtol=0, atol=0)

        _run_updates(donor, donor_collector, 1)
        logs = _run_updates(restored, restored_collector, 1)
        assert restored.critic.checkpoint_state()["priv_critic_update_count"] == 3
        assert restored.critic.lr_scheduler.state_dict() == donor.critic.lr_scheduler.state_dict()
        assert restored.critic.lr_scheduler.get_last_lr() < expected["priv_critic_lr_scheduler"]["last_lr"]
        assert torch.isfinite(torch.tensor(logs["critic_loss"]))

    @pytest.mark.parametrize("removed_scheduler", ["policy", "critic"])
    def test_resume_without_scheduler_preserves_optimizer_lr(
        self, removed_scheduler: str,
    ) -> None:
        from contextlib import nullcontext

        from dex_rl.utils.optim import current_lr

        donor, collector = self._make_bc(with_critic=True)
        _run_updates(donor, collector, 2)
        checkpoint = donor.checkpoint_state()
        restored, restored_collector = self._make_bc(with_critic=True)
        if removed_scheduler == "critic":
            restored.critic.lr_scheduler = None
            expected_warning = pytest.warns(
                UserWarning, match="priv_critic_lr_scheduler.*retaining.*optimizer LR",
            )
        else:
            restored.lr_scheduler = None
            restored._lr_per_update = False
            expected_warning = nullcontext()

        with expected_warning:
            restored.restore_checkpoint(checkpoint)
        assert current_lr(restored.optimizer) == pytest.approx(checkpoint["lr"])
        assert current_lr(restored.critic.optimizer) == pytest.approx(
            checkpoint["priv_critic_optimizer"]["param_groups"][0]["lr"],
        )
        torch.testing.assert_close(
            restored.critic.optimizer.state_dict(),
            checkpoint["priv_critic_optimizer"], rtol=0, atol=0,
        )
        saved_lr = current_lr(
            restored.optimizer if removed_scheduler == "policy" else restored.critic.optimizer,
        )
        logs = _run_updates(restored, restored_collector, 1)
        assert current_lr(
            restored.optimizer if removed_scheduler == "policy" else restored.critic.optimizer,
        ) == pytest.approx(saved_lr)
        assert torch.isfinite(torch.tensor(logs["critic_loss"]))

    def test_bc_student_scaler_roundtrip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        scaler_type = torch.amp.GradScaler
        monkeypatch.setattr(
            torch.amp, "GradScaler",
            lambda *args, **kwargs: scaler_type("cpu", init_scale=128.0, growth_interval=1),
        )
        donor, collector = self._make_bc()
        _run_updates(donor, collector, 2)
        checkpoint = donor.checkpoint_state()
        assert checkpoint["grad_scaler"]["scale"] > 128.0
        path = tmp_path / "dagger-student.pth"
        torch.save(checkpoint, path)

        restored, restored_collector = self._make_bc()
        restored.restore_checkpoint(torch.load(path, weights_only=True))
        assert restored.checkpoint_state()["grad_scaler"] == checkpoint["grad_scaler"]
        _run_updates(donor, collector, 1)
        _run_updates(restored, restored_collector, 1)
        assert restored.checkpoint_state()["grad_scaler"] == donor.checkpoint_state()["grad_scaler"]

    def test_bc_legacy_checkpoint_without_student_scaler(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        scaler_type = torch.amp.GradScaler
        monkeypatch.setattr(
            torch.amp, "GradScaler",
            lambda *args, **kwargs: scaler_type("cpu", init_scale=128.0, growth_interval=1),
        )
        donor, collector = self._make_bc()
        _run_updates(donor, collector, 2)
        checkpoint = donor.checkpoint_state()
        del checkpoint["grad_scaler"]

        restored, restored_collector = self._make_bc()
        restored.restore_checkpoint(checkpoint)
        assert restored.checkpoint_state()["grad_scaler"]["scale"] == 128.0
        _run_updates(restored, restored_collector, 1)
        assert restored.checkpoint_state()["grad_scaler"]["scale"] > 128.0

    def test_critic_resume_reports_disabled_scaler(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        scaler_type = torch.amp.GradScaler
        with monkeypatch.context() as scoped:
            scoped.setattr(
                torch.amp, "GradScaler",
                lambda *args, **kwargs: scaler_type("cpu", init_scale=128.0, growth_interval=1),
            )
            donor, collector = self._make_bc(with_critic=True)
            _run_updates(donor, collector, 2)
            checkpoint = donor.critic.checkpoint_state()

        restored, _ = self._make_bc(with_critic=True)
        with pytest.warns(UserWarning, match="priv_critic_grad_scaler.*disabled"):
            restored.critic.restore_checkpoint(checkpoint)
        assert "priv_critic_grad_scaler" not in restored.critic.checkpoint_state()

    @pytest.mark.parametrize("with_optimizer", [False, True])
    def test_bc_critic_legacy_checkpoint_loads(
        self, tmp_path: Path, with_optimizer: bool,
    ) -> None:
        donor, collector = self._make_bc(with_critic=True)
        _run_updates(donor, collector, 2)
        checkpoint = donor.checkpoint_state()
        legacy_critic_keys = {"priv_critic"}
        if with_optimizer:
            legacy_critic_keys.add("priv_critic_optimizer")
        for key in list(checkpoint):
            if key.startswith("priv_critic") and key not in legacy_critic_keys:
                del checkpoint[key]
        path = tmp_path / "legacy-dagger.pth"
        torch.save(checkpoint, path)

        restored, _ = self._make_bc(with_critic=True)
        restored.restore_checkpoint(torch.load(path, weights_only=True))
        state = restored.critic.checkpoint_state()
        torch.testing.assert_close(state["priv_critic"], checkpoint["priv_critic"], rtol=0, atol=0)
        if with_optimizer:
            torch.testing.assert_close(
                state["priv_critic_optimizer"], checkpoint["priv_critic_optimizer"], rtol=0, atol=0,
            )
        else:
            assert not state["priv_critic_optimizer"]["state"]
        assert state["priv_critic_update_count"] == 0
        assert state["priv_critic_lr_scheduler"]["_step_count"] == 0

    def test_bc_checkpoint_roundtrip(self):
        algo, collector = self._make_bc()

        _run_updates(algo, collector, 3)

        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            save_path = f.name
        torch.save(algo.checkpoint_state(), save_path)
        saved_weights = {k: v.clone() for k, v in algo.policy.state_dict().items()}
        saved_lr = algo.lr_scheduler.get_last_lr()
        saved_count = algo._update_count

        _run_updates(algo, collector, 3)

        loaded = torch.load(save_path, map_location="cpu")
        algo.restore_checkpoint(loaded)
        restored = algo.policy.state_dict()
        for k in saved_weights:
            assert torch.equal(restored[k], saved_weights[k])
        assert algo.lr_scheduler.get_last_lr() == saved_lr
        assert algo._update_count == saved_count
        os.unlink(save_path)

    def test_bc_continues_after_resume(self):
        algo, collector = self._make_bc()

        _run_updates(algo, collector, 3)
        state = algo.checkpoint_state()
        algo.restore_checkpoint(state)

        logs = _run_updates(algo, collector, 2)
        assert "bc_loss" in logs
        assert torch.isfinite(torch.tensor(logs["bc_loss"]))

    def test_bc_loss_decreases_across_resume(self):
        """BC loss should continue decreasing after resume."""
        algo, collector = self._make_bc()

        # Train phase 1
        losses_phase1 = []
        for update, _ in enumerate(collector):
            logs = algo.update()
            losses_phase1.append(logs["bc_loss"])
            if update >= 4:
                break

        state = algo.checkpoint_state()
        algo.restore_checkpoint(state)

        # Train phase 2
        losses_phase2 = []
        for update, _ in enumerate(collector):
            logs = algo.update()
            losses_phase2.append(logs["bc_loss"])
            if update >= 4:
                break

        # Phase 2 should start from similar loss as end of phase 1
        # (restored policy weights)
        assert abs(losses_phase2[0] - losses_phase1[-1]) < losses_phase1[0] * 0.5, \
            f"After resume, loss should be near phase1 end: " \
            f"phase1_end={losses_phase1[-1]:.4f}, phase2_start={losses_phase2[0]:.4f}"
