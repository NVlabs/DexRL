"""Tests for behavioral cloning (teacher→student distillation).

Covers:
- BCLoss: all loss types, gradient flow, zero-loss when matching
- DAgger algorithm: pure BC, BC+RL, checkpoint round-trip
- DAggerRolloutPolicy: teacher inference during rollout via LocalCollector
- Surgery: obs normalizer + sigma copy
"""
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import yaml

from dex_rl.algos.dagger import DAgger, build_teacher_cfg, resolve_teacher_roles
from dex_rl.algos.dagger.rollout_policy import DAggerRolloutPolicy
from dex_rl.algos.dagger.surgery import perform_surgery
from dex_rl.algos.losses import BC_LOSS_TYPES, BCLoss
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.local import LocalCollector
from dex_rl.config import TrainingRunConfig
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.running_norm import RunningNorm, RunningNormDict
from tests.fixtures import apply_lr_cfg
from tests.helpers import read

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_policy(obs_dim=6, action_dim=2, hidden_dims=(16,), obs_keys=("obs",), **head_kw):
    from tests.fixtures import make_policy
    return make_policy(obs_dim, action_dim, hidden_dims=list(hidden_dims),
                       obs_keys=obs_keys, **head_kw)


def _make_teacher(obs_dim=6, action_dim=2):
    teacher = _make_policy(obs_dim, action_dim, hidden_dims=(32,))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def _make_bc(obs_dim=6, action_dim=2, num_envs=4, horizon=4,
             actor_coef=0.0, teacher=None, teacher_obs_keys=None, student=None,
             **extra):
    if student is None:
        student = _make_policy(obs_dim, action_dim)
    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu")
    cfg = {
        "obs_shape": (obs_dim,),
        "action_shape": (action_dim,),
        "num_envs": num_envs,
        "device": "cpu",
        "minibatch_size": num_envs * horizon,
        "num_epochs": 1,
        "actor_coef": actor_coef,
    }
    num_updates = apply_lr_cfg(cfg, extra)
    cfg.update(extra)
    algo = DAgger(
        student, buffer, cfg, num_updates=num_updates,
        teacher_policy=teacher,
        teacher_obs_keys=teacher_obs_keys,
    )
    return algo, student, buffer


class SimpleEnv:
    """Minimal env for testing."""
    def __init__(self, num_envs=4, obs_dim=6, action_dim=2):
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self._steps = None
        self.observation_space = None
        self.action_space = None

    def reset(self):
        self._steps = torch.zeros(self.num_envs)
        return {"obs": torch.randn(self.num_envs, self.obs_dim)}, {}

    def step(self, action):
        reward = torch.randn(self.num_envs)
        self._steps += 1
        terminated = self._steps >= 20
        if terminated.any():
            self._steps[terminated] = 0
        return ({"obs": torch.randn(self.num_envs, self.obs_dim)},
                reward, terminated,
                torch.zeros(self.num_envs, dtype=torch.bool), {})

    def close(self):
        pass


# ==================================================================
# BCLoss unit tests
# ==================================================================

class TestBCLoss:
    """BCLoss is distribution-agnostic: builds the student dist from emb
    via ``student_head.distribution(emb)`` and reads teacher params under
    ``teacher_<spec.name>`` keys (Gaussian: ``teacher_loc``/``teacher_scale``).
    """

    def _make_student(self, action_dim=2, emb_dim=16):
        from dex_rl.nn.blocks import GaussianActionHeadBlock, GaussianActionHeadConfig
        return GaussianActionHeadBlock(GaussianActionHeadConfig(
            inputs={"emb": "emb", "action": "action"},
            outputs={"loc": "loc", "scale": "scale",
                     "log_prob": "log_prob", "entropy": "entropy"},
            input_dim=emb_dim, action_dim=action_dim,
            log_std_init=0.0, mean_activation="none",
            sigma_mode="free", log_std_bounds=(float("-inf"), float("inf")),
            sampling_mode="icdf",
        ))

    def _make_teacher_kw(self, B=8, action_dim=2):
        return {
            "teacher_loc":    torch.randn(B, action_dim),
            "teacher_scale": torch.ones(B, action_dim).abs() + 0.1,
        }

    def test_invalid_loss_type_raises(self):
        head = self._make_student()
        with pytest.raises(ValueError, match="Unknown BC loss type"):
            BCLoss(name="bc", student_action_head=head, loss_type="invalid")

    @pytest.mark.parametrize("loss_type", BC_LOSS_TYPES)
    def test_all_types_finite_positive(self, loss_type):
        head = self._make_student()
        loss_fn = BCLoss(name="bc", weight=1.0,
                         student_action_head=head, loss_type=loss_type)
        emb = torch.randn(8, 16)
        loss, _ = loss_fn.compute(emb=emb, **self._make_teacher_kw())
        assert torch.isfinite(loss), f"{loss_type}: loss not finite"
        assert loss.item() >= 0, f"{loss_type}: loss negative"

    @pytest.mark.parametrize("loss_type", BC_LOSS_TYPES)
    def test_gradient_flows(self, loss_type):
        head = self._make_student()
        loss_fn = BCLoss(name="bc", weight=1.0,
                         student_action_head=head, loss_type=loss_type)
        emb = torch.randn(8, 16, requires_grad=True)
        loss, _ = loss_fn.compute(emb=emb, **self._make_teacher_kw())
        loss.backward()
        assert emb.grad is not None
        assert emb.grad.abs().sum() > 0

    def test_zero_loss_when_matching(self):
        head = self._make_student()
        loss_fn = BCLoss(name="bc", weight=1.0,
                         student_action_head=head, loss_type="mse")
        emb = torch.randn(4, 16)
        with torch.no_grad():
            dist = head.distribution(emb)
        loss, _ = loss_fn.compute(
            emb=emb,
            teacher_loc=dist.mean.detach(),
            teacher_scale=dist.stddev.detach(),
        )
        assert loss.item() < 1e-6, f"Loss should be ~0 when matching: {loss.item()}"


# ==================================================================
# DAgger algorithm tests
# ==================================================================

class TestDAgger:

    def test_pure_bc_registers_only_bc_loss(self):
        algo, _, _ = _make_bc(actor_coef=0.0)
        names = [l.name for l in algo.losses._losses.values()]
        assert "bc_loss" in names
        assert "policy_loss" not in names

    def test_bc_rl_registers_ppo_losses(self):
        algo, _, _ = _make_bc(actor_coef=1.0)
        names = [l.name for l in algo.losses._losses.values()]
        assert "bc_loss" in names
        assert "policy_loss" in names
        assert "value_loss" in names
        assert "entropy_loss" in names

    def test_clamp_sampling_is_rejected_at_construction(self):
        """The kl BC loss, the stored student_sample log_prob and the per-update KL
        consume the density, which under clamp is the pre-clamp Gaussian's (and the
        truncated KL raises), so DAgger refuses the head when it is built."""
        student = _make_policy(squash="truncated", sampling_mode="clamp")
        with pytest.raises(ValueError, match=r"DAgger cannot .*sampling_mode='clamp'"):
            _make_bc(student=student)

    @pytest.mark.parametrize("key", ["copy_sigma", "perform_surgery"])
    @pytest.mark.parametrize("value", [None, "false", 0])
    def test_a_surgery_switch_that_is_not_a_bool_is_refused(self, key, value):
        """``copy_sigma: null`` would silently skip the copy and ``"false"`` run it."""
        with pytest.raises(TypeError, match=rf"algo_cfg\.{key} must be a bool"):
            _make_bc(**{key: value})

    def test_perform_surgery_false_leaves_the_student_unseeded_by_its_live_teacher(self):
        teacher = _make_teacher()
        teacher.action_head.log_std.data.fill_(0.5)
        algo, student, _ = _make_bc(teacher=teacher, perform_surgery=False)
        assert torch.equal(student.action_head.log_std.detach(), torch.zeros(2))
        algo, student, _ = _make_bc(teacher=teacher)
        assert torch.equal(student.action_head.log_std.detach(), torch.full((2,), 0.5))

    def test_pure_bc_update(self):
        torch.manual_seed(42)
        N, T, obs_dim, act_dim = 4, 4, 6, 2
        teacher = _make_teacher(obs_dim, act_dim)
        algo, student, buffer = _make_bc(
            obs_dim, act_dim, N, T, actor_coef=0.0, teacher=teacher)

        env = SimpleEnv(num_envs=N, obs_dim=obs_dim, action_dim=act_dim)
        collector = LocalCollector(
            env, policy=algo.rollout_policy, buffer=buffer,
            rollout_horizon=T, num_envs=N)

        it = iter(collector)
        next(it)
        logs = algo.update()

        assert "bc_loss" in logs
        assert torch.isfinite(torch.tensor(logs["bc_loss"]))
        assert "policy_loss" not in logs

    def test_bc_rl_update(self):
        torch.manual_seed(42)
        N, T, obs_dim, act_dim = 4, 4, 6, 2
        teacher = _make_teacher(obs_dim, act_dim)
        algo, student, buffer = _make_bc(
            obs_dim, act_dim, N, T, actor_coef=1.0, teacher=teacher)

        env = SimpleEnv(num_envs=N, obs_dim=obs_dim, action_dim=act_dim)
        collector = LocalCollector(
            env, policy=algo.rollout_policy, buffer=buffer,
            rollout_horizon=T, num_envs=N)

        it = iter(collector)
        next(it)
        logs = algo.update()

        assert "bc_loss" in logs
        assert "policy_loss" in logs
        assert "value_loss" in logs
        for k, v in logs.items():
            assert torch.isfinite(torch.tensor(v)), f"{k} not finite"

    def test_backward_clips_all_optimizer_params(self):
        """Regression: every param the optimizer steps on must be in
        the gradient-clip set.

        The bug this guards against: ``DAgger.update`` previously
        passed only ``self.policy.parameters()`` to
        ``backward_step``'s gradient clip, while the optimizer
        itself stepped on ``policy + aux_heads`` params. Aux head
        gradients flowed **unclipped** into Adam, which — combined
        with inverse-variance weighting (``aux.outputs.<name>.
        normalize: true``) on a low-variance target dim — drove the
        aux head's output off into the thousands within a few
        optimizer steps. PPO.update got this right (added aux_heads
        to the clip list explicitly); DAgger missed it.

        We monkey-patch ``clip_grad_norm_`` to capture the param
        ``id`` set it was called with, then assert that EVERY param
        in the optimizer's groups is in that set. Catches both the
        original aux_heads case and any future
        "added a new trainable module to the optimizer but forgot
        to clip it" regression.
        """
        torch.manual_seed(42)
        N, T, obs_dim, act_dim = 4, 4, 6, 2
        teacher = _make_teacher(obs_dim, act_dim)

        # Post-BlockGraph aux: the aux head lives inside the policy
        # graph (``make_policy_with_aux``), and the algo learns about
        # it via an :class:`AuxLossConfig` entry. The original
        # ``aux_heads=AuxHeadGroup`` kwarg + ``dex_rl.models.heads.aux``
        # module were both retired in the BlockGraph refactor.
        from tests.fixtures import make_policy_with_aux
        from dex_rl.algos.losses import AuxLossConfig
        student = make_policy_with_aux(obs_dim, act_dim,
                                       pred_key="pred_object_pos")
        aux_spec = [AuxLossConfig(
            prediction_key="pred_object_pos",
            target_key="aux_object_pos",
            loss_type="l2",
            loss_coef=1.0,
            normalize=False,
        )]
        buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
        cfg = {
            "obs_shape": (obs_dim,),
            "action_shape": (act_dim,),
            "num_envs": N,
            "device": "cpu",
            "minibatch_size": N * T,
            "num_epochs": 1,
            "actor_coef": 0.0,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            # Pin a real max_grad_norm so the assertion below can
            # check clipping happens, not just that the call site
            # passes some list.
            "max_grad_norm": 0.5,
        }
        algo = DAgger(student, buffer, cfg,
                      teacher_policy=teacher, aux_spec=aux_spec)

        # Collect one horizon so update() has data.
        env = SimpleEnv(num_envs=N, obs_dim=obs_dim, action_dim=act_dim)
        collector = LocalCollector(
            env, policy=algo.rollout_policy, buffer=buffer,
            rollout_horizon=T, num_envs=N)
        # Inject aux targets every step (env doesn't produce them).
        # The collector reads ``info["aux_info"]`` and writes them as
        # ``aux_<key>`` buffer extras — same wire as dex.
        original_step = env.step
        def _step_with_aux(action):
            obs, reward, term, trunc, info = original_step(action)
            info = dict(info)
            info["aux_info"] = {"object_pos": torch.randn(N, 3)}
            return obs, reward, term, trunc, info
        env.step = _step_with_aux

        original_reset = env.reset

        def _reset_with_aux():
            obs, info = original_reset()
            return obs, dict(info, aux_info={"object_pos": torch.randn(N, 3)})

        env.reset = _reset_with_aux

        it = iter(collector)
        next(it)

        # Patch ``clip_grad_norm_`` to capture the params it sees.
        import torch.nn.utils as nn_utils
        captured: list = []
        original_clip = nn_utils.clip_grad_norm_
        def _capture(params, max_norm, *args, **kwargs):
            # ``params`` may be an iterator — materialize so we can both
            # capture and forward.
            param_list = list(params)
            captured.append([id(p) for p in param_list])
            return original_clip(param_list, max_norm, *args, **kwargs)
        nn_utils.clip_grad_norm_ = _capture
        try:
            algo.update()
        finally:
            nn_utils.clip_grad_norm_ = original_clip

        assert captured, "clip_grad_norm_ was never called during update"
        clipped_ids = set().union(*captured)

        # Every param the optimizer steps on must have been clipped at
        # least once. Lists the offenders explicitly so the failure
        # message points at WHICH module was forgotten.
        offenders: list = []
        for pg in algo.optimizer.param_groups:
            for p in pg["params"]:
                if id(p) not in clipped_ids:
                    offenders.append(p)
        assert not offenders, (
            f"{len(offenders)} optimizer param(s) stepped without "
            f"gradient clipping (the original aux_heads bug). Any new "
            f"trainable module added to the optimizer must also appear "
            f"in the param_groups passed to ``backward_step``. "
            f"Offending shapes: {[tuple(p.shape) for p in offenders[:5]]}"
        )

    def test_bc_loss_decreases(self):
        torch.manual_seed(42)
        N, T, obs_dim, act_dim = 8, 8, 6, 2
        teacher = _make_teacher(obs_dim, act_dim)
        algo, _, buffer = _make_bc(
            obs_dim, act_dim, N, T, actor_coef=0.0,
            teacher=teacher, num_epochs=4, lr=1e-3)

        env = SimpleEnv(num_envs=N, obs_dim=obs_dim, action_dim=act_dim)
        collector = LocalCollector(
            env, policy=algo.rollout_policy, buffer=buffer,
            rollout_horizon=T, num_envs=N)

        losses = []
        for update, _ in enumerate(collector):
            logs = algo.update()
            losses.append(logs["bc_loss"])
            if update >= 9:
                break

        early = sum(losses[:3]) / 3
        late = sum(losses[-3:]) / 3
        assert late < early, (
            f"BC loss didn't decrease: early={early:.4f} → late={late:.4f}")

    def test_checkpoint_roundtrip(self):
        algo, student, _ = _make_bc()
        state = algo.checkpoint_state()
        assert "policy" in state
        assert "optimizer" in state
        algo.restore_checkpoint(state)


# ==================================================================
# DAggerRolloutPolicy tests
# ==================================================================

class TestDAggerRolloutPolicy:

    def test_teacher_data_in_buffer(self):
        """Teacher mu/sigma should be written to buffer via collector."""
        torch.manual_seed(42)
        N, T, obs_dim, act_dim = 4, 4, 6, 2
        teacher = _make_teacher(obs_dim, act_dim)
        algo, _, buffer = _make_bc(
            obs_dim, act_dim, N, T, teacher=teacher)

        env = SimpleEnv(num_envs=N, obs_dim=obs_dim, action_dim=act_dim)
        collector = LocalCollector(
            env, policy=algo.rollout_policy, buffer=buffer,
            rollout_horizon=T, num_envs=N)

        it = iter(collector)
        next(it)

        data = read(buffer)
        # Buffer slots follow ActionHead.dist_param_specs (Gaussian:
        # loc/scale) mirrored under teacher_ prefix.
        assert "teacher_loc"   in data
        assert "teacher_scale" in data
        assert data["teacher_loc"].shape   == (T, N, act_dim)
        assert data["teacher_scale"].shape == (T, N, act_dim)
        assert (data["teacher_scale"] > 0).all()

    def test_teacher_same_obs(self):
        """Teacher sees same obs as student (state-based BC)."""
        torch.manual_seed(42)
        N, T, obs_dim, act_dim = 4, 4, 6, 2
        teacher = _make_teacher(obs_dim, act_dim)
        algo, _, buffer = _make_bc(
            obs_dim, act_dim, N, T, teacher=teacher)

        env = SimpleEnv(num_envs=N, obs_dim=obs_dim, action_dim=act_dim)
        collector = LocalCollector(
            env, policy=algo.rollout_policy, buffer=buffer,
            rollout_horizon=T, num_envs=N)

        it = iter(collector)
        next(it)
        logs = algo.update()
        assert "bc_loss" in logs
        assert torch.isfinite(torch.tensor(logs["bc_loss"]))


# ==================================================================
# Surgery tests
# ==================================================================

class TestSurgery:

    def test_copy_sigma(self):
        student = _make_policy()
        teacher = _make_policy()
        teacher.action_head.log_std.data.fill_(0.5)
        student.action_head.log_std.data.fill_(0.0)

        perform_surgery(student, teacher, copy_obs_stats=False, copy_sigma=True)
        assert torch.allclose(student.action_head.log_std.data,
                              teacher.action_head.log_std.data)

    @pytest.mark.parametrize("as_state_dict", [False, True])
    @pytest.mark.parametrize("chunk_size", [1, 4])
    def test_a_chunk_student_repeats_the_teachers_sigma_per_step(self, as_state_dict, chunk_size):
        from tests.test_action_chunking import _chunk_policy

        student = _chunk_policy(chunk_size, action_dim=2)
        teacher = _make_policy(action_dim=2)
        teacher.action_head.log_std.data.copy_(torch.tensor([-0.3, 0.4]))
        perform_surgery(student, teacher.state_dict() if as_state_dict else teacher,
                        copy_obs_stats=False)
        expected = torch.tensor([-0.3, 0.4] * chunk_size)
        assert torch.equal(student.action_head.log_std.data, expected)

    def test_any_other_shape_mismatch_names_both_shapes(self):
        student, teacher = _make_policy(action_dim=3), _make_policy(action_dim=2)
        with pytest.raises(ValueError, match=r"\(2,\).*\(3,\)"):
            perform_surgery(student, teacher, copy_obs_stats=False)

    def test_copy_obs_normalizer(self):
        student = _make_policy()
        teacher = _make_policy()

        norm_s = RunningNormDict({"obs": (6,)}, clip=5.0)
        norm_t = RunningNormDict({"obs": (6,)}, clip=5.0)
        # Set teacher normalizer to non-trivial values
        norm_t.norms["obs"].mean.fill_(1.0)
        norm_t.norms["obs"].var.fill_(2.0)

        student.set_obs_normalizer(norm_s)
        teacher.set_obs_normalizer(norm_t)

        perform_surgery(student, teacher, copy_obs_stats=True, copy_sigma=False)
        assert torch.allclose(
            student.obs_normalizer.norms["obs"].mean,
            teacher.obs_normalizer.norms["obs"].mean)

    @pytest.mark.parametrize("obs_slices", [None, {"obs": None}])
    def test_an_obs_stat_copy_into_a_student_without_an_obs_normalizer_is_refused(self, obs_slices):
        """A requested copy with nowhere to land would be a silent no-op (the dex_scale learner
        ran its surgery before the student had a normalizer)."""
        with pytest.raises(ValueError, match="no obs normalizer"):
            perform_surgery(_make_policy(), _make_policy(), copy_sigma=False, obs_slices=obs_slices,
                            teacher_roles={})

    def test_a_value_stat_copy_into_a_student_without_a_value_normalizer_is_refused(self):
        teacher = _make_policy()
        teacher.set_value_normalizer(RunningNorm((1,)))
        with pytest.raises(ValueError, match="no value normalizer"):
            perform_surgery(_make_policy(), teacher, copy_obs_stats=False, copy_sigma=False,
                            copy_value_stats=True)

    def test_state_dict_path_copies_sigma(self):
        """perform_surgery must accept a raw state_dict (not a Policy).
        Used by dex_scale's distributed learner to avoid building the
        full teacher policy when only the normalizer/sigma surgery is
        needed."""
        student = _make_policy()
        teacher = _make_policy()
        teacher.action_head.log_std.data.fill_(0.5)
        student.action_head.log_std.data.fill_(0.0)

        teacher_sd = teacher.state_dict()
        # No teacher Policy object passed — just the state_dict.
        perform_surgery(student, teacher_sd,
                        copy_obs_stats=False, copy_sigma=True)
        assert torch.allclose(student.action_head.log_std.data,
                              torch.full_like(student.action_head.log_std.data, 0.5))

    def test_state_dict_path_copies_obs_normalizer(self):
        student = _make_policy()
        teacher = _make_policy()

        norm_s = RunningNormDict({"obs": (6,)}, clip=5.0)
        norm_t = RunningNormDict({"obs": (6,)}, clip=5.0)
        norm_t.norms["obs"].mean.fill_(1.0)
        norm_t.norms["obs"].var.fill_(2.0)

        student.set_obs_normalizer(norm_s)
        teacher.set_obs_normalizer(norm_t)

        teacher_sd = teacher.state_dict()
        perform_surgery(student, teacher_sd,
                        copy_obs_stats=True, copy_sigma=False)
        assert torch.allclose(
            student.obs_normalizer.norms["obs"].mean,
            torch.ones_like(student.obs_normalizer.norms["obs"].mean))

    def test_state_dict_path_accepts_full_checkpoint(self):
        """A full checkpoint (``{'policy': sd, 'optimizer': ...}``) should
        be unwrapped — caller doesn't have to know which slice to pass."""
        student = _make_policy()
        teacher = _make_policy()
        teacher.action_head.log_std.data.fill_(0.5)
        student.action_head.log_std.data.fill_(0.0)

        ckpt = {
            "policy": teacher.state_dict(),
            "optimizer": {"state": {}},  # ignored
            "update": 100,
        }
        perform_surgery(student, ckpt, copy_obs_stats=False, copy_sigma=True)
        assert torch.allclose(student.action_head.log_std.data,
                              torch.full_like(student.action_head.log_std.data, 0.5))

    def test_state_dict_path_rejects_garbage_input(self):
        student = _make_policy()
        import pytest
        with pytest.raises(TypeError, match="must be a Policy"):
            perform_surgery(student, "not a Policy or state_dict")

    @pytest.mark.parametrize("as_state_dict", [False, True])
    def test_a_channel_whose_moments_do_not_fit_is_refused_not_seeded_by_its_count(
            self, as_state_dict):
        """A teacher channel with the student's name but another width: its count alone would
        anchor the student's fresh mean 0 / var 1 against adaptation, so a channel is copied
        whole or the surgery refuses, before any channel is written."""
        student, teacher = _make_policy(), _make_policy()
        student.set_obs_normalizer(RunningNormDict({"obs": (5,), "aux": (2,)}))
        norm_t = RunningNormDict({"obs": (8,), "aux": (2,)})
        norm_t.norms["obs"].count.fill_(1e6)
        norm_t.norms["aux"].mean.fill_(3.0)
        teacher.set_obs_normalizer(norm_t)
        source = teacher.state_dict() if as_state_dict else teacher
        with pytest.raises(ValueError, match=r"'norms\.obs'.*\(8,\).*\(5,\)"):
            perform_surgery(student, source, copy_obs_stats=True, copy_sigma=False)
        norms = student.obs_normalizer.norms
        assert float(norms["obs"].count) == 1.0 and float(norms["aux"].mean[0]) == 0.0

    @pytest.mark.parametrize("as_state_dict", [False, True])
    def test_a_channel_the_teacher_does_not_normalize_is_refused(self, as_state_dict):
        """A normalized student channel with no teacher channel of its name would start from
        fresh statistics while the others take the teacher's; the surgery names it, the teacher's
        channels and the declaration that maps it, before any channel is written."""
        student, teacher = _make_policy(), _make_policy()
        student.set_obs_normalizer(RunningNormDict({"obs": (6,), "img": (3,)}))
        norm_t = RunningNormDict({"obs": (6,), "proprio": (4,)})
        norm_t.norms["obs"].count.fill_(50.0)
        teacher.set_obs_normalizer(norm_t)
        with pytest.raises(ValueError, match=r"\['img'\].*\['obs', 'proprio'\].*teacher_obs_slices"):
            perform_surgery(student, teacher.state_dict() if as_state_dict else teacher,
                            copy_obs_stats=True, copy_sigma=False)
        assert float(student.obs_normalizer.norms["obs"].count) == 1.0

    @pytest.mark.parametrize("as_state_dict", [False, True])
    @pytest.mark.parametrize("teacher_norm", [None, "every_key_ignored"])
    def test_a_teacher_without_obs_statistics_leaves_every_channel_its_own(
            self, as_state_dict, teacher_norm):
        """No channel is seeded, so none sits on another scale than its neighbours: a teacher
        without an obs normalizer and one whose normalizer ignores every key alike."""
        student, teacher = _make_policy(), _make_policy()
        student.set_obs_normalizer(RunningNormDict({"obs": (6,), "img": (3,)}))
        if teacher_norm == "every_key_ignored":
            teacher.set_obs_normalizer(RunningNormDict({"obs": (6,)}, ignore_keys=["obs"]))
        perform_surgery(student, teacher.state_dict() if as_state_dict else teacher,
                        copy_obs_stats=True, copy_sigma=False)
        norms = student.obs_normalizer.norms
        assert all(float(norms[k].count) == 1.0 for k in ("obs", "img"))

    @pytest.mark.parametrize("as_state_dict", [False, True])
    def test_a_channel_the_env_declares_without_teacher_columns_keeps_its_own_statistics(
            self, as_state_dict):
        student, teacher = _make_policy(), _make_policy()
        student.set_obs_normalizer(RunningNormDict({"obs": (6,), "img": (3,)}))
        norm_t = RunningNormDict({"obs": (6,)})
        norm_t.norms["obs"].mean.fill_(1.0)
        norm_t.norms["obs"].count.fill_(50.0)
        teacher.set_obs_normalizer(norm_t)
        perform_surgery(student, teacher.state_dict() if as_state_dict else teacher,
                        copy_obs_stats=True, copy_sigma=False,
                        obs_slices={"obs": ["obs", 0, 6], "img": None}, teacher_roles={})
        norms = student.obs_normalizer.norms
        assert torch.equal(norms["obs"].mean, norm_t.norms["obs"].mean)
        assert float(norms["obs"].count) == 50.0 and float(norms["obs"]._synced_n) == 50.0
        assert float(norms["img"].mean.abs().max()) == 0.0 and float(norms["img"].count) == 1.0


# ==================================================================
# Obs-normalizer surgery from a packed teacher input
# ==================================================================

class TestSurgeryFromATeacherPack:
    """A teacher that normalizes one packed input (a ``policy`` pack) shares no
    normalizer key with a per-channel student; ``obs_slices`` (the env's
    ``teacher_obs_slices``) names each student channel's columns of the pack, and the student
    takes those columns' mean and var and the pack's count."""

    SLICES = {"a": ["teacher", 0, 3], "b": ["teacher", 5, 9]}
    ROLES = {"teacher": "policy"}

    def _pair(self, as_state_dict, student_keys=("a", "b")):
        widths = {"a": 3, "b": 4, "c": 2}
        student, teacher = _make_policy(), _make_policy()
        student.set_obs_normalizer(RunningNormDict({k: (widths[k],) for k in student_keys}))
        norm_t = RunningNormDict({"policy": (10,)})
        norm_t.norms["policy"].mean.copy_(torch.arange(10, dtype=torch.float64))
        norm_t.norms["policy"].var.copy_(torch.arange(10, dtype=torch.float64) + 0.5)
        norm_t.norms["policy"].count.fill_(1234.0)
        teacher.set_obs_normalizer(norm_t)
        return student, (teacher.state_dict() if as_state_dict else teacher), norm_t.norms["policy"]

    @pytest.mark.parametrize("as_state_dict", [False, True])
    def test_each_channel_takes_its_columns_and_the_count(self, as_state_dict):
        student, teacher, pack = self._pair(as_state_dict)
        perform_surgery(student, teacher, copy_sigma=False,
                        obs_slices=self.SLICES, teacher_roles=self.ROLES)
        norms = student.obs_normalizer.norms
        for key, (_, start, stop) in self.SLICES.items():
            assert torch.equal(norms[key].mean, pack.mean[start:stop])
            assert torch.equal(norms[key].var, pack.var[start:stop])
            assert torch.equal(norms[key].count, pack.count)
            # loaded, not written in place: the cross-rank merge snapshot starts at the copy
            assert torch.equal(norms[key]._synced_n, pack.count)

    def test_a_channel_declared_without_columns_keeps_its_own_statistics(self):
        student, teacher, pack = self._pair(False)
        fresh = {k: v.clone() for k, v in student.obs_normalizer.norms["b"].state_dict().items()}
        perform_surgery(student, teacher, copy_sigma=False,
                        obs_slices={**self.SLICES, "b": None}, teacher_roles=self.ROLES)
        norms = student.obs_normalizer.norms
        assert torch.equal(norms["a"].mean, pack.mean[0:3])
        assert all(torch.equal(v, fresh[k]) for k, v in norms["b"].state_dict().items())

    def test_an_unmapped_role_names_the_teachers_own_key(self):
        student, teacher, pack = self._pair(False)
        slices = {"a": ["policy", 0, 3], "b": ["policy", 5, 9]}
        perform_surgery(student, teacher, copy_sigma=False, obs_slices=slices, teacher_roles={})
        assert torch.equal(student.obs_normalizer.norms["b"].mean, pack.mean[5:9])

    def test_a_student_channel_without_a_slice_is_refused(self):
        student, teacher, _ = self._pair(False, student_keys=("a", "b", "c"))
        with pytest.raises(ValueError, match=r"\['c'\]"):
            perform_surgery(student, teacher, copy_sigma=False,
                            obs_slices=self.SLICES, teacher_roles=self.ROLES)

    def test_a_slice_for_a_channel_the_student_does_not_normalize_is_refused(self):
        student, teacher, _ = self._pair(False, student_keys=("a",))
        with pytest.raises(ValueError, match=r"\['b'\]"):
            perform_surgery(student, teacher, copy_sigma=False,
                            obs_slices=self.SLICES, teacher_roles=self.ROLES)

    @pytest.mark.parametrize("span, match", [([5, 8], r"'b'.*\(3,\).*\(4,\)"),
                                             ([7, 11], r"'b'.*\[7, 11\].*\(10,\)")])
    def test_a_span_of_the_wrong_width_or_outside_the_pack_is_refused(self, span, match):
        student, teacher, _ = self._pair(False)
        slices = {**self.SLICES, "b": ["teacher", *span]}
        with pytest.raises(ValueError, match=match):
            perform_surgery(student, teacher, copy_sigma=False,
                            obs_slices=slices, teacher_roles=self.ROLES)

    def test_a_pack_the_teacher_does_not_normalize_is_refused(self):
        student, teacher, _ = self._pair(False)
        with pytest.raises(ValueError, match=r"'teacher'.*\['policy'\]"):
            perform_surgery(student, teacher, copy_sigma=False, obs_slices=self.SLICES,
                            teacher_roles={})

    def test_slices_without_teacher_roles_are_refused(self):
        """The roles map is read strictly: slices without it would read every role as the
        teacher's own key."""
        student, teacher, _ = self._pair(False)
        with pytest.raises(ValueError, match="teacher_roles"):
            perform_surgery(student, teacher, copy_sigma=False, obs_slices=self.SLICES)

    def test_a_teacher_without_an_obs_normalizer_is_refused(self):
        student, _, _ = self._pair(False)
        with pytest.raises(ValueError, match="no obs normalizer"):
            perform_surgery(student, _make_policy(), copy_sigma=False,
                            obs_slices=self.SLICES, teacher_roles=self.ROLES)


# ==================================================================
# DAggerRolloutPolicy teacher role rename
# ==================================================================

class TestDAggerRolloutPolicyTeacherRoles:

    def test_env_roles_feed_the_teacher_under_the_declared_spec_names(self):
        """A teacher trained on "obs" fed from the env's "teacher" role: the declared role map is
        validated once, when the policy is built, and every step's teacher obs carries the spec name."""
        from dex_rl.algos.dagger.rollout_policy import DAggerRolloutPolicy
        student = _make_policy(obs_keys=("policy",))
        teacher = _make_teacher()
        assert teacher.obs_keys == ["obs"]
        rp = DAggerRolloutPolicy(policy=student, teacher_policy=teacher, teacher_obs_keys=["teacher"],
                                 teacher_roles={"teacher": "obs"})
        assert rp._teacher_roles == {"teacher": "obs"}
        obs = {"policy": torch.randn(4, 6), "teacher": torch.randn(4, 6)}
        teacher_obs = rp._build_teacher_obs(obs)
        assert list(teacher_obs) == ["obs"] and torch.equal(teacher_obs["obs"], obs["teacher"])
        record = rp.act(obs)
        assert record.action.shape == (4, 2) and "teacher_loc" in record.extras

    def test_a_role_without_a_teacher_spec_is_refused_at_construction(self):
        """An env role the teacher reads under no spec name and no map for it: refused before any
        step (and so before a simulator boots), not on the first observation."""
        from dex_rl.algos.dagger.rollout_policy import DAggerRolloutPolicy
        student = _make_policy(obs_keys=("policy",))
        with pytest.raises(ValueError, match="bind to no obs spec"):
            DAggerRolloutPolicy(policy=student, teacher_policy=_make_teacher(),
                                teacher_obs_keys=["teacher", "context"])
        with pytest.raises(ValueError, match="not in obs_groups"):
            DAggerRolloutPolicy(policy=student, teacher_policy=_make_teacher(),
                                teacher_obs_keys=["obs"], teacher_roles={"teacher": "obs"})

    def test_matching_role_names_need_no_map(self):
        from dex_rl.algos.dagger.rollout_policy import DAggerRolloutPolicy
        rp = DAggerRolloutPolicy(policy=_make_policy(), teacher_policy=_make_teacher(), teacher_obs_keys=["obs"])
        assert rp._teacher_roles == {"obs": "obs"}
        obs = {"obs": torch.randn(4, 6), "extra": torch.randn(4, 1)}
        assert list(rp._build_teacher_obs(obs)) == ["obs"]


# ==================================================================
# DAggerRolloutPolicy with masks tests
# ==================================================================

class TestDAggerRolloutPolicyMasks:

    def test_mask_passing(self):
        """Masks routed through observe_step land in _last_masks for the transform."""
        from dex_rl.algos.dagger.rollout_policy import DAggerRolloutPolicy

        class _Transform:
            def __call__(self, obs, masks=None):
                return obs

            def reset(self, dones):
                pass

        student = _make_policy()
        teacher = _make_teacher()
        rp = DAggerRolloutPolicy(
            policy=student, teacher_policy=teacher, obs_transform=_Transform())
        info = {"aux_info": {"mask_obs": torch.ones(4, 1, 8, 8)}}
        rp.observe_step(info)
        assert rp._last_masks is not None
        assert "mask_obs" in rp._last_masks
        # Also verify the policy declares its consumption contract.
        assert rp.is_observed_aux_key("mask_obs") is True
        assert rp.is_observed_aux_key("teacher_loc") is False

    def test_act_without_masks_no_crash(self):
        """act() should work fine when no masks are set."""
        from dex_rl.algos.dagger.rollout_policy import DAggerRolloutPolicy
        student = _make_policy()
        teacher = _make_teacher()
        rp = DAggerRolloutPolicy(
            policy=student, teacher_policy=teacher)
        obs = {"obs": torch.randn(4, 6)}
        record = rp.act(obs)
        assert record.action.shape == (4, 2)
        assert "teacher_loc" in record.extras


# ==================================================================
# Auxiliary head integration tests
# ==================================================================

class TestBCAuxHeads:

    def _make_aux_policy(self, obs_dim=6, action_dim=2):
        from tests.fixtures import make_policy_with_aux
        return make_policy_with_aux(obs_dim, action_dim, hidden_dims=[16],
                                    pred_key="pred_object_pos")

    def test_aux_buffer_slot_created_on_first_write(self):
        """aux_ slots are created lazily on first add_timestep, not upfront."""
        import torch
        student = self._make_aux_policy()
        buffer = SlotBuffer(horizon=4, slots_per_round=4, device="cpu")
        cfg = {
            "obs_shape": (6,), "action_shape": (2,),
            "num_envs": 4, "device": "cpu",
            "minibatch_size": 16, "num_epochs": 1,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            "aux_specs": [{"prediction_key": "pred_object_pos", "target_key": "aux_object_pos", "loss_type": "l2", "loss_coef": 10.0, "normalize": False}],
        }
        from dex_rl.algos.losses import AuxLossConfig
        _raw = cfg.pop("aux_specs", None)
        aux_spec = [AuxLossConfig(**e) for e in _raw] if _raw else None
        algo = DAgger(student, buffer, cfg, aux_spec=aux_spec)
        assert "aux_object_pos" in buffer.declared_keys  # pre-declared from predict_bus_specs
        handle = buffer.begin_rollout(policy_version=0)
        buffer.add_timestep(
            handle,
            obs=torch.zeros(4, 6),
            action=torch.zeros(4, 2),
            log_prob=torch.zeros(4),
            value=torch.zeros(4),
            reward=torch.zeros(4),
            done=torch.zeros(4, dtype=torch.bool),
            truncated=torch.zeros(4),
            loc=torch.zeros(4, 2),
            scale=torch.zeros(4, 2),
            teacher_loc=torch.zeros(4, 2),
            teacher_scale=torch.zeros(4, 2),
            aux_object_pos=torch.zeros(4, 3),
            aux_valid_mask=torch.ones(4, dtype=torch.bool),
        )

    def test_bc_with_aux_loss(self):
        """DAgger registers AuxLoss when aux_prediction_losses is set."""
        student = self._make_aux_policy()
        buffer = SlotBuffer(horizon=4, slots_per_round=4, device="cpu")
        cfg = {
            "obs_shape": (6,), "action_shape": (2,),
            "num_envs": 4, "device": "cpu",
            "minibatch_size": 16, "num_epochs": 1,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            "aux_specs": [{"prediction_key": "pred_object_pos", "target_key": "aux_object_pos", "loss_type": "l2", "loss_coef": 10.0, "normalize": False}],
        }
        from dex_rl.algos.losses import AuxLossConfig
        _raw = cfg.pop("aux_specs", None)
        aux_spec = [AuxLossConfig(**e) for e in _raw] if _raw else None
        algo = DAgger(student, buffer, cfg, aux_spec=aux_spec)
        names = list(algo.losses._losses.keys())
        assert any("aux_" in n for n in names), f"No aux loss in {names}"
        assert "bc_loss" in names


# ==================================================================
# DAgger with recurrent (LSTM) student — guards the regression where
# DAgger's minibatch loop transposed _rnn_* initials and
# Algorithm._set_policy_rnn_state permuted them again. The double
# transpose put the LSTM hidden in (B, layers, U) order; the
# done-mask broadcast then exploded the shape into (B, B, U) and
# nn.LSTM raised "Expected hidden[0] size (1, B, U), got [B, B, U]".
# ==================================================================


class _ProbeEnv:
    """Vec-env that forces dones on a known step so the LSTM block
    actually takes the boundary-zero path during the update forward."""

    def __init__(self, num_envs, obs_dim, action_dim, done_after=2):
        self.num_envs    = num_envs
        self.obs_dim     = obs_dim
        self.action_dim  = action_dim
        self.done_after  = done_after
        self._steps      = None
        self.observation_space = None
        self.action_space      = None

    def reset(self):
        self._steps = torch.zeros(self.num_envs, dtype=torch.long)
        return {"obs": torch.randn(self.num_envs, self.obs_dim)}, {}

    def step(self, action):
        reward = torch.randn(self.num_envs)
        self._steps += 1
        terminated = (self._steps >= self.done_after)
        if terminated.any():
            self._steps[terminated] = 0
        return ({"obs": torch.randn(self.num_envs, self.obs_dim)},
                reward, terminated,
                torch.zeros(self.num_envs, dtype=torch.bool), {})

    def close(self):
        pass


def _make_lstm_dagger(*, num_envs=4, obs_dim=6, action_dim=2,
                      horizon=4, seq_length=1, lstm_units=8,
                      actor_coef=0.0, **cfg_extra):
    """LSTM student + LSTM teacher DAgger wired with a fresh buffer.

    Defaults match the dextrah distill yaml (seq_length=1, single
    horizon, pure BC) but accept overrides so the seq-mode path is
    also exercised.
    """
    from tests.fixtures import make_lstm_policy
    student = make_lstm_policy(obs_dim, action_dim, num_envs=num_envs,
                               lstm_units=lstm_units, mlp_units=[8],
                               layer_norm=False)
    teacher = make_lstm_policy(obs_dim, action_dim, num_envs=num_envs,
                               lstm_units=lstm_units, mlp_units=[8],
                               layer_norm=False)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs,
                            device="cpu")
    cfg = {
        "obs_shape":   (obs_dim,),
        "action_shape": (action_dim,),
        "num_envs":    num_envs,
        "device":      "cpu",
        "minibatch_size":  num_envs * horizon,
        "num_epochs":  1,
        "actor_coef":  actor_coef,
        "seq_length":  seq_length,
        "optimizer":   {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    cfg.update(cfg_extra)
    algo = DAgger(student, buffer, cfg, teacher_policy=teacher)
    env = _ProbeEnv(num_envs=num_envs, obs_dim=obs_dim,
                    action_dim=action_dim, done_after=max(horizon // 2, 1))
    collector = LocalCollector(
        env, policy=algo.rollout_policy, buffer=buffer,
        rollout_horizon=horizon, num_envs=num_envs,
        seq_length=seq_length)
    return algo, student, buffer, collector


class TestDAggerRecurrent:

    def test_lstm_update_with_dones_flat_mode_does_not_crash(self):
        """The exact path that crashed in dextrah distillation:
        seq_length=1, LSTM student, dones fire during the horizon →
        learner-side forward through ``_set_policy_rnn_state`` →
        the LSTM block's done masking. With the double-transpose
        bug, ``nn.LSTM`` raises
        ``Expected hidden[0] size (1, B, U), got [B, B, U]``.
        """
        torch.manual_seed(0)
        algo, _, _, collector = _make_lstm_dagger(seq_length=1, horizon=4)
        it = iter(collector)
        next(it)
        logs = algo.update()
        assert "bc_loss" in logs
        assert torch.isfinite(torch.tensor(logs["bc_loss"]))

    def test_lstm_update_with_dones_seq_mode_does_not_crash(self):
        """Seq-mode (BPTT) path — windowed ``_rnn_*`` initials follow a
        different reshape than flat mode, exercise it explicitly so
        the regression cannot sneak in via the windowed branch."""
        torch.manual_seed(0)
        algo, _, _, collector = _make_lstm_dagger(
            seq_length=2, horizon=4, num_envs=4)
        it = iter(collector)
        next(it)
        logs = algo.update()
        assert "bc_loss" in logs
        assert torch.isfinite(torch.tensor(logs["bc_loss"]))

    def test_set_policy_rnn_state_receives_batch_first_initials(self):
        """Shape contract on the iter→set_policy_rnn_state handoff.

        The batch passed into ``_set_policy_rnn_state`` must be
        batch-first ``(mb_size, layers, U)`` — that function does the
        single cuDNN ``permute(1, 0, 2)`` to get to ``(layers, B, U)``.
        Any caller that pre-transposes here cancels the permute and
        re-introduces the broadcast-explosion bug.
        """
        torch.manual_seed(0)
        algo, student, _, collector = _make_lstm_dagger(seq_length=1)
        it = iter(collector)
        next(it)

        captured: list = []
        original = algo._set_policy_rnn_state
        def _spy(batch):
            for k, v in batch.items():
                if k.startswith("_rnn_"):
                    captured.append((k, tuple(v.shape)))
            return original(batch)
        algo._set_policy_rnn_state = _spy
        try:
            algo.update()
        finally:
            algo._set_policy_rnn_state = original

        assert captured, "no _rnn_* keys reached _set_policy_rnn_state"
        # Resolve the LSTM block's true (layers, U) so the assertion
        # below isn't a tautology.
        lstm_block = student.blocks["encoder"]
        layers     = lstm_block._lstm_layers
        units      = lstm_block._lstm_units
        for name, shape in captured:
            assert len(shape) == 3, f"{name}: expected 3-D, got {shape}"
            mb, dim1, dim2 = shape
            assert dim1 == layers and dim2 == units, (
                f"{name}: batch entry must be (mb, layers={layers}, "
                f"units={units}); got {shape}. A pre-transpose to "
                f"(layers, mb, U) — like the dagger v3.1 regression — "
                f"would put {layers} in dim 0 here.")

    def test_critic_with_lstm_update_does_not_crash(self):
        """DAgger + LSTM critic forward through ``critic.update``.

        Pins the critic path: ``Critic.gather_minibatch`` over
        ``rnn_initials`` then ``set_state`` directly. critic
        uses a different state-set route than the policy LSTM, so a
        regression in either path is caught independently.
        """
        from tests.fixtures import make_lstm_policy, make_lstm_critic
        torch.manual_seed(0)
        num_envs, obs_dim, critic_dim, action_dim, horizon = 4, 6, 5, 2, 4
        student = make_lstm_policy(obs_dim, action_dim, num_envs=num_envs,
                                    lstm_units=8, mlp_units=[8],
                                    layer_norm=False)
        teacher = make_lstm_policy(obs_dim, action_dim, num_envs=num_envs,
                                    lstm_units=8, mlp_units=[8],
                                    layer_norm=False)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        cv = make_lstm_critic(critic_dim, num_envs=num_envs,
                                    lstm_units=8)
        buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs,
                                 device="cpu")
        cfg = {
            "obs_shape":         (obs_dim,),
            "action_shape":      (action_dim,),
            "critic_obs_shape":  (critic_dim,),
            "num_envs":          num_envs,
            "device":            "cpu",
            "minibatch_size":        num_envs * horizon,
            "num_epochs":        1,
            "actor_coef":        1.0,  # turns on PPO surrogate + GAE
            "optimizer":         {"type": "torch.optim.Adam", "lr": 3e-4},
        }
        cv_cfg = {
            "minibatch_size": num_envs * horizon,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [critic_dim],
                                         "dtype": "float32"}},
        }
        algo = DAgger(student, buffer, cfg, teacher_policy=teacher,
                      critic=cv, critic_cfg=cv_cfg)

        env = _ProbeEnv(num_envs=num_envs, obs_dim=obs_dim,
                        action_dim=action_dim, done_after=2)
        # Inject critic_obs via the env stash so LocalCollector picks it up.
        env.critic_obs = torch.randn(num_envs, critic_dim)
        original_step = env.step
        def _step_with_critic(action):
            out = original_step(action)
            env.critic_obs = torch.randn(num_envs, critic_dim)
            return out
        env.step = _step_with_critic

        collector = LocalCollector(
            env, policy=algo.rollout_policy, buffer=buffer,
            rollout_horizon=horizon, num_envs=num_envs, seq_length=1)
        it = iter(collector)
        next(it)
        logs = algo.update()
        assert "bc_loss" in logs
        assert "critic_loss" in logs
        assert torch.isfinite(torch.tensor(logs["bc_loss"]))
        assert torch.isfinite(torch.tensor(logs["critic_loss"]))


# ==================================================================
# RolloutPolicy.act: value_normalizer.denormalize must run inside
# the no_grad / inference_mode context — otherwise a future
# variant of denormalize that touches running stats would mutate
# state on every rollout step.
# ==================================================================


# ==================================================================
# BC+RL parity tests — DAgger with ``actor_coef > 0`` must emit the
# same PPO machinery (kl, training diagnostics, optional update_start
# cache, kl_threshold LR adaptation) that PPO itself does. Pre-port
# DAgger silently dropped all of these, so even though BC+PPO mode
# "worked", the surrogate ratio in epochs 1+ used stale rollout-time
# logp and there was no KL clipping to catch divergence.
# ==================================================================


def _make_bc_rl_algo(*, actor_coef=1.0, num_epochs=2, minibatch_size=8,
                     kl_threshold=None, schedule_type="legacy"):
    """BC+RL DAgger with a small feed-forward policy + teacher.

    Defaults match the smallest config that exercises the PPO branch
    (``num_epochs > 1``) and KL-adaptive LR (``kl_threshold`` set).
    Caller picks which extras to enable per test.
    """
    torch.manual_seed(0)
    N, T, obs_dim, act_dim = 4, 4, 6, 2
    teacher = _make_teacher(obs_dim, act_dim)
    algo, _, buffer = _make_bc(
        obs_dim, act_dim, N, T,
        actor_coef=actor_coef,
        teacher=teacher,
        num_epochs=num_epochs,
        minibatch_size=minibatch_size,
        kl_threshold=kl_threshold,
        schedule_type=schedule_type,
        lr_min=1e-7, lr_max=1e-2,
    )
    env = SimpleEnv(num_envs=N, obs_dim=obs_dim, action_dim=act_dim)
    collector = LocalCollector(
        env, policy=algo.rollout_policy, buffer=buffer,
        rollout_horizon=T, num_envs=N)
    return algo, collector


class TestDAggerBCRLParity:

    def test_bc_rl_emits_training_diagnostics(self):
        """BC+PPO mode must log clip_frac / approx_kl / value_mse /
        explained_variance / old_approx_kl, the same set PPO emits.
        Pre-port DAgger emitted none of these."""
        algo, collector = _make_bc_rl_algo(actor_coef=1.0, num_epochs=1)
        it = iter(collector)
        next(it)
        logs = algo.update()
        for k in ("clip_frac", "approx_kl", "old_approx_kl",
                  "value_mse", "explained_variance", "kl", "lr"):
            assert k in logs, f"BC+RL update missing diagnostic: {k}"
            assert torch.isfinite(torch.tensor(logs[k])), \
                f"BC+RL {k} not finite: {logs[k]}"

    def test_pure_bc_skips_ppo_diagnostics(self):
        """Pure BC (``actor_coef=0``) must NOT emit the PPO-only
        diagnostics — they're computed from a clip-surrogate ratio
        that doesn't exist in pure BC. Logging a meaningless zero
        would clutter wandb."""
        algo, collector = _make_bc_rl_algo(actor_coef=0.0, num_epochs=1)
        it = iter(collector)
        next(it)
        logs = algo.update()
        for k in ("clip_frac", "approx_kl", "old_approx_kl",
                  "value_mse", "explained_variance", "kl"):
            assert k not in logs, (
                f"Pure-BC update should not emit PPO diagnostic {k}; "
                f"got {logs.get(k)}")

    def test_kl_threshold_adapts_lr(self):
        """Setting ``kl_threshold`` makes the LR scheduler react to
        the per-mb KL — across enough minibatches the LR must move
        away from ``lr_initial``. Pre-port DAgger ignored
        ``kl_threshold`` entirely so LR was frozen."""
        algo, collector = _make_bc_rl_algo(
            actor_coef=1.0, num_epochs=4, minibatch_size=4,
            # Tiny threshold so the KL crosses it most minibatches —
            # we only need to prove the call site fires, not that
            # any specific direction is taken.
            kl_threshold=1e-6,
        )
        lr_before = algo.lr_scheduler.get_last_lr()
        it = iter(collector)
        # Drive a few updates so the LR has chances to move.
        for _ in range(3):
            next(it)
            algo.update()
        assert algo.lr_scheduler.get_last_lr() != lr_before, (
            "LR did not adapt despite kl_threshold being set — "
            "`legacy` schedule should call lr_scheduler.step(kl) every "
            "minibatch.")

    def test_kl_threshold_standard_schedule_adapts_lr(self):
        """``schedule_type='standard'`` adapts once per epoch on the
        epoch-mean KL. Mirrors PPO's standard branch."""
        algo, collector = _make_bc_rl_algo(
            actor_coef=1.0, num_epochs=4, minibatch_size=4,
            kl_threshold=1e-6, schedule_type="standard",
        )
        lr_before = algo.lr_scheduler.get_last_lr()
        it = iter(collector)
        for _ in range(3):
            next(it)
            algo.update()
        assert algo.lr_scheduler.get_last_lr() != lr_before, (
            "LR did not adapt under schedule_type='standard' — the "
            "epoch-end adapt branch never fired.")


def test_rollout_policy_value_denormalize_no_grad():
    from dex_rl.core.rollout_policy import RolloutPolicy
    from dex_rl.utils.running_norm import RunningNorm
    student = _make_policy()
    student.set_value_normalizer(RunningNorm((1,), clip=5.0, initial_count=1.0))
    rp = RolloutPolicy(policy=student)
    obs = {"obs": torch.randn(4, 6)}
    record = rp.act(obs)
    # The returned value tensor must not carry a grad fn — denormalize
    # ran under no_grad/inference_mode, so requires_grad=False end-to-end.
    assert not record.value.requires_grad, (
        "RolloutPolicy.act produced a value tensor with grad — "
        "value_normalizer.denormalize leaked outside the no_grad context.")


# ==================================================================
# DDP regression: pure-BC + value_head dangling → DDP must not raise
# "Expected to have finished reduction in the prior iteration" on
# iter 2. The fix: ``distributed_config`` returns
# ``DistributedConfig(static_graph=True)`` for the policy attr even
# when no warmup schedule is set, so DDP discovers the unused
# value_head params on iter 1 and caches that set forever.
# ==================================================================


def _dagger_pure_bc_ddp_worker(rank: int, world_size: int, init_file: str,
                                result_q) -> None:
    import os
    import torch.distributed as dist
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    try:
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=world_size,
        )
        from dex_rl.utils.distributed import DistributedContext
        from tests.fixtures import make_policy
        from dex_rl.algos.dagger import DAgger
        from dex_rl.buffers import SlotBuffer
        from dex_rl.collectors.local import LocalCollector

        torch.manual_seed(rank)
        N, T, obs_dim, act_dim = 4, 4, 6, 2
        student = make_policy(obs_dim, act_dim)
        teacher = make_policy(obs_dim, act_dim)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
        cfg = {
            "obs_shape":   (obs_dim,),
            "action_shape": (act_dim,),
            "num_envs":    N,
            "device":      "cpu",
            "minibatch_size":  N * T,
            "num_epochs":  1,
            "actor_coef":  0.0,  # pure BC — value_head dangles
            "optimizer":   {"type": "torch.optim.Adam", "lr": 3e-4},
        }
        # Inject a DDP-enabled context so wrap_ddp actually wraps.
        dist_ctx = DistributedContext(device="cpu", world_size=world_size,
                                       global_rank=rank)
        algo = DAgger(student, buffer, cfg,
                       teacher_policy=teacher, dist_ctx=dist_ctx)

        env = SimpleEnv(num_envs=N, obs_dim=obs_dim, action_dim=act_dim)
        collector = LocalCollector(
            env, policy=algo.rollout_policy, buffer=buffer,
            rollout_horizon=T, num_envs=N)
        it = iter(collector)
        # Three updates: catches both the iter-2 "unused parameters"
        # variant (no static_graph) AND the iter-3 "training graph
        # changed" variant (static_graph on a non-static unused set).
        # Both manifested in the dextrah distill run; the fix
        # (find_unused_parameters=True) covers both.
        next(it)
        logs1 = algo.update()
        next(it)
        logs2 = algo.update()
        next(it)
        logs3 = algo.update()
        result_q.put({"rank": rank,
                       "bc_loss_1": logs1["bc_loss"],
                       "bc_loss_2": logs2["bc_loss"],
                       "bc_loss_3": logs3["bc_loss"]})
    except Exception as e:
        import traceback
        result_q.put({"error": f"rank {rank}: {e}\n{traceback.format_exc()}"})
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def test_dagger_pure_bc_ddp_two_iters_does_not_raise():
    """Pure-BC DAgger under DDP must survive iter 2 even though
    ``value_head`` doesn't receive grad. Pre-fix this crashed with
    ``Expected to have finished reduction in the prior iteration``
    on iter 2 because ``distributed_config`` returned an empty
    :class:`DistributedConfig` (no ``static_graph``) when no warmup
    schedule was declared.
    """
    import os
    import tempfile
    import torch.multiprocessing as mp
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "rendezvous")
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [
            ctx.Process(target=_dagger_pure_bc_ddp_worker,
                         args=(rank, 2, init_file, q))
            for rank in range(2)
        ]
        for p in procs:
            p.start()
        results = [q.get(timeout=120) for _ in procs]
        for p in procs:
            p.join(timeout=10)
    errors = [r for r in results if "error" in r]
    assert not errors, "\n".join(r["error"] for r in errors)
    # Both ranks must report finite bc_loss on all three iters.
    for r in results:
        assert torch.isfinite(torch.tensor(r["bc_loss_1"])), r
        assert torch.isfinite(torch.tensor(r["bc_loss_2"])), r
        assert torch.isfinite(torch.tensor(r["bc_loss_3"])), r
    # Rank-specific teachers produce different local losses. The real update
    # path must pool BC reporting, not expose those local contributions.
    for name in ("bc_loss_1", "bc_loss_2", "bc_loss_3"):
        assert results[0][name] == pytest.approx(results[1][name])


def test_warmup_config_freezes_then_unfreezes_block():
    """algo_cfg.warmup={block: N} freezes that block until iter N, then
    unfreezes it — the backbone-finetune schedule. Guards the
    num_epochs_before_finetune_backbone → warmup migration."""
    from tests.fixtures import make_policy
    obs_dim, act_dim, N, T = 6, 2, 4, 4
    student, teacher = make_policy(obs_dim, act_dim), make_policy(obs_dim, act_dim)
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    cfg = {"obs_shape": (obs_dim,), "action_shape": (act_dim,), "num_envs": N,
           "device": "cpu", "minibatch_size": N * T, "num_epochs": 1,
           "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
           "warmup": {"encoder": 5}}
    algo = DAgger(student, buffer, cfg, teacher_policy=teacher)

    assert algo._warmup_schedule == {"encoder": 5}  # parsed to Dict[str, int]

    dcfg = algo.distributed_config("policy")
    after_by_module = {tm.module: tm.finetune_after for tm in dcfg.trainable_modules}
    enc = algo.policy.blocks["encoder"]
    assert after_by_module[enc] == 5
    assert all(a == 0 for m, a in after_by_module.items() if m is not enc)

    algo._apply_distributed_freeze(algo.policy, dcfg, iter_count=0)
    assert not any(p.requires_grad for p in enc.parameters()), "encoder must be frozen at iter 0"
    algo._apply_distributed_freeze(algo.policy, dcfg, iter_count=5)
    assert all(p.requires_grad for p in enc.parameters()), "encoder must unfreeze at iter 5"


@pytest.mark.parametrize("actor_coef, value_head_trains", [(0.0, False), (1.0, True)])
def test_warmup_value_head_trainable_only_with_ppo(actor_coef, value_head_trains):
    """Under a warmup schedule (static_graph DDP path), value_head must train
    iff PPO is on. In pure-BC it receives no grad, so leaving it trainable
    trips DDP's static_graph reducer at the unfreeze transition."""
    from tests.fixtures import make_policy
    obs_dim, act_dim, N, T = 6, 2, 4, 4
    student, teacher = make_policy(obs_dim, act_dim), make_policy(obs_dim, act_dim)
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    cfg = {"obs_shape": (obs_dim,), "action_shape": (act_dim,), "num_envs": N,
           "device": "cpu", "minibatch_size": N * T, "num_epochs": 1,
           "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
           "actor_coef": actor_coef, "warmup": {"encoder": 2}}
    algo = DAgger(student, buffer, cfg, teacher_policy=teacher)

    dcfg = algo.distributed_config("policy")
    algo._apply_distributed_freeze(algo.policy, dcfg, iter_count=10)  # past warmup
    vh = algo.policy._value_head
    grads = any(p.requires_grad for p in vh.parameters())
    assert grads is value_head_trains, f"value_head requires_grad={grads}"


# ---------------------------------------------------------------------------
# Teacher presence is a run-level fact
# ---------------------------------------------------------------------------

def test_teacher_fields_are_declared_only_when_the_run_has_a_teacher():
    with_teacher, _, _ = _make_bc()                                   # direct construction: a teacher somewhere
    names = {s.name for s in with_teacher.algo_tensor_specs()}
    assert {"teacher_loc", "teacher_scale"} <= names
    assert "bc_loss" in with_teacher.losses

    student = _make_policy()
    buffer = SlotBuffer(horizon=4, slots_per_round=4, device="cpu")
    cfg = {"obs_shape": (6,), "action_shape": (2,), "num_envs": 4, "device": "cpu",
           "minibatch_size": 16, "num_epochs": 1, "actor_coef": 0.5}
    apply_lr_cfg(cfg, {})
    without = DAgger(student, buffer, cfg, has_teacher=False)
    names = {s.name for s in without.algo_tensor_specs()}
    assert not {n for n in names if n.startswith("teacher_")}
    assert "bc_loss" not in without.losses and "policy_loss" in without.losses


def test_teacherless_pure_bc_is_refused_at_construction():
    student = _make_policy()
    buffer = SlotBuffer(horizon=4, slots_per_round=4, device="cpu")
    cfg = {"obs_shape": (6,), "action_shape": (2,), "num_envs": 4, "device": "cpu",
           "minibatch_size": 16, "num_epochs": 1, "actor_coef": 0.0}
    apply_lr_cfg(cfg, {})
    with pytest.raises(ValueError, match="nothing to train"):
        DAgger(student, buffer, cfg, has_teacher=False)


def test_setup_derives_teacher_presence_from_the_run_config():
    """dex_scale learners build with teacher=None while their rollouts own the
    teacher: teacher_ckpt on the run is what declares the fields."""
    from types import SimpleNamespace

    from dex_rl.utils.env import EnvInfo
    student = _make_policy()
    cfg = {"obs_shape": (6,), "action_shape": (2,), "num_envs": 4, "device": "cpu",
           "minibatch_size": 16, "num_epochs": 1, "actor_coef": 0.0}
    apply_lr_cfg(cfg, {})
    exp = SimpleNamespace(algo_cfg=dict(cfg), rollout_horizon=4, num_updates=1, teacher_ckpt="teacher.pt", critic=None,
                          env_info=EnvInfo())
    algo = DAgger.setup(exp=exp, policy=student, buffer=None, teacher=None)
    assert algo.has_teacher and "bc_loss" in algo.losses
    exp_none = SimpleNamespace(algo_cfg={**cfg, "actor_coef": 0.5}, rollout_horizon=4, num_updates=1, teacher_ckpt=None,
                               critic=None, env_info=EnvInfo())
    algo = DAgger.setup(exp=exp_none, policy=_make_policy(), buffer=None, teacher=None)
    assert not algo.has_teacher and "bc_loss" not in algo.losses


def test_setup_seeds_the_students_normalizer_from_the_envs_teacher_obs_slices():
    """DAgger.setup passes the env's teacher_obs_slices and algo_cfg.teacher_roles to the
    surgery: the student's channel takes its columns of the teacher's packed input."""
    from types import SimpleNamespace

    from dex_rl.utils.env import TEACHER_OBS_SLICES, EnvInfo
    teacher = _make_policy(obs_dim=10, obs_keys=("policy",))
    teacher.set_obs_normalizer(RunningNormDict({"policy": (10,)}))
    pack = teacher.obs_normalizer.norms["policy"]
    pack.mean.copy_(torch.arange(10, dtype=torch.float64))
    pack.count.fill_(99.0)
    cfg = {"obs_shape": (6,), "action_shape": (2,), "num_envs": 4, "device": "cpu",
           "minibatch_size": 16, "num_epochs": 1, "actor_coef": 0.0,
           "teacher_roles": {"teacher": "policy"}, "normalization": {"obs": {"enabled": True, "clip": 5.0}}}
    apply_lr_cfg(cfg, {})
    exp = SimpleNamespace(algo_cfg=dict(cfg), rollout_horizon=4, num_updates=1, teacher_ckpt="teacher.pt",
                          critic=None, env_info=EnvInfo(extras={TEACHER_OBS_SLICES: {"obs": ["teacher", 2, 8]}}))
    student = _make_policy()
    DAgger.setup(exp=exp, policy=student, buffer=None, teacher=teacher, teacher_obs_keys=["teacher"])
    norm = student.obs_normalizer.norms["obs"]
    assert torch.equal(norm.mean, pack.mean[2:8]) and torch.equal(norm.count, pack.count)


class TestLearnerAssemblySurgery:
    """dex_scale learners assemble with ``build_teacher=False``: no live teacher, the surgery
    reads the teacher checkpoint's state dict, and it must land in the student's normalizers,
    which only exist once ``DAgger`` has attached them."""

    SLICES = {"obs": ["teacher", 2, 8]}

    @staticmethod
    def _teacher(normalized=True, value_normalized=False):
        teacher = _make_policy(obs_dim=10, obs_keys=("policy",))
        if normalized:
            teacher.set_obs_normalizer(RunningNormDict({"policy": (10,)}))
            pack = teacher.obs_normalizer.norms["policy"]
            pack.mean.copy_(torch.arange(10, dtype=torch.float64))
            pack.var.copy_(torch.arange(10, dtype=torch.float64) + 0.5)
            pack.count.fill_(1234.0)
        if value_normalized:
            teacher.set_value_normalizer(RunningNorm((1,)))
            teacher.value_normalizer.mean.fill_(3.0)
            teacher.value_normalizer.count.fill_(77.0)
        return teacher

    @staticmethod
    def _assemble(tmp_path, state, extras, **algo_cfg):
        from types import SimpleNamespace

        from dex_rl.algos.dagger.assembly import assemble_dagger_algorithm
        from dex_rl.utils.env import EnvInfo
        from tests.fixtures import make_policy_cfg
        ckpt = tmp_path / "teacher.pth"
        torch.save({"policy": state}, ckpt)
        cfg = {"obs_shape": (6,), "action_shape": (2,), "num_envs": 4, "device": "cpu",
               "minibatch_size": 16, "num_epochs": 1, "actor_coef": 0.0,
               "teacher_roles": {"teacher": "policy"},
               "normalization": {"obs": {"enabled": True, "clip": 5.0}}, **algo_cfg}
        apply_lr_cfg(cfg, {})
        exp = SimpleNamespace(policy=make_policy_cfg(6, 2), critic=None, algo_cfg=cfg,
                              env_info=EnvInfo(extras=extras), device="cpu", num_envs=4,
                              rollout_horizon=4, num_updates=1, teacher_ckpt=str(ckpt))
        return assemble_dagger_algorithm(exp=exp, dist_ctx=None, build_teacher=False)

    def test_the_student_takes_its_columns_of_the_pack_and_the_teachers_sigma(self, tmp_path):
        from dex_rl.utils.env import TEACHER_OBS_SLICES
        teacher = self._teacher()
        teacher.action_head.log_std.data.copy_(torch.tensor([-0.3, 0.4]))
        algo = self._assemble(tmp_path, teacher.state_dict(), {TEACHER_OBS_SLICES: self.SLICES})
        norm, pack = algo.policy.obs_normalizer.norms["obs"], teacher.obs_normalizer.norms["policy"]
        assert torch.equal(norm.mean, pack.mean[2:8]) and torch.equal(norm.var, pack.var[2:8])
        assert torch.equal(norm.count, pack.count)
        assert torch.equal(algo.policy.action_head.log_std.data, teacher.action_head.log_std.data)

    def test_the_student_takes_the_teachers_value_statistics_when_both_normalize_values(
            self, tmp_path):
        from dex_rl.utils.env import TEACHER_OBS_SLICES
        teacher = self._teacher(value_normalized=True)
        algo = self._assemble(tmp_path, teacher.state_dict(), {TEACHER_OBS_SLICES: self.SLICES},
                              normalization={"obs": {"enabled": True, "clip": 5.0},
                                             "value": {"enabled": True, "mode": "running", "clip": None,
                                                       "update_from": "returns"}})
        assert torch.equal(algo.policy.value_normalizer.mean, teacher.value_normalizer.mean)
        assert torch.equal(algo.policy.value_normalizer.count, teacher.value_normalizer.count)

    def test_slices_with_obs_normalization_disabled_build_a_student_without_a_normalizer(
            self, tmp_path):
        """A config that disables obs normalization requests no obs-stat copy, so the env's
        declared slices are not a misconfiguration there."""
        from dex_rl.utils.env import TEACHER_OBS_SLICES
        algo = self._assemble(tmp_path, self._teacher().state_dict(), {TEACHER_OBS_SLICES: self.SLICES},
                              normalization={"obs": {"enabled": False}})
        assert algo.policy.obs_normalizer is None

    def test_perform_surgery_false_loads_no_teacher_checkpoint(self, tmp_path, monkeypatch):
        """One gate, in ``DAgger``: a learner that opts out never reads the checkpoint."""
        from dex_rl.algos.dagger import assembly
        from dex_rl.utils.env import TEACHER_OBS_SLICES
        loads = []
        monkeypatch.setattr(assembly.torch, "load", lambda *a, **k: loads.append(a))
        algo = self._assemble(tmp_path, self._teacher().state_dict(), {TEACHER_OBS_SLICES: self.SLICES},
                              perform_surgery=False)
        assert loads == [] and float(algo.policy.obs_normalizer.norms["obs"].count) == 1.0

    def test_slices_against_a_teacher_without_an_obs_normalizer_are_refused(self, tmp_path):
        from dex_rl.utils.env import TEACHER_OBS_SLICES
        with pytest.raises(ValueError, match="no obs normalizer"):
            self._assemble(
                tmp_path,
                self._teacher(normalized=False).state_dict(),
                {TEACHER_OBS_SLICES: self.SLICES},
            )


IMG = (3, 8, 8)

STUDENT = {"image": IMG, "proprio": (6,), "context": (5,)}

ROLES = {**STUDENT, "critic": (17,), "teacher": (13,)}


N = 2


def test_teacher_roles_are_declared_and_validated_by_name():
    specs = ["policy", "context"]
    # roles already named like the saved specs need no map, in any order
    assert resolve_teacher_roles({}, ["policy", "context"], specs) == {
        "policy": "policy",
        "context": "context",
    }
    assert resolve_teacher_roles({}, ["context", "policy"], specs) == {
        "context": "context",
        "policy": "policy",
    }
    assert resolve_teacher_roles({"teacher": "obs"}, ["teacher"], ["obs"]) == {"teacher": "obs"}
    assert resolve_teacher_roles({"teacher": "policy"}, ["teacher", "context"], specs) == {
        "teacher": "policy",
        "context": "context",
    }
    with pytest.raises(
        ValueError, match=r"bind to no obs spec.*its specs: \['policy', 'context'\]"
    ):
        resolve_teacher_roles(
            {}, ["teacher", "context"], specs
        )  # a role without a spec, no guessing
    with pytest.raises(ValueError, match="the saved teacher cfg carries no obs_specs"):
        resolve_teacher_roles({}, ["teacher"], [])  # a saved cfg without obs_specs says so
    with pytest.raises(
        ValueError, match="not in obs_groups"
    ):  # a map entry for a role the group lacks
        resolve_teacher_roles(
            {"teacher": "policy", "extra": "policy"}, ["teacher", "context"], specs
        )
    with pytest.raises(ValueError, match="both bind"):  # two roles on one spec
        resolve_teacher_roles({"teacher": "context"}, ["teacher", "context"], specs)


def _write_saved_run_cfg(ckpt_dir: str, run_cfg: dict) -> str:
    nn_dir = os.path.join(ckpt_dir, "nn")
    cfg_dir = os.path.join(ckpt_dir, "configs")
    os.makedirs(nn_dir, exist_ok=True)
    os.makedirs(cfg_dir, exist_ok=True)
    with open(os.path.join(cfg_dir, "dex_rl_exp.yaml"), "w") as f:
        yaml.safe_dump(run_cfg, f)
    ckpt = os.path.join(nn_dir, "best_lvl50_x.pth")
    open(ckpt, "wb").close()
    return ckpt


def _teacher_exp(tmp_path) -> TrainingRunConfig:
    saved = {
        "policy": {
            "obs_specs": {
                "policy": {"shape": [13], "dtype": "float32"},
                "context": {"shape": [5], "dtype": "float32"},
            },
            "graph": {
                "concat": {
                    "type": "ConcatBlock",
                    "inputs": ["policy", "context"],
                    "outputs": ["obs_concat"],
                }
            },
        }
    }
    ckpt = _write_saved_run_cfg(str(tmp_path), saved)
    exp = TrainingRunConfig(
        experiment_name="t",
        task="T-v0",
        num_envs=N,
        device="cpu",
        algorithm="dagger",
        rollout_horizon=1,
        num_updates=1,
        save_interval=1,
        seed=0,
        policy={
            "obs_specs": {k: {"shape": list(s), "dtype": "float32"} for k, s in STUDENT.items()},
            "graph": {},
        },
        algo_cfg={
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
            "teacher_roles": {"teacher": "policy"},
        },
    )
    exp.teacher_ckpt = ckpt
    return exp


def test_build_teacher_cfg_multi_key_keeps_saved_spec_names(tmp_path):
    exp = _teacher_exp(tmp_path)
    teacher_cfg, keys = build_teacher_cfg(
        exp,
        obs_groups={"obs": list(STUDENT), "teacher": ["teacher", "context"]},
        obs_space_shapes=dict(ROLES),
    )
    assert keys == ["teacher", "context"]
    assert teacher_cfg["obs_specs"] == {
        "policy": {"shape": [13], "dtype": "float32"},
        "context": {"shape": [5], "dtype": "float32"},
    }
    assert teacher_cfg["graph"]["concat"]["inputs"] == ["policy", "context"]  # graph untouched


def test_build_teacher_cfg_missing_teacher_key_fails_loud(tmp_path):
    exp = _teacher_exp(tmp_path)
    shapes = {k: s for k, s in ROLES.items() if k != "teacher"}
    with pytest.raises(KeyError, match="teacher"):
        build_teacher_cfg(
            exp,
            obs_groups={"obs": list(STUDENT), "teacher": ["teacher", "context"]},
            obs_space_shapes=shapes,
        )


def test_build_teacher_cfg_reordered_group_still_binds_by_name(tmp_path):
    exp = _teacher_exp(tmp_path)
    teacher_cfg, keys = build_teacher_cfg(
        exp,
        obs_groups={"obs": list(STUDENT), "teacher": ["context", "teacher"]},
        obs_space_shapes=dict(ROLES),
    )
    assert keys == ["context", "teacher"]
    assert teacher_cfg["obs_specs"] == {
        "context": {"shape": [5], "dtype": "float32"},
        "policy": {"shape": [13], "dtype": "float32"},
    }


def _rollout_policy(teacher_keys, spec_keys, roles=None):
    rp = DAggerRolloutPolicy.__new__(DAggerRolloutPolicy)
    rp._teacher_obs_keys = list(teacher_keys)
    rp._teacher = SimpleNamespace(policy=SimpleNamespace(obs_keys=list(spec_keys)))
    # the mapping __init__ resolves once at construction
    rp._teacher_roles = resolve_teacher_roles(roles or {}, list(teacher_keys), list(spec_keys))
    return rp


def test_rollout_policy_feeds_the_teacher_under_the_declared_spec_names():
    rp = _rollout_policy(["teacher", "context"], ["policy", "context"], {"teacher": "policy"})
    t, c = torch.randn(N, 13), torch.zeros(N, 5)
    out = rp._build_teacher_obs({"teacher": t, "context": c, "image": torch.zeros(N, *IMG)})
    assert list(out) == ["policy", "context"]
    assert torch.equal(out["policy"], t) and torch.equal(out["context"], c)


def test_rollout_policy_single_key_role_map():
    rp = _rollout_policy(["teacher"], ["obs"], {"teacher": "obs"})
    t = torch.randn(N, 7)
    out = rp._build_teacher_obs({"teacher": t, "image": torch.zeros(N, *IMG)})
    assert list(out) == ["obs"] and torch.equal(out["obs"], t)


def test_rollout_policy_missing_teacher_key_fails_loud():
    rp = _rollout_policy(["teacher", "context"], ["policy", "context"], {"teacher": "policy"})
    with pytest.raises(KeyError, match="context"):
        rp._build_teacher_obs({"teacher": torch.randn(N, 13)})


def test_build_teacher_cfg_rejects_shape_mismatch(tmp_path):
    exp = _teacher_exp(tmp_path)
    shapes = dict(ROLES)
    shapes["teacher"] = (7,)  # incompatible with the saved teacher width
    with pytest.raises(ValueError, match="shape"):
        build_teacher_cfg(
            exp,
            obs_groups={"obs": list(STUDENT), "teacher": ["teacher", "context"]},
            obs_space_shapes=shapes,
        )


def test_build_teacher_cfg_binds_a_three_input_teacher(tmp_path):
    saved = {
        "policy": {
            "obs_specs": {
                "policy": {"shape": [13], "dtype": "float32"},
                "context": {"shape": [5], "dtype": "float32"},
                "target": {"shape": [4], "dtype": "float32"},
            },
            "graph": {
                "concat": {
                    "type": "ConcatBlock",
                    "inputs": ["policy", "context"],
                    "outputs": ["obs_concat"],
                }
            },
        }
    }
    exp = _teacher_exp(tmp_path)
    exp.teacher_ckpt = _write_saved_run_cfg(str(tmp_path), saved)
    teacher_cfg, keys = build_teacher_cfg(
        exp,
        obs_groups={"obs": list(STUDENT), "teacher": ["teacher", "context", "target"]},
        obs_space_shapes={**ROLES, "target": (4,)},
    )
    assert keys == ["teacher", "context", "target"]
    assert list(teacher_cfg["obs_specs"]) == ["policy", "context", "target"]
