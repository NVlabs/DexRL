"""Tests for the config-driven LR schedulers (dotted-path only)."""
import pytest
import torch

from dex_rl.utils.lr_scheduler import (
    AdaptiveLRScheduler,
    LinearLRScheduler,
    build_lr_scheduler,
)

# Canonical dotted paths (no short aliases — clean break).
ADAPTIVE = "dex_rl.utils.lr_scheduler.AdaptiveLRScheduler"
LINEAR = "dex_rl.utils.lr_scheduler.LinearLRScheduler"
COSINE = "torch.optim.lr_scheduler.CosineAnnealingLR"


def _opt(lr):
    return torch.optim.Adam([torch.nn.Parameter(torch.randn(2))], lr=lr)


def _lr(opt):
    return opt.param_groups[0]["lr"]


def _capturable_opt(lr):
    """A captured optimizer as OffPolicy builds it under cuda_graph: capturable, then tensorized."""
    from dex_rl.utils.optim import build_optimizer, tensorize_lr
    opt = build_optimizer([torch.nn.Parameter(torch.randn(2))],
                          {"type": "torch.optim.Adam", "lr": lr, "capturable": True})
    tensorize_lr(opt)
    return opt


def test_schedulers_keep_a_float_state_on_a_capturable_optimizer():
    """A capturable optimizer holds its lr as a 0-dim device tensor. The schedulers read it
    back as a host float, so ``get_last_lr`` / ``state_dict`` / the adaptive bands never hold a
    tensor (a tensor there flips the lr type at the first clamp and puts a host read in every
    ``max`` / ``min``), and a checkpoint's ``last_lr`` is the float it always was."""
    opt = _capturable_opt(1e-3)
    assert isinstance(_lr(opt), torch.Tensor)
    lin = LinearLRScheduler(opt, num_updates=10, lr_min=0.0)
    assert isinstance(lin.get_last_lr(), float) and isinstance(lin.lr_initial, float)
    lin.step()
    assert isinstance(lin.get_last_lr(), float) and lin.get_last_lr() == pytest.approx(9e-4)
    assert lin.state_dict() == {"last_lr": pytest.approx(9e-4), "_step_count": 1}
    assert all(isinstance(v, float) for v in lin.state_dict().values() if not isinstance(v, int))
    ada = AdaptiveLRScheduler(_capturable_opt(1e-3), kl_threshold=0.01, lr_max=1e-3, factor=1.5)
    for kl in (0.05, 0.0, 0.0):                      # down once, then clamped at lr_max
        ada.step(kl)
        assert isinstance(ada.get_last_lr(), float)
    assert ada.get_last_lr() == pytest.approx(1e-3)


# ── adaptive ──────────────────────────────────────────────────────────────

def test_adaptive_bands():
    opt = _opt(1e-3)
    s = AdaptiveLRScheduler(opt, kl_threshold=0.01, factor=1.5)
    s.step(0.05)                       # kl > 2*thr → decrease
    assert _lr(opt) == pytest.approx(1e-3 / 1.5)
    lo = _lr(opt)
    s.step(0.001)                      # kl < 0.5*thr → increase
    assert _lr(opt) > lo
    mid = _lr(opt)
    s.step(0.01)                       # in band → unchanged
    assert _lr(opt) == pytest.approx(mid)


def test_adaptive_clamps():
    opt = _opt(1e-3)
    s = AdaptiveLRScheduler(opt, kl_threshold=0.01, lr_min=8e-4, lr_max=1.2e-3)
    for _ in range(10):
        s.step(1.0)                    # huge kl → keep decreasing, floored
    assert _lr(opt) == pytest.approx(8e-4)
    for _ in range(10):
        s.step(0.0)                    # zero kl → keep increasing, capped
    assert _lr(opt) == pytest.approx(1.2e-3)


# ── linear ────────────────────────────────────────────────────────────────

def test_linear_first_update_is_lr0_then_decays():
    opt = _opt(1.0)
    s = LinearLRScheduler(opt, num_updates=10, lr_min=0.0)
    assert _lr(opt) == pytest.approx(1.0)   # update 0 trains at lr0 (no step yet)
    s.step()
    assert _lr(opt) == pytest.approx(0.9)   # progress 1/10
    for _ in range(9):
        s.step()
    assert _lr(opt) == pytest.approx(0.0)   # progress 10/10 → lr_min


def test_linear_floor_and_clamp():
    opt = _opt(1.0)
    s = LinearLRScheduler(opt, num_updates=4, lr_min=0.2)
    for _ in range(20):                     # past the horizon → clamps at lr_min
        s.step()
    assert _lr(opt) == pytest.approx(0.2)


def test_linear_matches_torch_LinearLR():
    """Our LinearLRScheduler is algebraically identical to torch.optim's LinearLR."""
    lr0, lr_min, N = 1e-2, 1e-4, 25
    ours_opt = _opt(lr0)
    ours = LinearLRScheduler(ours_opt, num_updates=N, lr_min=lr_min)
    ref_opt = _opt(lr0)
    ref = torch.optim.lr_scheduler.LinearLR(
        ref_opt, start_factor=1.0, end_factor=lr_min / lr0, total_iters=N)
    assert _lr(ours_opt) == pytest.approx(_lr(ref_opt))   # both at lr0
    for _ in range(N + 5):
        ours.step()
        ref.step()
        assert _lr(ours_opt) == pytest.approx(_lr(ref_opt), rel=1e-6)


def test_linear_state_roundtrip():
    opt = _opt(1.0)
    s = LinearLRScheduler(opt, num_updates=10, lr_min=0.0)
    s.step()
    s.step()
    s.step()
    state = s.state_dict()
    opt2 = _opt(1.0)
    s2 = LinearLRScheduler(opt2, num_updates=10, lr_min=0.0)
    s2.load_state_dict(state)
    assert s2._step_count == 3
    assert _lr(opt2) == pytest.approx(_lr(opt))
    s.step()
    s2.step()
    assert _lr(opt2) == pytest.approx(_lr(opt))


# ── cosine (stock torch) ────────────────────────────────────────────────────

def test_cosine_builds_torch_class_and_anneals():
    opt = _opt(1e-2)
    s = build_lr_scheduler(opt, {"type": COSINE, "T_max": 20, "eta_min": 1e-4})
    assert isinstance(s, torch.optim.lr_scheduler.CosineAnnealingLR)
    assert _lr(opt) == pytest.approx(1e-2)          # starts at base
    for _ in range(20):
        s.step()
    assert _lr(opt) == pytest.approx(1e-4, abs=1e-9)  # reaches eta_min at T_max


def test_cosine_matches_direct_construction():
    base, N, eta = 1e-2, 15, 1e-5
    a_opt = _opt(base)
    a = build_lr_scheduler(a_opt, {"type": COSINE, "T_max": N, "eta_min": eta})
    b_opt = _opt(base)
    b = torch.optim.lr_scheduler.CosineAnnealingLR(b_opt, T_max=N, eta_min=eta)
    for _ in range(N + 3):
        a.step()
        b.step()
        assert _lr(a_opt) == pytest.approx(_lr(b_opt), rel=1e-6)


def test_cosine_T_max_defaults_to_num_updates():
    opt = _opt(1e-2)
    s = build_lr_scheduler(opt, {"type": COSINE, "eta_min": 0.0}, num_updates=12)
    assert s.T_max == 12


def test_cosine_bad_kwarg_raises():
    with pytest.raises(ValueError, match="bad kwargs"):
        build_lr_scheduler(_opt(1e-2), {"type": COSINE, "T_max": 10, "bogus": 1})


# ── build_lr_scheduler dispatch ─────────────────────────────────────────────

@pytest.mark.parametrize("cfg", [None, {}, {"type": None}, {"type": "null"}])
def test_build_returns_none_for_constant(cfg):
    assert build_lr_scheduler(_opt(1e-3), cfg) is None


def test_build_adaptive_and_linear():
    assert isinstance(
        build_lr_scheduler(_opt(1e-3), {"type": ADAPTIVE, "kl_threshold": 0.01}),
        AdaptiveLRScheduler)
    assert isinstance(
        build_lr_scheduler(_opt(1e-3), {"type": LINEAR, "num_updates": 100}),
        LinearLRScheduler)


def test_build_adaptive_requires_kl_threshold():
    # kl_threshold is a required ctor arg of AdaptiveLRScheduler → surfaces as a
    # bad-kwargs error when omitted.
    with pytest.raises(ValueError, match="bad kwargs"):
        build_lr_scheduler(_opt(1e-3), {"type": ADAPTIVE})


def test_adaptive_override_replaces_linear_scheduler_kwargs() -> None:
    """A type-only override preserves Linear's explicit horizon; replace the block."""
    from dex_rl.utils.dex_rl_cfg import apply_dex_rl_overrides

    cfg = {
        "algo_cfg": {
            "num_updates": 1000,
            "lr_scheduler": {"type": LINEAR, "num_updates": 100, "lr_min": 1e-6},
        }
    }
    apply_dex_rl_overrides(
        cfg,
        [
            f"algo_cfg.lr_scheduler.type={ADAPTIVE}",
            "algo_cfg.lr_scheduler.kl_threshold=0.016",
        ],
    )
    opt = _opt(1e-3)
    with pytest.raises(ValueError, match="bad kwargs.*num_updates"):
        build_lr_scheduler(opt, cfg["algo_cfg"]["lr_scheduler"], num_updates=1000)

    apply_dex_rl_overrides(
        cfg,
        [
            "algo_cfg.lr_scheduler={type: dex_rl.utils.lr_scheduler.AdaptiveLRScheduler, "
            "kl_threshold: 0.016, lr_min: 1e-6, lr_max: 1e-3}",
        ],
    )
    scheduler = build_lr_scheduler(
        opt, cfg["algo_cfg"]["lr_scheduler"], num_updates=cfg["algo_cfg"]["num_updates"]
    )
    assert isinstance(scheduler, AdaptiveLRScheduler)
    scheduler.step(0.1)
    assert _lr(opt) == pytest.approx(1e-3 / 1.5)
    assert "num_updates" not in cfg["algo_cfg"]["lr_scheduler"]


def test_build_linear_requires_num_updates():
    with pytest.raises(ValueError, match="requires num_updates"):
        build_lr_scheduler(_opt(1e-3), {"type": LINEAR})


def test_short_alias_rejected():
    """Short aliases (adaptive/linear/cosine) are no longer accepted."""
    for alias in ("adaptive", "linear", "cosine", "exponential"):
        with pytest.raises(ValueError, match="dotted path"):
            build_lr_scheduler(_opt(1e-3), {"type": alias})


# ── dotted-path torch schedulers ────────────────────────────────────────────

def test_dotted_path_exponential_scheduler():
    """A torch scheduler with no alias is reachable by dotted path."""
    opt = _opt(1e-2)
    s = build_lr_scheduler(
        opt, {"type": "torch.optim.lr_scheduler.ExponentialLR", "gamma": 0.5},
        num_updates=100)
    assert isinstance(s, torch.optim.lr_scheduler.ExponentialLR)
    s.step()
    assert _lr(opt) == pytest.approx(5e-3)   # 1e-2 * 0.5


def test_dotted_path_non_scheduler_rejected_before_instantiation():
    """A dotted path to a non-scheduler class is rejected by the subclass guard."""
    with pytest.raises(ValueError, match="must be a subclass of"):
        build_lr_scheduler(_opt(1e-2), {"type": "torch.nn.Linear"})


def test_dotted_path_bad_kwarg_raises():
    with pytest.raises(ValueError, match="bad kwargs"):
        build_lr_scheduler(
            _opt(1e-2),
            {"type": "torch.optim.lr_scheduler.ExponentialLR", "gamma": 0.5, "bogus": 1})


# ── num_updates: loop cap vs LR horizon ───────────────────────────────────

def test_algo_cfg_num_updates_sets_the_budget():
    """The algorithm owns its budget: algo_cfg is where it is declared."""
    from dex_rl.algos.ppo import PPO
    from dex_rl.buffers import SlotBuffer
    from tests.fixtures import make_policy

    cfg = {
        "obs_shape": (4,), "action_shape": (2,), "num_envs": 1, "device": "cpu",
        "minibatch_size": 4, "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        "num_updates": 100,
    }
    algo = PPO(make_policy(4, 2, hidden_dims=[8]),
               SlotBuffer(horizon=4, slots_per_round=1, device="cpu"),
               cfg, num_updates=0)
    assert algo.num_updates == 100


def test_top_level_num_updates_is_rejected():
    """The budget differs per algorithm, so the shared top level cannot hold it."""
    from dex_rl.config import TrainingRunConfig

    with pytest.raises(ValueError, match="top-level 'num_updates' is no longer read"):
        TrainingRunConfig.from_dex_rl_cfg(
            {"algorithm": "ppo", "num_updates": 500},
            task_id="t", algorithm="ppo", num_envs=1, device="cpu")


def test_loop_length_comes_from_the_algorithm():
    """The run config derives its loop length rather than declaring a second one."""
    from dex_rl.config import TrainingRunConfig

    exp = TrainingRunConfig.from_dex_rl_cfg(
        {"algorithm": "ppo", "algo_cfg": {"num_updates": 750}},
        task_id="t", algorithm="ppo", num_envs=1, device="cpu")
    assert exp.num_updates == 750


def test_lr_horizon_defaults_to_the_loop_cap():
    """An lr_scheduler with no explicit horizon ramps over the training length."""
    from tests.fixtures import make_ppo

    algo, _, _ = make_ppo(
        4, 2, num_updates=250,
        lr_scheduler={"type": LINEAR, "lr_min": 1e-6},
    )
    assert algo.num_updates == 250
    assert algo.lr_scheduler.num_updates == 250


def test_explicit_scheduler_horizon_overrides_the_loop_cap():
    """A deliberately different ramp stays possible, and is spelled unambiguously."""
    from tests.fixtures import make_ppo

    algo, _, _ = make_ppo(
        4, 2, num_updates=250,
        lr_scheduler={"type": LINEAR, "num_updates": 1000, "lr_min": 1e-6},
    )
    assert algo.num_updates == 250            # loop still stops here
    assert algo.lr_scheduler.num_updates == 1000   # ramp stretched on purpose


def test_dex_rl_schedulers_write_a_capturable_tensor_lr_in_place():
    """On a capturable optimizer the schedulers must not rebind the group's lr to a float: a
    captured step keeps reading the tensor it recorded. Every write — ``step`` and
    ``load_state_dict`` — lands in the same tensor object, at the scheduled value."""
    opt = _capturable_opt(1e-3)
    tensor = _lr(opt)
    lin = LinearLRScheduler(opt, num_updates=4, lr_min=0.0)
    lin.step()
    assert _lr(opt) is tensor and tensor.item() == pytest.approx(7.5e-4)
    lin.load_state_dict({"last_lr": 2e-4, "_step_count": 3})
    assert _lr(opt) is tensor and tensor.item() == pytest.approx(2e-4)

    opt = _capturable_opt(1e-3)
    tensor = _lr(opt)
    ada = AdaptiveLRScheduler(opt, kl_threshold=0.01, lr_min=1e-6, lr_max=1e-2)
    ada.step(kl=0.1)                       # above the band: lr / 1.5
    assert _lr(opt) is tensor and tensor.item() == pytest.approx(1e-3 / 1.5)
    assert isinstance(ada.get_last_lr(), float)
