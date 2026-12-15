"""Tests for GaussianActionHeadBlock sigma modes.

Covers each mode (free / fixed / predicted_diagonal / predicted_full) in
isolation, then end-to-end through a PPO update() — the real shake-out for
the buffer dist-param slots (incl. the full-covariance scale_tril matrix)
and the analytical KL that drives the adaptive-LR scheduler.
"""
import math

import pytest
import torch

from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.nn.blocks.action_heads.gaussian import (
    SIGMA_MODES,
    GaussianActionHeadBlock,
    GaussianActionHeadConfig,
)
from tests.fixtures import make_policy, make_ppo
from tests.helpers import end_rollout, read, rollout_step

IN, A = 8, 3


@pytest.fixture(autouse=True)
def _seed():
    """Deterministic RNG so tests that randomise weights are order-independent."""
    torch.manual_seed(0)


def _head(sigma_mode="free", *, log_std_init=-1.0,
          log_std_bounds=(float("-inf"), float("inf")), **kw):
    """Build a standalone Gaussian head (no ComposedPolicy, so _zero_biases
    does not run — use ComposedPolicy for that interaction). ``log_std_bounds``
    defaults to the preset's neutral (no-clamp) range."""
    scale_key = "scale_tril" if sigma_mode == "predicted_full" else "scale"
    cfg = dict(
        input_dim=IN, action_dim=A, log_std_init=log_std_init,
        mean_activation="none", sigma_mode=sigma_mode,
        log_std_bounds=log_std_bounds, sampling_mode="icdf",
        inputs={"emb": "emb", "action": "action"},
        outputs={"loc": "loc", scale_key: scale_key,
                 "log_prob": "log_prob", "entropy": "entropy"},
    )
    cfg.update(kw)
    return GaussianActionHeadBlock(GaussianActionHeadConfig(**cfg))


# ---------------------------------------------------------------------------
# free (default)
# ---------------------------------------------------------------------------

def test_preset_declares_free_and_neutral_bounds():
    """The block preset is the single source of truth for the σ-mode defaults."""
    from pathlib import Path

    from neural_blocks.utils.yaml_load import load_yaml

    preset = load_yaml(
        Path(__file__).resolve().parents[1]
        / "configs" / "blocks" / "action_heads" / "gaussian.yaml")
    assert preset["sigma_mode"] == "free"
    assert preset["fixed_sigma"] is None
    assert [float(x) for x in preset["log_std_bounds"]] == [float("-inf"), float("inf")]


def test_free_is_state_independent():
    h = _head("free", log_std_init=-1.0)
    out = h._forward_impl(torch.randn(5, IN), torch.randn(5, A))
    assert out["scale"].shape == (5, A)
    assert out["log_prob"].shape == (5,) and out["entropy"].shape == (5,)
    assert torch.allclose(out["scale"], torch.full((5, A), math.exp(-1.0)), atol=1e-6)
    params = [n for n, _ in h.named_parameters()]
    assert params == ["log_std", "mean_layer.weight", "mean_layer.bias"]


# ---------------------------------------------------------------------------
# fixed
# ---------------------------------------------------------------------------

def test_fixed_scalar_broadcasts_and_is_constant():
    h = _head("fixed", fixed_sigma=0.2)
    emb = torch.randn(5, IN)
    s1 = h._forward_impl(emb, torch.randn(5, A))["scale"]
    s2 = h._forward_impl(torch.randn(5, IN), torch.randn(5, A))["scale"]
    assert torch.allclose(s1, torch.full((5, A), 0.2))
    assert torch.allclose(s1, s2), "fixed sigma must not depend on the input"


def test_fixed_vector_per_dim():
    h = _head("fixed", fixed_sigma=[0.1, 0.2, 0.3])
    s = h._forward_impl(torch.randn(4, IN), torch.randn(4, A))["scale"]
    assert torch.allclose(s[0], torch.tensor([0.1, 0.2, 0.3]))


def test_fixed_sigma_is_not_a_parameter():
    h = _head("fixed", fixed_sigma=0.2)
    assert not any("fixed" in n for n, _ in h.named_parameters())
    # non-persistent buffer → not serialized (config is the single source).
    assert "_fixed_sigma" not in h.state_dict()


# ---------------------------------------------------------------------------
# predicted_diagonal
# ---------------------------------------------------------------------------

def test_predicted_diagonal_init_matches_free():
    h = _head("predicted_diagonal", log_std_init=-1.0)
    assert torch.allclose(h.sigma_layer.weight, torch.zeros_like(h.sigma_layer.weight))
    assert torch.allclose(h.sigma_layer.bias, torch.full((A,), -1.0))
    assert getattr(h.sigma_layer, "preserve_bias", False) is True
    # Default clamp is neutral (no-clamp); it never binds.
    assert (h._log_std_min, h._log_std_max) == (float("-inf"), float("inf"))
    # Zero weights + bias=log_std_init → sigma == exp(log_std_init) for any input.
    s = h._forward_impl(torch.randn(5, IN), torch.randn(5, A))["scale"]
    assert torch.allclose(s, torch.full((5, A), math.exp(-1.0)), atol=1e-6)


def test_predicted_diagonal_is_state_dependent():
    h = _head("predicted_diagonal")
    with torch.no_grad():
        h.sigma_layer.weight.normal_(0, 1.0)
    emb = torch.randn(5, IN)
    s1 = h._forward_impl(emb, torch.randn(5, A))["scale"]
    s2 = h._forward_impl(torch.randn(5, IN), torch.randn(5, A))["scale"]
    assert not torch.allclose(s1, s2), "predicted sigma should vary with the input"


def test_predicted_diagonal_clamp():
    h = _head("predicted_diagonal", log_std_init=0.0, log_std_bounds=[-0.5, 0.5])
    with torch.no_grad():
        h.sigma_layer.weight.normal_(0, 5.0)
    s = h._forward_impl(torch.randn(16, IN), torch.randn(16, A))["scale"]
    assert (s >= math.exp(-0.5) - 1e-5).all()
    assert (s <= math.exp(0.5) + 1e-5).all()


# ---------------------------------------------------------------------------
# predicted_full
# ---------------------------------------------------------------------------

def test_predicted_full_lower_triangular_and_psd():
    h = _head("predicted_full")
    with torch.no_grad():
        h.sigma_layer.weight.normal_(0, 1.0)
    L = h._forward_impl(torch.randn(6, IN), torch.randn(6, A))["scale_tril"]
    assert L.shape == (6, A, A)
    # Exact construction invariants: lower-triangular with a strictly-positive
    # diagonal ⇒ Σ = LLᵀ is symmetric positive-definite by construction (no need
    # to check PD via an eigensolver, which only adds float32 roundoff noise).
    assert torch.allclose(L, torch.tril(L)), "L must be lower-triangular"
    assert (torch.diagonal(L, dim1=-2, dim2=-1) > 0).all()
    sigma = L @ L.transpose(-1, -2)
    assert torch.allclose(sigma, sigma.transpose(-1, -2), atol=1e-5)


def test_predicted_full_init_is_diagonal():
    h = _head("predicted_full", log_std_init=-1.0)
    L = h._forward_impl(torch.randn(4, IN), torch.randn(4, A))["scale_tril"]
    # Zero weights, diagonal bias=log_std_init, off-diagonal bias=0
    #   → L = exp(log_std_init) · I (no initial correlation).
    assert torch.allclose(L[0], math.exp(-1.0) * torch.eye(A), atol=1e-6)


def test_predicted_full_grad_flows_to_sigma_layer():
    h = _head("predicted_full")
    with torch.no_grad():
        h.sigma_layer.weight.normal_(0, 1.0)
    out = h._forward_impl(torch.randn(5, IN), torch.randn(5, A))
    out["log_prob"].sum().backward()
    assert h.sigma_layer.weight.grad is not None
    assert h.sigma_layer.weight.grad.abs().sum() > 0


def test_predicted_full_reduces_event_dim():
    # MultivariateNormal log_prob/entropy are per-sample scalars (no extra sum).
    h = _head("predicted_full")
    out = h._forward_impl(torch.randn(7, IN), torch.randn(7, A))
    assert out["log_prob"].shape == (7,) and out["entropy"].shape == (7,)


# ---------------------------------------------------------------------------
# Cross-mode contracts
# ---------------------------------------------------------------------------

def test_amp_autocast_diagonal():
    """predicted_diagonal must run under autocast — exp() promotes scale to fp32
    while loc stays low-precision, so mixed dtypes reach Normal.

    Full-cov's AMP fix (cast the fp16 Cholesky off-diagonals to L's fp32 dtype
    before index_put, and keep loc/scale_tril the same dtype for MVN) can't be
    exercised on CPU: CUDA autocast promotes exp() to fp32 while the raw linear
    output stays fp16 (the mismatch), but CPU autocast keeps everything bf16 and
    MVN's triangular_solve is unimplemented for bf16 on CPU. It is validated by a
    direct fp32-dest/fp16-source index_put repro and end-to-end on the ant
    (amp=true) runs."""
    h = _head("predicted_diagonal")
    with torch.no_grad():
        h.sigma_layer.weight.normal_(0, 0.5)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = h._forward_impl(torch.randn(5, IN), torch.randn(5, A))
    assert torch.isfinite(out["log_prob"]).all() and out["log_prob"].shape == (5,)


@pytest.mark.parametrize("mode,expected", [
    ("free", [("loc", (A,)), ("scale", (A,))]),
    ("fixed", [("loc", (A,)), ("scale", (A,))]),
    ("predicted_diagonal", [("loc", (A,)), ("scale", (A,))]),
    ("predicted_full", [("loc", (A,)), ("scale_tril", (A, A))]),
])
def test_dist_param_specs(mode, expected):
    kw = {"fixed_sigma": 0.2} if mode == "fixed" else {}
    specs = _head(mode, **kw).dist_param_specs
    assert [(s.name, s.shape) for s in specs] == expected


@pytest.mark.parametrize("mode", ["predicted_diagonal", "predicted_full"])
def test_kl_round_trip_is_zero(mode):
    h = _head(mode)
    with torch.no_grad():
        h.sigma_layer.weight.normal_(0, 1.0)
    emb = torch.randn(5, IN)
    dist = h.distribution(emb)
    rebuilt = h.distribution_from_params(h.params_from_distribution(dist))
    kl = torch.distributions.kl_divergence(dist, rebuilt)
    assert kl.abs().max() < 1e-5


@pytest.mark.parametrize("mode", SIGMA_MODES)
def test_seq_shapes(mode: str) -> None:
    kw = {"fixed_sigma": 0.2} if mode == "fixed" else {}
    bus = {"emb": torch.randn(4, 6, IN), "action": torch.randn(4, 6, A)}
    if mode == "external_diagonal":
        kw = {"log_std_init": 0.0, "inputs": {"emb": "emb", "action": "action", "log_std": "log_std"}}
        bus["log_std"] = torch.full((4, 6, A), -1.0)
    h = _head(mode, **kw)
    out = h(bus)
    assert out["log_prob"].shape == (4, 6) and out["entropy"].shape == (4, 6)


# ---------------------------------------------------------------------------
# Fail-loud validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kw,match", [
    ({"sigma_mode": "bogus"}, "sigma_mode"),
    ({"sigma_mode": "fixed"}, "fixed_sigma"),
    ({"sigma_mode": "fixed", "fixed_sigma": [0.1, 0.2]}, "length"),
    ({"sigma_mode": "fixed", "fixed_sigma": -0.1}, "positive"),
    ({"sigma_mode": "fixed", "fixed_sigma": float("inf")}, "finite"),
    ({"sigma_mode": "fixed", "fixed_sigma": float("nan")}, "finite"),
    ({"log_std_bounds": [1.0]}, "min, max"),
    ({"log_std_bounds": [1.0, -1.0]}, "exceeds"),
    ({"mean_activation": "relu"}, "mean_activation"),
])
def test_validation_fails_loud(kw, match):
    with pytest.raises(ValueError, match=match):
        _head(**kw)


# ---------------------------------------------------------------------------
# ComposedPolicy interaction: _zero_biases must NOT clobber sigma bias
# ---------------------------------------------------------------------------

def test_predicted_bias_survives_zero_biases():
    """_zero_biases runs in ComposedPolicy.__init__ and zeros every Linear
    bias; the sigma_layer bias (=log_std_init) must be preserved, while the
    mean_layer bias is still zeroed."""
    cfg = {
        "obs_specs": {"obs": {"shape": [6], "dtype": "float32"}},
        "graph": {
            "encoder": {"type": "MLPEncoderBlock", "inputs": ["obs"],
                "interlayer_norm": False, "first_activation": None,
                        "outputs": {"embedding": "emb"}, "input_dim": 6,
                        "hidden_dims": [8], "activation": "elu"},
            "action_head": {
                "type": "GaussianActionHeadBlock",
                "inputs": {"emb": "emb", "action": "action"},
                "outputs": {"loc": "loc", "scale": "scale",
                            "log_prob": "log_prob", "entropy": "entropy"},
                "predict_inputs": {"emb": "emb"},
                "predict_outputs": {"loc": "loc", "scale": "scale", "action": "action",
                                    "log_prob": "log_prob", "entropy": "entropy"},
                "input_dim": 8, "action_dim": A,
                "log_std_init": -1.0, "mean_activation": "none",
                "sigma_mode": "predicted_diagonal",
                "sampling_mode": "icdf",
                "log_std_bounds": [float("-inf"), float("inf")]},
            "value_head": {"type": "LinearValueHeadBlock", "inputs": {"emb": "emb"},
                           "outputs": {"value": "value"}, "input_dim": 8},
        },
    }
    head = ComposedPolicy(cfg, num_envs=1).action_head
    assert torch.allclose(head.sigma_layer.bias, torch.full((A,), -1.0))
    assert torch.allclose(head.mean_layer.bias, torch.zeros(A))  # control: still zeroed


def test_full_cov_graph_predict_and_forward():
    policy = make_policy(6, A, sigma_mode="predicted_full")
    bus = policy.predict({"obs": torch.randn(5, 6)})
    assert bus["action"].shape == (5, A) and bus["scale_tril"].shape == (5, A, A)
    bus["action"] = torch.randn(5, A)
    out = policy.forward(bus)
    assert out["log_prob"].shape == (5,)


# ---------------------------------------------------------------------------
# End-to-end PPO update (buffer dist-param slots + analytical KL)
# ---------------------------------------------------------------------------

def _run_ppo(sigma_mode, **overrides):
    torch.manual_seed(0)
    N, T, obs_dim = 4, 4, 6
    algo, policy, buffer = make_ppo(
        obs_dim, A, num_envs=N, horizon=T, sigma_mode=sigma_mode,
        num_epochs=2, minibatch_size=8, kl_threshold=0.016, **overrides)
    for _ in range(T):
        rollout_step(algo, {"obs": torch.randn(N, obs_dim)},
                     reward=torch.randn(N), done=torch.zeros(N, dtype=torch.bool))
    end_rollout(algo, {"obs": torch.randn(N, obs_dim)})
    return algo, buffer


@pytest.mark.parametrize("mode,kw", [
    ("free", {}),
    ("fixed", {"fixed_sigma": 0.2}),
    ("predicted_diagonal", {}),
    ("predicted_full", {}),
])
def test_ppo_update_runs_for_all_modes(mode, kw):
    algo, _ = _run_ppo(mode, **kw)
    logs = algo.update()
    for key in ("policy_loss", "value_loss", "entropy_loss", "kl"):
        assert key in logs and math.isfinite(logs[key]), (mode, key, logs.get(key))


def test_full_cov_buffer_stores_scale_tril_matrix():
    N, T = 4, 4
    algo, buffer = _run_ppo("predicted_full")
    data = read(buffer)
    assert data["scale_tril"].shape == (T, N, A, A)
    assert "scale" not in data  # full-cov emits scale_tril, not scale
    algo.update()  # KL over MVN params must not crash (the _compute_kl reshape fix)


def test_fixed_sigma_unchanged_by_update():
    algo, _ = _run_ppo("fixed", fixed_sigma=0.2)
    before = algo.policy.action_head._fixed_sigma.clone()
    algo.update()
    assert torch.allclose(algo.policy.action_head._fixed_sigma, before)


# ---------------------------------------------------------------------------
# log_std_mode — how predicted log-σ is held inside the bounds
# ---------------------------------------------------------------------------

BOUNDS = (-5.0, 2.0)


def test_clamp_is_the_default_and_saturates_with_zero_gradient():
    head = _head("predicted_diagonal", log_std_bounds=BOUNDS)
    assert head._log_std_mode == "clamp"
    raw = torch.full((4, A), 50.0, requires_grad=True)
    head._bound_log_std(raw).sum().backward()
    assert torch.equal(raw.grad, torch.zeros_like(raw))


def test_tanh_mode_matches_cleanrl_and_keeps_gradient_alive():
    """CleanRL: log_std = LOG_STD_MIN + 0.5*(MAX-MIN)*(tanh(raw)+1)."""
    head = _head("predicted_diagonal", log_std_bounds=BOUNDS,
                 log_std_mode="tanh", log_std_init=-1.5)
    raw = torch.randn(4, A, requires_grad=True)
    low, high = BOUNDS
    expected = low + 0.5 * (high - low) * (torch.tanh(raw) + 1.0)
    bounded = head._bound_log_std(raw)
    assert torch.allclose(bounded, expected, atol=1e-6)

    bounded.sum().backward()
    assert not torch.equal(raw.grad, torch.zeros_like(raw))


def test_tanh_mode_stays_inside_the_bounds_for_extreme_inputs():
    head = _head("predicted_diagonal", log_std_bounds=BOUNDS,
                 log_std_mode="tanh", log_std_init=-1.5)
    bounded = head._bound_log_std(torch.tensor([[-1e4] * A, [1e4] * A]))
    assert bounded.min() >= BOUNDS[0] - 1e-6
    assert bounded.max() <= BOUNDS[1] + 1e-6


def test_log_std_init_means_the_same_thing_in_both_modes():
    """The bias init is inverted through the rescale, so a config asking for
    sigma_init = exp(log_std_init) gets it either way."""
    emb = torch.zeros(2, IN)
    for mode in ("clamp", "tanh"):
        head = _head("predicted_diagonal", log_std_bounds=BOUNDS,
                     log_std_mode=mode, log_std_init=-1.0)
        scale = head._diagonal_scale(emb, torch.zeros(2, A))
        assert torch.allclose(scale, torch.full((2, A), math.exp(-1.0)), atol=1e-5)


def test_tanh_mode_requires_finite_bounds():
    with pytest.raises(ValueError, match="both bounds must be finite"):
        _head("predicted_diagonal", log_std_mode="tanh")


def test_tanh_mode_rejects_an_unreachable_initial_sigma():
    with pytest.raises(ValueError, match="not strictly inside log_std_bounds"):
        _head("predicted_diagonal", log_std_bounds=BOUNDS,
              log_std_mode="tanh", log_std_init=9.0)


def test_unknown_log_std_mode_is_rejected():
    with pytest.raises(ValueError, match="Unsupported log_std_mode"):
        _head("predicted_diagonal", log_std_bounds=BOUNDS, log_std_mode="sigmoid")


def test_predict_log_prob_is_exact_for_the_sample_it_just_drew():
    """`dist.mode` walks the transforms and evicts the cache_size=1 entry that
    `rsample` populated; a log_prob computed after it falls back to the lossy
    atanh(clamp) reconstruction — double-digit nats wrong for saturated draws.
    The order inside the predict dict is therefore load-bearing: log_prob must
    be read before the mode."""
    h = _head("free", log_std_init=math.log(4.0), squash="tanh",
              action_bounds=[-1.0, 1.0], mean_init="zero",
              predict_inputs={"emb": "emb"},
              predict_outputs={"loc": "loc", "scale": "scale",
                               "action": "action", "mode": "mode",
                               "log_prob": "log_prob", "entropy": "entropy"})
    emb = torch.zeros(4096, IN)

    torch.manual_seed(1)
    _, _, dist = h._distribution(emb)
    action = dist.rsample()
    reference = dist.log_prob(action).sum(-1)

    torch.manual_seed(1)
    out = h._predict_impl(emb)
    assert torch.equal(out["action"], action)
    assert torch.equal(out["log_prob"], reference)



def test_free_log_std_honours_finite_bounds():
    """A free log-σ vector is held inside finite log_std_bounds at forward time (a drifted
    checkpoint value far above the cap acts just under it); infinite bounds keep it untouched."""
    emb = torch.zeros(2, IN)
    loc = torch.zeros(2, A)
    capped = _head("free", log_std_bounds=(-5.0, 0.5))
    with torch.no_grad():
        capped.log_std.fill_(30.0)
    scale = capped._diagonal_scale(emb, loc)
    assert torch.all(scale <= math.exp(0.5)) and torch.allclose(scale, torch.full((2, A), math.exp(0.5)), atol=1e-6)
    free = _head("free")
    with torch.no_grad():
        free.log_std.fill_(3.0)
    assert torch.allclose(free._diagonal_scale(emb, loc), torch.full((2, A), math.exp(3.0)))


@pytest.mark.parametrize("log_std_mode", ["clamp", "tanh"])
def test_free_log_std_starts_at_log_std_init_under_finite_bounds(log_std_mode):
    """The bound is inverted at init, so σ starts at exp(log_std_init) whatever the
    predicted-mode field says (the free vector ignores it)."""
    head = _head("free", log_std_init=0.0, log_std_bounds=(-5.0, 2.0), log_std_mode=log_std_mode)
    scale = head._diagonal_scale(torch.zeros(2, IN), torch.zeros(2, A))
    assert torch.allclose(scale, torch.ones(2, A), atol=1e-6)
    # The raw parameter is the tanh preimage of log_std_init on [-5, 2]: mid -1.5, half 3.5.
    assert head.log_std[0].item() == pytest.approx(math.atanh(1.5 / 3.5))


def test_free_log_std_bound_is_not_one_way():
    """A clamp has zero gradient past the cap, so a state-independent σ would be pinned
    there for the rest of the run; the smooth bound keeps a gradient and recovers."""
    head = _head("free", log_std_init=0.4, log_std_bounds=(-5.0, 0.5))
    with torch.no_grad():
        head.log_std.fill_(3.0)   # driven past the cap by an entropy bonus
    scale = head._diagonal_scale(torch.zeros(1, IN), torch.zeros(1, A))
    scale.sum().backward()
    assert torch.all(head.log_std.grad != 0)
    opt = torch.optim.Adam([head.log_std], lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        head._diagonal_scale(torch.zeros(1, IN), torch.zeros(1, A)).sum().backward()   # wants a smaller σ
        opt.step()
    assert torch.all(head.log_std < 0.0)


def test_free_log_std_init_outside_finite_bounds_raises():
    with pytest.raises(ValueError, match="strictly inside"):
        _head("free", log_std_init=2.0, log_std_bounds=(-5.0, 2.0))


def test_free_log_std_with_infinite_bounds_adds_no_bounding_kernel():
    """The preset's [-inf, inf] bounds leave the free vector raw: no identity clamp on the
    collector forward (one kernel per step) or its backward (four more per minibatch)."""
    from collections import Counter

    from torch.utils._python_dispatch import TorchDispatchMode

    class Count(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = Counter()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.ops[str(func.overloadpacket)] += 1
            return func(*args, **(kwargs or {}))

    head = _head("free", log_std_init=-1.0)
    with Count() as c:
        head._diagonal_scale(torch.zeros(2, IN), torch.zeros(2, A))
    assert "aten.clamp" not in c.ops and "aten.tanh" not in c.ops, dict(c.ops)
    bounded = _head("free", log_std_init=-1.0, log_std_bounds=(-5.0, 2.0))
    with Count() as c:
        bounded._diagonal_scale(torch.zeros(2, IN), torch.zeros(2, A))
    assert "aten.tanh" in c.ops


@pytest.mark.parametrize("bounds", [(-math.inf, 2.0), (-5.0, math.inf)])
@pytest.mark.parametrize("mode", ["clamp", "tanh"])
def test_free_sigma_rejects_one_sided_bounds(bounds, mode):
    with pytest.raises(ValueError, match="log_std_bounds.*both"):
        _head("free", log_std_bounds=bounds, log_std_mode=mode)


@pytest.mark.parametrize("bounds, raw, expected", [
    ((-math.inf, 2.0), 30.0, 2.0),
    ((-5.0, math.inf), -30.0, -5.0),
])
def test_predicted_sigma_preserves_one_sided_clamp(bounds, raw, expected):
    head = _head("predicted_diagonal", log_std_bounds=bounds, log_std_mode="clamp")
    torch.testing.assert_close(head._bound_log_std(torch.tensor(raw)), torch.tensor(expected))


