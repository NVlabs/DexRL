"""The optional TD3 pre-tanh penalty restores saturated actor gradients."""

import copy

import pytest
import torch
from fixtures import (
    make_off_policy,
    make_off_policy_algo_cfg,
    make_policy,
    make_q_critic_cfg,
    make_recurrent_off_policy,
)

import dex_rl.algos.off_policy as off_policy_package
from dex_rl.algos.losses import PreTanhPenalty, QValueLoss, TD3ActorLoss
from dex_rl.algos.off_policy import OffPolicy
from dex_rl.config import TrainingRunConfig
from dex_rl.config_data import config_root
from dex_rl.utils.distributions import TruncatedGaussian
from dex_rl.utils.logger import build_metrics
from dex_rl.utils.metrics import MetricAccumulator
from neural_blocks.utils.yaml_load import load_yaml

BOUND = {"enabled": True, "type": "bound", "coef": 1.0e-4, "soft_bound": 3.0}
L2 = {"enabled": True, "type": "l2", "coef": 1.0e-4}
PenaltyScalar = bool | int | float | str | None


@pytest.mark.parametrize(
    "penalty",
    [
        pytest.param(True, id="true-is-not-a-block"),
        pytest.param(False, id="false-is-not-a-block"),
        pytest.param(0, id="zero-is-not-a-block"),
        pytest.param(1, id="number-is-not-a-block"),
        pytest.param([], id="empty-list-is-not-a-block"),
        pytest.param({}, id="missing-enabled"),
        pytest.param({"enabled": "yes"}, id="enabled-must-be-bool"),
        pytest.param({"enabled": 1}, id="numeric-enabled-refused"),
        pytest.param({"enabled": True}, id="missing-type-and-coef"),
        pytest.param({"enabled": True, "type": "bound"}, id="missing-coef"),
        pytest.param({"enabled": True, "coef": 1e-4}, id="missing-type"),
        pytest.param({**BOUND, "type": "huber"}, id="unsupported-type"),
        pytest.param({**BOUND, "soft_bounds": 3.0}, id="unknown-key"),
        pytest.param({"enabled": False, "weight": 1e-4}, id="unknown-key-while-disabled"),
        pytest.param({**L2, "soft_bound": 3.0}, id="l2-refuses-soft-bound"),
        pytest.param({**L2, "soft_bound": None}, id="l2-refuses-null-soft-bound"),
        pytest.param(
            {key: value for key, value in BOUND.items() if key != "soft_bound"},
            id="bound-requires-soft-bound",
        ),
        *[
            pytest.param({**BOUND, key: value}, id=f"{key}-{label}")
            for key in ("coef", "soft_bound")
            for label, value in (
                ("true", True),
                ("false", False),
                ("string", "1"),
                ("null", None),
                ("zero", 0),
                ("negative", -1),
                ("nan", float("nan")),
                ("positive-inf", float("inf")),
                ("negative-inf", -float("inf")),
            )
        ],
    ],
)
def test_invalid_penalty_fails_at_construction(
    penalty: PenaltyScalar | list[PenaltyScalar] | dict[str, PenaltyScalar],
) -> None:
    with pytest.raises(ValueError, match="pre_tanh_penalty"):
        make_off_policy(3, 2, policy_loss="td3", pre_tanh_penalty=penalty)


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("enabled", "yes", id="string-enabled"),
        pytest.param("type", "huber", id="unknown-kind"),
        pytest.param("coef", "1e-4", id="yaml-scientific-notation-string"),
        pytest.param("soft_bound", True, id="boolean-bound"),
    ],
)
def test_invalid_penalty_names_received_value_and_type(field: str, value: PenaltyScalar) -> None:
    with pytest.raises(ValueError, match=f"pre_tanh_penalty.{field}") as exc:
        make_off_policy(3, 2, policy_loss="td3", pre_tanh_penalty={**BOUND, field: value})
    assert repr(value) in str(exc.value)
    assert type(value).__name__ in str(exc.value)


@pytest.mark.parametrize("penalty", [pytest.param(BOUND, id="bound"), pytest.param(L2, id="l2")])
def test_sac_rejects_an_enabled_penalty(penalty: dict[str, bool | str | float]) -> None:
    with pytest.raises(ValueError, match="pre_tanh_penalty.*td3"):
        make_off_policy(3, 2, policy_loss="sac", pre_tanh_penalty=penalty.copy())


def test_old_spelling_is_rejected_instead_of_silently_disabling_penalty() -> None:
    with pytest.raises(ValueError, match="raw_mean_bounds.*pre_tanh_penalty"):
        make_off_policy(
            3, 2, policy_loss="td3", raw_mean_bounds={"weight": 1e-4, "soft_bound": 5.0}
        )


def test_launch_config_names_the_replacement_for_old_spelling() -> None:
    cfg = load_yaml(str(config_root() / "cartpole" / "dex_rl_td3_cfg.yaml"))
    cfg["algo_cfg"]["raw_mean_bounds"] = {"weight": 1e-4, "soft_bound": 5.0}
    with pytest.raises(ValueError, match="raw_mean_bounds -> algo_cfg.pre_tanh_penalty"):
        TrainingRunConfig.from_dex_rl_cfg(
            cfg, task_id="Isaac-Cartpole-Direct-v0", algorithm="td3", num_envs=4, device="cpu"
        )


class OwnLossesTD3(OffPolicy):
    def register_losses(self) -> None:
        self.losses.add(QValueLoss(name="q_loss", apply_at="critic"))
        self.losses.add(TD3ActorLoss(name="actor_loss", apply_at="policy"))


def test_subclass_cannot_silently_drop_an_enabled_penalty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(off_policy_package, "OffPolicy", OwnLossesTD3)
    with pytest.raises(ValueError, match="pre_tanh_penalty.*register_losses"):
        make_off_policy(3, 2, policy_loss="td3", pre_tanh_penalty=BOUND.copy())


@pytest.mark.parametrize("penalty", [None, {"enabled": False}])
def test_subclass_can_replace_losses_when_penalty_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
    penalty: dict[str, bool] | None,
) -> None:
    monkeypatch.setattr(off_policy_package, "OffPolicy", OwnLossesTD3)
    algo, _, _ = make_off_policy(3, 2, policy_loss="td3", pre_tanh_penalty=penalty)
    assert {loss.name for loss in algo.losses} == {"q_loss", "actor_loss"}


@pytest.mark.parametrize(
    "squash,tanh_loc",
    [
        pytest.param("tanh", False, id="tanh-family"),
        pytest.param("truncated", False, id="truncated-without-tanh-loc"),
    ],
)
def test_unsupported_td3_heads_fail_at_construction(squash: str, tanh_loc: bool) -> None:
    policy = make_policy(
        3,
        2,
        value_head=False,
        sigma_mode="fixed",
        fixed_sigma=0.1,
        squash=squash,
        tanh_loc=tanh_loc,
        action_bounds=[-1.0, 1.0],
    )
    cfg = make_off_policy_algo_cfg(
        3,
        2,
        1,
        policy_loss="td3",
        pre_tanh_penalty=BOUND.copy(),
        replay={"min_complete_slots": 1},
    )
    with pytest.raises(ValueError, match="pre_tanh_penalty.*truncated.*tanh_loc"):
        OffPolicy(policy, None, cfg, q_critic_cfg=make_q_critic_cfg(3, 2), rollout_horizon=4)


@pytest.mark.parametrize("penalty", [pytest.param(BOUND, id="bound"), pytest.param(L2, id="l2")])
def test_registration_uses_single_schema_and_coefficient(
    penalty: dict[str, bool | str | float],
) -> None:
    algo, _, _ = make_off_policy(3, 2, policy_loss="td3", pre_tanh_penalty=penalty.copy())
    term = algo.losses["pre_tanh_penalty"]
    assert type(term) is PreTanhPenalty
    assert term.apply_at == "policy" and term.weight == penalty["coef"]
    assert term.penalty == penalty["type"]
    assert term.soft_bound == penalty.get("soft_bound")
    assert {term.name for term in algo.losses} == {"q_loss", "actor_loss", "pre_tanh_penalty"}
    assert algo._cfg["pre_tanh_penalty"] == penalty
    assert algo.pre_tanh_penalty.type == penalty["type"]
    assert algo.pre_tanh_penalty.coef == penalty["coef"]
    assert algo.pre_tanh_penalty.soft_bound == penalty.get("soft_bound")


@pytest.mark.parametrize("kind", ["bound", "l2"])
def test_loss_arithmetic_and_detached_diagnostics(kind: str) -> None:
    raw = torch.tensor([[0.5, -4.0], [2.0, 10.0]], requires_grad=True)
    loss = PreTanhPenalty(name="penalty", penalty=kind, soft_bound=3.0 if kind == "bound" else None)
    value, metrics = loss.compute(pre_tanh_loc=raw)
    if kind == "bound":
        expected_value = torch.tensor((1.0 + 49.0) / 2)
        expected_gradient = torch.tensor([[0.0, -1.0], [0.0, 7.0]])
    else:
        expected_value = torch.tensor((0.25 + 16.0 + 4.0 + 100.0) / 2)
        expected_gradient = raw.detach()
    torch.testing.assert_close(value, expected_value)
    (gradient,) = torch.autograd.grad(value, raw)
    torch.testing.assert_close(gradient, expected_gradient)
    assert set(metrics) == set(loss.produces) == {"pre_tanh_abs_mean", "pre_tanh_absmax"}
    torch.testing.assert_close(metrics["pre_tanh_abs_mean"], torch.tensor(16.5 / 4))
    torch.testing.assert_close(metrics["pre_tanh_absmax"], torch.tensor(10.0))
    assert all(
        metric.ndim == 0 and not metric.requires_grad and metric.device == raw.device
        for metric in metrics.values()
    )


def test_bound_has_no_loss_or_gradient_inside_including_boundary() -> None:
    raw = torch.tensor([[-3.0, -1.0], [0.0, 3.0]], requires_grad=True)
    value, _ = PreTanhPenalty(name="penalty", penalty="bound", soft_bound=3.0).compute(
        pre_tanh_loc=raw
    )
    value.backward()
    assert value.item() == 0.0
    assert torch.count_nonzero(raw.grad) == 0


@pytest.mark.parametrize("kind", ["bound", "l2"])
@pytest.mark.parametrize(
    "dtype", [pytest.param(torch.float16, id="fp16"), pytest.param(torch.bfloat16, id="bf16")]
)
@pytest.mark.parametrize(
    "magnitude", [pytest.param(9.0, id="saturated"), pytest.param(300.0, id="large-finite")]
)
def test_low_precision_loss_and_diagnostics_use_fp32_without_losing_gradients(
    kind: str,
    dtype: torch.dtype,
    magnitude: float,
) -> None:
    raw = torch.tensor([[0.25, -magnitude], [3.5, magnitude]], dtype=dtype, requires_grad=True)
    loss = PreTanhPenalty(name="penalty", penalty=kind, soft_bound=3.0 if kind == "bound" else None)
    with torch.autocast("cpu", dtype=dtype):
        value, metrics = loss.compute(pre_tanh_loc=raw)
        weighted = BOUND["coef"] * value
    fp32 = raw.detach().float()
    excess = (fp32.abs() - 3.0).clamp_min(0) if kind == "bound" else fp32.abs()
    expected_value = excess.square().sum() / 2
    expected_gradient = BOUND["coef"] * fp32.sign() * excess
    assert value.dtype == torch.float32 and torch.isfinite(value)
    torch.testing.assert_close(value, expected_value, rtol=0, atol=0)
    (gradient,) = torch.autograd.grad(weighted, raw)
    torch.testing.assert_close(gradient, expected_gradient.to(dtype), rtol=0, atol=0)
    for key, expected in (
        ("pre_tanh_abs_mean", fp32.abs().mean()),
        ("pre_tanh_absmax", fp32.abs().max()),
    ):
        assert metrics[key].dtype == torch.float32 and not metrics[key].requires_grad
        torch.testing.assert_close(metrics[key], expected, rtol=0, atol=0)


def test_bfloat16_diagnostics_accumulate_without_low_precision_drift() -> None:
    raw = torch.full((4, 3), 1.3, dtype=torch.bfloat16)
    loss = PreTanhPenalty(name="penalty", penalty="bound", soft_bound=3.0)
    accumulator = MetricAccumulator()
    for _ in range(512):
        _, metrics = loss.compute(pre_tanh_loc=raw)
        accumulator.add(metrics)
    expected = raw[0, 0].float().item()
    assert accumulator.mean() == {
        "pre_tanh_abs_mean": expected,
        "pre_tanh_absmax": expected,
    }


def test_reported_absmax_is_the_mean_of_actor_batch_maxima() -> None:
    loss = PreTanhPenalty(name="penalty", penalty="bound", soft_bound=3.0)
    accumulator = MetricAccumulator()
    for raw in (torch.tensor([[0.0, 1.0]]), torch.tensor([[0.0, 9.0]])):
        _, metrics = loss.compute(pre_tanh_loc=raw)
        accumulator.add(metrics)
    reported = build_metrics(accumulator.mean())
    assert reported["Train/pre_tanh_absmax"] == 5.0
    assert reported["Train/pre_tanh_abs_mean"] == 2.5


@pytest.mark.parametrize(
    "shape", [pytest.param((4, 2), id="feedforward"), pytest.param((4, 3, 2), id="sequence")]
)
def test_bound_five_preserves_original_weighted_gradient(shape: tuple[int, ...]) -> None:
    penalty_cfg = {**BOUND, "soft_bound": 5.0}
    algo, _, _ = make_off_policy(3, 2, policy_loss="td3", pre_tanh_penalty=penalty_cfg)
    raw = torch.tensor([12.0, -12.0]).expand(shape).clone().requires_grad_()
    dist = TruncatedGaussian(raw, torch.full_like(raw, 0.1), -1.0, 1.0, tanh_loc=True)
    action, ctx = algo._actor_action_and_context(dist)
    assert ctx["pre_tanh_loc"] is dist.raw_loc
    assert torch.equal(action.abs(), torch.ones_like(action))
    (td3_chain,) = torch.autograd.grad(action.sum(), raw, retain_graph=True)
    assert torch.count_nonzero(td3_chain) == 0
    penalty, _ = algo.losses["pre_tanh_penalty"].compute(**ctx)
    assert penalty.item() == 2 * 7**2
    weighted, logs = algo.losses.compute_all(
        apply_at="policy",
        q_values_pi=torch.zeros((2, *shape[:-1])),
        **ctx,
    )
    torch.testing.assert_close(weighted, BOUND["coef"] * penalty)
    torch.testing.assert_close(logs["pre_tanh_penalty"], penalty.detach())
    (gradient,) = torch.autograd.grad(weighted, raw)
    expected = 2 * BOUND["coef"] * raw.detach().sign() * 7 / raw[..., 0].numel()
    torch.testing.assert_close(gradient, expected)


@pytest.mark.parametrize(
    "recurrent",
    [pytest.param(False, id="feedforward"), pytest.param(True, id="recurrent-with-burn-in")],
)
@pytest.mark.parametrize("penalty", [pytest.param(BOUND, id="bound"), pytest.param(L2, id="l2")])
def test_real_actor_forward_restores_saturated_gradient(
    recurrent: bool,
    penalty: dict[str, bool | str | float],
) -> None:
    if recurrent:
        algo, policy, _ = make_recurrent_off_policy(
            3,
            2,
            num_envs=4,
            policy_loss="td3",
            seq_length=3,
            burn_in=2,
            state_init="zero",
            pre_tanh_penalty=penalty.copy(),
        )
        batch = {
            "obs": torch.randn(4, 6, 3),
            "action": torch.zeros(4, 6, 2),
            "done": torch.zeros(4, 6),
        }
        expected_shape = (4, 3, 2)
    else:
        algo, policy, _ = make_off_policy(3, 2, policy_loss="td3", pre_tanh_penalty=penalty.copy())
        batch = {"obs": torch.randn(4, 3), "action": torch.zeros(4, 2)}
        expected_shape = (4, 2)
    mean = policy.action_head.mean_layer
    with torch.no_grad():
        mean.weight.zero_()
        mean.bias.copy_(torch.tensor([12.0, -12.0]))
    ctx = algo.build_actor_context(batch)
    # Recurrent loss rows exclude both burn-in and the bootstrap-only tail.
    assert ctx["pre_tanh_loc"].shape == expected_shape
    torch.testing.assert_close(ctx["pre_tanh_loc"], mean.bias.expand(expected_shape))
    actor_loss, _ = algo.losses["actor_loss"].compute(**ctx)
    (original_gradient,) = torch.autograd.grad(actor_loss, mean.bias, retain_graph=True)
    assert torch.count_nonzero(original_gradient) == 0
    total, logs = algo.losses.compute_all(apply_at="policy", **ctx)
    total.backward()
    magnitude = 18e-4 if penalty["type"] == "bound" else 24e-4
    torch.testing.assert_close(mean.bias.grad, torch.tensor([magnitude, -magnitude]))
    torch.testing.assert_close(logs["pre_tanh_abs_mean"], torch.tensor(12.0))
    torch.testing.assert_close(logs["pre_tanh_absmax"], torch.tensor(12.0))
    before = mean.bias.detach().clone()
    algo.optimizer.step()
    assert (mean.bias.detach().abs() < before.abs()).all()


@pytest.mark.parametrize("policy_loss", ["td3", "sac"])
def test_default_null_and_disabled_preserve_actor_math_and_rng(policy_loss: str) -> None:
    results = []
    for extra in ({}, {"pre_tanh_penalty": None}, {"pre_tanh_penalty": {"enabled": False}}):
        torch.manual_seed(7)
        algo, policy, _ = make_off_policy(3, 2, policy_loss=policy_loss, **extra)
        assert algo.pre_tanh_penalty is None
        assert "pre_tanh_penalty" not in algo.losses
        assert "pre_tanh_penalty" in algo._cfg
        batch = {"obs": torch.randn(4, 3), "action": torch.zeros(4, 2)}
        ctx = algo.build_actor_context(batch)
        assert "pre_tanh_loc" not in ctx
        total, logs = algo.losses.compute_all(apply_at="policy", **ctx)
        assert "pre_tanh_abs_mean" not in logs and "pre_tanh_absmax" not in logs
        total.backward()
        algo.optimizer.step()
        results.append(
            (copy.deepcopy(policy.state_dict()), total.detach(), logs, torch.get_rng_state())
        )
    first = results[0]
    for result in results[1:]:
        for key in first[0]:
            torch.testing.assert_close(first[0][key], result[0][key], rtol=0, atol=0)
        torch.testing.assert_close(first[1], result[1], rtol=0, atol=0)
        assert first[2].keys() == result[2].keys()
        for key in first[2]:
            torch.testing.assert_close(first[2][key], result[2][key], rtol=0, atol=0)
        assert torch.equal(first[3], result[3])


def test_pre_tanh_metrics_keep_train_and_loss_namespaces() -> None:
    metrics = build_metrics(
        {"pre_tanh_penalty": 0.5, "pre_tanh_abs_mean": 1.5, "pre_tanh_absmax": 8.0}
    )
    assert metrics["Loss/pre_tanh_penalty"] == 0.5
    assert metrics["Train/pre_tanh_abs_mean"] == 1.5
    assert metrics["Train/pre_tanh_absmax"] == 8.0
    assert "Loss/pre_tanh_abs_mean" not in metrics and "Loss/pre_tanh_absmax" not in metrics
