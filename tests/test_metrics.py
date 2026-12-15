"""``MetricAccumulator`` and the device-tensor contract ``compute_all`` returns."""
import pytest
import torch

from dex_rl.core.losses import Loss, LossRegistry
from dex_rl.utils.metrics import MetricAccumulator


class _ConstantLoss(Loss):
    """A loss whose value is fixed, so the accumulator's arithmetic is checkable."""
    consumes = ("x",)

    def __init__(self, value: float, **kw) -> None:
        super().__init__(**kw)
        self.value = value

    def compute(self, x, **kw):
        return x * self.value, {}


class _ReportingLoss(Loss):
    """A loss that reports metrics through the channel."""
    consumes = ("x",)
    produces = ("doubled",)

    def compute(self, x, **kw):
        with torch.no_grad():
            return x, {"doubled": x * 2.0}


# ---------------------------------------------------------------------------
# The registry's contract
# ---------------------------------------------------------------------------

def test_compute_all_returns_detached_tensors():
    """Scalars come back as tensors, not floats: reading each one costs a
    device-to-host sync per loss per minibatch, and they are only logged."""
    registry = LossRegistry()
    registry.add(_ConstantLoss(2.0, name="a", apply_at="policy"))
    registry.add(_ConstantLoss(3.0, name="b", apply_at="policy"))

    total, logs = registry.compute_all(apply_at="policy",
                                       x=torch.tensor(1.0, requires_grad=True))

    assert set(logs) == {"a", "b"}
    for name, value in logs.items():
        assert isinstance(value, torch.Tensor), name
        assert not value.requires_grad, f"{name} still carries the autograd graph"
        assert value.grad_fn is None, name
    assert total.requires_grad, "the summed loss must still be differentiable"


def test_compute_all_weights_the_total_but_not_the_logs():
    """Logged scalars are unweighted — the weight belongs to the objective."""
    registry = LossRegistry()
    registry.add(_ConstantLoss(2.0, name="a", weight=10.0, apply_at="policy"))

    total, logs = registry.compute_all(apply_at="policy", x=torch.tensor(1.0))

    assert float(logs["a"]) == pytest.approx(2.0)
    assert float(total) == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# The metrics channel
# ---------------------------------------------------------------------------

def test_reported_metrics_land_beside_the_scalars_and_are_detached():
    """A reported metric is logged under its own flat key, not the loss's, so
    ``build_metrics`` maps it exactly as it always has."""
    registry = LossRegistry()
    registry.add(_ReportingLoss(name="reporter", weight=2.0))

    total, logs = registry.compute_all(x=torch.tensor(3.0, requires_grad=True))

    assert set(logs) == {"reporter", "doubled"}
    assert float(logs["reporter"]) == pytest.approx(3.0)
    assert float(logs["doubled"]) == pytest.approx(6.0)
    assert logs["doubled"].grad_fn is None
    assert float(total) == pytest.approx(6.0)   # weight applies to the loss only


def test_a_metric_colliding_with_another_loss_is_rejected_at_registration():
    """Both land in one flat dict, so one would overwrite the other. Caught at
    construction — before a run spends GPU time logging a wrong number."""
    registry = LossRegistry()
    registry.add(_ReportingLoss(name="first"))

    with pytest.raises(ValueError, match="doubled"):
        registry.add(_ReportingLoss(name="second"))


def test_a_metric_colliding_with_a_loss_name_is_rejected_at_registration():
    registry = LossRegistry()
    registry.add(_ConstantLoss(1.0, name="doubled"))

    with pytest.raises(ValueError, match="doubled"):
        registry.add(_ReportingLoss(name="reporter"))


def test_re_adding_under_the_same_name_replaces_rather_than_collides():
    """``add`` has always overwritten by name; its own keys must not read as a
    collision with the instance it replaces."""
    registry = LossRegistry()
    registry.add(_ReportingLoss(name="reporter"))
    registry.add(_ReportingLoss(name="reporter"))

    assert len(registry) == 1


def test_reporting_an_undeclared_metric_raises():
    """``add`` reserves the declared keys against every other loss, so a key
    that skipped that check is a key nothing tested for collisions."""

    class _Undeclared(Loss):
        consumes = ("x",)
        produces = ("declared",)

        def compute(self, x, **kw):
            return x, {"declared": x, "smuggled": x}

    registry = LossRegistry()
    registry.add(_Undeclared(name="sneaky"))

    with pytest.raises(ValueError, match="smuggled"):
        registry.compute_all(x=torch.tensor(1.0))


def test_failing_to_report_a_declared_metric_raises():
    """The other direction: a declared key its consumers would silently lose."""

    class _Missing(Loss):
        consumes = ("x",)
        produces = ("declared",)

        def compute(self, x, **kw):
            return x, {}

    registry = LossRegistry()
    registry.add(_Missing(name="forgetful"))

    with pytest.raises(ValueError, match="declared"):
        registry.compute_all(x=torch.tensor(1.0))


# ---------------------------------------------------------------------------
# The accumulator
# ---------------------------------------------------------------------------

def test_mean_matches_the_python_float_average():
    """Spelled out against the arithmetic it replaces, so a regression in the
    device path shows up as a number rather than as a shape."""
    accumulator = MetricAccumulator()
    for value in (1.0, 2.0, 6.0):
        accumulator.add({"loss": torch.tensor(value)})

    assert accumulator.mean()["loss"] == pytest.approx(3.0)


def test_host_floats_and_device_tensors_accumulate_together():
    """Both callers mix them — a learning rate beside a loss scalar."""
    accumulator = MetricAccumulator()
    accumulator.add({"loss": torch.tensor(1.0), "count": 4.0})
    accumulator.add({"loss": torch.tensor(3.0), "count": 6.0})

    result = accumulator.mean()
    assert result["loss"] == pytest.approx(2.0)
    assert result["count"] == pytest.approx(5.0)
    assert all(isinstance(v, float) for v in result.values())


def test_each_metric_is_averaged_over_its_own_occurrences():
    """A metric present in only some steps is averaged over those steps.

    The loop this replaces divided everything by the minibatch count, which is
    the same whenever every metric appears every step — true for both callers
    today — and undercounts otherwise.
    """
    accumulator = MetricAccumulator()
    accumulator.add({"always": torch.tensor(2.0), "sometimes": torch.tensor(10.0)})
    accumulator.add({"always": torch.tensor(4.0)})

    result = accumulator.mean()
    assert result["always"] == pytest.approx(3.0)
    assert result["sometimes"] == pytest.approx(10.0)


def test_an_empty_accumulator_yields_no_metrics():
    assert MetricAccumulator().mean() == {}
    assert len(MetricAccumulator()) == 0


def test_a_graph_attached_scalar_is_accepted_and_read_back_as_a_float():
    """Callers hand it live loss scalars, so it has to take them and hand back
    plain numbers — it detaches on the way in rather than pinning every step's
    autograd graph until the metrics are read."""
    accumulator = MetricAccumulator()
    parameter = torch.tensor(2.0, requires_grad=True)
    accumulator.add({"loss": parameter * 3.0})

    result = accumulator.mean()
    assert result["loss"] == pytest.approx(6.0)
    assert isinstance(result["loss"], float)


def test_a_non_scalar_tensor_is_rejected_where_it_is_handed_over():
    """``torch.stack`` in ``mean()`` would fail on a shape mismatch without
    saying which metric carried the offending shape."""
    accumulator = MetricAccumulator()

    with pytest.raises(ValueError, match="per_token"):
        accumulator.add({"per_token": torch.zeros(4)})

    assert "per_token" not in accumulator


def test_a_metric_cannot_switch_between_a_tensor_and_a_host_float():
    """The host and device sums are separate: a metric that switches leaves a
    partial sum in each while its count covers both, so the mean would be one
    partial over the combined count — wrong, and not obviously so."""
    accumulator = MetricAccumulator()
    accumulator.add({"loss": torch.tensor(1.0), "lr": 3.0})

    with pytest.raises(ValueError, match="loss"):
        accumulator.add({"loss": 2.0})
    with pytest.raises(ValueError, match="lr"):
        accumulator.add({"lr": torch.tensor(4.0)})

    # The rejected values left no count behind.
    result = accumulator.mean()
    assert result["loss"] == pytest.approx(1.0)
    assert result["lr"] == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# Metric-name mapping
# ---------------------------------------------------------------------------

def test_behavior_policy_kl_lands_under_train() -> None:
    from dex_rl.utils.logger import build_metrics

    metrics = build_metrics({"approx_kl": 0.01, "kl_vs_behavior": 0.01})

    assert metrics["Train/approx_kl"] == 0.01
    assert metrics["Train/kl_vs_behavior"] == 0.01
    assert "Loss/kl_vs_behavior" not in metrics


def test_every_learning_rate_lands_under_train():
    """A learning rate is not a loss.

    Unmapped keys fall through to ``Loss/<key>``, which put the off-policy
    critic and temperature rates under ``Loss/critic_lr`` and ``Loss/alpha_lr``
    while the actor's sat correctly at ``Train/lr`` — so a dashboard row for the
    three of them could not be built from one namespace. The same fallthrough
    once filed episode stats as ``Loss/episode_reward``.
    """
    from dex_rl.utils.logger import build_metrics

    metrics = build_metrics({"lr": 3e-4, "critic_lr": 1e-3, "alpha_lr": 5e-4})

    assert metrics["Train/lr"] == 3e-4
    assert metrics["Train/critic_lr"] == 1e-3
    assert metrics["Train/alpha_lr"] == 5e-4
    assert not [k for k in metrics if k.startswith("Loss/") and k.endswith("lr")]


def test_the_first_store_does_not_alias_the_callers_tensor():
    """A cudagraph replay overwrites its output buffers in place.

    So an accumulator that keeps the caller's tensor is not holding the value it
    was given, it is holding a window onto whatever that buffer contains later.
    `compile_mode: reduce-overhead` is cudagraph trees, and it hit exactly this:
    torch raised "accessing tensor output of CUDAGraphs that has been
    overwritten by a subsequent run" on the second gradient step. Where torch
    does not detect it, the running mean is silently wrong instead.

    Mutating in place is how that reproduces without a GPU. Only the first store
    is at risk — every later one is a fresh tensor from the add.
    """
    accumulator = MetricAccumulator()
    reused_buffer = torch.tensor(1.0)

    accumulator.add({"m": reused_buffer})
    reused_buffer.fill_(99.0)          # what the next replay does to the buffer
    accumulator.add({"m": torch.tensor(3.0)})

    assert accumulator.mean()["m"] == pytest.approx(2.0)


def test_sectioned_info_extras_keep_their_section():
    from dex_rl.utils.logger import build_metrics

    metrics = build_metrics({}, info_extras={"Datasets/episodes": 12.0,
                                             "Datasets/return/walker_stand": 300.0,
                                             "success": 0.5})
    assert metrics["Datasets/episodes"] == 12.0
    assert metrics["Datasets/return/walker_stand"] == 300.0
    assert metrics["Info/success"] == 0.5


def test_a_sectioned_info_key_may_not_shadow_a_built_metric():
    from dex_rl.utils.logger import build_metrics

    with pytest.raises(ValueError, match="Env/ep_rew_mean"):
        build_metrics({}, episode_reward=1.0, info_extras={"Env/ep_rew_mean": 99.0})
    # Reserved whether or not this call built it: without a completed episode the collector
    # passes episode_reward=None, and the best-checkpoint selector only checks presence.
    with pytest.raises(ValueError, match="Env/ep_rew_mean"):
        build_metrics({}, episode_reward=None, info_extras={"Env/ep_rew_mean": 99.0})
    # ``Train/kl`` is PPO vocabulary: reserved only when this call renamed ``kl`` from ``logs``.
    with pytest.raises(ValueError, match="Train/kl"):
        build_metrics({"kl": 0.01}, info_extras={"Train/kl": 0.0})
    assert build_metrics({}, env_steps=1, info_extras={"Train/kl": 0.0})["Train/kl"] == 0.0
    # A sectioned info key may not take a name ``logs`` already carries either.
    with pytest.raises(ValueError, match="Perf/t_step"):
        build_metrics({"Perf/t_step": 1.0}, info_extras={"Perf/t_step": 2.0})


def test_info_extras_round_trip_of_the_same_value_is_idempotent():
    """dex-scale's learner passes its already-sectioned ``Info/`` metrics through ``logs`` and,
    stripped of the prefix, through ``info_extras``: the same value re-derived is not a
    collision but the pre-guard idempotent overwrite."""
    from dex_rl.utils.logger import build_metrics

    logs = {"Info/success": 0.5, "Info/lift_reward": 2.0, "policy_loss": 1.0}
    metrics = build_metrics(logs, env_steps=1, info_extras={"success": 0.5, "lift_reward": 2.0})
    assert metrics["Info/success"] == 0.5 and metrics["Info/lift_reward"] == 2.0
    assert metrics["Loss/policy"] == 1.0


def test_a_nested_info_key_round_trips_to_one_series():
    """dex-scale flattens Isaac Lab's ``extras["log"]`` into ``Info/log/Metrics/<x>`` and passes
    the stripped ``log/Metrics/<x>`` through ``info_extras`` too. The stripped key keeps its
    slashes, so without the ``Info/<k>`` check it came back as a bare ``log/`` section next
    to the ``Info/`` series it duplicates."""
    from dex_rl.utils.logger import build_metrics

    logs = {"Info/log/Metrics/success_rate": 0.7, "policy_loss": 1.0}
    metrics = build_metrics(logs, env_steps=1, info_extras={"log/Metrics/success_rate": 0.7})
    assert metrics["Info/log/Metrics/success_rate"] == 0.7
    assert "log/Metrics/success_rate" not in metrics
    assert not [k for k in metrics if k.startswith("log/")]


def test_the_info_round_trip_does_not_compare_values():
    """The round-trip check is on the key alone: under DDP ``mean_episode_extras`` is per
    rank, so a value-dependent guard could raise on one rank only and hang the others at
    the next collective. The entry that arrived through ``logs`` stays."""
    from dex_rl.utils.logger import build_metrics

    metrics = build_metrics({"Info/success": 0.5}, env_steps=1, info_extras={"success": 0.25})
    assert metrics["Info/success"] == 0.5


def test_reservation_is_call_local_so_an_off_policy_run_may_log_an_env_kl():
    """The rename table is PPO / DAgger vocabulary; TD3 and SAC never build ``Train/kl``, so an
    env info key ``kl`` in an off-policy run lands under ``Info/`` instead of being refused as
    a collision with a metric nobody built. The logger-owned episode / throughput names stay
    reserved on every call."""
    from dex_rl.utils.logger import build_metrics

    metrics = build_metrics({"critic_loss": 0.5, "actor_loss": -1.0}, env_steps=1,
                            info_extras={"kl": 0.3})
    assert metrics["Info/kl"] == 0.3 and "Train/kl" not in metrics
    with pytest.raises(ValueError, match="Perf/env_steps"):
        build_metrics({}, env_steps=1, info_extras={"Perf/env_steps": 5})
