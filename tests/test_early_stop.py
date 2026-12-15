"""``evaluation.early_stop``: plateau detection on the periodic evaluation metric."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from dex_rl.config import (
    EarlyStopConfig,
    EarlyStopGateConfig,
    EvaluationConfig,
    ResolvedEvaluationSchedule,
)
from dex_rl.utils.early_stop import EarlyStopMonitor
from dex_rl.utils.evaluation import EvaluationResult
from dex_rl.utils.training import default_train_loop
from tests.training_fixtures import (
    _FakeAlgorithm,
    _FakeCheckpointManager,
    _FakeDistributedContext,
    _FakeEvaluationRunner,
    _FakeLogger,
    _FakeTrainingCollector,
)

METRIC = "Info/in_success_region"


def _cfg(**overrides) -> EarlyStopConfig:
    values = dict(metric=METRIC, patience_evals=3, min_gain=0.01)
    values.update(overrides)
    return EarlyStopConfig(**values)


def _metrics(success: float, **training) -> dict[str, float]:
    return {f"Eval/{METRIC}": success, "Eval/Env/ep_rew_mean": 1.0, **training}


def _monitor(cfg: EarlyStopConfig, reduce_scalar=lambda value: value) -> EarlyStopMonitor:
    return EarlyStopMonitor(cfg, reduce_scalar=reduce_scalar)


# ── config ──────────────────────────────────────────────────────────────


def test_early_stop_config_parses_and_round_trips():
    cfg = EvaluationConfig.from_dict({
        "enabled": True,
        "early_stop": {"metric": METRIC, "patience_evals": 12, "min_gain": 0.01,
                       "gate": {"metric": "Info/adr_num_increments", "min": 50}},
    })
    assert cfg.early_stop == EarlyStopConfig(
        metric=METRIC, patience_evals=12, min_gain=0.01,
        gate=EarlyStopGateConfig(metric="Info/adr_num_increments", min=50.0))
    assert EvaluationConfig.from_dict(asdict(cfg)) == cfg
    assert EvaluationConfig.from_dict({"enabled": True}).early_stop is None


def test_early_stop_config_requires_evaluation_and_sane_values():
    with pytest.raises(ValueError, match="requires evaluation.enabled"):
        EvaluationConfig.from_dict({"enabled": False, "early_stop": asdict(_cfg())})
    with pytest.raises(ValueError, match="patience_evals"):
        _cfg(patience_evals=1)
    with pytest.raises(ValueError, match="min_gain"):
        _cfg(min_gain=0.0)
    with pytest.raises(TypeError, match="unexpected"):
        EarlyStopConfig.from_dict({**asdict(_cfg()), "patience": 3})
    with pytest.raises(TypeError, match="gate.min"):
        EarlyStopGateConfig(metric="Info/adr_num_increments", min=float("nan"))
    with pytest.raises(TypeError):  # every criterion parameter is stated explicitly
        EarlyStopConfig.from_dict({"metric": METRIC})


# ── monitor ─────────────────────────────────────────────────────────────


def test_gate_waits_when_chunk_padding_has_no_metric_contributions():
    monitor = _monitor(_cfg(gate=EarlyStopGateConfig(metric=METRIC, min=0.5)))
    assert monitor.observe(1, _metrics(0.4, **{f"{METRIC}/contributed_controls": 0.0})) is None
    assert monitor.history == []
    monitor.observe(2, _metrics(0.4, **{METRIC: 0.6, f"{METRIC}/contributed_controls": 2.0}))
    assert monitor.history == [0.4]


def test_plateau_stops_after_patience_evaluations():
    monitor = _monitor(_cfg(patience_evals=3))
    verdicts = [monitor.observe(k, _metrics(0.40 + 0.002 * (k % 2))) for k in range(1, 4)]
    assert verdicts == [None, None, None]  # patience+1 points are needed
    reason = monitor.observe(4, _metrics(0.401))
    assert reason is not None and f"Eval/{METRIC}" in reason and "3 evaluations" in reason


def test_slow_steady_climb_keeps_training():
    # Each evaluation gains less than min_gain, but the best keeps moving:
    # window gain, not per-evaluation gain, decides.
    monitor = _monitor(_cfg(patience_evals=3, min_gain=0.01))
    for k in range(1, 30):
        assert monitor.observe(k, _metrics(0.10 + 0.005 * k)) is None


def test_a_late_improvement_resets_the_plateau():
    monitor = _monitor(_cfg(patience_evals=3))
    for k, value in enumerate((0.40, 0.40, 0.40, 0.45), start=1):
        assert monitor.observe(k, _metrics(value)) is None
    assert monitor.observe(5, _metrics(0.45)) is None
    assert monitor.observe(6, _metrics(0.45)) is None
    assert monitor.observe(7, _metrics(0.45)) is not None


def test_evaluations_before_the_gate_opens_are_not_recorded():
    gate = EarlyStopGateConfig(metric="Info/adr_num_increments", min=50)
    monitor = _monitor(_cfg(patience_evals=2, gate=gate))
    # High success on an easy curriculum must not count as the plateau.
    for k in range(1, 6):
        assert monitor.observe(k, _metrics(0.9, **{"Info/adr_num_increments": 20.0})) is None
    assert monitor.history == []
    for k in range(6, 8):
        assert monitor.observe(k, _metrics(0.4, **{"Info/adr_num_increments": 50.0})) is None
    # Sticky: the curriculum counts as finished even if the metric dips later.
    assert monitor.observe(8, _metrics(0.4, **{"Info/adr_num_increments": 49.0})) is not None
    assert monitor.history == [0.4, 0.4, 0.4]


def test_min_updates_delays_recording():
    monitor = _monitor(_cfg(patience_evals=2, min_updates=100))
    for k in (10, 50, 99):
        assert monitor.observe(k, _metrics(0.4)) is None
    assert monitor.history == []
    for k in (100, 200, 300):
        monitor.observe(k, _metrics(0.4))
    assert len(monitor.history) == 3


def test_missing_metrics_raise():
    with pytest.raises(KeyError, match="among the evaluation metrics"):
        _monitor(_cfg(metric="Info/typo")).observe(1, _metrics(0.4))
    gated = _monitor(_cfg(gate=EarlyStopGateConfig(metric="Info/typo", min=1)))
    with pytest.raises(KeyError, match="among the training metrics"):
        gated.observe(1, _metrics(0.4))


def test_non_finite_metrics_raise_instead_of_corrupting_the_history():
    monitor = _monitor(_cfg())
    with pytest.raises(ValueError, match="non-finite"):
        monitor.observe(1, _metrics(float("nan")))
    gated = _monitor(_cfg(gate=EarlyStopGateConfig(metric="Info/adr_num_increments", min=1)))
    with pytest.raises(ValueError, match="non-finite"):
        gated.observe(1, _metrics(0.4, **{"Info/adr_num_increments": float("inf")}))
    assert monitor.history == [] and gated.history == []


def test_gate_reads_the_cross_rank_reduced_value():
    # The training metric is rank-local; the loop hands the monitor the
    # distributed mean so every rank opens the gate on the same evaluation.
    gate = EarlyStopGateConfig(metric="Info/adr_num_increments", min=50)
    monitor = _monitor(_cfg(patience_evals=2, gate=gate), reduce_scalar=lambda value: value - 1.0)
    assert monitor.observe(1, _metrics(0.4, **{"Info/adr_num_increments": 50.0})) is None
    assert monitor.history == []  # 50 - 1 stays below the gate
    monitor.observe(2, _metrics(0.4, **{"Info/adr_num_increments": 51.0}))
    assert monitor.history == [0.4]


def test_state_dict_round_trip_continues_the_judgement():
    gate = EarlyStopGateConfig(metric="Info/adr_num_increments", min=50)
    first = _monitor(_cfg(patience_evals=3, gate=gate))
    for k in range(1, 4):
        assert first.observe(k, _metrics(0.4, **{"Info/adr_num_increments": 50.0})) is None
    resumed = _monitor(_cfg(patience_evals=3, gate=gate))
    resumed.load_state_dict(first.state_dict())
    # The gate stays open across the resume even if the metric is missing
    # its threshold in the first post-resume row; the fourth flat evaluation
    # completes the plateau.
    assert resumed.observe(4, _metrics(0.4, **{"Info/adr_num_increments": 20.0})) is not None
    with pytest.raises(KeyError):
        _monitor(_cfg()).load_state_dict({"history": []})


# ── the training loop ───────────────────────────────────────────────────


class _ImprovingEvaluationRunner(_FakeEvaluationRunner):
    """Success rises 0.02 per evaluation — a slow climb the stop must respect."""

    def run(self, *, max_env_steps: int, progress_callback=None) -> EvaluationResult:
        result = super().run(max_env_steps=max_env_steps, progress_callback=progress_callback)
        return EvaluationResult(
            episode_returns=result.episode_returns, episode_lengths=result.episode_lengths,
            info_sums={"in_success_region": 4.0 + 0.2 * len(self.max_env_steps)},
            info_counts=result.info_counts, tracked_episode_sums={},
            env_steps=result.env_steps, elapsed_seconds=result.elapsed_seconds)


def _run_config(num_updates: int, early_stop: EarlyStopConfig) -> SimpleNamespace:
    evaluation = EvaluationConfig(enabled=True, frequency_episodes=0.4, duration_episodes=0.6,
                                  early_stop=early_stop)
    return SimpleNamespace(
        algorithm="ppo", algo_cfg={}, num_updates=num_updates, evaluation=evaluation,
        evaluation_schedule=ResolvedEvaluationSchedule.from_config(
            evaluation, episode_length_steps=10, rollout_horizon=2),
        score_to_win=None)


def _run(num_updates: int, early_stop: EarlyStopConfig, runner) -> tuple:
    collector, algo, logger, ckpt = (_FakeTrainingCollector(), _FakeAlgorithm(), _FakeLogger(),
                                     _FakeCheckpointManager())
    default_train_loop(collector=collector, algo=algo, dist_ctx=_FakeDistributedContext(),
                       exp=_run_config(num_updates, early_stop), start_update=0,
                       print_logger=None, logger=logger, ckpt_mgr=ckpt, evaluation_runner=runner)
    return collector, logger, ckpt


def test_loop_stops_on_a_plateau_through_the_normal_completion_path():
    # Evaluations land after epochs 2, 4, 6 (frequency 0.4 episodes of 10
    # steps at horizon 2); constant success plateaus at the third one.
    collector, logger, ckpt = _run(50, _cfg(patience_evals=2), _FakeEvaluationRunner())
    assert collector.train_epochs == 6
    assert ckpt.final_update == 6 and ckpt.marked_path == "last_fake_ep_6.pth"
    last_update, last_metrics = logger.records[-1]
    assert last_update == 5
    assert last_metrics["Train/early_stopped"] == 1.0
    assert last_metrics[f"Eval/{METRIC}"] == pytest.approx(0.4)


def test_loop_keeps_training_while_evaluation_still_improves():
    collector, logger, ckpt = _run(12, _cfg(patience_evals=2), _ImprovingEvaluationRunner())
    assert collector.train_epochs == 12 and ckpt.final_update == 12
    assert not any("Train/early_stopped" in metrics for _, metrics in logger.records)


def test_plateau_on_the_final_budgeted_update_is_not_labelled_early():
    # The third evaluation lands on the budget's last update: the budget ends
    # the run and the telemetry must say so, not "early stop".
    collector, logger, ckpt = _run(6, _cfg(patience_evals=2), _FakeEvaluationRunner())
    assert collector.train_epochs == 6 and ckpt.final_update == 6
    assert not any("Train/early_stopped" in metrics for _, metrics in logger.records)


def test_loop_checkpoints_the_monitor_and_resumes_from_it():
    # First segment: two evaluations, no plateau yet; its checkpoints carry
    # the monitor's history.
    cfg = _cfg(patience_evals=3)
    collector, logger, ckpt = _run(4, cfg, _FakeEvaluationRunner())
    assert collector.train_epochs == 4
    saved = ckpt.last_train_loop_state
    assert saved["early_stop"] == {"history": [0.4, 0.4], "gate_open": True}

    # Second segment resumes with that state: evaluations after epochs 6 and 8
    # bring the history to four flat points, so it stops at update 7 instead
    # of waiting out a fresh patience window.
    collector2, algo2, logger2, ckpt2 = (_FakeTrainingCollector(), _FakeAlgorithm(), _FakeLogger(),
                                         _FakeCheckpointManager())
    default_train_loop(collector=collector2, algo=algo2, dist_ctx=_FakeDistributedContext(),
                       exp=_run_config(50, cfg), start_update=4, print_logger=None,
                       logger=logger2, ckpt_mgr=ckpt2, evaluation_runner=_FakeEvaluationRunner(),
                       train_loop_state=saved)
    assert ckpt2.final_update == 8
    assert logger2.records[-1][1]["Train/early_stopped"] == 1.0
    assert ckpt2.last_train_loop_state["early_stop"]["history"] == [0.4] * 4
