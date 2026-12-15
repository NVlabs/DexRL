"""RND exploration module unit tests.

The oracle test ports the OpenAI reference semantics (openai/
random-network-distillation) verbatim — per-key running whitening with a
clip, mean-squared embedding error, per-env RewardForwardFilter over time
(never reset at episode ends), division by the running std of the filtered
values with no mean subtraction — and checks the module reproduces them
across sequential rollouts. Tolerances cover the two documented
implementation deltas: RunningNorm's eps inside the sqrt and its zero
(vs 1e-4) count seed.
"""
from __future__ import annotations

import copy
import logging

import pytest
import torch

from dex_rl.algos.exploration import RND, build_exploration_module
from dex_rl.core.types import TensorSpec
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.reward_norm import RewardNormalizer

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

T, N, D = 8, 4, 6
EMBED = 16


def _graph_cfg(obs_key: str, obs_dim: int, hidden_dims, embed_dim: int = EMBED) -> dict:
    return {
        "embed": {
            "type": "MLPHeadBlock",
            "input_dim": obs_dim,
            "output_dim": embed_dim,
            "hidden_dims": list(hidden_dims),
            "activation": "elu",
            "inputs": {"emb": obs_key},
            "outputs": {"prediction": "rnd_emb"},
        }
    }


def _expl_cfg(obs_dim: int = D, obs_key: str = "obs", **overrides) -> dict:
    cfg = {
        "type": "dex_rl.algos.exploration.rnd.RND",
        "weight": 1.0,
        "obs_specs": {obs_key: "???"},
        "obs_clip": 5.0,
        "reward_normalization": {"enabled": True, "mode": "return_std",
                                 "g_max": float("inf"), "clip": None},
        "update_proportion": 1.0,
        "predictor_update": "first_epoch",
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        "target_graph": _graph_cfg(obs_key, obs_dim, [32]),
        "predictor_graph": _graph_cfg(obs_key, obs_dim, [32, 32]),
    }
    cfg.update(overrides)
    return cfg


def _algo_cfg(obs_dim: int = D) -> dict:
    return {"obs_shape": (obs_dim,), "action_shape": (2,),
            "critic_obs_shape": None, "obs_keys_shapes": {"obs": (obs_dim,)},
            "num_envs": N}


def _build(seed: int = 0, gamma: float = 0.99, device: str = "cpu", **overrides) -> RND:
    torch.manual_seed(seed)
    return build_exploration_module(
        _expl_cfg(**overrides), algo_cfg=_algo_cfg(),
        num_envs=N, gamma=gamma, device=device)


def _bound(module: RND) -> RND:
    """The module's off-policy step (``rnd_opt_step``) under an eager runner -- what the owning
    algorithm's ``_bind_optimizer_steps`` does in a run; a bare module has to do it itself."""
    import math

    from dex_rl.core.optimizer_step import bind_optimizer_steps
    from dex_rl.core.step_runner import StepRunner

    runner = StepRunner(
        compile_mode=None,
        cuda_graph=False,
        amp=False,
        amp_dtype=torch.float16,
        device=module.device,
        dist=module.dist,
        networks=module.networks,
    )
    bind_optimizer_steps(module, runner, max_grad_norm=math.inf)
    return module


def _data(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"obs": torch.randn(T, N, D, generator=g),
            "terminal_obs": torch.randn(N, D, generator=g)}


def _train(module: RND, idx) -> torch.Tensor:
    """One predictor step on rows ``idx`` of the cached stream, as the algorithm's minibatch loop
    takes it (``train_rows`` -> the bound ``train_step``; a bare module is bound here); the
    detached loss."""
    if module.rnd_opt_step is None:
        _bound(module)
    return module.train_step(module.train_rows(idx))["rnd_predictor_loss"]


def _train_full_pass(module: RND) -> torch.Tensor:
    """One shuffled pass over the whole cached stream — what the algorithm's
    epoch-0 minibatch loop amounts to at this fixture size."""
    return _train(module, torch.randperm(T * N))


# ---------------------------------------------------------------------------
# Oracle: the OpenAI reference pipeline, ported verbatim
# ---------------------------------------------------------------------------


class _OpenAIOracle:
    """Reference semantics with the module's nets as black boxes.

    Obs stats use the baselines RunningMeanStd parallel update (count seeded
    1e-4); whitening is ``clip((x - mean) / std, ±5)`` with no eps. Reward
    normalization is the RewardForwardFilter (``rewems = rewems*γ + r`` per
    env over time, never reset) with the running variance updated once per
    rollout on the raveled filtered values, dividing the raw error by its
    sqrt.
    """

    def __init__(self, gamma: float) -> None:
        self.mean = torch.zeros(D, dtype=torch.float64)
        self.var = torch.ones(D, dtype=torch.float64)
        self.count = 1e-4
        self.gamma = gamma
        self.rewems = None
        self.r_mean, self.r_var, self.r_count = 0.0, 1.0, 1e-4

    @staticmethod
    def _combine(mean, var, count, x):
        b_mean = x.mean(0)
        b_var = x.var(0, unbiased=False)
        b_n = x.shape[0]
        delta = b_mean - mean
        tot = count + b_n
        new_mean = mean + delta * b_n / tot
        m2 = var * count + b_var * b_n + delta ** 2 * count * b_n / tot
        return new_mean, m2 / tot, tot

    def bonus(self, module: RND, data: dict) -> torch.Tensor:
        next_obs = torch.cat([data["obs"][1:], data["terminal_obs"][None]], 0)
        flat = next_obs.reshape(-1, D).double()
        self.mean, self.var, self.count = self._combine(
            self.mean, self.var, self.count, flat)
        whitened = ((flat - self.mean) / torch.sqrt(self.var)).clamp(-5, 5).float()
        with torch.no_grad():
            t_emb = module.target({"obs": whitened})["rnd_emb"]
            p_emb = module.predictor({"obs": whitened})["rnd_emb"]
        err = (t_emb - p_emb).pow(2).mean(-1).reshape(T, N).double()
        filtered = []
        for t in range(T):
            self.rewems = (err[t] if self.rewems is None
                           else self.rewems * self.gamma + err[t])
            filtered.append(self.rewems.clone())
        f = torch.stack(filtered).reshape(-1, 1)
        self.r_mean, self.r_var, self.r_count = self._combine(
            torch.as_tensor(self.r_mean, dtype=torch.float64),
            torch.as_tensor(self.r_var, dtype=torch.float64),
            self.r_count, f)
        return (err / torch.sqrt(self.r_var)).float()


def test_matches_openai_reference_semantics_across_rollouts():
    module = _build(seed=0)
    oracle = _OpenAIOracle(gamma=0.99)
    for r in range(3):
        data = _data(seed=100 + r)
        expected = oracle.bonus(module, data)
        bonus, metrics = module.score_rollout(data)
        torch.testing.assert_close(bonus, expected, rtol=2e-3, atol=1e-5)
        assert metrics["rnd_error_mean"] > 0.0
        # The reported discounted return is the oracle's own accumulator.
        torch.testing.assert_close(
            torch.tensor(metrics["rnd_return_mean"], dtype=torch.float64),
            oracle.rewems.mean(), rtol=2e-3, atol=1e-6)
        # Train between rollouts: round r+1 must match with the moved predictor.
        _train_full_pass(module)


def test_never_reset_accumulator_ignores_episode_ends():
    """The intrinsic return filter is non-episodic: the module's API takes no
    dones, so episode ends cannot reach the accumulator. Pinned on
    ``reward_normalizer.G`` itself — a one-row second rollout must advance it
    as ``G₂ = γ·G₁ + err`` from the carried ``G₁``, not from zeros. ``err``
    is recovered exactly from the returned bonus: with ``g_max: inf`` and
    ``clip: null`` normalization is a pure division by ``denominator()``."""
    module = _build(seed=1, gamma=0.99)
    module.score_rollout(_data(seed=7))
    rn = module.reward_normalizer
    g1 = rn.G.clone()
    assert not torch.equal(g1, torch.zeros_like(g1))

    step = _data(seed=8)
    step["obs"] = step["obs"][:1]  # next-obs stream = the terminal row only
    bonus, _ = module.score_rollout(step)
    err = (bonus[0] * rn.denominator()).to(rn.G.dtype)
    torch.testing.assert_close(rn.G, 0.99 * g1 + err)


def test_denominator_is_pure_running_std_with_inf_g_max():
    module = _build(seed=2)
    module.score_rollout(_data(seed=3))
    rn = module.reward_normalizer
    denom = rn.denominator()
    assert denom is not None
    # normalize(1) == 1/denominator ⇒ the inf g_max floor never binds.
    torch.testing.assert_close(rn.normalize(torch.ones(N)),
                               1.0 / denom.float().expand(N))
    scalar = RewardNormalizer(N, mode="scalar", scale=1.0)
    assert scalar.denominator() is None
    assert scalar.return_mean() is None
    torch.testing.assert_close(rn.return_mean(), rn.G.mean())


def test_row0_is_never_scored():
    d1 = _data(seed=11)
    d2 = copy.deepcopy(d1)
    d2["obs"][0] += 10.0  # only the first row differs — not part of s_{t+1}
    b1, _ = _build(seed=4).score_rollout(d1)
    b2, _ = _build(seed=4).score_rollout(d2)
    assert torch.equal(b1, b2)


def test_missing_terminal_obs_raises():
    module = _build(seed=5)
    data = {"obs": torch.randn(T, N, D)}
    with pytest.raises(KeyError, match="terminal_obs"):
        module.score_rollout(data)


def test_score_requires_stats_first():
    module = _build(seed=6)
    with pytest.raises(RuntimeError, match="advance_stats"):
        module.score({"obs": torch.randn(5, D)})


def test_score_decides_its_guard_without_a_host_read():
    """``score()`` is the sampled/flat entry the off-policy RND path calls once per gradient
    step; its guard is a host flag ``_advance`` sets, not a device count read per call.
    Counted through ``Tensor.item`` / ``Tensor.__float__``."""
    module = _build(seed=6)
    module.advance_stats({"obs": torch.randn(T, N, D)})
    count = {"n": 0}
    orig_item, orig_float = torch.Tensor.item, torch.Tensor.__float__

    def item(self):
        count["n"] += 1
        return orig_item(self)

    def as_float(self):
        count["n"] += 1
        return orig_float(self)
    torch.Tensor.item, torch.Tensor.__float__ = item, as_float
    try:
        out = module.score({"obs": torch.randn(5, D)})
    finally:
        torch.Tensor.item, torch.Tensor.__float__ = orig_item, orig_float
    assert out.shape == (5,) and count["n"] == 0, count


def test_score_guard_follows_the_counted_statistics_not_the_call():
    """An all-non-finite first fresh batch passes the constant check but ``RunningNorm.update``
    skips it (count stays 0): the guard must keep refusing, as develop's count read did, rather
    than whiten with the seed statistics. The next finite batch opens it."""
    # With reward normalization off, nothing else would have raised
    # and score() would have returned bonuses whitened by the seed statistics.
    module = _build(seed=6, reward_normalization={"enabled": False})
    module.advance_stats({"obs": torch.full((T, N, D), float("nan"))})
    assert float(next(iter(module.obs_normalizer.norms.values())).count) == 0.0
    with pytest.raises(RuntimeError, match="advance_stats"):
        module.score({"obs": torch.randn(5, D)})
    module.advance_stats({"obs": torch.randn(T, N, D)})
    assert module.score({"obs": torch.randn(5, D)}).shape == (5,)


def test_score_guard_survives_a_state_restore():
    """A resumed module carries its statistics in the state dict; the guard learns that at
    restore (one host read there) so scoring needs no fresh advance."""
    advanced = _build(seed=6)
    advanced.advance_stats({"obs": torch.randn(T, N, D)})
    resumed = _build(seed=7)
    resumed.load_state_dict(advanced.state_dict())
    assert resumed.score({"obs": torch.randn(5, D)}).shape == (5,)
    fresh = _build(seed=8)
    fresh.load_state_dict(_build(seed=9).state_dict())     # statistics never advanced
    with pytest.raises(RuntimeError, match="advance_stats"):
        fresh.score({"obs": torch.randn(5, D)})


def test_constant_curiosity_input_raises():
    """An all-constant curiosity key means the collector/data plane never
    filled the slot (e.g. pre-allocated zeros); whitened it would decay to
    zero error and silently read as 'novelty exhausted'."""
    module = _build(seed=6)
    before = copy.deepcopy(module.obs_normalizer.state_dict())
    with pytest.raises(ValueError, match="constant across"):
        module.advance_stats({"obs": torch.zeros(T, N, D)})
    torch.testing.assert_close(module.obs_normalizer.state_dict(), before, rtol=0, atol=0)


def test_constant_obs_tensor_check_stops_after_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _build(reward_normalization={"enabled": False})
    for _ in range(10):
        module.advance_stats({"obs": torch.randn(T, N, D)})
        module.merge_across_ranks()

    def forbidden_comparison(self: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        raise AssertionError("constant-observation tensor scan after startup")

    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "__eq__", forbidden_comparison)
        module.advance_stats({"obs": torch.zeros(T, N, D)})
        module.merge_across_ranks()
    assert float(module.obs_normalizer.norms["obs"].count) == 11 * T * N


def test_multi_key_curiosity_with_exploration_obs_dim():
    """${exploration_obs_dim} resolves to the flat sum of the resolved
    obs_specs, so multi-key concat graphs never restate per-key env dims."""
    d_a, d_b = 6, 4
    graph = {
        "fuse": {"type": "ConcatBlock", "inputs": ["obs", "extra"],
                 "outputs": ["rnd_cat"]},
        "embed": {"type": "MLPHeadBlock", "input_dim": "${exploration_obs_dim}",
                  "output_dim": EMBED, "hidden_dims": [32], "activation": "elu",
                  "inputs": {"emb": "rnd_cat"}, "outputs": {"prediction": "rnd_emb"}},
    }
    cfg = _expl_cfg(obs_specs={"obs": "???",
                               "extra": {"shape": [d_b], "dtype": "float32"}},
                    target_graph=graph, predictor_graph=copy.deepcopy(graph),
                    output_key="rnd_emb")
    algo_cfg = _algo_cfg()
    algo_cfg["env_obs_shapes"] = {"obs": (d_a,), "extra": (d_b,)}
    torch.manual_seed(0)
    # Without output_key the intermediate concat key makes the embedding
    # ambiguous — inference must refuse rather than guess.
    ambiguous = dict(cfg)
    del ambiguous["output_key"]
    with pytest.raises(ValueError, match="output_key"):
        build_exploration_module(copy.deepcopy(ambiguous), algo_cfg=algo_cfg,
                                 num_envs=N, gamma=0.99, device="cpu")
    module = build_exploration_module(cfg, algo_cfg=algo_cfg, num_envs=N,
                                      gamma=0.99, device="cpu")
    data = {"obs": torch.randn(T, N, d_a), "extra": torch.randn(T, N, d_b),
            "terminal_obs": torch.randn(N, d_a), "terminal_extra": torch.randn(N, d_b)}
    bonus, _ = module.score_rollout(data)
    assert bonus.shape == (T, N)
    assert {s.name for s in module.extra_tensor_specs()} == {"terminal_obs",
                                                             "terminal_extra"}


def test_advance_stats_rejects_flat_batches():
    """A flat (B, D) batch would broadcast each row's error into EVERY env's
    return accumulator; the contract demands time-ordered (T, N, D) rows and
    the check runs before any statistic moves."""
    module = _build(seed=6)
    count_before = next(iter(module.obs_normalizer.norms.values())).count.clone()
    with pytest.raises(ValueError, match="time-ordered"):
        module.advance_stats({"obs": torch.randn(20, D)})
    assert torch.equal(
        next(iter(module.obs_normalizer.norms.values())).count, count_before)
    # Wrong env dimension is rejected the same way.
    with pytest.raises(ValueError, match="time-ordered"):
        module.advance_stats({"obs": torch.randn(T, N + 1, D)})


def test_extra_specs_declare_boundary_slots():
    module = _build(seed=6)
    (spec,) = module.extra_tensor_specs()
    assert (spec.name, tuple(spec.shape), spec.per_timestep) == ("terminal_obs", (D,), False)


# ---------------------------------------------------------------------------
# Multi-round batches: rounds are the unit of acquisition and of freshness
# ---------------------------------------------------------------------------


def _rounds_data(seed: int, rounds: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"obs": torch.randn(T, rounds * N, D, generator=g),
            "terminal_obs": torch.randn(rounds * N, D, generator=g)}


def _round(data: dict, r: int) -> dict:
    cols = slice(r * N, (r + 1) * N)
    return {"obs": data["obs"][:, cols], "terminal_obs": data["terminal_obs"][cols]}


def _round_mask(*fresh: bool) -> torch.Tensor:
    return torch.cat([torch.full((T, N), f, dtype=torch.bool) for f in fresh], dim=1)


def _obs_count(module: RND) -> float:
    return float(next(iter(module.obs_normalizer.norms.values())).count)


def _assert_same_statistics(a: RND, b: RND) -> None:
    for owner in ("obs_normalizer", "reward_normalizer"):
        for x, y in zip(getattr(a, owner).state_dict().values(),
                        getattr(b, owner).state_dict().values()):
            torch.testing.assert_close(x, y)


def test_multi_round_batch_advances_each_fresh_round_once_in_claim_order():
    """A batch of k*N columns holds k rounds acquired and counted whole: every
    entirely-fresh round advances the statistics exactly as one update per
    round would have (claim order), a replayed round advances none, and the
    whole batch is scored with the advanced statistics."""
    module = _build(seed=0)
    module.score_rollout(_data(seed=1))
    reference = copy.deepcopy(module)

    # All fresh (FreeAfterUse hands fresh=None): both rounds advance, in order.
    count = _obs_count(module)
    data = _rounds_data(seed=2, rounds=2)
    bonus, _ = module.score_rollout(data)
    assert bonus.shape == (T, 2 * N) and module._train_inputs["obs"].shape == (T * 2 * N, D)
    assert _obs_count(module) == count + 2 * T * N
    reference.score_rollout(_round(data, 0))
    reference.score_rollout(_round(data, 1))
    _assert_same_statistics(module, reference)
    torch.testing.assert_close(bonus, reference.score(module._assemble_next_obs(data)))

    # Mixed under a retaining rule: only the fresh round advances.
    count = _obs_count(module)
    data = _rounds_data(seed=3, rounds=2)
    bonus, _ = module.score_rollout(data, fresh=_round_mask(False, True))
    assert _obs_count(module) == count + T * N
    reference.score_rollout(_round(data, 1))
    _assert_same_statistics(module, reference)
    torch.testing.assert_close(bonus, reference.score(module._assemble_next_obs(data)))

    # Every round replayed: scored, nothing advances.
    count = _obs_count(module)
    module.score_rollout(_rounds_data(seed=4, rounds=2), fresh=_round_mask(False, False))
    assert _obs_count(module) == count
    _assert_same_statistics(module, reference)


def test_partially_fresh_rounds_and_ragged_columns_are_refused_before_any_statistic_moves():
    module = _build(seed=0)
    module.score_rollout(_data(seed=1))
    reference = copy.deepcopy(module)
    partial = _round_mask(True, True)
    partial[:, N + 1] = False                                  # one slot of round 1 replayed
    with pytest.raises(ValueError, match="partially fresh"):
        module.score_rollout(_rounds_data(seed=2, rounds=2), fresh=partial)
    with pytest.raises(ValueError, match="whole rounds"):
        module.score_rollout({"obs": torch.randn(T, N + 1, D), "terminal_obs": torch.randn(N + 1, D)})
    _assert_same_statistics(module, reference)                # round 0 was fresh; it did not advance


# ---------------------------------------------------------------------------
# Predictor training
# ---------------------------------------------------------------------------


def test_update_trains_predictor_and_freezes_target():
    module = _build(seed=0)
    data = _data(seed=42)
    target_before = {k: v.clone() for k, v in module.target.state_dict().items()}

    losses = []
    for _ in range(20):
        module.score_rollout(data)
        losses.append(float(_train_full_pass(module)))
    assert losses[-1] < losses[0]

    for k, v in module.target.state_dict().items():
        assert torch.equal(v, target_before[k]), f"target drifted at {k}"
    opt_params = {id(p) for g in module.optimizer.param_groups for p in g["params"]}
    assert opt_params == {id(p) for p in module.predictor.parameters()}
    assert opt_params.isdisjoint({id(p) for p in module.target.parameters()})
    assert all(not p.requires_grad for p in module.target.parameters())


def test_train_rows_requires_scored_inputs():
    module = _build(seed=0)
    with pytest.raises(RuntimeError, match="score_rollout"):
        module.train_rows(torch.arange(4))
    module.score_rollout(_data(seed=1))
    # Repeated calls are the contract: the algorithm's minibatch loop steps
    # the predictor many times per scored rollout.
    _train_full_pass(module)
    _train_full_pass(module)


def test_training_does_not_advance_normalizer_stats():
    module = _build(seed=0)
    module.score_rollout(_data(seed=1))
    count = next(iter(module.obs_normalizer.norms.values())).count.clone()
    denom = module.reward_normalizer.denominator().clone()
    _train_full_pass(module)
    assert torch.equal(next(iter(module.obs_normalizer.norms.values())).count, count)
    assert torch.equal(module.reward_normalizer.denominator(), denom)


def test_update_proportion_mask_arithmetic():
    # p=1: every row kept — loss is exactly the plain per-sample mean over the
    # normalized next-obs stream the bonus used (rebuilt via public APIs).
    module = _build(seed=0, update_proportion=1.0)
    data = _data(seed=2)
    module.score_rollout(data)
    next_obs = torch.cat([data["obs"][1:], data["terminal_obs"][None]], 0)
    normed = module.obs_normalizer.normalize({"obs": next_obs.reshape(-1, D)})
    with torch.no_grad():
        t_emb = module.target(dict(normed))["rnd_emb"]
        p_emb = module.predictor(dict(normed))["rnd_emb"]
        expected = (t_emb - p_emb).pow(2).mean(-1).mean()
    loss = _train(module, torch.arange(T * N))
    torch.testing.assert_close(loss, expected)
    # ... and p=1 draws no mask: the checkpointed generator state is where it started (the draw
    # would be a graph break in a compiled predictor step, and its outcome is constant anyway)
    fresh = _build(seed=0, update_proportion=1.0)
    assert torch.equal(module.state_dict()["mask_rng"], fresh.state_dict()["mask_rng"])

    # Tiny p: an all-dropped minibatch must yield loss 0, not NaN (the
    # max(mask.sum(), 1) guard), and a zero-grad first Adam step moves nothing.
    module = _build(seed=0, update_proportion=1e-9)
    module.score_rollout(data)
    before = {k: v.clone() for k, v in module.predictor.state_dict().items()}
    loss = _train(module, torch.arange(T * N))
    assert float(loss) == 0.0
    for k, v in module.predictor.state_dict().items():
        assert torch.equal(v, before[k])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_the_constant_keep_mask_is_the_drawn_paths_arithmetic_bitwise(device: str) -> None:
    """p = 1 skips the draw and nothing else: the loss is bitwise the masked path's with an
    all-ones mask, on a row count that is not a power of two -- where ``per_sample.mean()`` is an
    ulp off on CUDA (torch multiplies by the reciprocal there) and NaN on an empty batch."""
    module = _build(seed=0, update_proportion=1.0, device=device)
    data = {k: v.to(device) for k, v in _data(seed=2).items()}
    module.score_rollout(data)
    rows = torch.arange(T * N - 1, device=device)
    normed = module.obs_normalizer.normalize(module.train_rows(rows))
    with torch.no_grad():
        t_emb = module.target(dict(normed))["rnd_emb"]
        p_emb = module.predictor(dict(normed))["rnd_emb"]
        per_sample = (t_emb - p_emb).pow(2).mean(-1)
        ones = torch.ones_like(per_sample)
        expected = (per_sample * ones).sum() / torch.clamp(ones.sum(), min=1.0)
    loss = _train(module, rows)
    assert loss.shape == () and torch.equal(loss, expected)


def test_novelty_decays_on_seen_states_only():
    module = _build(seed=0, reward_normalization={"enabled": False})
    seen = {"obs": torch.randn(T, N, D, generator=torch.Generator().manual_seed(0)),
            "terminal_obs": torch.randn(N, D, generator=torch.Generator().manual_seed(1))}
    for _ in range(60):
        module.score_rollout(seen)
        _train_full_pass(module)
    held_out_seen = seen["obs"].reshape(-1, D)[:32]
    unseen = held_out_seen + 4.0  # a region the predictor never fit
    assert module.score({"obs": unseen}).mean() > module.score({"obs": held_out_seen}).mean()


# ---------------------------------------------------------------------------
# Construction guards
# ---------------------------------------------------------------------------


def _build_raw_graph(cfg: dict):
    import dex_rl.nn.blocks  # noqa: F401
    from neural_blocks import BlockGraph, BlockGraphConfig
    return BlockGraph.from_config(BlockGraphConfig.from_dict(cfg, verbose=False))


def test_missing_required_field_raises():
    cfg = _expl_cfg()
    del cfg["update_proportion"]
    with pytest.raises(ValueError, match="update_proportion"):
        build_exploration_module(cfg, algo_cfg=_algo_cfg(), num_envs=N,
                                 gamma=0.99, device="cpu")


def test_missing_type_raises():
    cfg = _expl_cfg()
    del cfg["type"]
    with pytest.raises(ValueError, match="type"):
        build_exploration_module(cfg, algo_cfg=_algo_cfg(), num_envs=N,
                                 gamma=0.99, device="cpu")


def test_type_must_subclass_the_module_base():
    with pytest.raises(ValueError, match="subclass"):
        build_exploration_module(_expl_cfg(type="torch.nn.Linear"),
                                 algo_cfg=_algo_cfg(), num_envs=N,
                                 gamma=0.99, device="cpu")


def test_reward_normalization_typo_names_the_exploration_block():
    typo = {"enabled": True, "mode": "reward_std", "clipp": 5.0}
    with pytest.raises(ValueError, match=r"^algo_cfg\.exploration\.reward_normalization has unknown key\(s\) \['clipp'\]"):
        build_exploration_module(_expl_cfg(reward_normalization=typo),
                                 algo_cfg=_algo_cfg(), num_envs=N,
                                 gamma=0.99, device="cpu")


def test_unknown_obs_key_raises():
    with pytest.raises(ValueError, match="no shape is known"):
        build_exploration_module(_expl_cfg(obs_specs={"nonexistent": "???"}),
                                 algo_cfg=_algo_cfg(), num_envs=N,
                                 gamma=0.99, device="cpu")
    # Explicit shape does not bypass collectability.
    with pytest.raises(ValueError, match="never fill"):
        build_exploration_module(
            _expl_cfg(obs_specs={"nonexistent": {"shape": [3], "dtype": "float32"}}),
            algo_cfg=_algo_cfg(), num_envs=N, gamma=0.99, device="cpu")


def test_scalar_reward_normalization_rejected():
    bad = {"enabled": True, "mode": "scalar", "scale": 0.5}
    with pytest.raises(ValueError, match="weight"):
        build_exploration_module(_expl_cfg(reward_normalization=bad),
                                 algo_cfg=_algo_cfg(), num_envs=N,
                                 gamma=0.99, device="cpu")
    sneaky = {"enabled": True, "mode": "return_std", "g_max": 10.0, "scale": 2.0}
    with pytest.raises(ValueError, match="weight"):
        build_exploration_module(_expl_cfg(reward_normalization=sneaky),
                                 algo_cfg=_algo_cfg(), num_envs=N,
                                 gamma=0.99, device="cpu")


def test_predictor_update_flag_validated():
    with pytest.raises(ValueError, match="predictor_update"):
        build_exploration_module(_expl_cfg(predictor_update="always"),
                                 algo_cfg=_algo_cfg(), num_envs=N,
                                 gamma=0.99, device="cpu")


def test_predictor_update_is_optional_for_the_module_itself():
    """The key belongs to the on-policy algorithm (PPO requires it, OffPolicy refuses it);
    the module builds without it and keeps the contract's class default, which nothing
    off-policy reads."""
    cfg = _expl_cfg()
    del cfg["predictor_update"]
    module = build_exploration_module(cfg, algo_cfg=_algo_cfg(), num_envs=N, gamma=0.99, device="cpu")
    assert module.predictor_update == "first_epoch"
    assert "predictor_update" not in module.resolved_cfg
    assert RND.__doc__, "the class docstring must stay the first statement of the class body"
    # A present-but-null key is neither setting nor absence: refused by the module itself.
    cfg["predictor_update"] = None
    with pytest.raises(ValueError, match="predictor_update: null is not a setting"):
        build_exploration_module(cfg, algo_cfg=_algo_cfg(), num_envs=N, gamma=0.99, device="cpu")


def test_update_proportion_bounds():
    for bad in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError, match="update_proportion"):
            build_exploration_module(_expl_cfg(update_proportion=bad),
                                     algo_cfg=_algo_cfg(), num_envs=N,
                                     gamma=0.99, device="cpu")


def test_mismatched_embedding_shapes_raise():
    cfg = _expl_cfg(predictor_graph=_graph_cfg("obs", D, [32, 32], embed_dim=EMBED // 2))
    with pytest.raises(ValueError, match="embedding shapes differ"):
        build_exploration_module(cfg, algo_cfg=_algo_cfg(), num_envs=N,
                                 gamma=0.99, device="cpu")


def test_identical_target_and_predictor_raise():
    torch.manual_seed(0)
    g1 = _build_raw_graph(_graph_cfg("obs", D, [32]))
    g2 = _build_raw_graph(_graph_cfg("obs", D, [32]))
    g2.load_state_dict(g1.state_dict())
    obs_specs = {"obs": TensorSpec("obs", (D,))}
    with pytest.raises(ValueError, match="identical"):
        RND(g1, g2, obs_specs, weight=1.0, obs_clip=5.0, update_proportion=1.0,
            predictor_update="first_epoch",
            optimizer_cfg={"type": "torch.optim.Adam", "lr": 1e-3},
            reward_normalizer=RewardNormalizer(N), num_envs=N, device="cpu")


# ---------------------------------------------------------------------------
# State round-trip
# ---------------------------------------------------------------------------


def test_state_dict_roundtrip_restores_the_bonus_function():
    src = _build(seed=0)
    src.score_rollout(_data(seed=1))
    _train_full_pass(src)
    src.score_rollout(_data(seed=2))

    dst = _build(seed=123)  # different random target — must be overwritten
    dst.load_state_dict(src.state_dict())

    probe = {"obs": torch.randn(17, D, generator=torch.Generator().manual_seed(9))}
    assert torch.equal(src.score(probe), dst.score(probe))


# ---------------------------------------------------------------------------
# reward_std: the divisor is the running std of the scored errors themselves
# ---------------------------------------------------------------------------

_REWARD_STD_NORM = {"enabled": True, "mode": "reward_std", "clip": None}


def test_reward_std_advances_from_ordered_rows_on_the_on_policy_path_too():
    """score_rollout's rollout IS the scored batch, so under reward_std the
    divisor advances there — once per rollout row."""
    module = _build(seed=0, reward_normalization=_REWARD_STD_NORM)
    module.score_rollout(_data(seed=1))
    assert float(module.reward_normalizer._rms.count) == T * N


def test_score_rollout_reports_the_reward_std_divisor_under_its_own_name():
    module = _build(seed=0, reward_normalization=_REWARD_STD_NORM)
    _, metrics = module.score_rollout(_data(seed=1))
    assert metrics["rnd_reward_std"] == float(module.reward_normalizer.denominator())
    assert "rnd_return_std" not in metrics and "rnd_return_mean" not in metrics


# ---------------------------------------------------------------------------
# Off-policy entry: score_batch
# ---------------------------------------------------------------------------

class _URLBRMS:
    """URL Benchmark ``utils.RMS`` verbatim: running mean/var of the scored
    prediction errors, count seeded 1e-4 with unit variance prior, updated on
    every scored batch, dividing by ``sqrt(S) + 1e-8``."""

    def __init__(self) -> None:
        self.M = torch.zeros(1, dtype=torch.float64)
        self.S = torch.ones(1, dtype=torch.float64)
        self.n = 1e-4

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, 1).double()
        bs = x.shape[0]
        delta = x.mean(0) - self.M
        new_m = self.M + delta * bs / (self.n + bs)
        new_s = (self.S * self.n + x.var(0) * bs
                 + delta.pow(2) * self.n * bs / (self.n + bs)) / (self.n + bs)
        self.M, self.S, self.n = new_m, new_s, self.n + bs
        return self.S


def test_score_batch_matches_urlb_update_order_and_rms():
    """``update_rnd(obs)`` then ``compute_intr_reward(obs)``: the bonus is the
    error under the *stepped* predictor divided by the running std of every
    error scored so far. The nets are black boxes; the oracle recomputes the
    post-step error from them and keeps URL Benchmark's own RMS. Tolerance
    covers their 1e-4 prior count and unbiased batch variance."""
    module = _bound(_build(seed=0, reward_normalization=_REWARD_STD_NORM))
    module.advance_stats({"obs": _data(seed=1)["obs"]})
    rms = _URLBRMS()
    for r in range(4):
        obs = {"obs": torch.randn(64, D, generator=torch.Generator().manual_seed(50 + r))}
        bonus, metrics = module.score_batch(obs)
        normed = module.obs_normalizer.normalize({"obs": obs["obs"]})
        with torch.no_grad():
            err = (module.target(dict(normed))["rnd_emb"]
                   - module.predictor(dict(normed))["rnd_emb"]).pow(2).mean(-1)
        expected = err / (torch.sqrt(rms(err)).float() + 1e-8)
        torch.testing.assert_close(bonus, expected, rtol=1e-2, atol=1e-6)
        assert bonus.shape == (64,)
        for key in ("rnd_predictor_loss", "rnd_error_mean", "rnd_reward_mean", "rnd_reward_std"):
            assert metrics[key].ndim == 0 and torch.isfinite(metrics[key]), key


def test_score_batch_steps_the_predictor_and_leaves_obs_stats_alone():
    module = _bound(_build(seed=0, reward_normalization=_REWARD_STD_NORM))
    module.advance_stats({"obs": _data(seed=1)["obs"]})
    count = next(iter(module.obs_normalizer.norms.values())).count.clone()
    obs = {"obs": torch.randn(64, D, generator=torch.Generator().manual_seed(3))}
    losses = [float(module.score_batch(obs)[1]["rnd_predictor_loss"]) for _ in range(20)]
    assert losses[-1] < losses[0]
    assert torch.equal(next(iter(module.obs_normalizer.norms.values())).count, count)


def test_score_batch_under_return_std_reads_the_divisor_without_moving_it():
    module = _bound(_build(seed=0))
    module.advance_stats({"obs": _data(seed=1)["obs"]})
    denom = module.reward_normalizer.denominator().clone()
    obs = {"obs": torch.randn(32, D, generator=torch.Generator().manual_seed(3))}
    bonus, metrics = module.score_batch(obs)
    assert torch.equal(module.reward_normalizer.denominator(), denom)
    assert "rnd_return_std" in metrics and "rnd_reward_std" not in metrics
    # Bonus = raw error / the fresh-row divisor, which score() also computes.
    torch.testing.assert_close(bonus, module.score(obs))


def test_score_batch_scores_any_leading_shape():
    """A recurrent update hands over ``(B, T, *feature)`` windows; the bonus keeps the lead."""
    module = _bound(_build(seed=0, reward_normalization=_REWARD_STD_NORM))
    module.advance_stats({"obs": _data(seed=1)["obs"]})
    bonus, _ = module.score_batch({"obs": torch.randn(16, 7, D)})
    assert bonus.shape == (16, 7) and torch.isfinite(bonus).all()


def test_single_fresh_row_is_not_flagged_as_constant():
    """One row is trivially constant; the wiring check needs two to mean anything."""
    module = build_exploration_module(
        _expl_cfg(), algo_cfg={**_algo_cfg(), "num_envs": 1}, num_envs=1,
        gamma=0.99, device="cpu")
    module.advance_stats({"obs": torch.randn(1, 1, D)})
    with pytest.raises(ValueError, match="constant across"):
        module.advance_stats({"obs": torch.zeros(2, 1, D)})


# ---------------------------------------------------------------------------
# Forward reuse and host-free guards: the off-policy step pays per gradient step
# ---------------------------------------------------------------------------

def _fresh(device: str = "cpu") -> dict:
    return {"obs": torch.randn(T, N, D, device=device)}


def test_advance_stats_skips_the_error_forward_when_nothing_consumes_it(monkeypatch):
    """Under ``reward_std`` the reward statistic advances from scored batches, so the
    error of the fresh rows is never consumed and is not computed; ``return_std``'s
    accumulator is fed from it and keeps the forward. The obs statistics advance either way."""
    calls = {"n": 0}
    for module, expected in ((_build(reward_normalization=_REWARD_STD_NORM), 0), (_build(), 1)):
        original = module._error

        def counting(normed, target_emb=None, _o=original):
            calls["n"] += 1
            return _o(normed, target_emb)
        monkeypatch.setattr(module, "_error", counting)
        calls["n"] = 0
        module.advance_stats(_fresh())
        assert calls["n"] == expected, \
            f"{module.reward_normalizer.mode}: {calls['n']} error forwards in advance_stats"
        assert module._stats_advanced
        assert float(module.obs_normalizer.norms["obs"].count) == T * N, "obs stats still advance"


def test_score_batch_runs_the_frozen_target_once_per_call(monkeypatch):
    module = _bound(_build(reward_normalization=_REWARD_STD_NORM))
    module.advance_stats(_fresh())
    forwards = {"n": 0}
    original = module.target.forward

    def counting(*args, **kwargs):
        forwards["n"] += 1
        return original(*args, **kwargs)
    monkeypatch.setattr(module.target, "forward", counting)
    bonus, metrics = module.score_batch({"obs": torch.randn(32, D)})
    assert forwards["n"] == 1, "the predictor step's target embedding is the scoring one"
    assert bonus.shape == (32,) and torch.isfinite(bonus).all()


def test_score_batch_guard_reads_the_host_flag_and_survives_a_restore():
    module = _bound(_build(reward_normalization=_REWARD_STD_NORM))
    with pytest.raises(RuntimeError, match="before any statistics"):
        module.score_batch({"obs": torch.randn(4, D)})
    module.advance_stats(_fresh())
    module.score_batch({"obs": torch.randn(4, D)})
    restored = _bound(_build(reward_normalization=_REWARD_STD_NORM))
    restored.load_state_dict(copy.deepcopy(module.state_dict()))
    assert restored._stats_advanced, "a restored module has recorded what its checkpoint had"
    restored.score_batch({"obs": torch.randn(4, D)})
    fresh = _build(reward_normalization=_REWARD_STD_NORM)
    fresh.load_state_dict(copy.deepcopy(_build(reward_normalization=_REWARD_STD_NORM).state_dict()))
    assert not fresh._stats_advanced


def test_advance_stats_issues_no_collective_and_merge_across_ranks_does(monkeypatch):
    """The shared host calls ``advance_stats`` only on ranks whose shard published rows, so a
    collective inside it would hang the others; the algorithm merges once per update on every
    rank through ``merge_across_ranks``. Counted against a stood-in two-rank group."""
    import torch.distributed as dist

    module = _build(mode="reward_std")
    module.dist = DistributedContext(device="cpu", world_size=2)
    calls = {"n": 0}
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)

    def all_reduce(t, op=None):
        calls["n"] += 1

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    module.advance_stats(_fresh())
    assert calls["n"] == 0, "advance_stats must not issue a collective"
    assert module._stats_advanced, "a rank with fresh rows attests locally"
    module.merge_across_ranks()
    # Startup wiring vote, packed obs/reward statistics, and optional G_max.
    assert calls["n"] == 3 + (1 if module.reward_normalizer.return_filter else 0)
    assert module.score({"obs": torch.randn(3, D)}).shape == (3,)


def test_the_base_merge_is_a_no_op():
    from dex_rl.algos.exploration.base import IntrinsicRewardModule

    class Count:   # a module with no cross-rank state
        pass

    assert IntrinsicRewardModule.merge_across_ranks(Count()) is None


def test_score_batch_needs_the_bound_step():
    """The step belongs to an OptimizerStep the owning algorithm binds; a bare module names what
    is missing instead of stepping some way of its own."""
    module = _build()
    module.advance_stats(_fresh())
    assert module.rnd_opt_step is None
    with pytest.raises(RuntimeError, match="bind_optimizer_steps"):
        module.score_batch({"obs": torch.randn(4, D)})


def test_the_step_declares_what_a_recording_must_carry():
    """The keep-mask generator advances per replay and the reward statistic goes back after the
    warm-up: both are declared on the spec, so the recorder (``tests/test_step_runner.py``) and the
    off-policy recording (``tests/test_off_policy_cuda_graph.py``) get them from one place."""
    from dex_rl.core.optimizer_step import optimizer_step_specs

    (spec,) = optimizer_step_specs(_build())
    assert spec.name == "rnd" and spec.apply_at is None and not spec.clip
    assert spec.generators == ("_mask_rng",) and spec.extra_state == ("reward_normalizer",)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="host reads are only costly on CUDA")
def test_score_batch_makes_no_host_read_with_a_fused_optimizer():
    """The property the off-policy step needs from the module: with the
    predictor's Adam fused (the non-finite verdict resolved on device), a
    gradient step's RND work forces no device-to-host transfer."""
    from test_nonfinite_hardening import _count_host_reads

    torch.manual_seed(0)
    module = _bound(
        build_exploration_module(
            _expl_cfg(
                reward_normalization=_REWARD_STD_NORM,
                optimizer={"type": "torch.optim.Adam", "lr": 1e-3, "fused": True},
            ),
            algo_cfg=_algo_cfg(),
            num_envs=N,
            gamma=0.99,
            device="cuda",
        )
    )
    module.advance_stats(_fresh("cuda"))
    batch = {"obs": torch.randn(64, D, device="cuda")}
    module.score_batch(batch)  # first call may build optimizer state
    assert _count_host_reads(lambda: module.score_batch(batch)) == 0


def test_augmented_predictor_batch_preserves_statistics_and_next_obs_alignment() -> None:
    module = _bound(_build(seed=0))
    data = _data(seed=2)
    module.score_rollout(data)
    count = module.obs_normalizer.norms["obs"].count.clone()
    order = torch.tensor([3, 1, 0, 2, 1])
    augmented = {"obs": data["obs"][:, order], "terminal_obs": data["terminal_obs"][order]}
    next_obs = torch.cat((augmented["obs"][1:], augmented["terminal_obs"].unsqueeze(0)))
    normalized = module.obs_normalizer.normalize({"obs": next_obs.transpose(0, 1).reshape(-1, D)})
    with torch.no_grad():
        target = module.target(dict(normalized))["rnd_emb"]
        prediction = module.predictor(dict(normalized))["rnd_emb"]
        expected = (target - prediction).square().mean()
    module.prepare_training_batch(augmented)
    assert torch.equal(module.obs_normalizer.norms["obs"].count, count)
    rows = module.train_rows(torch.arange(T * len(order)))
    torch.testing.assert_close(rows["obs"], next_obs.transpose(0, 1).reshape(-1, D))
    actual = module.train_step(rows)["rnd_predictor_loss"]
    assert torch.equal(module.obs_normalizer.norms["obs"].count, count)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("world_size", [1, 8])
def test_restore_preserves_reward_accumulators_and_rank_local_rng(world_size: int) -> None:
    normalization = {"enabled": True, "mode": "return_std", "g_max": 2.0, "clip": None}
    src = _build(seed=12, reward_normalization=normalization)
    src.score_rollout(_data(seed=13))
    state = src.state_dict()

    dst = _build(seed=14, reward_normalization=normalization)
    original_rank_rng = dst._mask_rng.get_state().clone()
    dst.dist.world_size = world_size
    dst.load_state_dict(state)

    assert torch.count_nonzero(src.reward_normalizer.G) > 0
    torch.testing.assert_close(dst.reward_normalizer.G, src.reward_normalizer.G)
    torch.testing.assert_close(
        dst.reward_normalizer._rms.mean,
        src.reward_normalizer._rms.mean,
    )
    torch.testing.assert_close(
        dst.reward_normalizer._rms.var,
        src.reward_normalizer._rms.var,
    )
    torch.testing.assert_close(
        dst.reward_normalizer.G_max,
        src.reward_normalizer.G_max,
    )
    if world_size > 1:
        assert torch.equal(dst._mask_rng.get_state(), original_rank_rng)
    else:
        torch.testing.assert_close(dst.score_rollout(_data(15))[0], src.score_rollout(_data(15))[0])


#: a loaded CI box can hold two spawned interpreters past a minute before their first collective
JOIN_BUDGET_S = 300


def _stderr_path(result_template: str, rank: int) -> str:
    return result_template.format(f"{rank}-stderr")


def _route_stderr(result_template: str, rank: int) -> None:
    """In a spawned rank: everything written to stderr lands in a file the parent can show."""
    import sys

    sys.stderr = open(_stderr_path(result_template, rank), "w", buffering=1, encoding="utf-8")


def _run_ranks(processes, result_template: str) -> None:
    """Start the ranks, wait ``JOIN_BUDGET_S`` for each, and fail naming the rank, its exit code
    and its stderr (a hang is terminated first and reported as one)."""
    import os

    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=JOIN_BUDGET_S)
    for rank, process in enumerate(processes):
        hung = process.is_alive()
        if hung:
            process.terminate()
            process.join(timeout=10)
        path = _stderr_path(result_template, rank)
        stderr = open(path, encoding="utf-8").read() if os.path.exists(path) else "<no stderr file>"
        assert not hung and process.exitcode == 0, (
            f"rank {rank} {'did not finish within ' + str(JOIN_BUDGET_S) + ' s' if hung else f'exited {process.exitcode}'};"
            f" stderr:\n{stderr}")


def _distributed_constant_curiosity_worker(
    rank: int,
    init_file: str,
    result_template: str,
    mode: str,
    constant: bool,
) -> None:
    """Check the common validation boundary with different fresh rows on each rank."""
    import torch.distributed as dist

    from dex_rl.utils.distributed import DistributedContext

    _route_stderr(result_template, rank)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    context = DistributedContext(
        device="cpu",
        local_rank=rank,
        global_rank=rank,
        world_size=2,
    )
    try:
        torch.manual_seed(100 + rank)
        module = build_exploration_module(
            _expl_cfg(),
            algo_cfg=_algo_cfg(),
            num_envs=N,
            gamma=0.99,
            device="cpu",
            dist_ctx=context,
        )
        try:
            if mode == "on_policy_uneven":
                data = {
                    "obs": torch.randn(T, 2 * N, D),
                    "terminal_obs": torch.randn(2 * N, D),
                }
                if rank == 0 and constant:
                    for value in data.values():
                        value.zero_()
                module.score_rollout(data, fresh=torch.full((T, 2 * N), rank == 0))
                expected_count = 2 * T * N
            else:
                if mode == "off_policy" or rank == 0:
                    values = torch.randn(T, N, D)
                    if rank == 0 and constant:
                        values.zero_()
                    module.advance_stats({"obs": values})
                module.merge_across_ranks()
                expected_count = (2 if mode == "off_policy" else 1) * T * N
            assert float(module.obs_normalizer.norms["obs"].count) == expected_count
            assert torch.isfinite(module.score({"obs": torch.randn(3, D)})).all()
            verdict = "ok"
        except ValueError as error:
            verdict = str(error)
        with open(result_template.format(rank), "w", encoding="utf-8") as stream:
            stream.write(verdict)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["off_policy", "off_policy_empty_peer", "on_policy_uneven"])
@pytest.mark.parametrize("constant", [False, True])
def test_rank_local_constant_curiosity_input_reaches_every_rank(tmp_path, mode, constant) -> None:
    import torch.multiprocessing as mp

    init_file = tmp_path / "rnd-constant-rendezvous"
    result_template = str(tmp_path / "rnd-constant-rank-{}.txt")
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_distributed_constant_curiosity_worker,
            args=(rank, str(init_file), result_template, mode, constant),
        )
        for rank in range(2)
    ]
    _run_ranks(processes, result_template)
    for rank in range(2):
        verdict = (tmp_path / f"rnd-constant-rank-{rank}.txt").read_text()
        if constant:
            assert "constant across all fresh rows" in verdict
            assert "rank 0: 'obs'" in verdict
        else:
            assert verdict == "ok"


def _distributed_startup_window_worker(
    rank: int, init_file: str, result_template: str, fault_update: int | None,
) -> None:
    import torch.distributed as dist

    from dex_rl.utils.distributed import DistributedContext

    _route_stderr(result_template, rank)
    dist.init_process_group(
        backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=2,
    )
    try:
        module = build_exploration_module(
            _expl_cfg(reward_normalization={"enabled": False}),
            algo_cfg=_algo_cfg(), num_envs=N, gamma=0.99, device="cpu",
            dist_ctx=DistributedContext(device="cpu", local_rank=rank, global_rank=rank, world_size=2),
        )
        validation_merges = 0
        original_reduce = dist.all_reduce

        def count_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM) -> None:
            nonlocal validation_merges
            if tensor.dtype == torch.uint8 and op == dist.ReduceOp.MAX:
                validation_merges += 1
            original_reduce(tensor, op=op)

        verdict = "ok"
        try:
            with pytest.MonkeyPatch.context() as scoped:
                scoped.setattr(dist, "all_reduce", count_reduce)
                for update in range(12):
                    if rank == 0:
                        for _ in range(3):
                            values = torch.randn(T, N, D)
                            if update == fault_update or update >= 10:
                                values.zero_()
                            module.advance_stats({"obs": values})
                    module.merge_across_ranks()
            assert validation_merges == 10
            assert float(module.obs_normalizer.norms["obs"].count) == 12 * 3 * T * N
        except ValueError as error:
            verdict = str(error)
        with open(result_template.format(rank), "w", encoding="utf-8") as stream:
            stream.write(verdict)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fault_update", [None, 9])
def test_constant_obs_validation_counts_shared_merges_only(tmp_path, fault_update: int | None) -> None:
    import torch.multiprocessing as mp

    init_file = tmp_path / "rnd-startup-rendezvous"
    result_template = str(tmp_path / "rnd-startup-rank-{}.txt")
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_distributed_startup_window_worker,
            args=(rank, str(init_file), result_template, fault_update),
        )
        for rank in range(2)
    ]
    _run_ranks(processes, result_template)
    for rank in range(2):
        verdict = (tmp_path / f"rnd-startup-rank-{rank}.txt").read_text()
        if fault_update is None:
            assert verdict == "ok"
        else:
            assert "constant across all fresh rows" in verdict
            assert "rank 0: 'obs'" in verdict


def test_state_dict_roundtrip_restores_private_mask_rng() -> None:
    src = _build(seed=0, update_proportion=0.5)
    src.score_rollout(_data(seed=1))
    _train_full_pass(src)

    dst = _build(seed=123, update_proportion=0.5)
    dst.load_state_dict(copy.deepcopy(src.state_dict()))

    assert torch.equal(
        torch.rand(128, generator=src._mask_rng),
        torch.rand(128, generator=dst._mask_rng),
    )


def test_legacy_state_without_mask_rng_is_backward_compatible() -> None:
    src = _build(seed=0)
    legacy = copy.deepcopy(src.state_dict())
    legacy.pop("mask_rng")

    dst = _build(seed=123)  # different random target — must be overwritten
    rng_before = dst._mask_rng.get_state().clone()
    dst.load_state_dict(legacy)

    assert torch.equal(dst._mask_rng.get_state(), rng_before)


def test_restore_across_a_collector_size_change(caplog):
    """A checkpoint from N collectors restores into a 2N module: the per-env return
    accumulator is this run's fresh zeros, the running statistics come from the file."""
    source = _bound(_build())
    for _ in range(3):
        source.reward_normalizer.update_stats(torch.randn(N), torch.zeros(N, dtype=torch.bool))
    state = source.state_dict()
    torch.manual_seed(1)
    target = build_exploration_module(_expl_cfg(), algo_cfg={**_algo_cfg(), "num_envs": 2 * N},
                                      num_envs=2 * N, gamma=0.99, device="cpu")
    with caplog.at_level(logging.WARNING, logger="dex_rl.utils.reward_norm"):
        target.load_state_dict(state)
    assert tuple(target.reward_normalizer.G.shape) == (2 * N,) and torch.all(target.reward_normalizer.G == 0)
    torch.testing.assert_close(target.reward_normalizer.G_max, source.reward_normalizer.G_max)
    torch.testing.assert_close(target.reward_normalizer._rms.count, source.reward_normalizer._rms.count)
    for name, tensor in target.predictor.state_dict().items():
        torch.testing.assert_close(tensor, source.predictor.state_dict()[name])
    assert "keeping this run's fresh per-env" in caplog.text
