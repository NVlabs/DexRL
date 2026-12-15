"""Off-policy (SAC / TD3) + RND integration: ring wiring, the per-gradient-step
bonus mix, reward-free training, the recurrent window, checkpointing, and the
no-exploration null path.
"""

from __future__ import annotations

import pytest
import torch
from fixtures import fill_replay, make_off_policy, make_recurrent_off_policy
from test_off_policy_pipeline import _ReachEnv, _train

from tests.helpers import fill_rounds, read

OBS_DIM = ACTION_DIM = 2
N = 8


def _graph_cfg(obs_key: str, obs_dim: int, hidden_dims, embed_dim: int = 16) -> dict:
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


def _expl_cfg(
    obs_key: str = "obs",
    obs_dim: int = OBS_DIM,
    weight: float = 0.5,
    mode: str = "reward_std",
    **overrides,
) -> dict:
    if mode == "reward_std":
        reward_norm = {"enabled": True, "mode": "reward_std", "clip": None}
    else:
        reward_norm = {"enabled": True, "mode": "return_std", "g_max": float("inf"), "clip": None}
    cfg = {
        "type": "dex_rl.algos.exploration.rnd.RND",
        "weight": weight,
        "obs_specs": {obs_key: "???"},
        "obs_clip": 5.0,
        "reward_normalization": reward_norm,
        "update_proportion": 1.0,
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        "target_graph": _graph_cfg(obs_key, obs_dim, [32]),
        "predictor_graph": _graph_cfg(obs_key, obs_dim, [32, 32]),
    }
    cfg.update(overrides)
    return cfg


def _make(
    exploration: dict | None = None,
    *,
    policy_loss: str = "sac",
    capacity_per_env: int = 128,
    **overrides,
):
    overrides.setdefault("obs_keys_shapes", {"obs": (OBS_DIM,)})
    overrides.setdefault("batch_size", 64)
    overrides.setdefault("gradient_steps", 2)
    if exploration is not None:
        overrides["exploration"] = exploration
    return make_off_policy(
        OBS_DIM,
        ACTION_DIM,
        N,
        policy_loss=policy_loss,
        capacity_per_env=capacity_per_env,
        **overrides,
    )


def _make_recurrent(**overrides):
    return make_recurrent_off_policy(
        OBS_DIM,
        ACTION_DIM,
        N,
        state_init="zero",
        seq_length=4,
        burn_in=2,
        capacity_per_env=64,
        batch_size=16,
        obs_keys_shapes={"obs": (OBS_DIM,)},
        **overrides,
    )


def _reward_free_norm() -> dict:
    """Reward-free is the normalization block zeroing the extrinsic stream at sample time."""
    return {
        "obs": {"enabled": True, "clip": 5.0},
        "reward": {"enabled": True, "mode": "scalar", "scale": 0.0},
    }


class _CuriosityKeyReachEnv(_ReachEnv):
    """``_ReachEnv`` that also emits a dedicated curiosity key the policy never reads."""

    def __init__(self, extra_key: str, extra_dim: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self._extra_key, self._extra_dim = extra_key, extra_dim

    def _obs(self):
        obs = super()._obs()
        obs[self._extra_key] = torch.randn(self.num_envs, self._extra_dim)
        return obs


def _fill_constant_reward(buffer, rows: int, reward: float) -> None:
    """``fill_replay`` with every stored reward at ``reward`` (a leak into a reward-free
    target has to be visible)."""
    torch.manual_seed(2)
    fill_rounds(
        buffer,
        rows // buffer.T,
        lambda: dict(
            obs=torch.randn(N, OBS_DIM),
            action=torch.randn(N, ACTION_DIM).clamp(-1.0, 1.0),
            reward=torch.full((N,), reward),
            done=torch.zeros(N, dtype=torch.bool),
            terminated=torch.zeros(N, dtype=torch.bool),
            truncated=torch.zeros(N, dtype=torch.bool),
        ),
    )


_RND_KEYS = ("rnd_predictor_loss", "rnd_error_mean", "rnd_reward_mean", "rnd_reward_std")


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_off_policy_rnd_trains_end_to_end(policy_loss):
    torch.manual_seed(0)
    algo, _, buffer = _make(_expl_cfg(), policy_loss=policy_loss)
    # The curiosity key is a policy obs key: nothing new on the ring, and no
    # boundary slots — the off-policy path scores rows the ring already holds.
    assert buffer.timestep_keys == {"obs", "action", "reward", "done", "terminated", "truncated"}
    assert not buffer.declared_batch_keys
    updates = 30
    _, logs = _train(algo, _ReachEnv(), updates=updates)
    learning = [entry for entry in logs if "q_loss" in entry]
    assert learning, "the ring never left warmup"
    for entry in learning:
        for key in _RND_KEYS:
            assert key in entry and torch.isfinite(torch.tensor(entry[key])), key
    # Statistics advance over exactly the rows collected, once each.
    count = float(algo.exploration.obs_normalizer.norms["obs"].count)
    assert count == updates * buffer.T * N


def test_predictor_learns_and_the_target_stays_frozen():
    torch.manual_seed(0)
    algo, _, _ = _make(_expl_cfg(), gradient_steps=4)
    target_before = {k: v.clone() for k, v in algo.exploration.target.state_dict().items()}
    _, logs = _train(algo, _ReachEnv(), updates=60)
    logs = [entry for entry in logs if "q_loss" in entry]
    early = sum(e["rnd_predictor_loss"] for e in logs[:5]) / 5
    late = sum(e["rnd_predictor_loss"] for e in logs[-5:]) / 5
    assert late < early, f"predictor did not learn: {early:.4g} -> {late:.4g}"
    for k, v in algo.exploration.target.state_dict().items():
        assert torch.equal(v, target_before[k]), f"target drifted at {k}"


def test_weight_zero_reproduces_plain_off_policy_bitwise():
    """The module's own mask RNG keeps its draws off the global stream, so the sampled
    batches and actor noise stay paired."""
    torch.manual_seed(0)
    algo_rnd, _, buf_rnd = _make(_expl_cfg(weight=0.0))
    torch.manual_seed(0)
    algo_plain, _, buf_plain = _make(None)
    for k, v in algo_plain.policy.state_dict().items():
        assert torch.equal(v, algo_rnd.policy.state_dict()[k]), "fixture init not paired"

    fill_replay(buf_rnd, N, OBS_DIM, ACTION_DIM, rows=40, seed=1)
    fill_replay(buf_plain, N, OBS_DIM, ACTION_DIM, rows=40, seed=1)
    for _ in range(3):
        torch.manual_seed(7)
        algo_rnd.update()
        torch.manual_seed(7)
        algo_plain.update()

    for k, v in algo_plain.policy.state_dict().items():
        assert torch.equal(v, algo_rnd.policy.state_dict()[k]), f"policy diverged at {k}"
    for g_plain, g_rnd in zip(algo_plain.q_critic.graphs, algo_rnd.q_critic.graphs):
        for k, v in g_plain.state_dict().items():
            assert torch.equal(v, g_rnd.state_dict()[k]), f"critic diverged at {k}"


@pytest.mark.parametrize("reward_free", [False, True])
def test_the_mixed_reward_is_the_extrinsic_plus_weighted_bonus(reward_free):
    """The bonus is each transition's own observation scored after the predictor step,
    which is what ``score()`` returns once ``score_batch`` has run."""
    torch.manual_seed(0)
    weight = 0.7
    normalization = _reward_free_norm()
    if not reward_free:
        normalization["reward"] = {"enabled": False}
    algo, _, buffer = _make(_expl_cfg(weight=weight), n_step=2, normalization=normalization)
    # Large extrinsic rewards so a leak into the reward-free target is visible.
    _fill_constant_reward(buffer, rows=40, reward=1000.0)
    algo._advance_normalizer_stats()
    torch.manual_seed(3)
    batch = algo._sample()
    batch.update(algo.reduce_windows(batch))
    extrinsic = batch["nstep_reward"].clone()
    if reward_free:
        assert torch.equal(extrinsic, torch.zeros_like(extrinsic)), "scale 0 zeroes the stream"
    else:
        assert extrinsic.abs().min() > 100.0
    algo._mix_intrinsic_reward(batch)
    expected = extrinsic + weight * algo.exploration.score({"obs": batch["obs"]})
    torch.testing.assert_close(batch["nstep_reward"], expected)
    # The ring still holds the raw reward — only the learning signal is zeroed.
    assert float(read(buffer)["reward"].min()) == 1000.0


def test_recurrent_update_scores_the_window_and_cuts_it_to_the_scored_positions():
    torch.manual_seed(0)
    algo, _, buffer = _make_recurrent(exploration=_expl_cfg(mode="reward_std"))
    fill_replay(buffer, N, OBS_DIM, ACTION_DIM, rows=48, seed=4)
    algo._advance_normalizer_stats()
    algo.exploration.merge_across_ranks()
    batch = algo._sample()
    batch.update(algo.reduce_windows(batch))
    span = algo.burn_in + algo.seq_length + algo.n_step
    assert batch["obs"].shape == (16, span, OBS_DIM)
    extrinsic = batch["nstep_reward"].clone()
    scored = slice(algo.burn_in, algo.burn_in + algo.seq_length)
    algo._mix_intrinsic_reward(batch)
    assert batch["nstep_reward"].shape == (16, algo.seq_length)
    # Only the scored positions were stepped on and counted: the divisor saw B x seq_length
    # rows, not the whole span, and the mixed value is extrinsic + weight * bonus of exactly
    # those rows under the stepped predictor and the advanced divisor.
    assert float(algo.exploration.reward_normalizer._rms.count) == 16 * algo.seq_length
    bonus = algo.exploration.score({"obs": batch["obs"][:, scored]})
    torch.testing.assert_close(batch["nstep_reward"], extrinsic + algo.exploration.weight * bonus)
    logs = algo.update()
    for key in _RND_KEYS:
        assert key in logs and torch.isfinite(torch.tensor(logs[key])), key


def test_return_std_statistics_advance_from_fresh_rows_only():
    """The return filter is a property of the fresh error stream, so the divisor moves in
    advance_stats and is only read at scoring time."""
    torch.manual_seed(0)
    algo, _, buffer = _make(_expl_cfg(mode="return_std"))
    fill_replay(buffer, N, OBS_DIM, ACTION_DIM, rows=40, seed=5)
    algo._advance_normalizer_stats()
    rn = algo.exploration.reward_normalizer
    denom = rn.denominator().clone()
    batch = algo._sample()
    batch.update(algo.reduce_windows(batch))
    metrics = algo._mix_intrinsic_reward(batch)
    assert torch.equal(rn.denominator(), denom)
    assert "rnd_return_std" in metrics and "rnd_return_mean" in metrics
    assert "rnd_reward_std" not in metrics


def test_a_partially_surviving_round_is_refused_before_any_statistic_moves():
    """The module's statistics advance over whole rounds of per-env rows; a round a retention
    rule left partial has no per-env order to restore, so the read refuses it and neither the
    statistics nor the publication cursor move."""
    torch.manual_seed(0)
    algo, _, buffer = _make(_expl_cfg(mode="return_std"))
    fill_replay(buffer, N, OBS_DIM, ACTION_DIM, rows=40, seed=5)
    # Two slots of the first round: the surviving row count still divides N, so only the
    # buffer's per-round widths tell the fold apart from whole rounds.
    buffer.table.free(torch.tensor([0, 1]))
    norm = next(iter(algo.exploration.obs_normalizer.norms.values()))
    count, cursor = float(norm.count), algo._normalizer_cursor

    with pytest.raises(ValueError, match="whole rounds"):
        algo._advance_normalizer_stats()

    assert float(norm.count) == count
    assert algo._normalizer_cursor == cursor


def test_exploration_asks_the_host_for_whole_rounds_and_a_host_without_them_fails_loud(monkeypatch):
    """With the module on, the fresh read is ``read_since(..., rounds=True)``: a host that only
    implements the two-argument contract (dex-scale's shared reader before its companion)
    raises at the first update instead of feeding the module unfolded rows."""
    algo, _, buffer = _make(_expl_cfg())
    read_since = buffer.read_since
    monkeypatch.setattr(buffer, "read_since", lambda cursor, keys: read_since(cursor, keys))
    with pytest.raises(TypeError, match="rounds"):
        algo._advance_normalizer_stats()


def test_the_update_merges_the_module_once_per_update_whether_or_not_rows_were_fresh(monkeypatch):
    """``advance_stats`` runs only when this rank's shard published rows; ``merge_across_ranks``
    runs on every update regardless, so under DDP the collective count never depends on what a
    shard published, preventing a shared-host deadlock."""
    algo, _, buffer = _make(_expl_cfg())
    fill_replay(buffer, N, OBS_DIM, ACTION_DIM, rows=32)
    calls = {"advance": 0, "merge": 0}
    advance, merge = algo.exploration.advance_stats, algo.exploration.merge_across_ranks

    def counting_advance(rows):
        calls["advance"] += 1
        return advance(rows)

    def counting_merge():
        calls["merge"] += 1
        return merge()

    monkeypatch.setattr(algo.exploration, "advance_stats", counting_advance)
    monkeypatch.setattr(algo.exploration, "merge_across_ranks", counting_merge)
    algo.update()  # fresh rows: advance + merge
    assert calls == {"advance": 1, "merge": 1}
    algo.update()  # nothing new published: merge only
    assert calls == {"advance": 1, "merge": 2}


def test_reward_std_statistics_advance_from_the_scored_batch():
    """reward_std is the std of the errors actually scored — the sampled batch — so it
    moves inside the gradient step, not in advance_stats."""
    torch.manual_seed(0)
    algo, _, buffer = _make(_expl_cfg(mode="reward_std"))
    fill_replay(buffer, N, OBS_DIM, ACTION_DIM, rows=40, seed=5)
    rn = algo.exploration.reward_normalizer
    algo._advance_normalizer_stats()
    assert float(rn._rms.count) == 0.0, "advance_stats must not feed the batch statistic"
    batch = algo._sample()
    batch.update(algo.reduce_windows(batch))
    metrics = algo._mix_intrinsic_reward(batch)
    assert float(rn._rms.count) == batch["obs"].shape[0]
    assert "rnd_reward_std" in metrics


def test_critic_obs_curiosity_reads_the_slot_the_collector_fills():
    """An asymmetric Q critic declares ``critic_obs``, the collector assembles it, and the
    module scores that same ring field. With a symmetric critic nothing produces the
    field, and the collector refuses the first rollout (it would stay zeros) -- the one
    check for every declared field, no construction-time special case."""
    torch.manual_seed(0)
    critic_dim = OBS_DIM + 3
    algo, _, buffer = _make(
        _expl_cfg(obs_key="critic_obs", obs_dim=critic_dim),
        critic_obs_dim=critic_dim,
        critic_obs_shape=(critic_dim,),
    )
    assert "critic_obs" in buffer.timestep_keys
    assert algo.exploration.obs_keys == ["critic_obs"]
    _, logs = _train(algo, _ReachEnv(critic_obs_dim=critic_dim), updates=12)
    logs = [e for e in logs if "q_loss" in e]
    assert logs and all(torch.isfinite(torch.tensor(e["rnd_predictor_loss"])) for e in logs)

    symmetric, _, sym_buffer = _make(
        _expl_cfg(obs_key="critic_obs", obs_dim=critic_dim), critic_obs_shape=(critic_dim,)
    )
    assert "critic_obs" in sym_buffer.timestep_keys  # declared by the module alone
    with pytest.raises(ValueError, match="produces no such field"):
        _train(symmetric, _ReachEnv(), updates=1)


def test_dedicated_curiosity_key_becomes_a_ring_field():
    torch.manual_seed(0)
    rnd_dim = 5
    expl = _expl_cfg(obs_key="rnd_state", obs_dim=rnd_dim)
    expl["obs_specs"] = {"rnd_state": {"shape": [rnd_dim], "dtype": "float32"}}
    algo, _, buffer = _make(expl, env_obs_shapes={"obs": (OBS_DIM,), "rnd_state": (rnd_dim,)})
    assert "rnd_state" in buffer.timestep_keys
    _, logs = _train(algo, _CuriosityKeyReachEnv("rnd_state", rnd_dim), updates=12)
    logs = [e for e in logs if "q_loss" in e]
    assert logs and all("rnd_predictor_loss" in e for e in logs)
    assert read(buffer)["rnd_state"].abs().sum() > 0


def test_the_off_policy_path_refuses_the_on_policy_epoch_gate():
    """``predictor_update`` gates PPO's minibatch epochs; here the replay ratio is the
    schedule and the key is never read, so a block carrying it is refused rather than
    recorded in the run config as a setting the run does not honour."""
    cfg = _expl_cfg()
    cfg["predictor_update"] = "every_epoch"
    with pytest.raises(ValueError, match="predictor_update.*on-policy"):
        _make(cfg)


def test_exploration_obs_shape_mismatch_raises():
    expl = _expl_cfg()
    expl["obs_specs"] = {"obs": {"shape": [OBS_DIM + 1], "dtype": "float32"}}
    with pytest.raises(ValueError, match="does not match"):
        _make(expl)


def test_checkpoint_roundtrip_restores_the_bonus_function():
    torch.manual_seed(0)
    src, _, _ = _make(_expl_cfg())
    _train(src, _ReachEnv(), updates=8)
    state = src.checkpoint_state()
    assert "exploration" in state and "exploration_optimizer" in state
    assert "rnd_predictor" in src.networks() and "rnd_target" in src.networks()

    torch.manual_seed(99)
    dst, _, _ = _make(_expl_cfg())
    dst.restore_checkpoint(state)
    probe = {"obs": torch.randn(13, OBS_DIM, generator=torch.Generator().manual_seed(8))}
    assert torch.equal(src.exploration.score(probe), dst.exploration.score(probe))


def test_restore_is_refused_once_the_step_is_recorded(monkeypatch):
    """The exploration module's step is part of the one recorded gradient step, so the guard
    reads the runner's ``captured`` and nothing module-specific. CPU stand-in for the flag; the
    CUDA test records for real."""
    from dex_rl.core.step_runner import StepRunner

    algo, _, _ = _make(_expl_cfg())
    state = algo.checkpoint_state()
    assert not algo.step_runner.captured
    algo.restore_checkpoint(state)  # nothing recorded: allowed
    monkeypatch.setattr(StepRunner, "captured", property(lambda self: True))
    with pytest.raises(RuntimeError, match="after a recorded update"):
        algo.restore_checkpoint(state)


def test_no_exploration_config_leaves_off_policy_untouched():
    torch.manual_seed(0)
    algo, _, _ = _make(None)
    assert algo.exploration is None
    _, logs = _train(algo, _ReachEnv(), updates=6)
    assert not any(k.startswith("rnd_") for entry in logs for k in entry)
    state = algo.checkpoint_state()
    assert "exploration" not in state
    assert "rnd_predictor" not in algo.networks()


def test_resolved_exploration_block_is_written_back_into_the_run_config():
    torch.manual_seed(0)
    algo, _, _ = _make(_expl_cfg())
    resolved = algo._cfg["exploration"]
    assert resolved["obs_specs"]["obs"]["shape"] == [OBS_DIM]

