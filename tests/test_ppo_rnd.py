"""PPO + RND integration: buffer wiring, update loop, collector boundary obs,
checkpointing, config builds, and the no-exploration null path.
"""
from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from dex_rl.algos.exploration import build_exploration_module
from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.local import LocalCollector
from dex_rl.config import TrainingRunConfig
from dex_rl.models.factory import build_critic, build_policy
from dex_rl.utils.env import EnvInfo
from dex_rl.utils.logger import build_metrics
from tests.fixtures import (
    make_critic,
    make_lstm_policy,
    make_policy,
    make_rnd_cfg,
    make_rnd_graph_cfg,
)
from tests.helpers import end_rollout, read, rollout_step

OBS_DIM, ACTION_DIM, CRITIC_DIM = 6, 2, 10
N, T = 8, 4


_graph_cfg = make_rnd_graph_cfg


def _expl_cfg(obs_key: str = "obs", obs_dim: int = OBS_DIM, weight: float = 0.5,
              predictor_update: str = "first_epoch") -> dict:
    return make_rnd_cfg(obs_dim, obs_key=obs_key, weight=weight,
                        predictor_update=predictor_update)


def _cfg(exploration: dict | None = None, critic: bool = False, **overrides) -> dict:
    cfg = {
        "obs_shape": (OBS_DIM,),
        "action_shape": (ACTION_DIM,),
        "critic_obs_shape": (CRITIC_DIM,) if critic else None,
        "obs_keys_shapes": {"obs": (OBS_DIM,)},
        "gamma": 0.99,
        "lam": 0.95,
        "minibatch_size": 16,
        "num_epochs": 2,
        "num_envs": N,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    if exploration is not None:
        cfg["exploration"] = exploration
    cfg.update(overrides)
    return cfg


def _fill_rollout(algo, seed: int, critic: bool = False) -> None:
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    obs = {"obs": torch.randn(N, OBS_DIM, generator=g)}
    for _ in range(T):
        critic_obs = torch.randn(N, CRITIC_DIM, generator=g) if critic else None
        rollout_step(algo, obs, torch.randn(N, generator=g),
                     torch.zeros(N, dtype=torch.bool), critic_obs=critic_obs)
        obs = {"obs": torch.randn(N, OBS_DIM, generator=g)}
    end_rollout(algo, obs,
                torch.randn(N, CRITIC_DIM, generator=g) if critic else None)


def _make_algo(exploration: dict | None = None, critic: bool = False,
               policy=None, critic_optimizer_lr: float | None = None, **overrides) -> PPO:
    if policy is None:
        policy = make_policy(OBS_DIM, ACTION_DIM, hidden_dims=[16, 16])
    priv = make_critic(CRITIC_DIM) if critic else None
    # The critic requires an explicit optimizer block — it is never fabricated.
    priv_cfg = ({"minibatch_size": 16, "num_epochs": 1,
                 "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4},
                 "obs_specs": {"critic_obs": {"shape": [CRITIC_DIM], "dtype": "float32"}}}
                if critic else None)
    if priv_cfg is not None and critic_optimizer_lr is not None:
        priv_cfg["optimizer"]["lr"] = critic_optimizer_lr
    buffer = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    return PPO(policy, buffer, _cfg(exploration, critic=critic, **overrides),
               critic=priv, critic_cfg=priv_cfg)


def test_ppo_rnd_update_end_to_end():
    torch.manual_seed(0)
    algo = _make_algo(_expl_cfg())
    assert "terminal_obs" in algo.buffer.declared_batch_keys
    for seed in (1, 2):
        _fill_rollout(algo, seed=seed)
        logs = algo.update()
        for key in ("rnd_predictor_loss", "rnd_reward_mean", "rnd_error_mean",
                    "rnd_return_std", "rnd_return_mean"):
            assert key in logs and torch.isfinite(torch.tensor(logs[key])), key


def test_ppo_requires_the_predictor_update_key():
    """PPO's minibatch loop reads ``predictor_update``; a block without it is refused rather
    than silently gated by the contract's class default."""
    cfg = _expl_cfg()
    del cfg["predictor_update"]
    with pytest.raises(ValueError, match="predictor_update is required on the on-policy path"):
        _make_algo(cfg)
    # Present but null is the same absence, not a setting: refused before the module is built
    # (develop refused it too), never recorded as ``null`` in the run config.
    cfg = _expl_cfg()
    cfg["predictor_update"] = None
    with pytest.raises(ValueError, match="predictor_update is required on the on-policy path"):
        _make_algo(cfg)


def test_predictor_update_flag_gates_epochs():
    """first_epoch steps the predictor only on epoch-0 minibatches;
    every_epoch on all of them. The fixture runs 2 epochs x 2 minibatches."""
    counts = {}
    for flag, expected in (("first_epoch", 2), ("every_epoch", 4)):
        torch.manual_seed(0)
        algo = _make_algo(_expl_cfg(predictor_update=flag))
        calls = []
        inner = algo.exploration.train_rows
        algo.exploration.train_rows = lambda idx, _inner=inner, _calls=calls: (
            _calls.append(1),
            _inner(idx),
        )[1]
        _fill_rollout(algo, seed=3)
        logs = algo.update()
        assert "rnd_predictor_loss" in logs
        counts[flag] = len(calls)
        assert len(calls) == expected, (flag, len(calls))
    assert counts["every_epoch"] == 2 * counts["first_epoch"]


def test_seq_path_trains_the_predictor_on_exact_window_rows():
    """seq_length > 1 minibatches carry WINDOW indices; the hook must expand
    them to the module's flat (T*N) rows — every row exactly once per trained
    epoch, and the expansion must match get_seq_view's env-major layout."""
    torch.manual_seed(0)
    algo = _make_algo(
        _expl_cfg(predictor_update="every_epoch"),
        policy=make_lstm_policy(OBS_DIM, ACTION_DIM, num_envs=N),
        seq_length=4,
    )
    seen: list = []
    inner = algo.exploration.train_rows
    algo.exploration.train_rows = lambda idx, _inner=inner: (
        seen.append(idx.detach().clone()),
        _inner(idx),
    )[1]
    _fill_rollout(algo, seed=5)
    logs = algo.update()
    assert "rnd_predictor_loss" in logs
    total_rows = algo.buffer.T * algo.buffer.N
    num_epochs = algo.num_epochs
    all_rows = torch.cat(seen)
    assert all_rows.numel() == total_rows * num_epochs
    counts = torch.bincount(all_rows, minlength=total_rows)
    assert torch.equal(counts, torch.full((total_rows,), num_epochs,
                                          dtype=counts.dtype))

    # Coverage alone would pass a permuted mapping. Pin the identity: each
    # window's expanded flat rows must gather, from the t-major flat view,
    # exactly the obs that window carries in the buffer's own seq view.
    _fill_rollout(algo, seed=5)
    batch = algo.buffer.peek()
    flat_obs = batch.flat()[0]["obs"].clone()
    seq_obs = batch.windows(algo.seq_length)[0]["obs"]
    for w in range(seq_obs.shape[0]):
        rows = algo._seq_window_rows(torch.tensor([w]))
        assert torch.equal(flat_obs[rows], seq_obs[w]), f"window {w}"


@pytest.mark.parametrize("shuffle_data", [False, True])
def test_weight_zero_reproduces_plain_ppo_bitwise(shuffle_data):
    """weight=0 must leave the policy path untouched — the strongest form of
    'absent/off ⇒ unchanged'. The shuffle_data=True case pins that the
    module's mask RNG is its own: on the global stream, mask draws would
    interleave with the minibatch randperm and reorder the policy's batches
    merely by enabling exploration."""
    torch.manual_seed(0)
    policy_rnd = make_policy(OBS_DIM, ACTION_DIM, hidden_dims=[16, 16])
    policy_plain = copy.deepcopy(policy_rnd)

    algo_rnd = _make_algo(_expl_cfg(weight=0.0), policy=policy_rnd,
                          shuffle_data=shuffle_data)
    algo_plain = _make_algo(None, policy=policy_plain,
                            shuffle_data=shuffle_data)

    _fill_rollout(algo_rnd, seed=5)
    _fill_rollout(algo_plain, seed=5)
    rng_state = torch.random.get_rng_state()
    algo_rnd.update()
    # Replay the identical global stream for the plain arm: had the module's
    # mask draws leaked onto it, the RND arm's shuffle perms would have
    # shifted relative to these and the weights below would diverge.
    torch.random.set_rng_state(rng_state)
    algo_plain.update()

    sd_rnd = algo_rnd.policy.state_dict()
    sd_plain = algo_plain.policy.state_dict()
    assert sd_rnd.keys() == sd_plain.keys()
    for k in sd_plain:
        assert torch.equal(sd_rnd[k], sd_plain[k]), f"policy diverged at {k}"


def test_rnd_on_critic_obs_with_critic():
    torch.manual_seed(0)
    algo = _make_algo(_expl_cfg(obs_key="critic_obs", obs_dim=CRITIC_DIM), critic=True)
    assert "terminal_critic_obs" in algo.buffer.declared_batch_keys
    _fill_rollout(algo, seed=3, critic=True)
    logs = algo.update()
    assert "rnd_predictor_loss" in logs
    assert "critic_loss" in logs


def test_rnd_on_critic_obs_without_a_producer_fails_at_the_first_rollout():
    """``critic_obs`` curiosity declares a ring field the collector fills only when the
    rollout carries the critic observation (a critic reads it, or the env wrapper splits
    a states group). With neither, the first rollout is refused by the collector's
    declared-producer check -- the field would otherwise stay zeros -- rather than by a
    construction-time guess about which consumer owns the slot."""
    torch.manual_seed(0)
    algo = _make_algo(_expl_cfg(obs_key="critic_obs", obs_dim=CRITIC_DIM),
                      critic=False, critic_obs_shape=(CRITIC_DIM,))
    assert "critic_obs" in algo.buffer.declared_keys
    collector = LocalCollector(_RandomEnv(N, OBS_DIM), policy=algo.rollout_policy,
                               buffer=algo.buffer, rollout_horizon=T, num_envs=N)
    with pytest.raises(ValueError, match="produces no such field"):
        next(iter(collector))


def test_no_exploration_config_leaves_ppo_untouched():
    torch.manual_seed(0)
    algo = _make_algo(None)
    assert algo.exploration is None
    assert "terminal_obs" not in algo.buffer.declared_batch_keys
    _fill_rollout(algo, seed=4)
    logs = algo.update()
    assert not any(k.startswith("rnd_") for k in logs)
    state = algo.checkpoint_state()
    assert "exploration" not in state


def test_exploration_obs_shape_mismatch_raises():
    torch.manual_seed(0)
    expl = _expl_cfg()
    expl["obs_specs"] = {"obs": {"shape": [OBS_DIM + 1], "dtype": "float32"}}
    with pytest.raises(ValueError, match="does not match"):
        _make_algo(expl)


class _RandomEnv:
    """Minimal VecEnv emitting random obs/rewards — collector wiring only.

    ``extra_key`` adds an env-exposed observation the policy never consumes
    (a dedicated curiosity group); ``last_obs`` records the most recent dict
    returned so tests can check boundary-slot contents against ground truth.
    """

    def __init__(self, num_envs: int, obs_dim: int,
                 extra_key: str | None = None, extra_dim: int = 0) -> None:
        self.num_envs = num_envs
        self._obs_dim = obs_dim
        self._extra_key = extra_key
        self._extra_dim = extra_dim
        self.last_obs: dict[str, torch.Tensor] = {}
        self.observation_space = None
        self.action_space = None

    def _obs(self):
        obs = {"obs": torch.randn(self.num_envs, self._obs_dim)}
        if self._extra_key is not None:
            obs[self._extra_key] = torch.randn(self.num_envs, self._extra_dim)
        self.last_obs = obs
        return obs

    def reset(self):
        return self._obs(), {}

    def step(self, action):
        return (self._obs(), torch.randn(self.num_envs),
                torch.zeros(self.num_envs, dtype=torch.bool),
                torch.zeros(self.num_envs, dtype=torch.bool), {})

    def close(self):
        pass


def test_local_collector_fills_boundary_obs_and_update_consumes_it():
    torch.manual_seed(0)
    algo = _make_algo(_expl_cfg())
    env = _RandomEnv(N, OBS_DIM)
    collector = LocalCollector(env, policy=algo.rollout_policy, buffer=algo.buffer,
                               rollout_horizon=T, num_envs=N)
    it = iter(collector)
    next(it)
    terminal = algo.buffer.get_batch_tensor("terminal_obs")
    assert terminal.shape == (N, OBS_DIM)
    logs = algo.update()
    assert "rnd_predictor_loss" in logs
    # Second rollout through the same collector/buffer lifecycle.
    next(it)
    algo.update()


def test_dedicated_curiosity_key_flows_through_local_collector():
    """A dedicated env-exposed curiosity key (Schwarke's rnd_state pattern) —
    consumed by neither the policy nor a critic — is stored per-step AND gets
    its terminal boundary slot written by LocalCollector, because the collector
    passes the full raw obs dict through and writes every declared slot. Pins
    the end-to-end path a review flagged as silently zero."""
    torch.manual_seed(0)
    rnd_dim = 5
    expl = _expl_cfg(obs_key="rnd_state", obs_dim=rnd_dim)
    expl["obs_specs"] = {"rnd_state": {"shape": [rnd_dim], "dtype": "float32"}}
    algo = _make_algo(expl, env_obs_shapes={"obs": (OBS_DIM,), "rnd_state": (rnd_dim,)})
    assert "rnd_state" in algo.buffer.declared_keys
    assert "terminal_rnd_state" in algo.buffer.declared_batch_keys

    env = _RandomEnv(N, OBS_DIM, extra_key="rnd_state", extra_dim=rnd_dim)
    collector = LocalCollector(env, policy=algo.rollout_policy, buffer=algo.buffer,
                               rollout_horizon=T, num_envs=N)
    next(iter(collector))

    # The boundary slot holds exactly the env's final rnd_state (ground truth
    # recorded by the env), and the per-step rows are the collected values —
    # not the zero-initialized allocation.
    terminal = algo.buffer.get_batch_tensor("terminal_rnd_state")
    assert torch.equal(terminal, env.last_obs["rnd_state"])
    assert read(algo.buffer)["rnd_state"].abs().sum() > 0

    logs = algo.update()
    assert "rnd_predictor_loss" in logs


def test_dedicated_key_flows_through_training_env_obs_filter():
    """The gap the first dedicated-key test missed: real envs are wrapped in
    TrainingEnv, whose ObsConfig policy-group filter DROPS non-policy keys
    (dextrah delivers states-group terms only as the critic_obs concat).
    passthrough_keys — derived from exploration.obs_specs — forwards them, and
    a passthrough key the env doesn't emit per-key raises at the first step."""
    from dex_rl.algos.exploration import exploration_passthrough_keys
    from dex_rl.utils.env import TrainingEnv

    torch.manual_seed(0)
    rnd_dim = 5
    expl = _expl_cfg(obs_key="rnd_state", obs_dim=rnd_dim)
    expl["obs_specs"] = {"rnd_state": {"shape": [rnd_dim], "dtype": "float32"}}
    algo = _make_algo(expl, env_obs_shapes={"obs": (OBS_DIM,), "rnd_state": (rnd_dim,)})

    obs_groups = {"obs": ["obs"]}
    keys = exploration_passthrough_keys({"exploration": expl})
    assert keys == ["rnd_state"]

    env = _RandomEnv(N, OBS_DIM, extra_key="rnd_state", extra_dim=rnd_dim)
    wrapped = TrainingEnv(env, obs_groups=obs_groups, passthrough_keys=keys)
    collector = LocalCollector(wrapped, policy=algo.rollout_policy,
                               buffer=algo.buffer, rollout_horizon=T, num_envs=N)
    next(iter(collector))
    terminal = algo.buffer.get_batch_tensor("terminal_rnd_state")
    assert torch.equal(terminal, env.last_obs["rnd_state"])
    logs = algo.update()
    assert "rnd_predictor_loss" in logs

    # Without the passthrough, the filter drops the key and the collector can
    # never produce it — the first step fails loudly at the declared-producer
    # check rather than training on zeros.
    algo2 = _make_algo(copy.deepcopy(expl),
                       env_obs_shapes={"obs": (OBS_DIM,), "rnd_state": (rnd_dim,)})
    env2 = _RandomEnv(N, OBS_DIM, extra_key="rnd_state", extra_dim=rnd_dim)
    wrapped2 = TrainingEnv(env2, obs_groups=obs_groups)
    collector2 = LocalCollector(wrapped2, policy=algo2.rollout_policy,
                                buffer=algo2.buffer, rollout_horizon=T, num_envs=N)
    with pytest.raises(ValueError, match="rnd_state.*produces no such field"):
        next(iter(collector2))

    # A passthrough key the env never emits raises at extraction, not later.
    env3 = _RandomEnv(N, OBS_DIM)
    wrapped3 = TrainingEnv(env3, obs_groups=obs_groups, passthrough_keys=["rnd_state"])
    with pytest.raises(KeyError, match="passthrough"):
        wrapped3.reset()


def test_algorithm_passthrough_uses_the_shared_derivation() -> None:
    from dex_rl.algos.exploration.base import exploration_passthrough_keys

    algo = _make_algo(_expl_cfg())
    with patch(
        "dex_rl.algos.exploration.base.exploration_passthrough_keys",
        wraps=exploration_passthrough_keys,
    ) as derive:
        assert algo.collection_passthrough_keys == ["obs"]
        derive.assert_called_once()
    algo.close()


def test_exploration_passthrough_keys_derivation():
    """The helper yields per-key CANDIDATES only; TrainingEnv decides against
    its resolved config (the caller's obs_groups view can be None while the
    env auto-detects groups and filters anyway)."""
    from dex_rl.algos.exploration import exploration_passthrough_keys
    cfg = {"exploration": {"obs_specs": {"object_state": "???",
                                         "object_goal": "???",
                                         "critic_obs": "???"}}}
    assert exploration_passthrough_keys(cfg) == ["object_state", "object_goal"]
    assert exploration_passthrough_keys({}) == []
    with pytest.raises(ValueError, match="obs_specs"):
        exploration_passthrough_keys({"exploration": {"weight": 1.0}})


def test_training_env_passthrough_decision_uses_resolved_config():
    """The forwarding set comes from the RESOLVED ObsConfig: policy keys are
    excluded, a config with no policy keys forwards the request as given (a
    role-keyed dict at runtime keeps the other roles' channels out of the
    policy observation unless they are asked for by name), and a requested
    'obs' on the flat-obs convention is judged against what the env declares:
    kept when a role declares a channel of that name (pinned in
    tests/test_role_obs_probing.py), dropped when none does because the
    extract alias is then the 'obs' asked for (forwarding it would demand a
    per-key field flat envs never emit — the failure every flat-obs task hit
    on the passthrough path's first run)."""
    from dex_rl.utils.env import TrainingEnv
    from dex_rl.utils.obs_config import ObsConfig

    env = _RandomEnv(N, OBS_DIM)
    # Dict-obs groups: non-policy candidates forward, policy keys don't.
    te = TrainingEnv(env, obs_config=ObsConfig(policy_keys=["proprio"]),
                     passthrough_keys=["rnd_state", "proprio"])
    assert te.obs_config.passthrough_keys == ["rnd_state"]
    # No filter (plain convention): the request is forwarded as given.
    te = TrainingEnv(env, obs_config=ObsConfig(),
                     passthrough_keys=["rnd_state"])
    assert te.obs_config.passthrough_keys == ["rnd_state"]
    # Flat-obs alias: policy_keys == ["policy"] and an env that declares no
    # 'obs' channel (this fake has no space at all) -- the request is dropped
    # and the extract alias is the 'obs' the consumer reads.
    te = TrainingEnv(env, obs_config=ObsConfig(policy_keys=["policy"]),
                     passthrough_keys=["obs"])
    assert not te.obs_config.passthrough_keys
    policy = torch.randn(N, OBS_DIM)
    out, _ = te.obs_config.extract({"policy": policy, "critic": torch.randn(N, 2)})
    assert list(out) == ["policy", "obs"]
    assert out["obs"] is out["policy"]


def test_checkpoint_roundtrip_restores_the_bonus_function():
    torch.manual_seed(0)
    src = _make_algo(_expl_cfg())
    _fill_rollout(src, seed=6)
    src.update()
    state = src.checkpoint_state()
    assert "exploration" in state and "exploration_optimizer" in state

    torch.manual_seed(777)  # different random target/predictor before restore
    dst = _make_algo(_expl_cfg())
    dst.restore_checkpoint(state)

    probe = {"obs": torch.randn(13, OBS_DIM, generator=torch.Generator().manual_seed(8))}
    assert torch.equal(src.exploration.score(probe), dst.exploration.score(probe))


@pytest.mark.parametrize("scaled", [False, True])
def test_critic_owns_full_checkpoint_roundtrip(
    monkeypatch: pytest.MonkeyPatch, scaled: bool
) -> None:
    from dex_rl.utils.lr_scheduler import LinearLRScheduler

    if scaled:
        scaler_type = torch.amp.GradScaler
        monkeypatch.setattr(
            torch.amp, "GradScaler",
            lambda *args, **kwargs: scaler_type("cpu", init_scale=128.0, growth_interval=1),
        )
    donor = _make_algo(critic=True)
    donor.critic.lr_scheduler = LinearLRScheduler(donor.critic.optimizer, num_updates=10)
    for seed in (3, 4):
        _fill_rollout(donor, seed=seed, critic=True)
        donor.update()
    critic_state = copy.deepcopy(donor.critic.checkpoint_state())
    assert critic_state["priv_critic_update_count"] == 2
    assert critic_state["priv_critic_optimizer"]["state"]
    assert "priv_critic_lr_scheduler" in critic_state
    assert ("priv_critic_grad_scaler" in critic_state) == scaled
    if scaled:
        assert critic_state["priv_critic_grad_scaler"]["scale"] > 128.0

    recipient = _make_algo(critic=True)
    recipient.critic.lr_scheduler = LinearLRScheduler(recipient.critic.optimizer, num_updates=10)
    recipient.critic.restore_checkpoint(critic_state)
    torch.testing.assert_close(recipient.critic.checkpoint_state(), critic_state)

    restored = _make_algo(critic=True)
    restored.critic.lr_scheduler = LinearLRScheduler(restored.critic.optimizer, num_updates=10)
    restored.restore_checkpoint(donor.checkpoint_state())
    torch.testing.assert_close(restored.critic.checkpoint_state(), critic_state)


def test_critic_restores_legacy_weights_only_checkpoint() -> None:
    donor = _make_algo(critic=True)
    recipient = _make_algo(critic=True)
    recipient.critic.restore_checkpoint({"priv_critic": donor.critic.graph.state_dict()})
    torch.testing.assert_close(recipient.critic.graph.state_dict(), donor.critic.graph.state_dict())
    assert recipient.critic.checkpoint_state()["priv_critic_update_count"] == 0


def test_rnd_metrics_map_to_structured_keys():
    logs = {"rnd_predictor_loss": 0.1, "rnd_reward_mean": 0.2,
            "rnd_error_mean": 0.3, "rnd_return_std": 0.4,
            "rnd_return_mean": 0.5, "rnd_reward_std": 0.6,
            # the per-task path's pair arrives under the per-task prefix and is kept as is
            "Info/task/2/rnd_return_std": 0.7, "Info/task/2/rnd_return_mean": 0.8}
    metrics = build_metrics(logs)
    for key in ("Loss/rnd_predictor", "Train/rnd_reward_mean",
                "Train/rnd_error_mean", "Train/rnd_return_std",
                "Train/rnd_return_mean", "Train/rnd_reward_std",
                "Info/task/2/rnd_return_std", "Info/task/2/rnd_return_mean"):
        assert key in metrics
    assert not {k for k in metrics if k.startswith("Loss/Info") or k.startswith("Loss/rnd_return")}


# ---------------------------------------------------------------------------
# Example configs build end-to-end (they are not covered by the
# dex_rl_ppo_cfg.yaml glob in test_per_task_configs).
# ---------------------------------------------------------------------------

_CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"
_RND_CONFIGS = sorted(_CONFIGS_DIR.glob("*/dex_rl_ppo_rnd_cfg.yaml"))


def _synthetic_env_info(data: dict) -> EnvInfo:
    """What the env reports for a config: the flat ``obs`` of a stock Isaac Lab task, or one
    shape per declared key for a dict-observation config (the dextrah hands) -- the policy's
    keys as the obs group, and the exploration block's other keys (dextrah's clean
    ``object_state``) as the states group the critic reads and the passthrough forwards."""
    policy_keys = list((data.get("policy") or {}).get("obs_specs") or {})
    exploration = (data.get("algo_cfg") or {}).get("exploration") or {}
    exploration_keys = list(exploration.get("obs_specs") or {})
    if policy_keys == ["obs"]:
        return EnvInfo(obs_dim=42, action_dim=8, critic_obs_dim=244,
                       obs_groups={"obs": ["obs"]}, obs_space_shapes={"obs": (42,)})
    states = [k for k in exploration_keys if k not in policy_keys and k != "critic_obs"]
    return EnvInfo(
        obs_dim=6 * len(policy_keys), action_dim=8, critic_obs_dim=6 * len(states),
        obs_groups={"obs": policy_keys, "states": states},
        obs_space_shapes={k: (6,) for k in policy_keys + states},
    )


@pytest.mark.parametrize("config_path", _RND_CONFIGS,
                         ids=[p.parent.name for p in _RND_CONFIGS])
def test_rnd_example_config_builds(config_path: Path):
    from neural_blocks.utils.yaml_load import load_yaml
    data = load_yaml(config_path) or {}
    exp = TrainingRunConfig.from_yaml(data)
    info = _synthetic_env_info(data)
    exp.set_env_info(info)
    exp.resolve_env_info()

    build_policy(exp.policy, num_envs=exp.num_envs, device="cpu")
    if exp.critic:
        build_critic(exp.critic, critic_obs_dim=info.critic_obs_dim,
                          num_envs=exp.num_envs, device="cpu")
    module = build_exploration_module(
        exp.algo_cfg["exploration"], algo_cfg=exp.algo_cfg,
        num_envs=exp.num_envs, gamma=float(exp.algo_cfg["gamma"]), device="cpu")
    assert module.weight == exp.algo_cfg["exploration"]["weight"]


def test_normalizer_skipped_batches_counts_the_exploration_normalizers():
    """``Algorithm.normalizer_skipped_batches`` reaches the exploration module's whitening
    dict and its reward normalizer — the bonus stream the skip counter exists for. RND is not
    an ``nn.Module``, so the two are passed to the walk as tops themselves; a walk that only
    looked for a bare RunningNorm on the module counted neither."""
    algo = _make_algo(_expl_cfg())
    assert algo.normalizer_skipped_batches() == 0.0
    obs_norm = algo.exploration.obs_normalizer.norms["obs"]
    obs_norm.update(torch.full((4, OBS_DIM), float("nan")))
    assert float(obs_norm.skipped) == 1.0
    assert algo.normalizer_skipped_batches() == 1.0
    reward_norm = algo.exploration.reward_normalizer
    assert reward_norm.has_running_stats
    reward_norm._rms.update(torch.full((4, 1), float("inf")))
    assert algo.normalizer_skipped_batches() == 2.0


def test_reapply_configured_optimizer_lrs_after_donor_restore() -> None:
    scheduler = {
        "type": "dex_rl.utils.lr_scheduler.LinearLRScheduler",
        "num_updates": 100,
        "lr_min": 0.0,
    }
    donor_exploration = _expl_cfg()
    donor_exploration["optimizer"]["lr"] = 1.0e-4
    donor = _make_algo(
        donor_exploration,
        critic=True,
        critic_optimizer_lr=2.0e-4,
        optimizer={"type": "torch.optim.Adam", "lr": 3.0e-4},
        lr_scheduler=scheduler,
    )
    donor.lr_scheduler.step()

    recipient_exploration = _expl_cfg()
    recipient_exploration["optimizer"]["lr"] = 7.0e-4
    recipient = _make_algo(
        recipient_exploration,
        critic=True,
        critic_optimizer_lr=8.0e-4,
        optimizer={"type": "torch.optim.Adam", "lr": 9.0e-4},
        lr_scheduler=scheduler,
    )

    recipient.restore_checkpoint(donor.checkpoint_state())
    assert recipient.optimizer.param_groups[0]["lr"] == pytest.approx(2.97e-4)
    assert recipient.critic.optimizer.param_groups[0]["lr"] == pytest.approx(2.0e-4)
    assert recipient.exploration.optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-4)

    applied = recipient.reapply_configured_optimizer_lrs({"policy"})
    assert applied == {"policy": pytest.approx(9.0e-4)}
    assert recipient.optimizer.param_groups[0]["lr"] == pytest.approx(9.0e-4)
    assert recipient.lr_scheduler.get_last_lr() == pytest.approx(9.0e-4)
    assert recipient.critic.optimizer.param_groups[0]["lr"] == pytest.approx(2.0e-4)
    assert recipient.exploration.optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-4)

    applied = recipient.reapply_configured_optimizer_lrs(
        {"critic", "exploration"}
    )
    assert applied == {
        "critic": pytest.approx(8.0e-4),
        "exploration": pytest.approx(7.0e-4),
    }
    assert recipient.critic.optimizer.param_groups[0]["lr"] == pytest.approx(8.0e-4)
    assert recipient.exploration.optimizer.param_groups[0]["lr"] == pytest.approx(7.0e-4)


def test_policy_warm_start_with_fresh_rnd_preserves_loaded_actor(tmp_path):
    from dex_rl.utils.checkpoint import warm_start_from_checkpoint
    from dex_rl.utils.distributed import DistributedContext

    torch.manual_seed(123)
    source = _make_algo()
    checkpoint = tmp_path / 'actor.pth'
    torch.save({'policy': source.policy.state_dict()}, checkpoint)
    target = _make_algo(_expl_cfg())
    warm_start_from_checkpoint(target, str(checkpoint), DistributedContext(device='cpu'))
    for name, value in source.policy.state_dict().items():
        torch.testing.assert_close(target.policy.state_dict()[name], value)
    assert target.completed_updates == 0
    for seed in range(4):
        _fill_rollout(target, seed=seed + 100)
        metrics = target.update()
        assert torch.isfinite(torch.tensor(metrics['rnd_predictor_loss']))
    assert target.completed_updates == 4
