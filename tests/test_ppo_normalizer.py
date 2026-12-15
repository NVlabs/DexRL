"""Tests for PPO observation normalizers: flat, dict, and timing."""
import pytest
import torch
import torch.nn as nn

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.utils.batch import flatten_rollout
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.running_norm import RunningNorm, RunningNormDict
from tests.fixtures import make_policy, make_critic
from tests.helpers import read, end_rollout, rollout_step


# --- from test_ppo_obs_normalizer_timing.py ---


def test_policy_obs_normalizer_updates_on_every_training_minibatch():
    torch.manual_seed(0)
    num_envs = 4
    horizon = 4
    obs_dim = 3
    action_dim = 2

    policy = make_policy(obs_dim, action_dim, hidden_dims=[16, 16])
    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu")
    algo = PPO(
        policy,
        buffer,
        {
            "obs_shape": (obs_dim,),
            "action_shape": (action_dim,),
            "num_envs": num_envs,
            "device": "cpu", "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            "minibatch_size": 8,
            "num_epochs": 2,
            "normalization": {"obs": {"enabled": True, "clip": 5.0}},
        },
    )

    obs = {"obs": torch.full((num_envs, obs_dim), 3.0)}
    for _ in range(horizon):
        next_obs = {"obs": torch.full((num_envs, obs_dim), 3.0)}
        rollout_step(algo, obs, torch.zeros(algo.num_envs), torch.zeros(algo.num_envs, dtype=torch.bool))

        obs = next_obs
    end_rollout(algo, obs)

    obs_norm = algo.policy.obs_normalizer.norms["obs"]
    assert float(obs_norm.count.item()) == 1.0
    algo.update()

    assert float(obs_norm.count.item()) == 1.0 + horizon * num_envs
    expected_mean = torch.full(
        (obs_dim,),
        3.0 * (horizon * num_envs) / (1.0 + horizon * num_envs),
        dtype=obs_norm.mean.dtype,
    )
    assert torch.allclose(obs_norm.mean, expected_mean)
    assert obs_norm.mean.dtype == torch.float64


def test_critic_obs_normalizer_updates_on_every_training_minibatch():
    torch.manual_seed(0)
    num_envs = 4
    horizon = 4
    obs_dim = 3
    critic_dim = 5
    action_dim = 2

    policy = make_policy(obs_dim, action_dim, hidden_dims=[16, 16])
    critic = make_critic(critic_dim)
    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu")
    algo = PPO(
        policy,
        buffer,
        {
            "obs_shape": (obs_dim,),
            "critic_obs_shape": (critic_dim,),
            "action_shape": (action_dim,),
            "num_envs": num_envs,
            "device": "cpu", "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            "minibatch_size": 8,
            "num_epochs": 2,
        },
        critic=critic,
        critic_cfg={
            "normalize_input": True,
            "minibatch_size": 8,
            "num_epochs": 2,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}},
        },
    )

    obs = {"obs": torch.randn(num_envs, obs_dim)}
    critic_obs = torch.full((num_envs, critic_dim), 7.0)
    for _ in range(horizon):
        next_obs = {"obs": torch.randn(num_envs, obs_dim)}
        rollout_step(algo, obs, torch.zeros(num_envs), torch.zeros(num_envs, dtype=torch.bool), critic_obs=critic_obs)
        obs = next_obs
    end_rollout(algo, obs, critic_obs)

    assert float(algo.critic.obs_normalizer.count.item()) == 1.0
    stored_critic_obs = read(algo.buffer)["critic_obs"][0].clone()   # freed by update()
    algo.update()

    assert float(algo.critic.obs_normalizer.count.item()) == 1.0 + horizon * num_envs
    assert torch.allclose(stored_critic_obs, torch.full((num_envs, critic_dim), 7.0))
    # Welford: mean = 0 * 1/(1+16) + 7.0 * 16/(1+16) = 7.0 * 16/17
    expected_mean = torch.full(
        (critic_dim,),
        7.0 * (horizon * num_envs) / (1.0 + horizon * num_envs),
        dtype=algo.critic.obs_normalizer.mean.dtype,
    )
    assert torch.allclose(algo.critic.obs_normalizer.mean, expected_mean)
    assert algo.critic.obs_normalizer.mean.dtype == torch.float64


# --- from test_ppo_dict_obs_normalizer.py ---


def test_ppo_creates_dict_normalizer_when_obs_keys_shapes_provided():
    action_dim = 2
    # Policy declares proprio + goal obs keys in obs_specs — normalizer derives
    # its keys from policy.obs_specs, not from algo_cfg.
    from tests.fixtures import make_policy_cfg
    policy = ComposedPolicy(make_policy_cfg(7, action_dim, hidden_dims=[16],
                            obs_keys=("proprio", "goal"),
                            obs_shapes={"proprio": (4,), "goal": (3,)}), num_envs=2)
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    algo = PPO(policy, buffer, {
        "num_envs": 2,
        "device": "cpu", "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "minibatch_size": 4,
        "num_epochs": 1,
        "normalization": {"obs": {"enabled": True, "clip": 5.0, "ignore_keys": ["goal"]}},
    })

    assert isinstance(algo.policy.obs_normalizer, RunningNormDict)
    assert "proprio" in algo.policy.obs_normalizer.norms
    assert "goal" not in algo.policy.obs_normalizer.norms  # ignored


def test_ppo_dict_obs_normalizer_updates_and_normalizes():
    obs_dim = 5  # 3 + 2
    action_dim = 1
    num_envs = 4
    horizon = 4

    from tests.fixtures import make_policy_cfg
    policy = ComposedPolicy(make_policy_cfg(obs_dim, action_dim, hidden_dims=[16],
                            obs_keys=["a", "b"],
                            obs_shapes={"a": (3,), "b": (2,)}), num_envs=num_envs)
    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu")
    algo = PPO(policy, buffer, {
        "num_envs": num_envs,
        "device": "cpu", "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "minibatch_size": 8,
        "num_epochs": 1,
        "normalization": {"obs": {"enabled": True, "clip": 5.0, "ignore_keys": ["b"]}},
    })

    # Per-key obs dict
    raw_a = torch.randn(num_envs, 3)
    raw_b = torch.full((num_envs, 2), 99.0)
    obs = {"a": raw_a, "b": raw_b}
    normed = algo.policy.normalize_obs(obs)

    # "a" should be normalized, "b" passed through (ignored key)
    assert "a" in normed and "b" in normed
    assert torch.equal(normed["b"], raw_b.float())

    # Run a full rollout + update to verify training path
    for _ in range(horizon):
        obs = {"a": torch.randn(num_envs, 3), "b": torch.full((num_envs, 2), 99.0)}
        rollout_step(algo, obs, torch.zeros(algo.num_envs), torch.zeros(algo.num_envs, dtype=torch.bool))
    end_rollout(algo, obs)

    # Normalizer should have been initialized with count=1.0
    assert float(algo.policy.obs_normalizer.norms["a"].count.item()) == 1.0

    algo.update()

    # After update, "a" normalizer should have updated stats
    assert float(algo.policy.obs_normalizer.norms["a"].count.item()) > 1.0
    # "b" should still not have a normalizer
    assert "b" not in algo.policy.obs_normalizer.norms


def test_ppo_single_key_normalizer_without_obs_keys_shapes():
    """Without obs_keys_shapes, PPO creates RunningNormDict from buffer keys."""
    obs_dim = 4
    action_dim = 1
    policy = make_policy(obs_dim, action_dim, hidden_dims=[16])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    algo = PPO(policy, buffer, {
        "obs_shape": (obs_dim,),
        "action_shape": (action_dim,),
        "num_envs": 2,
        "device": "cpu", "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "minibatch_size": 4,
        "num_epochs": 1,
        "normalization": {"obs": {"enabled": True, "clip": 5.0}},
    })

    assert isinstance(algo.policy.obs_normalizer, RunningNormDict)
    assert "obs" in algo.policy.obs_normalizer.norms


# --- from test_dict_vs_flat_normalizer.py ---


def test_dict_normalizer_matches_flat_no_ignore_keys():
    """Dict normalizer with no ignore_keys must produce same output as flat."""
    torch.manual_seed(0)

    obs_dim = 10
    key_shapes = {"a": (4,), "b": (3,), "c": (3,)}  # sum = 10
    N = 32

    flat_norm = RunningNorm((obs_dim,), clip=5.0, initial_count=1.0)
    dict_norm = RunningNormDict(key_shapes, ignore_keys=[], clip=5.0, initial_count=1.0)

    # Generate some data and update both normalizers identically
    for _ in range(5):
        data = torch.randn(N, obs_dim)

        # Update flat
        flat_norm.train()
        flat_out = flat_norm(data, update_stats=True)
        flat_norm.eval()

        # Update dict by splitting, updating, re-concatenating
        dict_norm.train()
        offset = 0
        obs_dict = {}
        for k, shape in key_shapes.items():
            d = shape[0]
            obs_dict[k] = data[:, offset:offset + d]
            offset += d
        dict_out_dict = dict_norm(obs_dict, update_stats=True)
        dict_out = torch.cat(list(dict_out_dict.values()), dim=-1)
        dict_norm.eval()

        assert torch.allclose(flat_out, dict_out, atol=1e-6), \
            f"Mismatch after update: flat vs dict max diff = {(flat_out - dict_out).abs().max()}"

    # Final normalize (eval mode, no stats update)
    test_data = torch.randn(N, obs_dim)

    flat_result = flat_norm.normalize(test_data)

    offset = 0
    test_dict = {}
    for k, shape in key_shapes.items():
        d = shape[0]
        test_dict[k] = test_data[:, offset:offset + d]
        offset += d
    dict_result_dict = dict_norm.normalize(test_dict)
    dict_result = torch.cat(list(dict_result_dict.values()), dim=-1)

    assert torch.allclose(flat_result, dict_result, atol=1e-6), \
        f"Normalize mismatch: max diff = {(flat_result - dict_result).abs().max()}"

    # Verify internal stats match
    flat_mean = flat_norm.mean
    flat_var = flat_norm.var
    dict_mean = torch.cat([dict_norm.norms[k].mean for k in key_shapes])
    dict_var = torch.cat([dict_norm.norms[k].var for k in key_shapes])

    assert torch.allclose(flat_mean, dict_mean, atol=1e-10), \
        f"Mean mismatch: {(flat_mean - dict_mean).abs().max()}"
    assert torch.allclose(flat_var, dict_var, atol=1e-10), \
        f"Var mismatch: {(flat_var - dict_var).abs().max()}"


def test_dict_normalizer_with_ignore_skips_correctly():
    """Ignored keys should pass through raw, others should match flat normalizer."""
    torch.manual_seed(42)

    key_shapes = {"obs1": (3,), "goal": (2,), "obs2": (4,)}
    N = 16

    # Dict norm ignoring "goal"
    dict_norm = RunningNormDict(key_shapes, ignore_keys=["goal"], clip=5.0, initial_count=1.0)

    # Flat norm over only the non-ignored dims (3 + 4 = 7)
    flat_norm = RunningNorm((7,), clip=5.0, initial_count=1.0)

    for _ in range(5):
        data = torch.randn(N, 9)  # 3 + 2 + 4
        obs_dict = {"obs1": data[:, :3], "goal": data[:, 3:5], "obs2": data[:, 5:]}
        non_ignored = torch.cat([data[:, :3], data[:, 5:]], dim=-1)

        dict_norm.train()
        dict_out = dict_norm(obs_dict, update_stats=True)

        flat_norm.train()
        flat_out = flat_norm(non_ignored, update_stats=True)

        # "goal" should pass through unchanged
        assert torch.equal(dict_out["goal"], obs_dict["goal"]), "Ignored key was modified"

        # Non-ignored keys should match flat normalizer
        dict_non_ignored = torch.cat([dict_out["obs1"], dict_out["obs2"]], dim=-1)
        assert torch.allclose(dict_non_ignored, flat_out, atol=1e-6), \
            f"Non-ignored keys don't match flat: max diff = {(dict_non_ignored - flat_out).abs().max()}"


def test_ppo_roundtrip_flat_vs_dict_normalizer():
    """Simulate PPO's _prepare_batch roundtrip: flat->dict->normalize->concat
    and verify it matches direct flat normalization when no keys are ignored."""
    torch.manual_seed(0)
    obs_dim = 7
    action_dim = 2
    num_envs = 4
    horizon = 4

    def make_algo(use_dict):
        from tests.fixtures import make_policy
        obs_keys = ["x", "y"] if use_dict else ["obs"]
        obs_shapes = {"x": (4,), "y": (3,)} if use_dict else None
        policy = make_policy(
            obs_dim, action_dim, hidden_dims=[16], obs_keys=tuple(obs_keys),
            obs_shapes=obs_shapes,
        )
        buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu")
        cfg = {
            "obs_shape": (obs_dim,),
            "action_shape": (action_dim,),
            "num_envs": num_envs,
            "device": "cpu", "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            "minibatch_size": 8,
            "num_epochs": 1,
            "normalization": {"obs": {"enabled": True, "clip": 5.0, "ignore_keys": []}},
        }
        if use_dict:
            cfg["obs_keys_shapes"] = {"x": (4,), "y": (3,)}
        return PPO(policy, buffer, cfg)

    algo_flat = make_algo(use_dict=False)
    algo_dict = make_algo(use_dict=True)

    # Feed identical data through both
    obs_data = torch.randn(num_envs, obs_dim)
    obs_flat = {"obs": obs_data}
    obs_dict = {"x": obs_data[:, :4], "y": obs_data[:, 4:]}

    for _ in range(horizon):
        rollout_step(algo_flat, obs_flat, torch.zeros(num_envs), torch.zeros(num_envs, dtype=torch.bool))
        rollout_step(algo_dict, obs_dict, torch.zeros(num_envs), torch.zeros(num_envs, dtype=torch.bool))

    end_rollout(algo_flat, obs_flat)
    end_rollout(algo_dict, obs_dict)

    # Get first minibatch from each and check obs after preprocessing
    flat_all, _ = flatten_rollout(read(algo_flat.buffer), algo_flat.buffer.T, algo_flat.buffer.N)
    dict_all, _ = flatten_rollout(read(algo_dict.buffer), algo_dict.buffer.T, algo_dict.buffer.N)
    flat_mb = {k: v[:8] for k, v in flat_all.items()}
    dict_mb = {k: v[:8] for k, v in dict_all.items()}

    algo_flat._obs_stats_step(flat_mb)
    algo_dict._obs_stats_step(dict_mb)
    flat_batch = algo_flat._prepare_batch(flat_mb)
    dict_batch = algo_dict._prepare_batch(dict_mb)

    flat_obs = flat_batch["obs"]
    dict_obs = torch.cat([dict_batch["x"], dict_batch["y"]], dim=-1)

    assert flat_obs.shape == dict_obs.shape, \
        f"Shape mismatch: flat={flat_obs.shape} dict={dict_obs.shape}"
    assert torch.allclose(flat_obs, dict_obs, atol=1e-5), \
        f"Normalized obs mismatch: max diff = {(flat_obs - dict_obs).abs().max()}"


# ---------------------------------------------------------------------------
# obs_clip / value_clip sourcing — algo_cfg threads through to normalizers
# ---------------------------------------------------------------------------


_UNSET = object()


def _make_algo_for_clip_check(*, obs_clip=_UNSET, value_clip=_UNSET,
                              normalize_obs=False, normalize_value=False):
    """Construct a minimal PPO with optional obs_clip / value_clip overrides.

    ``_UNSET`` (the default) omits the key from cfg entirely; with the feature
    enabled that now raises — clip is required, no default is substituted.  An
    explicit ``None`` passes ``None`` through to test the "disable clipping" path.

    Returns the algo; callers inspect ``algo.policy.value_normalizer.clip``
    and ``algo.policy.obs_normalizer.norms["obs"].clip`` to verify the cfg
    values reached the constructed normalizers.
    """
    obs_dim, action_dim = 3, 2
    policy = make_policy(obs_dim, action_dim, hidden_dims=[16])
    buffer = SlotBuffer(horizon=4, slots_per_round=2, device="cpu")
    obs_block = {"enabled": normalize_obs}
    if obs_clip is not _UNSET:
        obs_block["clip"] = obs_clip
    value_block = {"enabled": normalize_value, "mode": "running", "update_from": "values_and_returns"}
    if value_clip is not _UNSET:
        value_block["clip"] = value_clip
    cfg = {
        "obs_shape": (obs_dim,),
        "action_shape": (action_dim,),
        "num_envs": 2,
        "device": "cpu", "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "minibatch_size": 4,
        "num_epochs": 1,
        "normalization": {"obs": obs_block, "value": value_block},
    }
    return PPO(policy, buffer, cfg)


def test_value_clip_flows_from_cfg_to_value_normalizer():
    """algo_cfg.value_clip controls the value-target RunningNorm's clip."""
    algo = _make_algo_for_clip_check(value_clip=7.5, normalize_value=True)
    norm = algo.policy.value_normalizer
    assert norm is not None
    assert norm.clip == 7.5


def test_obs_clip_flows_from_cfg_to_obs_normalizer():
    """algo_cfg.obs_clip controls the obs RunningNormDict's clip.

    Regression test for a latent bug: obs_clip used to be parsed in
    _parse_cfg but ignored at normalizer-construction time (hardcoded 5.0).
    """
    algo = _make_algo_for_clip_check(obs_clip=3.0, normalize_obs=True)
    obs_norm = algo.policy.obs_normalizer.norms["obs"]
    assert obs_norm.clip == 3.0


def test_clips_required_when_enabled():
    """Enabling obs/value normalization without an explicit clip raises (no default)."""
    with pytest.raises(ValueError):
        _make_algo_for_clip_check(normalize_obs=True)
    with pytest.raises(ValueError):
        _make_algo_for_clip_check(normalize_value=True)


def test_value_clip_none_disables_value_clipping_end_to_end():
    """``algo_cfg.value_clip=None`` ⇒ value normalizer applies no clipping.

    End-to-end check: cfg flows through ``PPO._parse_cfg`` →
    ``RunningNorm(clip=None)`` → ``normalize()`` returns the unclipped value
    even when it would exceed the default ``±5.0`` clip range.
    """
    algo = _make_algo_for_clip_check(value_clip=None, normalize_value=True)
    vn = algo.policy.value_normalizer
    assert vn is not None
    assert vn.clip is None
    # Default stats (mean=0, var=1) make normalize(x) ≈ x.  With clip=5.0
    # this would clamp to 5.0; with clip=None it should pass through.
    large = torch.tensor([[100.0]])
    out = vn.normalize(large)
    assert out.item() > 50.0, (
        f"Expected large unclipped value (~100); got {out.item()} — "
        f"clipping must still be applied somewhere.")


def test_obs_clip_none_disables_obs_clipping_end_to_end():
    """``algo_cfg.obs_clip=None`` ⇒ obs normalizer applies no clipping.

    End-to-end mirror of the value-clip case.  Verifies the latent-bug fix
    path (``obs_clip`` flows through ``_parse_cfg`` → ``RunningNormDict``
    → ``RunningNorm.normalize``) honours ``None``.
    """
    algo = _make_algo_for_clip_check(obs_clip=None, normalize_obs=True)
    obs_norm = algo.policy.obs_normalizer.norms["obs"]
    assert obs_norm.clip is None
    # Default stats (mean=0, var=1) make normalize(x) ≈ x.  A 100-magnitude
    # input would be clipped to 5.0 under the default clip; with None it
    # passes through.
    large = torch.full((1, 3), 100.0)
    out = obs_norm.normalize(large)
    assert out.abs().max().item() > 50.0, (
        f"Expected large unclipped output; got max={out.abs().max().item()} — "
        f"clipping must still be applied somewhere.")


def test_normalizer_skipped_batches_counts_every_owned_normalizer():
    """``Algorithm.normalizer_skipped_batches`` reaches the obs and the value normalizer
    alike — the sum every ``update()`` reports as ``normalizer_skipped_batches``."""
    algo = _make_algo_for_clip_check(obs_clip=5.0, value_clip=5.0,
                                     normalize_obs=True, normalize_value=True)
    assert algo.normalizer_skipped_batches() == 0.0
    algo.policy.obs_normalizer.norms["obs"].update(torch.full((4, 3), float("nan")))
    assert algo.normalizer_skipped_batches() == 1.0
    value_norm = algo.policy.value_normalizer
    value_norm.update(torch.full((4, *value_norm.mean.shape), float("inf")))
    assert algo.normalizer_skipped_batches() == 2.0
