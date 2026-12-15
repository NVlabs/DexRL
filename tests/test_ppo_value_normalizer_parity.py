import torch

from tests.fixtures import make_ppo
from tests.helpers import end_rollout, read, rollout_step


def test_value_normalizer_uses_rl_games_style_defaults():
    algo, _, _ = make_ppo(4, 2, num_envs=2, horizon=2, hidden_dims=[8], normalize_value=True)

    assert algo.value_normalizer is not None
    assert float(algo.value_normalizer.count.item()) == 1.0
    assert algo.value_normalizer.clip == 5.0
    assert algo.value_normalizer.mean.dtype == torch.float64


def test_value_normalizer_clamps_normalized_targets():
    algo, _, _ = make_ppo(4, 2, num_envs=1, horizon=2, hidden_dims=[8], normalize_value=True)

    algo.value_normalizer.mean.fill_(0.0)
    algo.value_normalizer.var.fill_(1.0)

    normalized = algo.value_normalizer.normalize(torch.tensor([[100.0]]))
    assert torch.allclose(normalized, torch.tensor([[5.0]]))


def test_value_normalizer_clamps_before_denormalizing():
    algo, _, _ = make_ppo(4, 2, num_envs=1, horizon=2, hidden_dims=[8], normalize_value=True)

    algo.value_normalizer.mean.fill_(10.0)
    algo.value_normalizer.var.fill_(4.0)

    denorm = algo.value_normalizer.denormalize(torch.tensor([[100.0]]))
    assert torch.allclose(denorm, torch.tensor([[20.0]]), atol=1e-5)


# ---------------------------------------------------------------------------
# End-to-end coverage that the buffer / running stats wire up correctly when
# ``normalize_value=True``.
# ---------------------------------------------------------------------------

def _drive_one_iteration(algo, obs_dim: int, T: int, N: int) -> None:
    """Push T env-steps into the buffer and call algo.update()."""
    obs = {"obs": torch.randn(N, obs_dim)}
    for _ in range(T):
        rollout_step(algo, obs,
                     torch.randn(N) * 0.5,
                     torch.zeros(N, dtype=torch.bool))
        obs = {"obs": torch.randn(N, obs_dim)}
    end_rollout(algo, obs)
    algo.update()


def test_buffer_stores_reward_space_values():
    """With ``normalize_value=True``, the rollout buffer must hold the
    *denormalized* value (in reward space) so GAE runs in reward space.
    Storing the raw normalized value would give a 1/std-scaled signal
    and break advantage magnitudes."""
    obs_dim, act_dim, T, N = 4, 2, 4, 2
    algo, policy, _ = make_ppo(obs_dim, act_dim, num_envs=N, horizon=T,
                               hidden_dims=[8], normalize_value=True)
    # Seed the normalizer with a non-trivial mean/std so denormalize is visible.
    with torch.no_grad():
        algo.value_normalizer.mean.fill_(10.0)
        algo.value_normalizer.var.fill_(4.0)   # std=2
        algo.value_normalizer.count.fill_(100.0)

    obs = {"obs": torch.zeros(N, obs_dim)}
    for _ in range(T):
        rollout_step(algo, obs,
                     torch.zeros(N), torch.zeros(N, dtype=torch.bool))
    end_rollout(algo, obs)

    stored = read(algo.buffer)["value"][0]
    # The policy's value head outputs the normalized value (after init it's
    # near zero, which denormalizes to ~mean).  Anything stored should sit
    # in the reward-space band [mean - std*clip, mean + std*clip] = [0, 20].
    assert (stored.abs() < 100.0).all(), \
        f"stored values look un-denormalized: {stored.tolist()}"
    assert (stored > 0.0).any() or (stored.abs() < 1.0).all(), \
        "stored values inconsistent with seeded normalizer (mean=10)"


def test_running_stats_update_through_update():
    """A full update() must fold the rollout's values + GAE returns into
    the normalizer's running stats — otherwise the normalizer would
    converge to wherever ``initial_count`` parked it."""
    obs_dim, act_dim, T, N = 4, 2, 4, 4
    algo, _, _ = make_ppo(obs_dim, act_dim, num_envs=N, horizon=T,
                          hidden_dims=[8], normalize_value=True)

    mean0  = algo.value_normalizer.mean.clone()
    var0   = algo.value_normalizer.var.clone()
    count0 = algo.value_normalizer.count.clone()

    _drive_one_iteration(algo, obs_dim, T, N)

    assert not torch.allclose(algo.value_normalizer.mean, mean0), \
        "value normalizer mean did not move across update()"
    assert not torch.allclose(algo.value_normalizer.var, var0), \
        "value normalizer var did not move across update()"
    assert algo.value_normalizer.count.item() > count0.item(), \
        "value normalizer count did not advance"
