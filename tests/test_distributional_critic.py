"""Distributional (C51) critic — projection, loss, wiring and guards.

The oracle below is a verbatim transcription of FastTD3's
``DistributionalQNetwork.projection`` and its cross-entropy update block,
operating on pre-computed logits so only the target arithmetic is under test.
It is the load-bearing test here: everything else in the distributional path is
plumbing around it.
"""
import pathlib

import pytest
import torch
import torch.nn.functional as F
from fixtures import make_off_policy

from dex_rl.algos.losses import (
    CategoricalQValueLoss,
    compute_q_target,
    project_categorical_target,
    reduce_ensemble_distribution,
)
from tests.helpers import fill_rounds

BATCH = 32
NUM_ATOMS = 51
V_MIN, V_MAX = -10.0, 10.0
GAMMA = 0.99


@pytest.fixture
def support():
    return torch.linspace(V_MIN, V_MAX, NUM_ATOMS)


@pytest.fixture
def signals():
    torch.manual_seed(0)
    return {
        "next_logits": torch.randn(2, BATCH, NUM_ATOMS),
        "logits": torch.randn(2, BATCH, NUM_ATOMS, requires_grad=True),
        "rewards": torch.randn(BATCH),
        "discount": torch.full((BATCH,), GAMMA ** 3),
        "bootstrap": (torch.rand(BATCH) > 0.2).float(),
        "log_pi_next": torch.randn(BATCH),
    }


# ---------------------------------------------------------------------------
# FastTD3 oracle
# ---------------------------------------------------------------------------

def _fasttd3_projection(logits, rewards, bootstrap, discount, support):
    """Verbatim port of FastTD3 ``DistributionalQNetwork.projection``.

    Uses ``index_add_`` on a flattened view with an explicit offset, as the
    reference does — ours uses ``scatter_add_``, which is the same operation
    addressed differently.
    """
    num_atoms = support.numel()
    v_min, v_max = float(support[0]), float(support[-1])
    delta_z = (v_max - v_min) / (num_atoms - 1)
    batch_size = rewards.shape[0]

    target_z = (rewards.unsqueeze(1)
                + bootstrap.unsqueeze(1) * discount.unsqueeze(1) * support)
    target_z = target_z.clamp(v_min, v_max)
    b = (target_z - v_min) / delta_z
    l = torch.floor(b).long()  # noqa: E741 — the reference's own names
    u = torch.ceil(b).long()

    is_int = l == u
    l_mask = is_int & (l > 0)
    u_mask = is_int & (l == 0)
    l = torch.where(l_mask, l - 1, l)  # noqa: E741
    u = torch.where(u_mask, u + 1, u)

    next_dist = F.softmax(logits, dim=1)
    proj_dist = torch.zeros_like(next_dist)
    offset = (
        torch.linspace(0, (batch_size - 1) * num_atoms, batch_size)
        .unsqueeze(1).expand(batch_size, num_atoms).long()
    )
    proj_dist.view(-1).index_add_(
        0, (l + offset).view(-1), (next_dist * (u.float() - b)).view(-1))
    proj_dist.view(-1).index_add_(
        0, (u + offset).view(-1), (next_dist * (b - l.float())).view(-1))
    return proj_dist


def _fasttd3_update(next_logits, logits, rewards, bootstrap, discount, support):
    """Both twins projected, the lower-mean one selected, then cross-entropy."""
    proj = [_fasttd3_projection(next_logits[i], rewards, bootstrap, discount, support)
            for i in range(next_logits.shape[0])]
    values = [(p * support).sum(dim=1) for p in proj]
    target = torch.where(
        (values[0] < values[1]).unsqueeze(1), proj[0], proj[1])
    losses = [-torch.sum(target * F.log_softmax(logits[i], dim=1), dim=1).mean()
              for i in range(logits.shape[0])]
    return target, losses[0] + losses[1]


def test_projection_and_loss_match_fasttd3(signals, support):
    """Our projection + CE reproduce FastTD3's, target and loss alike."""
    want_target, want_loss = _fasttd3_update(
        signals["next_logits"], signals["logits"], signals["rewards"],
        signals["bootstrap"], signals["discount"], support)

    got_target = project_categorical_target(
        next_logits=signals["next_logits"], nstep_reward=signals["rewards"],
        discount=signals["discount"], bootstrap_mask=signals["bootstrap"],
        support=support, reduction="min")
    loss = CategoricalQValueLoss(support=support, reduction="min",
                                 name="q_loss", weight=1.0, apply_at="critic")
    got_loss, _ = loss.compute(
        signals["logits"], signals["next_logits"], signals["rewards"],
        signals["discount"], signals["bootstrap"])

    torch.testing.assert_close(got_target, want_target, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(got_loss, want_loss, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# The projection agrees with the scalar target it generalizes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("atom", [5, 25, 44])
@pytest.mark.parametrize("soft", [False, True])
def test_point_mass_projection_equals_scalar_target(signals, support, atom, soft):
    """With all next-state mass on one atom the distributional target is the
    scalar one: ``E[proj] == compute_q_target`` with ``Q' = support[atom]``.

    This is what pins the entropy term to the same place in both — a soft target
    that folded ``alpha`` in differently would pass the oracle above (which is
    TD3's, with no entropy at all) and fail here.

    Scored only on rows the support actually contains. The projection clamps into
    ``[v_min, v_max]`` and the scalar target does not, so they *should* part
    company outside it; that divergence is the subject of its own test below.
    """
    point_mass = torch.full((2, BATCH, NUM_ATOMS), -1e9)
    point_mass[:, :, atom] = 0.0
    entropy = ({"alpha": torch.tensor(0.2), "next_log_prob": signals["log_pi_next"]}
               if soft else {})

    projected = project_categorical_target(
        next_logits=point_mass, nstep_reward=signals["rewards"],
        discount=signals["discount"], bootstrap_mask=signals["bootstrap"],
        support=support, reduction="min", **entropy)
    got = (projected * support).sum(dim=-1)

    want = compute_q_target(
        next_q_values=support[atom].expand(2, BATCH),
        nstep_reward=signals["rewards"], discount=signals["discount"],
        bootstrap_mask=signals["bootstrap"], reduction="min", **entropy)

    inside = (want > V_MIN + 1e-3) & (want < V_MAX - 1e-3)
    assert inside.any(), "no unclipped rows — the fixture no longer tests anything"
    torch.testing.assert_close(got[inside], want[inside], atol=1e-4, rtol=1e-4)


def test_targets_past_the_support_are_clipped_into_it(support):
    """The bound is the whole point, and it is also the new failure mode: a
    target beyond ``v_max`` lands on the top atom instead of being represented,
    which biases the value low while every other metric stays healthy. That is
    what ``support_saturation`` is for.
    """
    point_mass = torch.full((2, 4, NUM_ATOMS), -1e9)
    point_mass[:, :, NUM_ATOMS // 2] = 0.0
    huge = torch.full((4,), 1e3)

    projected = project_categorical_target(
        next_logits=point_mass, nstep_reward=huge,
        discount=torch.full((4,), GAMMA), bootstrap_mask=torch.ones(4),
        support=support, reduction="min")

    torch.testing.assert_close(projected[:, -1], torch.ones(4))
    assert (projected * support).sum(dim=-1).max().item() == pytest.approx(V_MAX)


# Supports whose `(v_max - v_min) / delta_z` rounds a ULP above `num_atoms - 1`,
# so `ceil` names a bin that does not exist and `scatter_add_` indexes out of
# range. Which supports do it depends on the device — 0.56 rounds up on CPU,
# 5.33 only on CUDA — so both are listed and CI keeps teeth on either.
# 5.33 x 101 is what configs/shadow_hand_ff/dex_rl_sac_cfg.yaml ships.
@pytest.mark.parametrize("half_width, num_atoms", [(0.56, 101), (5.33, 101)])
def test_a_target_at_the_support_ceiling_stays_in_range(half_width, num_atoms):
    """A target clamped to ``v_max`` must land on the last atom, not past it.

    The clamp binds routinely under SAC: ``-alpha * log pi`` shifts the support
    before the discount multiplies it, so any sufficiently negative
    ``next_log_prob`` pushes the top atoms over ``v_max``. Nothing about the
    inputs is out of contract here — the failure is purely the bin arithmetic.
    """
    support = torch.linspace(-half_width, half_width, num_atoms)
    # A point mass on the top atom, pushed past v_max by the entropy shift alone.
    point_mass = torch.full((2, 4, num_atoms), -1e9)
    point_mass[:, :, -1] = 0.0

    projected = project_categorical_target(
        next_logits=point_mass, nstep_reward=torch.zeros(4),
        discount=torch.ones(4), bootstrap_mask=torch.ones(4),
        support=support, reduction="min",
        alpha=torch.tensor(0.01), next_log_prob=torch.full((4,), -20.0))

    torch.testing.assert_close(projected.sum(dim=-1), torch.ones(4),
                               atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(projected[:, -1], torch.ones(4))


def _shipped_supports():
    """``(label, v_min, v_max, num_atoms)`` for every categorical head in configs/.

    Read out of the YAML rather than restated here: a tuned support is a search
    output, and a hardcoded copy silently stops guarding the moment a config is
    retuned. ``load_yaml`` resolves the ``_include`` that carries the head type.
    """
    from neural_blocks.utils.yaml_load import load_yaml

    configs = pathlib.Path(__file__).resolve().parent.parent / "configs"
    found = []
    for pattern in ("*/dex_rl_sac*_cfg.yaml", "*/dex_rl_td3*_cfg.yaml"):
        for path in sorted(configs.glob(pattern)):
            graph = (load_yaml(path) or {}).get("q_critic", {}).get("graph", {})
            for name, block in graph.items():
                if block.get("type") == "CategoricalValueHeadBlock":
                    found.append((f"{path.parent.name}/{path.stem} {name}",
                                  block["v_min"], block["v_max"],
                                  block["num_atoms"]))
    return found


def test_every_shipped_support_keeps_the_projection_in_range():
    """The shipped C51 configs, exercised at their own support ceilings.

    ``delta_z`` is a rounded float32 quotient, so a target clamped to ``v_max``
    can still index one bin past the end — a property of the specific float and
    the device, invisible to the reader of the config.
    """
    shipped = _shipped_supports()
    assert shipped, "no categorical head found in configs/ — the glob is wrong"
    for label, v_min, v_max, num_atoms in shipped:
        support = torch.linspace(v_min, v_max, num_atoms)
        point_mass = torch.full((1, 2, num_atoms), -1e9)
        point_mass[:, :, -1] = 0.0
        projected = project_categorical_target(
            next_logits=point_mass, nstep_reward=torch.full((2,), 1e3),
            discount=torch.ones(2), bootstrap_mask=torch.ones(2),
            support=support, reduction="min")
        torch.testing.assert_close(
            projected.sum(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5,
            msg=lambda m, label=label: f"{label}: {m}")


def test_projection_returns_a_distribution(signals, support):
    """Every row is a probability vector — mass is redistributed, never lost."""
    projected = project_categorical_target(
        next_logits=signals["next_logits"], nstep_reward=signals["rewards"],
        discount=signals["discount"], bootstrap_mask=signals["bootstrap"],
        support=support, reduction="min")
    assert (projected >= 0).all()
    torch.testing.assert_close(projected.sum(dim=-1), torch.ones(BATCH),
                               atol=1e-5, rtol=1e-5)


def test_projection_is_detached(signals, support):
    """The target must not carry a gradient into the online critic."""
    logits = signals["next_logits"].clone().requires_grad_(True)
    projected = project_categorical_target(
        next_logits=logits, nstep_reward=signals["rewards"],
        discount=signals["discount"], bootstrap_mask=signals["bootstrap"],
        support=support, reduction="min")
    assert not projected.requires_grad


# ---------------------------------------------------------------------------
# Ensemble reduction
# ---------------------------------------------------------------------------

def test_min_reduction_keeps_a_whole_distribution(support):
    """``min`` picks the lower-*expected-value* member's distribution rather
    than taking a pointwise minimum, which would not be a distribution."""
    probs = torch.zeros(2, 3, NUM_ATOMS)
    probs[0, :, 10] = 1.0            # expected value support[10]
    probs[1, :, 40] = 1.0            # expected value support[40], larger
    reduced = reduce_ensemble_distribution(probs, support, "min")
    torch.testing.assert_close(reduced, probs[0])
    torch.testing.assert_close(reduced.sum(dim=-1), torch.ones(3))


def test_mean_reduction_mixes(support):
    probs = torch.zeros(2, 3, NUM_ATOMS)
    probs[0, :, 10] = 1.0
    probs[1, :, 40] = 1.0
    reduced = reduce_ensemble_distribution(probs, support, "mean")
    assert reduced[0, 10] == pytest.approx(0.5)
    assert reduced[0, 40] == pytest.approx(0.5)


def test_unknown_reduction_raises(support):
    with pytest.raises(ValueError, match="reduction must be one of"):
        reduce_ensemble_distribution(torch.zeros(2, 3, NUM_ATOMS), support, "median")


# ---------------------------------------------------------------------------
# The head
# ---------------------------------------------------------------------------

def _head(**over):
    cfg = {"type": "CategoricalValueHeadBlock", "input_dim": 8,
           "num_atoms": NUM_ATOMS, "v_min": V_MIN, "v_max": V_MAX,
           "inputs": {"emb": "e"}, "outputs": {"value": "value"}}
    cfg.update(over)
    from neural_blocks import build_block_from_dict
    return build_block_from_dict(cfg)


def test_head_emits_logits_over_the_support():
    head = _head()
    out = head({"e": torch.randn(4, 8)})
    assert out["value"].shape == (4, NUM_ATOMS)
    assert head.support.shape == (NUM_ATOMS,)


def test_head_support_is_not_persisted():
    """The config is the single source of the support, so a checkpoint can
    never restore one that disagrees with the config it is loaded into."""
    assert "support" not in _head().state_dict()


@pytest.mark.parametrize("bad,match", [
    ({"num_atoms": 1}, "num_atoms must be >= 2"),
    ({"v_min": 5.0, "v_max": -5.0}, "v_min must be < v_max"),
    ({"v_min": 1.0, "v_max": 1.0}, "v_min must be < v_max"),
])
def test_head_rejects_a_degenerate_support(bad, match):
    with pytest.raises(ValueError, match=match):
        _head(**bad)


# ---------------------------------------------------------------------------
# QCritic wiring
# ---------------------------------------------------------------------------

def test_expected_value_collapses_the_atom_axis():
    """All mass on one atom ⇒ the expectation is exactly that atom."""
    algo, _, _ = make_off_policy(6, 3, num_atoms=NUM_ATOMS,
                                 v_min=V_MIN, v_max=V_MAX)
    logits = torch.full((2, BATCH, NUM_ATOMS), -1e9)
    logits[:, :, 40] = 0.0
    got = algo.q_critic.expected_value(logits)
    assert got.shape == (2, BATCH)
    torch.testing.assert_close(got, algo.q_critic.support[40].expand(2, BATCH))


def test_scalar_critic_reports_itself_as_scalar():
    algo, _, _ = make_off_policy(6, 3)
    assert algo.q_critic.is_distributional is False
    assert algo.q_critic.support is None
    raw = torch.randn(2, BATCH)
    assert algo.q_critic.expected_value(raw) is raw


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_actor_sees_scalar_q_from_a_distributional_critic(policy_loss):
    """The expectation is taken before the actor context, so the actor
    objectives read the ``(K, B)`` they always have."""
    algo, _, buffer = make_off_policy(
        6, 3, policy_loss=policy_loss, num_atoms=NUM_ATOMS,
        v_min=V_MIN, v_max=V_MAX)
    batch = _fill_and_sample(algo, buffer)
    ctx = algo.build_actor_context(batch)
    assert ctx["q_values_pi"].shape == (algo.q_critic.num_critics, batch["obs"].shape[0])


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

def test_regression_loss_type_alongside_a_categorical_head_raises():
    with pytest.raises(ValueError, match="q_loss_type"):
        make_off_policy(6, 3, num_atoms=NUM_ATOMS, q_loss_type="huber")


def test_default_loss_type_is_accepted():
    """``asdict(OffPolicyConfig)`` materializes every default, so the guard has
    to compare against the default rather than test for the key's presence."""
    algo, _, _ = make_off_policy(6, 3, num_atoms=NUM_ATOMS, q_loss_type="mse")
    assert algo.q_critic.is_distributional


def test_batch_dims_must_come_from_the_logits(support, signals):
    """The batch axes are read off the logits, so a reward window that disagrees
    would otherwise only surface as a size mismatch inside the scatter."""
    with pytest.raises(ValueError, match="batch dims"):
        project_categorical_target(
            next_logits=signals["next_logits"],
            nstep_reward=signals["rewards"].reshape(BATCH // 4, 4),
            discount=signals["discount"], bootstrap_mask=signals["bootstrap"],
            support=support)


def test_ensemble_members_must_share_a_support():
    """Members come from one config, so a mismatch is a bug — but it would
    silently build a target on the wrong support, so it is checked."""
    algo, _, _ = make_off_policy(6, 3, num_atoms=NUM_ATOMS,
                                 v_min=V_MIN, v_max=V_MAX)
    algo.q_critic._value_heads[1].support.mul_(2.0)
    with pytest.raises(ValueError, match="different categorical support"):
        algo.q_critic._validate_shared_support()


# ---------------------------------------------------------------------------
# Selectable LayerNorm
# ---------------------------------------------------------------------------

def test_interlayer_norm_off_changes_nothing():
    """Default false must leave the module list — and so every checkpoint
    trained before the option existed — untouched.

    Turning it on shifts the ``nn.Sequential`` indices, so the two state_dicts
    are not in a subset relation; what matters is that the off graph carries no
    norm and keeps the bare Linear/activation layout it always had.
    """
    off, _, _ = make_off_policy(6, 3, hidden_dims=(32, 32))
    encoder = off.q_critic.graphs[0].blocks["encoder"]
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in encoder.modules())
    assert set(encoder.state_dict()) == {
        "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias"}


def test_interlayer_norm_on_adds_one_norm_per_hidden_layer():
    hidden = (32, 16)
    on, _, _ = make_off_policy(6, 3, hidden_dims=hidden, interlayer_norm=True)
    norms = [m for m in on.q_critic.graphs[0].modules()
             if isinstance(m, torch.nn.LayerNorm)]
    assert len(norms) == len(hidden)
    assert [n.normalized_shape[0] for n in norms] == list(hidden)


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

def _fill_and_sample(algo, buffer, steps=24, num_envs=4):
    """Drive enough synthetic transitions into the ring to sample a batch."""
    torch.manual_seed(0)
    fill_rounds(buffer, max(1, (steps) // buffer.T), lambda: dict(
            obs=torch.randn(num_envs, 6),
            action=torch.rand(num_envs, 3) * 2 - 1,
            reward=torch.randn(num_envs),
            done=torch.zeros(num_envs, dtype=torch.bool),
            terminated=torch.zeros(num_envs, dtype=torch.bool),
            truncated=torch.zeros(num_envs, dtype=torch.bool)))
    batch = algo._sample()
    batch.update(algo.reduce_windows(batch))
    return batch


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_distributional_update_runs_and_moves_the_critic(policy_loss):
    """A full ``update()`` on a categorical critic steps both networks and
    reports the diagnostics that replace ``q_divergence_limit``."""
    algo, _, buffer = make_off_policy(
        6, 3, policy_loss=policy_loss, num_atoms=NUM_ATOMS,
        v_min=V_MIN, v_max=V_MAX, batch_size=16, gradient_steps=2)
    _fill_and_sample(algo, buffer)
    before = [p.detach().clone() for p in algo.q_critic.parameters()]

    logs = algo.update()

    assert "q_loss" in logs and torch.isfinite(torch.tensor(logs["q_loss"]))
    assert "support_saturation" in logs
    assert 0.0 <= logs["support_saturation"] <= 1.0
    assert any(not torch.equal(b, a)
               for b, a in zip(before, algo.q_critic.parameters()))


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_the_projection_runs_once_per_gradient_step(monkeypatch, policy_loss):
    """The diagnostics used to rebuild the projected target to read its mean, so
    every gradient step projected twice — 0.65 ms, 9.7% of an ant C51 step at
    8192, and a second call site outside the autocast region. The loss reports
    `q_target_mean` and `support_saturation` now, so one projection serves both.
    """
    algo, _, buffer = make_off_policy(
        6, 3, policy_loss=policy_loss, num_atoms=NUM_ATOMS,
        v_min=V_MIN, v_max=V_MAX, batch_size=16, gradient_steps=3)
    _fill_and_sample(algo, buffer)

    calls = []

    def counted(**kw):
        calls.append(None)
        return project_categorical_target(**kw)

    # the symbol now lives in the losses.critic module and is bound there at
    # import, so patch it where it is used rather than on the package.
    monkeypatch.setattr("dex_rl.algos.losses.critic.project_categorical_target", counted)
    logs = algo.update()

    assert len(calls) == 3, f"3 gradient steps projected {len(calls)} times"
    # Both metrics the second projection existed to produce are still reported.
    assert "q_target_mean" in logs and "support_saturation" in logs


# ---------------------------------------------------------------------------
# Recurrent window
# ---------------------------------------------------------------------------

SEQ, BURN = 4, 4


def make_recurrent_distributional(policy_loss="sac", **kw):
    """LSTM actor and LSTM critics ending in a categorical head."""
    from fixtures import make_recurrent_off_policy

    return make_recurrent_off_policy(
        6, 3, policy_loss=policy_loss, seq_length=SEQ, burn_in=BURN,
        lstm_units=8, num_atoms=NUM_ATOMS, v_min=V_MIN, v_max=V_MAX, **kw)


def _fill_recurrent(buffer, steps=32, num_envs=4):
    torch.manual_seed(0)
    fill_rounds(buffer, max(1, (steps) // buffer.T), lambda: dict(
            obs=torch.randn(num_envs, 6),
            action=torch.rand(num_envs, 3) * 2 - 1,
            reward=torch.randn(num_envs),
            done=torch.zeros(num_envs, dtype=torch.bool),
            terminated=torch.zeros(num_envs, dtype=torch.bool),
            truncated=torch.zeros(num_envs, dtype=torch.bool)))


def test_projecting_a_window_matches_projecting_it_flattened(support):
    """The generalization's whole claim: the time axis is inert.

    Every term in the projection is elementwise across the batch, so scoring a
    ``(K, B, T, A)`` window must give exactly what scoring the same rows as a
    ``(K, B*T, A)`` batch gives. Anything else means the fold mixed rows.
    """
    torch.manual_seed(0)
    members, batch, time = 2, 8, 5
    logits = torch.randn(members, batch, time, NUM_ATOMS)
    reward = torch.randn(batch, time)
    discount = torch.full((batch, time), GAMMA ** 3)
    mask = (torch.rand(batch, time) > 0.2).float()
    log_prob = torch.randn(batch, time)
    alpha = torch.tensor(0.2)

    windowed = project_categorical_target(
        next_logits=logits, nstep_reward=reward, discount=discount,
        bootstrap_mask=mask, support=support, alpha=alpha,
        next_log_prob=log_prob)
    flat = project_categorical_target(
        next_logits=logits.reshape(members, batch * time, NUM_ATOMS),
        nstep_reward=reward.reshape(-1), discount=discount.reshape(-1),
        bootstrap_mask=mask.reshape(-1), support=support, alpha=alpha,
        next_log_prob=log_prob.reshape(-1))

    assert windowed.shape == (batch, time, NUM_ATOMS)
    assert torch.equal(windowed.reshape(batch * time, NUM_ATOMS), flat)


def test_a_window_loss_averages_over_time_rather_than_summing(support):
    """``flatten(1)`` folds time in with the batch, as :class:`QValueLoss` does,
    so a sequence contributes one averaged term and lengthening the window does
    not quietly scale the critic learning rate up."""
    torch.manual_seed(0)
    members, batch, time = 2, 8, 5
    logits = torch.randn(members, batch, time, NUM_ATOMS)
    kw = {"nstep_reward": torch.randn(batch, time),
          "discount": torch.full((batch, time), GAMMA ** 3),
          "bootstrap_mask": torch.ones(batch, time)}
    loss = CategoricalQValueLoss(support=support, name="q", weight=1.0,
                                 apply_at="critic")
    windowed, _ = loss.compute(q_values=logits, next_q_values=logits, **kw)
    flat, _ = loss.compute(
        q_values=logits.reshape(members, batch * time, NUM_ATOMS),
        next_q_values=logits.reshape(members, batch * time, NUM_ATOMS),
        nstep_reward=kw["nstep_reward"].reshape(-1),
        discount=kw["discount"].reshape(-1),
        bootstrap_mask=kw["bootstrap_mask"].reshape(-1))
    assert torch.allclose(windowed, flat)


def test_the_recurrent_bootstrap_gathers_whole_distributions():
    """A scalar critic gathers one number per scored position; a categorical one
    has to carry the trailing atom axis through the same gather."""
    algo, _, buffer = make_recurrent_distributional()
    _fill_recurrent(buffer)
    batch = algo._sample()
    batch.update(algo.reduce_windows(batch))
    ctx = algo.build_critic_context(batch)

    members = algo.q_critic.num_critics
    rows = batch["nstep_reward"].shape[0]
    assert ctx["next_q_values"].shape == (members, rows, SEQ, NUM_ATOMS)
    assert ctx["q_values"].shape == (members, rows, SEQ, NUM_ATOMS)


def test_the_recurrent_bootstrap_gathers_the_position_the_scalar_path_would():
    """Expectation and gather commute, so taking the mean of the gathered
    distribution must equal gathering the means. Shapes alone would not notice an
    atom axis expanded off the wrong dimension: the result stays ``(K, B, T, A)``
    either way and every downstream metric stays finite.
    """
    # TD3 with smoothing off and a zero start state: the target action is a mode
    # of a lagged policy seeded identically, so recomputing the unroll below
    # reproduces it exactly and any difference is the index rather than a redraw.
    algo, _, buffer = make_recurrent_distributional(
        policy_loss="td3", state_init="zero",
        target={"tau": 0.05, "update_freq": 1, "reduction": "min",
                "policy_source": "lagged", "action_noise": None})
    _fill_recurrent(buffer)
    batch = algo._sample()
    batch.update(algo.reduce_windows(batch))

    with torch.no_grad():
        ctx = algo.build_critic_context(batch)
        next_action, _ = algo._recurrent_target_actions(batch)
        target_values = algo.q_critic.target_q_values(
            algo._critic_bus(batch, next_action), burn_in=algo.burn_in)
    index = batch["bootstrap_index"] - algo.burn_in
    members = target_values.shape[0]
    gather_then_mean = algo.q_critic.expected_value(ctx["next_q_values"])
    scored = algo.q_critic.expected_value(target_values)
    mean_then_gather = scored.gather(
        2, index.unsqueeze(0).expand(members, -1, -1))

    assert torch.equal(gather_then_mean, mean_then_gather)
    # And no neighbouring position also matches, or the assertion above would
    # pass for a gather that is off by one in a critic whose values vary little.
    for shift in (-1, 1):
        moved = (index + shift).clamp(0, scored.shape[2] - 1)
        assert not torch.equal(
            gather_then_mean,
            scored.gather(2, moved.unsqueeze(0).expand(members, -1, -1)))


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_the_recurrent_actor_sees_scalar_q(policy_loss):
    """The expectation is taken in the recurrent actor context too. Left out, the
    actor loss would reduce over the atom axis as though it were the ensemble."""
    algo, _, buffer = make_recurrent_distributional(policy_loss=policy_loss)
    _fill_recurrent(buffer)
    batch = algo._sample()
    batch.update(algo.reduce_windows(batch))
    ctx = algo.build_actor_context(batch)

    rows = batch["nstep_reward"].shape[0]
    assert ctx["q_values_pi"].shape == (algo.q_critic.num_critics, rows, SEQ)


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_a_recurrent_distributional_update_moves_the_critic(policy_loss):
    algo, _, buffer = make_recurrent_distributional(
        policy_loss=policy_loss, batch_size=8, gradient_steps=2)
    _fill_recurrent(buffer)
    before = [p.detach().clone() for p in algo.q_critic.parameters()]

    logs = algo.update()

    assert any(not torch.equal(a, b)
               for a, b in zip(before, algo.q_critic.parameters()))
    assert "q_target_mean" in logs and "support_saturation" in logs
    for key, value in logs.items():
        assert torch.isfinite(torch.as_tensor(value)).all(), f"{key} is not finite"


@pytest.mark.parametrize("policy_loss", ["sac", "td3"])
def test_a_categorical_critic_can_seed_from_its_stored_rollout_state(policy_loss):
    """`critic_state_init: stored` and a categorical head had never met.

    They arrive from different lines — the distributional critic was blocked on
    the recurrent path while stored critic state was built, and stored critic
    state was built against a scalar one. Their intersection is a configuration
    nobody had run, which is the class both latent crashes in this projection
    belonged to. Stored seeding feeds one snapshot to the online member, its
    Polyak target *and* the actor pass, so the atom axis has to survive all three.
    """
    algo, _, buffer = make_recurrent_distributional(
        policy_loss=policy_loss, batch_size=8, gradient_steps=2,
        recurrent={"seq_length": SEQ, "burn_in": BURN,
                   "state_init": "stored", "critic_state_init": "stored"})
    assert algo.critic_state_init == "stored"
    _fill_recurrent(buffer)

    batch = algo._sample()
    batch.update(algo.reduce_windows(batch))
    ctx = algo.build_critic_context(batch)
    members = algo.q_critic.num_critics
    rows = batch["nstep_reward"].shape[0]
    assert ctx["next_q_values"].shape == (members, rows, SEQ, NUM_ATOMS)
    assert algo.build_actor_context(batch)["q_values_pi"].shape == (
        members, rows, SEQ)

    logs = algo.update()
    for key, value in logs.items():
        assert torch.isfinite(torch.as_tensor(value)).all(), f"{key} is not finite"
