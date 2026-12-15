"""QCritic ensemble + target-network updates."""
import copy

import pytest
import torch
from fixtures import make_q_critic_cfg

from dex_rl.models.critics.q_critic import QCritic

OBS_DIM, ACTION_DIM, BATCH = 6, 3, 5


def _critic(**kwargs) -> QCritic:
    torch.manual_seed(0)
    return QCritic(make_q_critic_cfg(OBS_DIM, ACTION_DIM, **kwargs), device="cpu")


def _bus(batch: int = BATCH) -> dict:
    return {"obs": torch.randn(batch, OBS_DIM),
            "action": torch.randn(batch, ACTION_DIM)}


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------

def test_ensemble_members_are_independently_initialized():
    critic = _critic()
    first, second = critic.graphs
    weights = [p for name, p in first.named_parameters() if name.endswith("weight")]
    other = [p for name, p in second.named_parameters() if name.endswith("weight")]
    assert any(not torch.equal(a, b) for a, b in zip(weights, other))

    values = critic.q_values(_bus())
    assert values.shape == (2, BATCH)
    assert not torch.allclose(values[0], values[1])


def test_ensemble_size_is_configurable():
    critic = _critic(num_critics=3)
    assert critic.num_critics == 3
    assert critic.q_values(_bus()).shape == (3, BATCH)


def test_q_values_carry_gradient_and_targets_do_not():
    critic = _critic()
    bus = _bus()
    assert critic.q_values(bus).requires_grad
    assert not critic.target_q_values(bus).requires_grad


def test_targets_start_as_frozen_copies():
    critic = _critic()
    bus = _bus()
    assert torch.allclose(critic.q_values(bus), critic.target_q_values(bus))
    for target in critic.targets:
        assert all(not p.requires_grad for p in target.parameters())


def test_optimizer_covers_every_ensemble_member():
    critic = _critic()
    owned = {id(p) for group in critic.optimizer.param_groups for p in group["params"]}
    assert owned == {id(p) for p in critic.parameters()}


def test_gradient_step_changes_only_live_critics():
    critic = _critic()
    before_targets = [copy.deepcopy(t.state_dict()) for t in critic.targets]
    before_live = copy.deepcopy(critic.graphs[0].state_dict())

    loss = critic.q_values(_bus()).pow(2).mean()
    critic.optimizer.zero_grad()
    loss.backward()
    critic.optimizer.step()

    after_live = critic.graphs[0].state_dict()
    assert any(not torch.equal(before_live[k], after_live[k]) for k in after_live)
    for before, target in zip(before_targets, critic.targets):
        now = target.state_dict()
        assert all(torch.equal(before[k], now[k]) for k in now)


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def test_soft_update_targets_applies_polyak_to_every_member():
    critic = _critic()
    tau = 0.25
    with torch.no_grad():
        for graph in critic.graphs:
            for p in graph.parameters():
                p.add_(1.0)
    expected = [[t.clone() * (1 - tau) + p * tau
                 for t, p in zip(target.parameters(), graph.parameters())]
                for target, graph in zip(critic.targets, critic.graphs)]

    critic.soft_update_targets(tau)

    for target, want in zip(critic.targets, expected):
        for got, w in zip(target.parameters(), want):
            assert torch.allclose(got, w)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def test_normalizer_statistics_move_only_on_explicit_update():
    critic = _critic(normalize_input=True)
    stats = critic.obs_normalizer.norms["obs"]
    assert float(stats.count) == 1.0

    critic.normalize_obs({"obs": torch.randn(32, OBS_DIM)})
    assert float(stats.count) == 1.0, "replayed batches must not move statistics"

    critic.update_obs_stats({"obs": torch.randn(32, OBS_DIM)})
    assert float(stats.count) == 33.0


def test_normalize_obs_is_identity_without_a_normalizer():
    critic = _critic(normalize_input=False)
    assert critic.obs_normalizer is None
    obs = {"obs": torch.randn(4, OBS_DIM)}
    assert critic.normalize_obs(obs) is obs


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def test_state_dict_round_trip_restores_live_and_target_weights():
    critic = _critic(normalize_input=True)
    critic.update_obs_stats({"obs": torch.randn(16, OBS_DIM)})
    critic.soft_update_targets(0.5)
    state = copy.deepcopy(critic.state_dict())
    bus = _bus()
    expected_q = critic.q_values(bus).detach()
    expected_target = critic.target_q_values(bus)

    restored = _critic(normalize_input=True)
    restored.load_state_dict(state)
    assert torch.allclose(restored.q_values(bus).detach(), expected_q)
    assert torch.allclose(restored.target_q_values(bus), expected_target)
    assert torch.equal(restored.obs_normalizer.norms["obs"].count,
                       critic.obs_normalizer.norms["obs"].count)


def test_load_state_dict_rejects_a_different_ensemble_size():
    state = _critic(num_critics=2).state_dict()
    with pytest.raises(ValueError, match="num_critics must match"):
        _critic(num_critics=3).load_state_dict(state)


# ---------------------------------------------------------------------------
# Configuration guards
# ---------------------------------------------------------------------------

def test_missing_graph_raises():
    cfg = make_q_critic_cfg(OBS_DIM, ACTION_DIM)
    del cfg["graph"]
    with pytest.raises(ValueError, match="must include a 'graph'"):
        QCritic(cfg, device="cpu")


def test_missing_obs_specs_raises():
    cfg = make_q_critic_cfg(OBS_DIM, ACTION_DIM)
    del cfg["obs_specs"]
    with pytest.raises(ValueError, match="must include 'obs_specs'"):
        QCritic(cfg, device="cpu")


def test_action_declared_as_obs_raises():
    cfg = make_q_critic_cfg(OBS_DIM, ACTION_DIM)
    cfg["obs_specs"]["action"] = {"shape": [ACTION_DIM], "dtype": "float32"}
    with pytest.raises(ValueError, match="must not declare 'action'"):
        QCritic(cfg, device="cpu")


def test_zero_critics_raises():
    with pytest.raises(ValueError, match="num_critics must be >= 1"):
        QCritic(make_q_critic_cfg(OBS_DIM, ACTION_DIM, num_critics=0), device="cpu")


# ---------------------------------------------------------------------------
# Recurrent critics
# ---------------------------------------------------------------------------

LSTM_UNITS, SEQ_LEN, BURN_IN = 16, 5, 3


def _recurrent_cfg(*, action_before_rnn: bool = False, num_critics: int = 2) -> dict:
    """Recurrent critic graph: obs -> LSTM -> concat(emb, action) -> value.

    ``action_before_rnn`` wires the rejected shape instead — the action folded
    into the encoder's input, which would make the recurrent state depend on
    the action being evaluated.
    """
    encoder_input = "q_in" if action_before_rnn else "critic_obs"
    graph = {}
    if action_before_rnn:
        graph["concat"] = {"type": "ConcatBlock",
                           "inputs": ["critic_obs", "action"],
                           "outputs": ["q_in"]}
    graph["encoder"] = {
        "type": "LSTMEncoderBlock",
        "inputs": {"x": encoder_input, "dones": "_dones"},
        "predict_inputs": {"x": encoder_input},
        "outputs": {"embedding": "q_emb"},
        "input_dim": OBS_DIM + (ACTION_DIM if action_before_rnn else 0),
        "lstm_units": LSTM_UNITS,
        "lstm_layers": 1,
        "mlp_units": [],
        "activation": "elu",
        "layer_norm": False,
        "before_mlp": True,
        "concat_input": False,
        "concat_output": False,
    }
    graph["fuse"] = {"type": "ConcatBlock",
                     "inputs": ["q_emb", "action"],
                     "outputs": ["q_head_in"]}
    # LinearValueHeadBlock, as the shipped configs use: it squeezes to (B, T),
    # so the shape assertions here are the shapes production sees.
    graph["q_head"] = {"type": "LinearValueHeadBlock",
                       "inputs": {"emb": "q_head_in"},
                       "outputs": {"value": "value"},
                       "input_dim": LSTM_UNITS + ACTION_DIM}
    return {
        "num_critics": num_critics,
        "normalize_input": False,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "obs_specs": {"critic_obs": {"shape": [OBS_DIM], "dtype": "float32"}},
        "graph": graph,
    }


def _seq_bus(batch=4, steps=SEQ_LEN + BURN_IN):
    return {
        "critic_obs": torch.randn(batch, steps, OBS_DIM),
        "action": torch.randn(batch, steps, ACTION_DIM),
        "_dones": torch.zeros(batch, steps, dtype=torch.bool),
    }


def _recurrent_critic(**kwargs) -> QCritic:
    torch.manual_seed(0)
    return QCritic(_recurrent_cfg(**kwargs), device="cpu")


def test_recurrent_critic_is_accepted_and_reports_itself():
    critic = _recurrent_critic()
    assert critic.is_recurrent
    assert not _critic().is_recurrent


def test_recurrent_values_cover_only_the_post_burn_in_region():
    critic = _recurrent_critic()
    values = critic.q_values(_seq_bus(), burn_in=BURN_IN)
    # The value head squeezes to (B, T); the ensemble axis leads.
    assert values.shape == (2, 4, SEQ_LEN)


def test_burn_in_changes_the_state_the_scored_region_starts_from():
    """The prefix is not decoration: dropping it changes the values, because the
    scored region then starts from zeros instead of a re-derived state."""
    critic = _recurrent_critic()
    bus = _seq_bus()
    with_prefix = critic.q_values(bus, burn_in=BURN_IN).detach()
    trimmed = {key: value[:, BURN_IN:] for key, value in bus.items()}
    without = critic.q_values(trimmed, burn_in=0).detach()
    assert with_prefix.shape == without.shape
    assert not torch.allclose(with_prefix, without)


def test_burn_in_carries_no_gradient():
    """R2D2's burn-in exists to produce a start state, not to be trained on."""
    critic = _recurrent_critic()
    bus = _seq_bus()
    bus["critic_obs"].requires_grad_(True)
    critic.q_values(bus, burn_in=BURN_IN).sum().backward()
    grad = bus["critic_obs"].grad
    assert torch.equal(grad[:, :BURN_IN], torch.zeros_like(grad[:, :BURN_IN]))
    assert not torch.equal(grad[:, BURN_IN:], torch.zeros_like(grad[:, BURN_IN:]))


def test_each_unroll_starts_from_a_zero_state():
    """Under ``critic_state_init: zero`` (the default) no critic state is
    collected, so every window starts from zeros — calling twice must give
    identical values, not a continued trajectory."""
    critic = _recurrent_critic()
    bus = _seq_bus()
    first = critic.q_values(bus, burn_in=BURN_IN).detach()
    second = critic.q_values(bus, burn_in=BURN_IN).detach()
    assert torch.allclose(first, second)


def test_recurrent_state_is_independent_of_the_evaluated_action():
    """Because the action enters after the RNN, one unroll serves both the
    stored action of the TD loss and the policy's action in the actor loss."""
    critic = _recurrent_critic()
    bus = _seq_bus()
    other = dict(bus)
    other["action"] = torch.randn_like(bus["action"])
    graph = critic.graphs[0]

    values = critic.q_values(bus, burn_in=BURN_IN).detach()
    state_a = [t.clone() for t in graph.get_state()["encoder"]]

    # Same observations, different actions: the encoder's trajectory must be
    # identical, while the head — which does see the action — must differ.
    values_other = critic.q_values(other, burn_in=BURN_IN).detach()
    state_b = graph.get_state()["encoder"]

    assert all(torch.allclose(a, b) for a, b in zip(state_a, state_b))
    assert not torch.allclose(values, values_other)


@pytest.mark.parametrize("burn_in", [0, 1])
def test_length_one_time_slices_keep_their_time_axis(burn_in):
    """A recurrent encoder squeezes a length-1 time dim — its step mode — while
    the rest of the bus keeps theirs, so a fusion downstream would see a 2-D
    embedding beside a 3-D action. seq_length or burn_in of 1 is a legal config
    and must not crash."""
    critic = _recurrent_critic()
    steps = burn_in + 1
    values = critic.q_values(_seq_bus(steps=steps), burn_in=burn_in)
    assert values.shape == (2, 4, steps - burn_in)


def test_targets_unroll_recurrently_without_grad():
    critic = _recurrent_critic()
    values = critic.target_q_values(_seq_bus(), burn_in=BURN_IN)
    assert not values.requires_grad
    assert values.shape == (2, 4, SEQ_LEN)


def test_action_fed_into_the_recurrence_is_rejected():
    with pytest.raises(ValueError, match="must encode the observation history"):
        _recurrent_critic(action_before_rnn=True)


def test_burn_in_on_a_feedforward_critic_drops_the_prefix_instead_of_scoring_it():
    """A feed-forward critic under a recurrent ACTOR still receives a windowed
    bus, because the actor's update is windowed.

    It has no state to build, so the prefix is not burned in — it is simply not
    scored, which is the only thing burn-in can mean to a network without memory.
    The returned width must match what a recurrent critic returns for the same
    window, or the loss and the bootstrap gather would index different positions
    depending on which critic is configured.
    """
    critic = _critic()
    burn_in, seq = 2, 4
    bus = {"obs": torch.randn(BATCH, burn_in + seq, OBS_DIM),
           "action": torch.randn(BATCH, burn_in + seq, ACTION_DIM)}

    scored = critic.q_values(bus, burn_in=burn_in)
    assert scored.shape == (critic.num_critics, BATCH, seq)

    # And it is the TAIL that survives: scoring the sliced window directly must
    # give the same values, so the prefix is dropped rather than folded in.
    tail = {k: v[:, burn_in:] for k, v in bus.items()}
    torch.testing.assert_close(scored, critic.q_values(tail))


def test_seeding_a_feedforward_critic_is_still_rejected():
    """Dropping the prefix is not the same as having a state: `init_states` names
    something a feed-forward critic does not have, so it still raises."""
    critic = _critic()
    with pytest.raises(ValueError, match="no recurrent state to seed"):
        critic.q_values(_bus(), burn_in=0, init_states=[(torch.zeros(1),)])


# ---------------------------------------------------------------------------
# Recurrent rollout state (critic_state_init: stored)
# ---------------------------------------------------------------------------

def test_rnn_components_expose_one_getter_per_member():
    critic = _recurrent_critic(num_critics=3)
    critic.set_rollout_num_envs(4)
    comps = critic.rnn_components()
    assert sorted(comps) == ["qcritic0", "qcritic1", "qcritic2"]
    for getter in comps.values():
        h, c = getter()  # LSTM state (h, c), each (layers, N, units)
        assert h.shape == (1, 4, LSTM_UNITS)
        assert c.shape == (1, 4, LSTM_UNITS)


def test_feedforward_critic_has_no_rollout_state():
    critic = _critic()
    assert critic.rnn_components() == {}
    assert critic.stored_rnn_states({"_rnn_qcritic0_0": torch.zeros(4, 1, 2)}) is None
    # A no-op that must not raise or invent state on a feed-forward critic.
    critic.advance_rollout_state({"obs": torch.randn(BATCH, OBS_DIM)},
                                 torch.randn(BATCH, ACTION_DIM))


def test_advance_rollout_state_advances_and_ignores_the_action():
    critic = _recurrent_critic()
    critic.set_rollout_num_envs(4)
    obs = {"critic_obs": torch.randn(4, OBS_DIM)}

    critic.advance_rollout_state(obs, torch.randn(4, ACTION_DIM))
    after_a = [t.clone() for t in critic.rnn_components()["qcritic0"]()]
    assert any(t.abs().sum() > 0 for t in after_a), "state never left zero"

    # The action joins after the recurrence, so a different action over the same
    # observation must reach the same state.
    critic.reset_rollout_state(torch.ones(4, dtype=torch.bool))
    critic.advance_rollout_state(obs, torch.randn(4, ACTION_DIM))
    after_b = [t.clone() for t in critic.rnn_components()["qcritic0"]()]
    assert all(torch.allclose(a, b) for a, b in zip(after_a, after_b))


def test_reset_rollout_state_zeros_finished_envs():
    critic = _recurrent_critic()
    critic.set_rollout_num_envs(4)
    critic.advance_rollout_state({"critic_obs": torch.randn(4, OBS_DIM)},
                                 torch.randn(4, ACTION_DIM))
    dones = torch.tensor([True, False, False, True])
    critic.reset_rollout_state(dones)
    h, c = critic.rnn_components()["qcritic0"]()  # (layers, N, units)
    for env, done in enumerate(dones.tolist()):
        is_zero = h[:, env].abs().sum().item() == 0.0
        assert is_zero == done, f"env {env}: zeroed={is_zero}, done={done}"


def test_stored_rnn_states_is_none_without_snapshots():
    critic = _recurrent_critic()
    assert critic.stored_rnn_states({"reward": torch.zeros(4)}) is None


def test_load_rnn_state_seeds_each_member_from_its_snapshot():
    critic = _recurrent_critic(num_critics=2)
    critic.set_rollout_num_envs(4)
    # Advance to a nonzero state, then snapshot it env-major (B, layers, units).
    critic.advance_rollout_state({"critic_obs": torch.randn(4, OBS_DIM)},
                                 torch.randn(4, ACTION_DIM))
    want = [tuple(t.clone() for t in critic.graphs[c].get_state()["encoder"])
            for c in range(2)]
    batch = {}
    for name, getter in critic.rnn_components().items():
        for i, s in enumerate(getter()):
            batch[f"_rnn_{name}_{i}"] = s.permute(1, 0, 2).contiguous()

    critic.clear_rollout_state()
    assert all(s is None for s in critic.graphs[0].get_state().values())
    critic.load_rnn_state(batch)
    for c in range(2):
        got = critic.graphs[c].get_state()["encoder"]
        assert all(torch.allclose(g, w) for g, w in zip(got, want[c]))


def test_init_states_seed_the_unroll_and_survive_reuse():
    """init_states replaces the zero start, and the same snapshot seeds the
    online member, its target and the actor pass — so the burn-in's in-place
    state updates must not corrupt it (clone-on-set)."""
    critic = _recurrent_critic()
    bus = _seq_bus()
    zero = critic.q_values(bus, burn_in=BURN_IN).detach()
    seed = [tuple(torch.randn(1, 4, LSTM_UNITS) for _ in range(2))
            for _ in range(critic.num_critics)]

    first = critic.q_values(bus, burn_in=BURN_IN, init_states=seed).detach()
    assert not torch.allclose(zero, first), "seeding did not change the unroll"
    second = critic.q_values(bus, burn_in=BURN_IN, init_states=seed).detach()
    assert torch.allclose(first, second), "the shared seed was corrupted in place"


def test_init_states_on_a_feedforward_critic_is_rejected():
    critic = _critic()
    with pytest.raises(ValueError, match="feed-forward"):
        critic.q_values(_bus(), init_states=[(torch.zeros(1, BATCH, 4),)])


# ---------------------------------------------------------------------------
# The actor path: detached parameters
# ---------------------------------------------------------------------------

# The reference for the detached path is the public ``q_values``: single-rank, ``wrap_ddp`` returns a
# module unchanged, so ``nets`` are the bare graphs and ``q_values`` is the undetached forward of the
# very graphs ``policy_q_values`` runs -- what it computed before the parameters were detached.

def _member_parameters(critic: QCritic) -> dict:
    """Every member parameter keyed by (member, name) -- the members share their names."""
    return {(i, name): p for i, g in enumerate(critic.graphs) for name, p in g.named_parameters()}


def test_policy_q_values_match_the_undetached_forward_bitwise():
    critic = _critic()
    bus = _bus()
    assert all(net is graph for net, graph in zip(critic.nets, critic.graphs))
    assert torch.equal(critic.policy_q_values(bus), critic.q_values(bus))


def test_policy_q_values_give_the_action_the_same_gradient_bitwise():
    critic = _critic()
    bus = _bus()
    action = bus["action"].clone().requires_grad_(True)
    reference = bus["action"].clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(critic.policy_q_values({**bus, "action": action}).sum(), action)
    (ref_grad,) = torch.autograd.grad(
        critic.q_values({**bus, "action": reference}).sum(), reference)
    assert torch.equal(grad, ref_grad)


def test_policy_q_values_leave_no_gradient_on_the_critic_parameters():
    critic = _critic()
    bus = _bus()
    action = bus["action"].clone().requires_grad_(True)
    critic.policy_q_values({**bus, "action": action}).sum().backward()
    assert action.grad is not None
    assert all(p.grad is None for g in critic.graphs for p in g.parameters())
    # the reference path writes every critic weight gradient, the one the next critic step discards
    critic.q_values({**bus, "action": action}).sum().backward()
    assert all(p.grad is not None for g in critic.graphs for p in g.parameters())


def test_policy_q_values_leave_the_registered_parameters_as_they_were():
    """The detached call must not touch the module's parameter registration: the same
    ``nn.Parameter`` objects, still requiring grad, no gradient written -- a swap of the parameters
    for the call, restored or not, or a ``requires_grad_(False)`` around it is what this guards
    against -- and the trained path then reaches the weights as before."""
    critic = _critic()
    bus = _bus()
    bus["action"].requires_grad_(True)
    before = _member_parameters(critic)
    critic.policy_q_values(bus).sum().backward()
    after = _member_parameters(critic)
    assert before.keys() == after.keys()
    assert all(isinstance(p, torch.nn.Parameter) and p is before[key] for key, p in after.items())
    assert all(p.requires_grad and p.grad is None for p in after.values())
    # the trained path still reaches the weights
    critic.q_values(_bus()).sum().backward()
    assert all(p.grad is not None for p in after.values())


def test_policy_q_values_read_the_live_weights():
    critic = _critic()
    bus = _bus()
    first = critic.policy_q_values(bus)
    with torch.no_grad():
        for g in critic.graphs:
            for p in g.parameters():
                p.add_(0.5)
    assert not torch.equal(critic.policy_q_values(bus), first)
    assert torch.equal(critic.policy_q_values(bus), critic.q_values(bus))


# The recurrent member loop hands the proxy to ``_unroll_graph`` as the module that runs, beside
# the bare graph whose state is seeded -- the window unroll, the burn-in prefix and the stored-state
# seed all go through it.

def _recurrent_seed(critic: QCritic) -> list:
    torch.manual_seed(1)
    return [tuple(torch.randn(1, 4, LSTM_UNITS) for _ in range(2)) for _ in range(critic.num_critics)]


def test_a_recurrent_critics_policy_q_values_match_the_undetached_unroll_bitwise():
    critic = _recurrent_critic()
    bus = _seq_bus()
    detached = critic.policy_q_values(bus, burn_in=BURN_IN)
    # the state the detached unroll left on the module, taken before the reference runs the same
    # window and leaves its own
    state = [t.clone() for t in critic.graphs[0].get_state()["encoder"]]
    assert torch.equal(detached, critic.q_values(bus, burn_in=BURN_IN))
    # the unroll's state updates reached the module itself, as they did before
    assert all(torch.equal(a, b) for a, b in zip(state, critic.graphs[0].get_state()["encoder"]))
    seed = _recurrent_seed(critic)
    seeded = critic.policy_q_values(bus, burn_in=BURN_IN, init_states=seed)
    assert torch.equal(seeded, critic.q_values(bus, burn_in=BURN_IN, init_states=seed))
    assert not torch.equal(seeded, critic.policy_q_values(bus, burn_in=BURN_IN))


def test_a_recurrent_critics_policy_q_values_give_the_action_the_same_gradient_and_the_weights_none():
    critic = _recurrent_critic()
    bus = _seq_bus()
    action = bus["action"].clone().requires_grad_(True)
    reference = bus["action"].clone().requires_grad_(True)
    critic.policy_q_values({**bus, "action": action}, burn_in=BURN_IN).sum().backward()
    assert torch.all(action.grad[:, :BURN_IN] == 0) and torch.any(action.grad[:, BURN_IN:] != 0)
    assert all(p.grad is None for p in _member_parameters(critic).values())
    critic.q_values({**bus, "action": reference}, burn_in=BURN_IN).sum().backward()
    assert torch.equal(action.grad, reference.grad)
    assert all(p.grad is not None for p in _member_parameters(critic).values())


def test_a_recurrent_critics_policy_q_values_leave_the_registered_parameters_as_they_were():
    """The feed-forward registration contract, through the window unroll with a stored seed."""
    critic = _recurrent_critic()
    bus = _seq_bus()
    bus["action"].requires_grad_(True)
    before = _member_parameters(critic)
    critic.policy_q_values(bus, burn_in=BURN_IN, init_states=_recurrent_seed(critic)).sum().backward()
    after = _member_parameters(critic)
    assert before.keys() == after.keys()
    assert all(isinstance(p, torch.nn.Parameter) and p is before[key] for key, p in after.items())
    assert all(p.requires_grad and p.grad is None for p in after.values())
    critic.q_values(_seq_bus(), burn_in=BURN_IN).sum().backward()
    assert all(p.grad is not None for p in after.values())
