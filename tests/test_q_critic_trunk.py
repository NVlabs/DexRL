"""``q_critic.trunk``: the ensemble's shared prefix (one recurrence + one (obs, action) shortcut
embedding feeding every Q head — the recurrent-critic layout of Ni et al. 2110.05038 / LSTM-TD3)."""
import copy

import pytest
import torch
from fixtures import fill_replay, make_recurrent_off_policy

from dex_rl.models.critics.q_critic import QCritic
from dex_rl.utils.distributed import unwrap_ddp

OBS_DIM, ACTION_DIM, BATCH = 6, 3, 4
EMB, UNITS, CUR, HEAD = 8, 16, 5, 12
SEQ_LEN, BURN_IN = 5, 3


def _trunk_graph(*, obs_key: str = "critic_obs", action_into_rnn: bool = False,
                 with_value_head: bool = False) -> dict:
    """obs -> [embed -> LSTM] -> q_mem ; (obs, action) -> shortcut -> q_cur ; cat -> q_joint.

    ``action_into_rnn`` feeds the (obs, action) concatenation to the recurrence instead — the
    shape QCritic rejects. ``with_value_head`` plants a head in the trunk — also rejected.
    """
    rnn_input = "q_sa" if action_into_rnn else obs_key
    graph = {
        "sa": {"type": "ConcatBlock", "inputs": [obs_key, "action"], "outputs": ["q_sa"]},
        "memory": {
            "type": "LSTMEncoderBlock",
            "inputs": {"x": rnn_input, "dones": "_dones"},
            "predict_inputs": {"x": rnn_input},
            "outputs": {"embedding": "q_mem"},
            "input_dim": OBS_DIM + (ACTION_DIM if action_into_rnn else 0),
            "lstm_units": UNITS,
            "lstm_layers": 1,
            "mlp_units": [EMB],            # Ni's observ_embedder: the block's pre-MLP
            "activation": "relu",
            "layer_norm": False,
            "before_mlp": False,
            "concat_input": False,
            "concat_output": False,
        },
        "shortcut": {"type": "MLPEncoderBlock", "interlayer_norm": False, "first_activation": None,
                     "inputs": ["q_sa"], "outputs": {"embedding": "q_cur"},
                     "input_dim": OBS_DIM + ACTION_DIM, "hidden_dims": [CUR], "activation": "relu"},
        "joint": {"type": "ConcatBlock", "inputs": ["q_mem", "q_cur"], "outputs": ["q_joint"]},
    }
    if with_value_head:
        graph["stray_head"] = {"type": "LinearValueHeadBlock", "inputs": {"emb": "q_joint"},
                               "outputs": {"value": "value"}, "input_dim": UNITS + CUR}
    return graph


def _head_graph(*, reads_trunk: bool = True, recurrent: bool = False) -> dict:
    """Per-member head over the trunk's joint embedding."""
    graph = {}
    source = "q_joint" if reads_trunk else "critic_obs"
    if recurrent:
        graph["own_rnn"] = {
            "type": "LSTMEncoderBlock", "inputs": {"x": source, "dones": "_dones"},
            "predict_inputs": {"x": source}, "outputs": {"embedding": "q_rnn"},
            "input_dim": UNITS + CUR, "lstm_units": UNITS, "lstm_layers": 1, "mlp_units": [],
            "activation": "relu", "layer_norm": False, "before_mlp": True,
            "concat_input": False, "concat_output": False,
        }
        source = "q_rnn"
    graph["head"] = {"type": "MLPEncoderBlock", "interlayer_norm": False, "first_activation": None,
                     "inputs": [source], "outputs": {"embedding": "q_head_in"},
                     "input_dim": (UNITS + CUR) if reads_trunk else OBS_DIM,
                     "hidden_dims": [HEAD], "activation": "relu"}
    graph["q_head"] = {"type": "LinearValueHeadBlock", "inputs": {"emb": "q_head_in"},
                       "outputs": {"value": "value"}, "input_dim": HEAD}
    return graph


def _cfg(*, obs_key: str = "critic_obs", num_critics: int = 2, trunk_kwargs=None,
         head_kwargs=None, extra=None) -> dict:
    cfg = {
        "num_critics": num_critics,
        "normalize_input": False,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "obs_specs": {obs_key: {"shape": [OBS_DIM], "dtype": "float32"}},
        "trunk": {"graph": _trunk_graph(obs_key=obs_key, **(trunk_kwargs or {}))},
        "graph": _head_graph(**(head_kwargs or {})),
    }
    cfg.update(extra or {})
    return cfg


def _critic(**kwargs) -> QCritic:
    torch.manual_seed(0)
    return QCritic(_cfg(**kwargs), device="cpu")


def _seq_bus(batch: int = BATCH, steps: int = SEQ_LEN + BURN_IN, obs_key: str = "critic_obs") -> dict:
    torch.manual_seed(1)
    return {
        obs_key: torch.randn(batch, steps, OBS_DIM),
        "action": torch.randn(batch, steps, ACTION_DIM),
        "_dones": torch.zeros(batch, steps, dtype=torch.bool),
    }


# ---------------------------------------------------------------------------
# Shape, sharing, gradients
# ---------------------------------------------------------------------------

def test_a_trunk_critic_is_recurrent_and_scores_the_post_burn_in_region():
    critic = _critic()
    assert critic.trunk is not None and critic.is_recurrent
    values = critic.q_values(_seq_bus(), burn_in=BURN_IN)
    assert values.shape == (2, BATCH, SEQ_LEN)
    assert values.requires_grad
    assert not critic.target_q_values(_seq_bus(), burn_in=BURN_IN).requires_grad


def test_the_trunk_is_one_module_and_the_heads_differ():
    critic = _critic()
    trunk_params = sum(p.numel() for p in critic.trunk.parameters())
    head_params = [sum(p.numel() for p in g.parameters()) for g in critic.graphs]
    assert sum(p.numel() for p in critic.parameters()) == trunk_params + sum(head_params)
    first, second = critic.graphs
    assert any(not torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))
    values = critic.q_values(_seq_bus(), burn_in=BURN_IN)
    assert not torch.allclose(values[0], values[1])


def test_the_shared_unroll_computes_what_two_independent_copies_would():
    """The trunk run once equals two members that each carry an identical copy of it: same
    zero start, same burn-in without gradient, same scored rows."""
    shared = _critic()
    separate_cfg = {
        **_cfg(), "graph": {**_trunk_graph(), **_head_graph()}}
    del separate_cfg["trunk"]
    torch.manual_seed(7)
    separate = QCritic(separate_cfg, device="cpu")
    for member, head in zip(separate.graphs, shared.graphs):
        for name in ("memory", "shortcut"):
            member.blocks[name].load_state_dict(shared.trunk.blocks[name].state_dict())
        for name in ("head", "q_head"):
            member.blocks[name].load_state_dict(head.blocks[name].state_dict())
    bus = _seq_bus()
    torch.testing.assert_close(shared.q_values(bus, burn_in=BURN_IN),
                               separate.q_values(bus, burn_in=BURN_IN))
    torch.testing.assert_close(shared.q_values(bus, burn_in=0), separate.q_values(bus, burn_in=0))


def test_the_burn_in_prefix_carries_no_gradient_through_the_trunk():
    critic = _critic()
    bus = _seq_bus()
    bus["critic_obs"].requires_grad_(True)
    critic.q_values(bus, burn_in=BURN_IN).sum().backward()
    grad = bus["critic_obs"].grad
    assert torch.all(grad[:, :BURN_IN] == 0)
    assert torch.any(grad[:, BURN_IN:] != 0)


def test_the_critic_loss_trains_the_trunk_and_both_heads():
    critic = _critic()
    critic.optimizer.zero_grad()
    critic.q_values(_seq_bus(), burn_in=BURN_IN).pow(2).mean().backward()
    assert all(p.grad is not None and torch.any(p.grad != 0)
               for name, p in critic.trunk.named_parameters() if name.endswith("weight"))
    for graph in critic.graphs:
        assert all(p.grad is not None for p in graph.parameters())


def test_the_optimizer_covers_trunk_and_members():
    critic = _critic()
    owned = {id(p) for group in critic.optimizer.param_groups for p in group["params"]}
    assert owned == {id(p) for p in critic.parameters()}
    assert all(id(p) in owned for p in critic.trunk.parameters())


@pytest.mark.parametrize("burn_in", [0, 1])
def test_length_one_time_slices_keep_their_time_axis(burn_in):
    critic = _critic()
    values = critic.q_values(_seq_bus(steps=burn_in + 1), burn_in=burn_in)
    assert values.shape == (2, BATCH, 1)


def test_the_recurrent_state_ignores_the_evaluated_action():
    """One unroll serves the stored action, the policy action and the bootstrap: the trunk's
    state after a window must not depend on the action input."""
    critic = _critic()
    bus = _seq_bus()
    critic.q_values(bus, burn_in=0)
    state_a = copy.deepcopy(critic.trunk.get_state())
    other = dict(bus, action=torch.randn_like(bus["action"]))
    critic.q_values(other, burn_in=0)
    state_b = critic.trunk.get_state()
    for key in state_a:
        for a, b in zip(state_a[key], state_b[key]):
            torch.testing.assert_close(a, b)


# ---------------------------------------------------------------------------
# Targets, checkpoints, rollout state
# ---------------------------------------------------------------------------

def test_targets_start_as_frozen_copies_including_the_trunk():
    critic = _critic()
    bus = _seq_bus()
    torch.testing.assert_close(critic.q_values(bus, burn_in=BURN_IN),
                               critic.target_q_values(bus, burn_in=BURN_IN))
    assert all(not p.requires_grad for p in critic.target_trunk.parameters())


def test_soft_update_moves_the_target_trunk_too():
    critic = _critic()
    with torch.no_grad():
        for p in critic.trunk.parameters():
            p.add_(1.0)
    before = [p.clone() for p in critic.target_trunk.parameters()]
    critic.soft_update_targets(0.5)
    for b, t, live in zip(before, critic.target_trunk.parameters(), critic.trunk.parameters()):
        torch.testing.assert_close(t, 0.5 * b + 0.5 * live)


def test_state_dict_round_trip_restores_the_trunk():
    critic = _critic()
    critic.q_values(_seq_bus(), burn_in=BURN_IN).pow(2).mean().backward()
    critic.optimizer.step()
    critic.soft_update_targets(0.3)
    state = critic.state_dict()
    assert "trunk" in state and "target_trunk" in state

    torch.manual_seed(99)
    fresh = QCritic(_cfg(), device="cpu")
    fresh.load_state_dict(state)
    bus = _seq_bus()
    torch.testing.assert_close(fresh.q_values(bus, burn_in=BURN_IN),
                               critic.q_values(bus, burn_in=BURN_IN))
    torch.testing.assert_close(fresh.target_q_values(bus, burn_in=BURN_IN),
                               critic.target_q_values(bus, burn_in=BURN_IN))


def test_a_checkpoint_without_a_trunk_is_refused_by_a_trunk_critic_and_vice_versa():
    critic = _critic()
    state = critic.state_dict()
    without = {k: v for k, v in state.items() if k not in ("trunk", "target_trunk")}
    with pytest.raises(ValueError, match="disagree on q_critic.trunk"):
        critic.load_state_dict(without)
    separate_cfg = {**_cfg(), "graph": {**_trunk_graph(), **_head_graph()}}
    del separate_cfg["trunk"]
    separate = QCritic(separate_cfg, device="cpu")
    with pytest.raises(ValueError, match="disagree on q_critic.trunk"):
        separate.load_state_dict(state)


def test_clear_rollout_state_clears_the_trunk():
    critic = _critic()
    critic.q_values(_seq_bus(), burn_in=0)
    assert all(s is not None for s in critic.trunk.get_state().values())
    critic.clear_rollout_state()
    assert all(s is None for s in critic.trunk.get_state().values())
    assert all(s is None for s in critic.target_trunk.get_state().values())


def test_the_stored_state_entry_points_refuse_a_trunk():
    critic = _critic()
    with pytest.raises(ValueError, match="no per-member rollout state"):
        critic.rnn_components()
    with pytest.raises(ValueError, match="no per-member rollout state"):
        critic.stored_rnn_states({})
    with pytest.raises(ValueError, match="shared trunk"):
        critic.q_values(_seq_bus(), burn_in=0, init_states=[()])


# ---------------------------------------------------------------------------
# Refusals at construction
# ---------------------------------------------------------------------------

def test_the_action_fed_into_the_trunk_recurrence_is_rejected():
    with pytest.raises(ValueError, match="recurrent and reads 'action'"):
        _critic(trunk_kwargs={"action_into_rnn": True})


def test_a_value_head_inside_the_trunk_is_rejected():
    with pytest.raises(ValueError, match=r"trunk.graph block\(s\) \['stray_head'\] write 'value'; the heads belong in q_critic.graph"):
        _critic(trunk_kwargs={"with_value_head": True})


def test_a_member_that_reads_none_of_the_trunk_is_rejected():
    with pytest.raises(ValueError, match="reads none of the trunk's recurrent outputs"):
        _critic(head_kwargs={"reads_trunk": False})


def test_a_feed_forward_trunk_is_rejected():
    """Sharing feed-forward layers was measured a tie (ant, shadow FF): the trunk is the recurrence."""
    cfg = _cfg()
    cfg["trunk"]["graph"] = {
        "sa": {"type": "ConcatBlock", "inputs": ["critic_obs", "action"], "outputs": ["q_sa"]},
        "shared": {"type": "MLPEncoderBlock", "interlayer_norm": False, "first_activation": None,
                   "inputs": ["q_sa"], "outputs": {"embedding": "q_joint"},
                   "input_dim": OBS_DIM + ACTION_DIM, "hidden_dims": [UNITS + CUR], "activation": "relu"},
    }
    with pytest.raises(ValueError, match="trunk.graph is feed-forward"):
        QCritic(cfg, device="cpu")


def test_a_recurrent_member_beside_a_trunk_is_rejected():
    with pytest.raises(ValueError, match="members are feed-forward heads"):
        _critic(head_kwargs={"recurrent": True})


def test_a_trunk_needs_a_graph_and_nothing_else():
    with pytest.raises(ValueError, match="exactly one key, 'graph'"):
        QCritic({**_cfg(), "trunk": {}}, device="cpu")
    with pytest.raises(ValueError, match="exactly one key, 'graph'"):
        QCritic({**_cfg(), "trunk": {"graph": _trunk_graph(), "optimizer": {}}}, device="cpu")


def test_a_trunk_output_must_feed_the_members_value_path():
    """A member graph whose value head traces back to critic_obs alone, plus a stray block that
    reads the trunk's q_joint and feeds nothing, would pass a check that only asks whether some
    member block reads the trunk, while Q never depended on the shared recurrence. The check
    walks the value head's dependency chain instead."""
    dead = {
        "sa": {"type": "ConcatBlock", "inputs": ["critic_obs", "action"], "outputs": ["m_sa"]},
        "head": {"type": "MLPEncoderBlock", "interlayer_norm": False, "first_activation": None,
                 "inputs": ["m_sa"], "outputs": {"embedding": "q_head_in"},
                 "input_dim": OBS_DIM + ACTION_DIM, "hidden_dims": [HEAD], "activation": "relu"},
        "q_head": {"type": "LinearValueHeadBlock", "inputs": {"emb": "q_head_in"},
                   "outputs": {"value": "value"}, "input_dim": HEAD},
        "stray": {"type": "MLPEncoderBlock", "interlayer_norm": False, "first_activation": None,
                  "inputs": ["q_joint"], "outputs": {"embedding": "unused"},
                  "input_dim": UNITS + CUR, "hidden_dims": [HEAD], "activation": "relu"},
    }
    with pytest.raises(ValueError, match="value path reads none of the trunk's recurrent outputs"):
        QCritic(_cfg(extra={"graph": dead}), device="cpu")


def test_the_members_value_path_must_read_the_trunks_recurrence():
    """A member wired only to a feed-forward trunk output (q_sa is concat(critic_obs, action))
    leaves the trunk's LSTM reaching no Q: recurrent in name only, dead weight per unroll, and
    under DDP the reducer's unused-parameter error. Refused. A member over concat(q_mem, action)
    -- the recurrence's own output read directly rather than through the joint concat, and the
    action at the head so Q depends on it (the algorithm's dQ/da probe refuses a Q that does
    not) -- is accepted, with the trunk's shortcut branch feeding it through q_joint."""
    def head_over(source: str, width: int) -> dict:
        return {
            "head": {"type": "MLPEncoderBlock", "interlayer_norm": False, "first_activation": None,
                     "inputs": [source], "outputs": {"embedding": "q_head_in"},
                     "input_dim": width, "hidden_dims": [HEAD], "activation": "relu"},
            "q_head": {"type": "LinearValueHeadBlock", "inputs": {"emb": "q_head_in"},
                       "outputs": {"value": "value"}, "input_dim": HEAD},
        }
    with pytest.raises(ValueError, match="reads none of the trunk's recurrent outputs"):
        QCritic(_cfg(extra={"graph": head_over("q_sa", OBS_DIM + ACTION_DIM)}), device="cpu")
    direct = {"fuse": {"type": "ConcatBlock", "inputs": ["q_mem", "action", "q_joint"], "outputs": ["q_in"]},
              **head_over("q_in", UNITS + ACTION_DIM + UNITS + CUR)}
    critic = QCritic(_cfg(extra={"graph": direct}), device="cpu")
    assert critic.trunk is not None


def test_every_trunk_branch_must_reach_a_q():
    """The other direction of the trunk-reads check: a trunk block whose outputs no member value
    path consumes, directly or through another trunk block, is dead weight per unroll and DDP's
    unused-parameter error. Here a second shortcut is wired into nothing."""
    trunk = _trunk_graph()
    trunk["spare"] = {"type": "MLPEncoderBlock", "interlayer_norm": False, "first_activation": None,
                      "inputs": ["q_sa"], "outputs": {"embedding": "q_spare"},
                      "input_dim": OBS_DIM + ACTION_DIM, "hidden_dims": [CUR], "activation": "relu"}
    with pytest.raises(ValueError, match="block 'spare' writes \\['q_spare'\\] and nothing on the members' value path reads"):
        QCritic({**_cfg(), "trunk": {"graph": trunk}}, device="cpu")


def test_a_member_must_not_redefine_a_trunk_output():
    """A member block writing a key the trunk also writes (its own ``q_mem`` from critic_obs) would
    shadow the trunk's tensor on the bus: the value head reads the member's tensor under the trunk's
    name, the check that matched names alone was satisfied, and the trunk's recurrence reached no Q
    (silent single-process, DDP's unused-parameter error distributed). Refused by name collision."""
    shadowing = {
        "own_mem": {"type": "MLPEncoderBlock", "interlayer_norm": False, "first_activation": None,
                    "inputs": ["critic_obs"], "outputs": {"embedding": "q_mem"},
                    "input_dim": OBS_DIM, "hidden_dims": [UNITS], "activation": "relu"},
        "head": {"type": "MLPEncoderBlock", "interlayer_norm": False, "first_activation": None,
                 "inputs": ["q_mem"], "outputs": {"embedding": "q_head_in"},
                 "input_dim": UNITS, "hidden_dims": [HEAD], "activation": "relu"},
        "q_head": {"type": "LinearValueHeadBlock", "inputs": {"emb": "q_head_in"},
                   "outputs": {"value": "value"}, "input_dim": HEAD},
    }
    with pytest.raises(ValueError, match=r"writes \['q_mem'\], which q_critic.trunk.graph also writes"):
        QCritic(_cfg(extra={"graph": shadowing}), device="cpu")


def test_reset_rollout_state_is_refused_with_a_trunk():
    """``reset_rollout_state`` is reached only under ``critic_state_init: stored`` (refused with a
    trunk), so with a trunk it refuses like ``advance_rollout_state`` instead of silently resetting
    the live trunk and not its target."""
    critic = QCritic(_cfg(), device="cpu")
    with pytest.raises(ValueError, match="no per-member rollout state"):
        critic.reset_rollout_state(torch.zeros(BATCH, dtype=torch.bool))
    critic.clear_rollout_state()   # the trunk's lifecycle hook stays available


def test_a_trunk_cannot_combine_with_the_actor_side_shared_trunk():
    cfg = _cfg()
    cfg.pop("obs_specs")
    cfg["shared_trunk"] = {"block": "encoder", "output": "emb", "detach": True}
    with pytest.raises(ValueError, match="both shared_trunk .* and trunk"):
        QCritic(cfg, device="cpu")


# ---------------------------------------------------------------------------
# Inside the algorithm
# ---------------------------------------------------------------------------

def _algo(**overrides):
    # The fixture's 16-step rollouts take windows whose stride divides them (4 + 4 here); the
    # QCritic-level tests above use their own odd lengths on a hand-built bus.
    torch.manual_seed(0)
    return make_recurrent_off_policy(
        OBS_DIM, ACTION_DIM, num_envs=4, q_critic_cfg=_cfg(obs_key="obs"),
        seq_length=4, burn_in=4, **overrides)


def test_the_target_trunk_is_broadcast_with_the_other_targets():
    """``_sync_targets_across_ranks`` must carry the ensemble trunk's Polyak copy: DDP syncs the live
    trunk at wrap time, but ``target_trunk`` is deep-copied from each rank's own initialization
    before the wrap, so without the broadcast every rank bootstraps through a different target
    trunk until Polyak averaging catches up."""
    algo, *_ = _algo()
    seen = []
    algo.dist.broadcast_weights = lambda *modules: seen.extend(modules)
    algo._sync_targets_across_ranks()
    assert algo.q_critic.target_trunk is not None
    assert any(m is algo.q_critic.target_trunk for m in seen)
    for target in algo.q_critic.targets:
        assert any(m is target for m in seen)
    assert algo._targets_synced


def test_a_membership_change_rebuilds_the_trunks_reducer_with_the_members(monkeypatch):
    """``finish_membership_change`` rebuilds every critic reducer: the trunk's wrapper is rebuilt
    beside the members' around the same Parameters (the optimizer keeps its references), and the
    target trunk is broadcast with the other targets once the reducers stand."""
    algo, *_ = _algo()
    wrapped, synchronized = [], []
    original = algo.dist.wrap_for_training

    def wrap(module, cfg, *, name="module"):
        wrapped.append((name, module))
        return original(module, cfg, name=name)

    monkeypatch.setattr(algo.dist, "wrap_for_training", wrap)
    monkeypatch.setattr(algo.dist, "broadcast_weights", lambda *modules: synchronized.extend(modules))
    parameters = [(id(p), p.data_ptr()) for p in algo.q_critic.parameters()]
    algo.prepare_membership_change(2)
    algo.finish_membership_change()
    names = [name for name, _ in wrapped]
    assert names.count("q_critic_trunk") == 1 and "q_critic_0" in names and "q_critic_1" in names
    assert dict(wrapped)["q_critic_trunk"] is algo.q_critic.trunk
    assert unwrap_ddp(algo.q_critic.trunk_net) is algo.q_critic.trunk
    assert parameters == [(id(p), p.data_ptr()) for p in algo.q_critic.parameters()]
    assert any(m is algo.q_critic.target_trunk for m in synchronized)


def test_stored_critic_state_is_refused_with_a_trunk():
    with pytest.raises(ValueError, match="never collected during rollout"):
        _algo(critic_state_init="stored")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="recording is CUDA-only")
@pytest.mark.parametrize("burn_in", [4, 0])
def test_a_recorded_update_with_a_trunk_computes_what_eager_does(burn_in):
    """The shared unroll records: zero state allocated inside the step, the burn-in prefix under
    no_grad, one trunk forward feeding two heads, the trunk's Polyak move. Five updates on the same
    draws match eager bit for bit (TD3 at the mode, as the recurrent recording test does)."""
    from test_off_policy_cuda_graph import (
        _DETERMINISTIC_TD3,
        CAPTURABLE_ADAM,
        _actor_params,
        _assert_same,
        _critic_params,
    )

    from dex_rl.utils.optim import tensorize_lr

    def build(cuda_graph: bool, tensor_lr: bool):
        torch.manual_seed(0)
        algo, _, buffer = make_recurrent_off_policy(
            OBS_DIM, ACTION_DIM, num_envs=4, device="cuda", batch_size=8, gradient_steps=1,
            capacity_per_env=128, cuda_graph=cuda_graph, q_optimizer=dict(CAPTURABLE_ADAM),
            q_critic_cfg=_cfg(obs_key="obs"), seq_length=4, burn_in=burn_in,
            optimizer=dict(CAPTURABLE_ADAM), **_DETERMINISTIC_TD3)
        if tensor_lr:
            for optimizer in algo.optimizers().values():
                tensorize_lr(optimizer)
        fill_replay(buffer, 4, OBS_DIM, ACTION_DIM, rows=128, device="cuda")
        return algo

    eager, control, recorded = build(False, True), build(False, True), build(True, False)
    for update in range(5):
        for algo in (eager, control, recorded):
            torch.manual_seed(100 + update)
            algo.update()
    for name, params in (("critic", _critic_params), ("actor", _actor_params)):
        _assert_same(params(control), params(eager), f"the eager control's {name} disagrees")
        _assert_same(params(recorded), params(eager),
                     f"the recorded update with a trunk moved the {name} elsewhere")
    assert recorded.step_runner.captured
    trunk_ids = {id(p) for p in recorded.q_critic.trunk.parameters()}
    assert trunk_ids <= {id(p) for p in recorded.q_critic.parameters()}


def test_an_update_runs_and_enumerates_the_trunk():
    algo, _, buffer = _algo(batch_size=4, gradient_steps=1, capacity_per_env=64)
    nets = algo.networks()
    assert nets["q_critic_trunk"] is algo.q_critic.trunk
    assert nets["target_q_critic_trunk"] is algo.q_critic.target_trunk
    fill_replay(buffer, 4, OBS_DIM, ACTION_DIM, rows=64)
    before = [p.clone() for p in algo.q_critic.trunk.parameters()]
    logs = algo.update()
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in logs.values()
               if isinstance(v, (int, float, torch.Tensor)))
    assert any(not torch.equal(b, p) for b, p in zip(before, algo.q_critic.trunk.parameters()))


# ---------------------------------------------------------------------------
# The actor path: detached parameters, trunk included
# ---------------------------------------------------------------------------

# The reference for the detached path is the public ``q_values``: single-rank, ``wrap_ddp`` returns a
# module unchanged, so ``trunk_net`` is the bare trunk and ``nets`` the bare members, and ``q_values``
# is the undetached unroll of the very graphs ``policy_q_values`` runs.

def _trunk_and_member_parameters(critic: QCritic) -> dict:
    params = {("trunk", name): p for name, p in critic.trunk.named_parameters()}
    params.update({(i, name): p for i, g in enumerate(critic.graphs) for name, p in g.named_parameters()})
    return params


def test_policy_q_values_match_the_undetached_unroll_bitwise_through_the_trunk():
    """The trunk runs through its proxy beside the bare trunk graph whose state is seeded, the
    way the members do."""
    critic = _critic()
    bus = _seq_bus()
    assert critic.trunk_net is critic.trunk and critic.nets[0] is critic.graphs[0]
    detached = critic.policy_q_values(bus, burn_in=BURN_IN)
    # the state the detached unroll left on the trunk, taken before the reference runs the same
    # window and leaves its own
    state = [t.clone() for t in critic.trunk.get_state()["memory"]]
    assert torch.equal(detached, critic.q_values(bus, burn_in=BURN_IN))
    # the unroll's state updates reached the trunk itself, as they did before
    assert all(torch.equal(a, b) for a, b in zip(state, critic.trunk.get_state()["memory"]))


def test_policy_q_values_give_the_action_the_same_gradient_and_the_trunk_none():
    critic = _critic()
    bus = _seq_bus()
    action = bus["action"].clone().requires_grad_(True)
    reference = bus["action"].clone().requires_grad_(True)
    critic.policy_q_values({**bus, "action": action}, burn_in=BURN_IN).sum().backward()
    assert torch.all(action.grad[:, :BURN_IN] == 0) and torch.any(action.grad[:, BURN_IN:] != 0)
    assert all(p.grad is None for p in _trunk_and_member_parameters(critic).values())
    # the reference path writes the trunk's and every member's weight gradient
    critic.q_values({**bus, "action": reference}, burn_in=BURN_IN).sum().backward()
    assert torch.equal(action.grad, reference.grad)
    assert all(p.grad is not None for p in _trunk_and_member_parameters(critic).values())


def test_policy_q_values_leave_the_trunk_and_members_as_they_were():
    """The detached call must not touch the trunk's or the members' parameter registration: the
    same ``nn.Parameter`` objects, still requiring grad, no gradient written (a swap of the
    parameters for the call, or a ``requires_grad_(False)`` around it, is what this guards
    against), and the trained path then reaches the trunk and the heads as before."""
    critic = _critic()
    bus = _seq_bus()
    bus["action"].requires_grad_(True)
    before = _trunk_and_member_parameters(critic)
    critic.policy_q_values(bus, burn_in=BURN_IN).sum().backward()
    after = _trunk_and_member_parameters(critic)
    assert before.keys() == after.keys()
    assert all(isinstance(p, torch.nn.Parameter) and p is before[key] for key, p in after.items())
    assert all(p.requires_grad and p.grad is None for p in after.values())
    # the trained path still reaches the trunk and the heads
    critic.q_values(_seq_bus(), burn_in=BURN_IN).sum().backward()
    assert all(p.grad is not None for p in after.values())


def test_policy_q_values_read_the_live_trunk_weights():
    critic = _critic()
    bus = _seq_bus()
    first = critic.policy_q_values(bus, burn_in=BURN_IN)
    with torch.no_grad():
        for p in critic.trunk.parameters():
            p.add_(0.5)
    assert not torch.equal(critic.policy_q_values(bus, burn_in=BURN_IN), first)
    assert torch.equal(critic.policy_q_values(bus, burn_in=BURN_IN), critic.q_values(bus, burn_in=BURN_IN))
