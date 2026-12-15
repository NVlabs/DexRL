"""Sharing one encoder between the actor and the Q critics.

PPO gets a shared trunk from graph wiring alone — one encoder writes ``emb`` and
both heads read it. A Q critic lives in its own graph with its own Polyak
targets, so the embedding is passed across explicitly instead, and three things
have to be checked that PPO never has to: which optimizer owns the trunk, which
losses reach it, and that the whole feature stays inert when it is not
configured.
"""
import copy

import pytest
import torch
from fixtures import (
    fill_replay,
    make_off_policy,
    make_off_policy_algo_cfg,
    make_policy,
    make_shared_trunk_q_critic_cfg,
)

OBS_DIM = ACTION_DIM = 3
NUM_ENVS = 4
HORIZON = 4
HIDDEN = (16, 16)


def _shared(detach=True, **kw):
    algo, policy, buffer = make_off_policy(
        OBS_DIM, ACTION_DIM, num_envs=NUM_ENVS, hidden_dims=HIDDEN,
        shared_trunk=detach, min_complete_slots=NUM_ENVS,
        batch_size=8, **kw)
    fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM)
    return algo, policy, buffer


# ---------------------------------------------------------------------------
# The default path must not notice this feature exists
# ---------------------------------------------------------------------------

def test_separate_critic_is_untouched():
    """No ``shared_trunk`` in the config → no trunk, no extra optimizer, and the
    actor optimizer still owns every policy parameter."""
    algo, policy, _ = make_off_policy(OBS_DIM, ACTION_DIM, num_envs=NUM_ENVS,
                                      hidden_dims=HIDDEN)
    assert algo.shared_trunk is None
    assert algo.trunk_optimizer is None
    assert algo._target_trunk is None
    owned = {id(p) for group in algo.optimizer.param_groups for p in group["params"]}
    assert owned == {id(p) for p in policy.parameters()}


# ---------------------------------------------------------------------------
# Ownership
# ---------------------------------------------------------------------------

def test_trunk_has_its_own_optimizer_and_the_actor_excludes_it():
    """Each optimizer zeroes its own gradients at the start of its backward, so
    a trunk inside either one would lose the other loss's contribution."""
    algo, policy, _ = _shared()
    trunk_ids = {id(p) for p in algo._trunk.parameters()}

    actor_ids = {id(p) for g in algo.optimizer.param_groups for p in g["params"]}
    trunk_opt_ids = {id(p) for g in algo.trunk_optimizer.param_groups
                     for p in g["params"]}
    critic_ids = {id(p) for p in algo.q_critic.parameters()}

    assert trunk_opt_ids == trunk_ids
    assert not (actor_ids & trunk_ids)
    assert not (critic_ids & trunk_ids)
    # Between them the two optimizers still cover the whole actor.
    assert actor_ids | trunk_ids == {id(p) for p in policy.parameters()}


def test_critic_declares_no_obs_of_its_own():
    algo, _, _ = _shared()
    assert algo.q_critic.obs_keys == []
    assert algo.q_critic.obs_normalizer is None


# ---------------------------------------------------------------------------
# Gradient routing
# ---------------------------------------------------------------------------

def _trunk_grad_norm(algo) -> float:
    total = 0.0
    for p in algo._trunk.parameters():
        if p.grad is not None:
            total += float(p.grad.pow(2).sum())
    return total ** 0.5


def _zero_trunk_grads(algo) -> None:
    for p in algo._trunk.parameters():
        p.grad = None


@pytest.mark.parametrize("detach", [True, False])
def test_actor_loss_reaches_the_trunk_only_when_not_detached(detach):
    """``detach: true`` is the SAC-AE / DrQ-v2 arrangement — the actor loss must
    not shape the trunk through *either* path, the action head or the critic."""
    algo, _, _ = _shared(detach=detach)
    batch = algo._sample()
    _zero_trunk_grads(algo)

    ctx = algo.build_actor_context(batch)
    loss, _ = algo.losses.compute_all(apply_at="policy", **ctx)
    loss.backward()

    if detach:
        assert _trunk_grad_norm(algo) == 0.0
    else:
        assert _trunk_grad_norm(algo) > 0.0


@pytest.mark.parametrize("detach", [True, False])
def test_critic_loss_always_reaches_the_trunk(detach):
    algo, _, _ = _shared(detach=detach)
    batch = algo._sample()
    batch.update(algo.reduce_windows(batch))
    _zero_trunk_grads(algo)

    ctx = algo.build_critic_context(batch)
    loss, _ = algo.losses.compute_all(apply_at="critic", **ctx)
    loss.backward()

    assert _trunk_grad_norm(algo) > 0.0


def test_a_gradient_step_moves_the_trunk():
    algo, _, _ = _shared()
    before = [p.detach().clone() for p in algo._trunk.parameters()]
    algo._sampled_gradient_step()
    after = list(algo._trunk.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after))


# ---------------------------------------------------------------------------
# The lagged trunk
# ---------------------------------------------------------------------------

def test_target_trunk_lags_the_live_one():
    """The bootstrap needs a trunk that moves with the target critics; a live one
    would shift the regression target under the critic mid-update."""
    algo, _, _ = _shared(target={"tau": 0.5, "update_freq": 1, "reduction": "min",
                                 "policy_source": "live", "action_noise": None})
    start = [p.detach().clone() for p in algo._target_trunk.parameters()]
    for _ in range(3):
        algo._sampled_gradient_step()

    live = list(algo._trunk.parameters())
    target = list(algo._target_trunk.parameters())
    moved = any(not torch.equal(s, t) for s, t in zip(start, target))
    lagging = any(not torch.equal(t, w) for t, w in zip(target, live))
    assert moved and lagging
    assert all(not p.requires_grad for p in algo._target_trunk.parameters())


def test_target_trunk_round_trips_through_a_checkpoint():
    algo, _, _ = _shared()
    for _ in range(2):
        algo._sampled_gradient_step()
    state = copy.deepcopy(algo.checkpoint_state())
    assert "target_trunk" in state and "trunk_optimizer" in state

    fresh, _, _ = _shared()
    fresh.restore_checkpoint(state)
    for a, b in zip(algo._target_trunk.parameters(),
                    fresh._target_trunk.parameters()):
        assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

def _build(q_cfg, algo_cfg=None, **policy_kw):
    from dex_rl.algos.off_policy import OffPolicy
    from dex_rl.buffers import RecycleOldest, SlotBuffer, ReplayRules

    policy = make_policy(OBS_DIM, ACTION_DIM, hidden_dims=list(HIDDEN),
                         num_envs=NUM_ENVS, value_head=False,
                         sigma_mode="predicted_diagonal",
                         log_std_bounds=(-5.0, 2.0), squash="tanh",
                         action_bounds=[-1.0, 1.0], **policy_kw)
    return OffPolicy(
        policy, SlotBuffer(horizon=HORIZON, slots_per_round=NUM_ENVS, capacity_slots=max(1, 8 // HORIZON) * NUM_ENVS, min_complete_slots=NUM_ENVS, replay_rules=ReplayRules(retention=RecycleOldest())),
        algo_cfg if algo_cfg is not None
        else make_off_policy_algo_cfg(OBS_DIM, ACTION_DIM, NUM_ENVS),
        q_critic_cfg=q_cfg)


def test_affine_action_path_is_caught_under_sharing():
    """The failure that made the recurrent path silently not learn applies
    verbatim here: fuse straight into a linear head and dQ/da is one constant
    vector for every state."""
    q_cfg = make_shared_trunk_q_critic_cfg(HIDDEN[-1], ACTION_DIM)
    del q_cfg["graph"]["post"]
    q_cfg["graph"]["q_head"]["inputs"] = {"emb": "q_fused"}
    q_cfg["graph"]["q_head"]["input_dim"] = HIDDEN[-1] + ACTION_DIM
    with pytest.raises(ValueError, match="affine in the action"):
        _build(q_cfg)


def test_obs_specs_alongside_shared_trunk_is_rejected():
    q_cfg = make_shared_trunk_q_critic_cfg(HIDDEN[-1], ACTION_DIM)
    q_cfg["obs_specs"] = {"obs": {"shape": [OBS_DIM], "dtype": "float32"}}
    with pytest.raises(ValueError, match="both shared_trunk and obs_specs"):
        _build(q_cfg)


def test_critic_normalizer_alongside_shared_trunk_is_rejected():
    q_cfg = make_shared_trunk_q_critic_cfg(HIDDEN[-1], ACTION_DIM)
    q_cfg["normalize_input"] = True
    with pytest.raises(ValueError, match="normalize_input is meaningless"):
        _build(q_cfg)


def test_detach_must_be_stated():
    q_cfg = make_shared_trunk_q_critic_cfg(HIDDEN[-1], ACTION_DIM)
    del q_cfg["shared_trunk"]["detach"]
    with pytest.raises(ValueError, match="shared_trunk.detach is required"):
        _build(q_cfg)


def test_unknown_trunk_block_is_rejected():
    q_cfg = make_shared_trunk_q_critic_cfg(HIDDEN[-1], ACTION_DIM,
                                           block="not_a_block")
    with pytest.raises(ValueError, match="not in the policy graph"):
        _build(q_cfg)


def test_wrong_trunk_output_key_is_rejected():
    q_cfg = make_shared_trunk_q_critic_cfg(HIDDEN[-1], ACTION_DIM)
    q_cfg["shared_trunk"]["output"] = "not_written"
    q_cfg["graph"]["fuse"]["inputs"] = ["not_written", "action"]
    with pytest.raises(ValueError, match="is not written by policy block"):
        _build(q_cfg)


def test_recurrent_sharing_is_rejected():
    """Sharing a recurrent trunk would hand the critics the actor's state and
    burn-in, which is unimplemented — and is the arrangement Ni et al. report
    failing to learn at all."""
    from fixtures import make_recurrent_off_policy

    with pytest.raises(ValueError, match="recurrent"):
        make_recurrent_off_policy(
            OBS_DIM, ACTION_DIM, num_envs=NUM_ENVS, lstm_units=16,
            seq_length=2, burn_in=1, state_init="zero",
            q_critic_cfg=make_shared_trunk_q_critic_cfg(16, ACTION_DIM))


# ---------------------------------------------------------------------------
# It has to actually learn
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("detach", [True, False])
def test_shared_trunk_learns_a_reaching_task(detach):
    """Every mechanical check above passed while the recurrent critic was affine
    in the action and the actor could only express a constant, so sharing gets a
    learning-curve assertion too rather than mechanics-only coverage.
    """
    from test_off_policy_pipeline import ACTION_DIM as ENV_ACTION_DIM
    from test_off_policy_pipeline import OBS_DIM as ENV_OBS_DIM
    from test_off_policy_pipeline import _ReachEnv, _train

    torch.manual_seed(0)
    algo, _, _ = make_off_policy(
        ENV_OBS_DIM, ENV_ACTION_DIM, num_envs=8, hidden_dims=(32, 32),
        shared_trunk=detach,
        capacity_per_env=256, batch_size=32, gradient_steps=8, lr=3e-3,
        min_complete_slots=16)
    rewards, _ = _train(algo, _ReachEnv(num_envs=8), updates=150)

    early = sum(rewards[5:15]) / 10
    late = sum(rewards[-10:]) / 10
    assert late > early, f"no improvement: {early:.3f} → {late:.3f}"
