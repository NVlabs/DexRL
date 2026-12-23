"""SlotBuffer: the slot table's invariants, the write contract, byte-identity
of the on-policy views against the buffer it replaced, within-slot draws and
the n-step reduction over what they draw."""
import numpy as np
import pytest
import torch
from oracles.legacy_on_policy_buffer import LegacyOnPolicyBuffer

from dex_rl.algos.off_policy.replay import draw_nstep, draw_sequences
from dex_rl.buffers import KeepKUses, RecycleOldest, ReplayRules, SlotBuffer, Status
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.buffers.slot_table import SlotTable
from dex_rl.core.buffer import NotEnoughUnits
from dex_rl.core.types import TensorSpec
from dex_rl.utils.returns import (
    bootstrap_offset,
    compute_n_step_rewards,
    nstep_window_boundary,
    reduce_intermediate_steps,
)
from tests.helpers import reduce_windows

pytestmark = pytest.mark.replay_buffer

T, N = 8, 3
UNIFORM = UniformWindows()


def _specs(rnn_windows=0):
    specs = [TensorSpec("obs", (2,)), TensorSpec("action", (1,)), TensorSpec("reward", ()),
             TensorSpec("done", (), dtype="bool"), TensorSpec("terminated", (), dtype="bool"),
             TensorSpec("truncated", (), dtype="bool"),
             TensorSpec("terminal_obs", (2,), per_timestep=False)]
    if rnn_windows:
        specs.append(TensorSpec("_rnn_actor_0", (1, 4), time_steps=rnn_windows))
    return specs


def _step(t, n=N, terminated=False, truncated=False, reward=None):
    envs = torch.arange(n, dtype=torch.float32)
    return dict(obs=torch.stack([t * 10 + envs, envs], -1), action=torch.full((n, 1), float(t)),
                reward=torch.full((n,), float(t) if reward is None else reward),
                done=torch.zeros(n, dtype=torch.bool),
                terminated=torch.full((n,), terminated, dtype=torch.bool),
                truncated=torch.full((n,), truncated, dtype=torch.bool))


def _fill_round(buf, version=0, n=N, terminate_at=None, truncate_at=None, reward=None):
    h = buf.begin_rollout(policy_version=version)
    for t in range(T):
        buf.add_timestep(h, **_step(t, n, terminated=(t == terminate_at),
                                    truncated=(t == truncate_at), reward=reward))
    buf.set_batch_tensor(h, "terminal_obs", torch.ones(n, 2))          # env-major at any N
    buf.end_rollout(h)
    return h


def _replay(batch_rounds=1):
    buf = SlotBuffer(T, N, capacity_slots=2 * N, batch_slots=batch_rounds * N,
                     replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs(_specs())
    return buf


# ---------------------------------------------------------------------------
# Slot table
# ---------------------------------------------------------------------------

def test_status_machine_allows_only_its_edges():
    tab = SlotTable(4, T, ReplayRules(), round_slots=2)
    slots = np.arange(2)
    tab.claim(slots, policy_version=0)
    with pytest.raises(RuntimeError, match="FILLING -> FILLING"):
        tab._transition(slots, Status.FILLING)
    tab.complete(slots)
    assert tab.count(Status.COMPLETE) == 2 and tab.count(Status.EMPTY) == 2
    with pytest.raises(RuntimeError, match="EMPTY -> COMPLETE"):
        tab.complete(np.array([3]))


def test_claim_seq_is_the_age_key_and_recycle_never_evicts_an_unread_round():
    tab = SlotTable(4, T, ReplayRules(retention=RecycleOldest()), round_slots=2)
    for r in range(2):
        tab.claim(np.arange(2 * r, 2 * r + 2), policy_version=r)
        tab.complete(np.arange(2 * r, 2 * r + 2))
    with pytest.raises(NotEnoughUnits, match="drawn from"):
        tab.claimable_block(2)
    tab.account_draw(np.array([2, 3]), T)            # newer round drawn, older not
    assert tab.claimable_block(2) == 1                # only the drawn-from round may go


def test_policy_params_are_required_inside_their_plugin_block():
    with pytest.raises(ValueError, match="k"):
        ReplayRules.from_config({"retention": {"type": "dex_rl.buffers.retention.KeepKUses"}})
    with pytest.raises(ValueError, match="live inside its block"):
        ReplayRules.from_config({"k": 2})
    with pytest.raises(ValueError, match="tolerance_rounds"):
        ReplayRules.from_config({"flow_control": {"type": "dex_rl.buffers.flow.ReplayRatio",
                                                 "target": 1.0, "tolerance_rounds": 0}})
    with pytest.raises(ValueError, match="takes"):
        ReplayRules.from_config({"retention": {"type": "dex_rl.buffers.retention.RecycleOldest",
                                              "k": 2}})


# ---------------------------------------------------------------------------
# Write contract
# ---------------------------------------------------------------------------

def test_every_declared_key_every_step_or_raise():
    buf = SlotBuffer(T, N)
    buf.create_from_specs(_specs())
    h = buf.begin_rollout(policy_version=0)
    step = _step(0)
    with pytest.raises(KeyError, match="missing=\\['truncated'\\]"):
        buf.add_timestep(h, **{k: v for k, v in step.items() if k != "truncated"})
    with pytest.raises(KeyError, match="undeclared=\\['bogus'\\]"):
        buf.add_timestep(h, bogus=torch.zeros(N), **step)


def test_only_the_claimants_handle_writes():
    buf = SlotBuffer(T, N, capacity_slots=2 * N)
    buf.create_from_specs(_specs())
    stale = _fill_round(buf, 0)
    live = buf.begin_rollout(policy_version=1)
    with pytest.raises(RuntimeError, match="does not name the round"):
        buf.add_timestep(stale, **_step(0))
    buf.add_timestep(live, **_step(0))


def test_shape_dtype_and_horizon_are_enforced():
    buf = SlotBuffer(T, N)
    buf.create_from_specs(_specs())
    h = buf.begin_rollout(policy_version=0)
    bad = _step(0)
    bad["reward"] = bad["reward"].double()
    with pytest.raises(TypeError, match="dtype"):
        buf.add_timestep(h, **bad)
    bad = _step(0)
    bad["obs"] = torch.zeros(N, 3)
    with pytest.raises(ValueError, match="shape"):
        buf.add_timestep(h, **bad)
    for t in range(T - 1):
        buf.add_timestep(h, **_step(t))
    with pytest.raises(RuntimeError, match="after 7 step"):
        buf.end_rollout(h)


def test_spec_dtype_resolves_the_named_dtype_and_refuses_an_unknown_name():
    """A spec's dtype string is resolved once, in ``spec_dtype``: the legal names map to their
    torch dtypes, a spec built without one carries TensorSpec's float32 default, and a name the
    map lacks (``uint8`` since its storage path left, a ``float`` shorthand) is refused naming
    the spec and the legal names instead of silently allocating float32."""
    from dex_rl.core.types import spec_dtype
    assert spec_dtype(TensorSpec("obs", (2,))) is torch.float32
    legal = {"float32": torch.float32, "float64": torch.float64, "float16": torch.float16,
             "int32": torch.int32, "int64": torch.int64, "bool": torch.bool}
    for name, dtype in legal.items():
        assert spec_dtype(TensorSpec("x", (), dtype=name)) is dtype
    for name in ("uint8", "float"):
        with pytest.raises(ValueError, match=rf"'pixels' names dtype '{name}'.*'bool'.*'float32'.*'int64'"):
            spec_dtype(TensorSpec("pixels", (3,), dtype=name))
    buf = SlotBuffer(T, N)
    with pytest.raises(ValueError, match="'pixels' names dtype 'uint8'"):
        buf.create_from_specs([*_specs(), TensorSpec("pixels", (3,), dtype="uint8")])


def test_end_rollout_requires_declared_boundary_fields_and_version_monotonic():
    buf = SlotBuffer(T, N)
    buf.create_from_specs(_specs())
    h = buf.begin_rollout(policy_version=3)
    for t in range(T):
        buf.add_timestep(h, **_step(t))
    with pytest.raises(RuntimeError, match="terminal_obs"):
        buf.end_rollout(h)
    with pytest.raises(KeyError, match="not declared"):
        buf.set_batch_tensor(h, "terminal_bogus", torch.ones(N, 2))
    buf.set_batch_tensor(h, "terminal_obs", torch.ones(N, 2))
    buf.end_rollout(h)
    with buf.acquire():
        pass
    with pytest.raises(ValueError, match="backwards"):
        buf.begin_rollout(policy_version=2)


def test_acquire_releases_on_exit_and_one_round_is_lockstep():
    buf = SlotBuffer(T, N)
    buf.create_from_specs(_specs())
    _fill_round(buf, version=0)
    with pytest.raises(NotEnoughUnits):
        buf.begin_rollout(policy_version=1)           # one round of capacity, not yet consumed
    with buf.acquire() as batch:
        assert batch.data["N"] == N
        assert batch.slots.tolist() == [0, 1, 2]
        with pytest.raises(RuntimeError, match="still held"):
            buf.acquire().__enter__()
    assert buf.table.count(Status.EMPTY) == N        # released on exit
    _fill_round(buf, version=1)


def test_acquire_releases_even_when_the_block_raises():
    buf = SlotBuffer(T, N)
    buf.create_from_specs(_specs())
    _fill_round(buf, 0)
    with pytest.raises(ZeroDivisionError):
        with buf.acquire():
            1 / 0
    assert buf.table.count(Status.EMPTY) == N


def test_peek_looks_without_consuming():
    buf = SlotBuffer(T, N)
    buf.create_from_specs(_specs())
    _fill_round(buf, 0)
    assert buf.peek().data["reward"][:, 0].tolist() == [float(t) for t in range(T)]
    assert buf.table.count(Status.COMPLETE) == N


# ---------------------------------------------------------------------------
# Byte identity with the buffer this replaces (PPO path)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, N])
@pytest.mark.parametrize("rnn_windows", [0, 2])
def test_views_match_the_legacy_on_policy_buffer(n, rnn_windows):
    new = SlotBuffer(T, n)
    old = LegacyOnPolicyBuffer(T, n)
    for b in (new, old):
        b.create_from_specs(_specs(rnn_windows))
    h = new.begin_rollout(policy_version=0)
    for t in range(T):
        if rnn_windows and t % (T // rnn_windows) == 0:
            snap = torch.full((n, 1, 4), float(t)) if n > 1 else torch.full((1, 4), float(t))
            new.add_state_snapshot(h, "_rnn_actor_0", snap)
            old.add_state_snapshot("_rnn_actor_0", snap)
        s = _step(t, n)
        if n == 1:
            s = {k: v.squeeze(0) for k, v in s.items()}
        new.add_timestep(h, **s)
        old.add_timestep(**s)
    new.set_batch_tensor(h, "terminal_obs", torch.ones(n, 2))                 # env-major at any N
    old.set_batch_tensor("terminal_obs", torch.ones(n, 2) if n > 1 else torch.ones(2))   # the legacy layout
    new.end_rollout(h)
    extra = {"advantages": torch.randn(T, n) if n > 1 else torch.randn(T)}
    with new.acquire() as batch:
        pairs = ((batch.data, old.get_data()),
                 *zip(batch.flat(extra), old.get_flat_view(extra)),
                 *zip(batch.windows(4, extra), old.get_seq_view(4, extra)))
        for a, b in pairs:
            # the slot buffer adds metadata columns; everything the legacy had is identical
            assert set(b) <= set(a), set(b) - set(a)
            for k in b:
                if isinstance(b[k], torch.Tensor):
                    assert torch.equal(a[k], b[k]), k
                else:
                    assert a[k] == b[k], k


def test_metadata_columns_are_per_slot_and_flatten_env_major():
    buf = _replay(batch_rounds=2)
    _fill_round(buf, 5)
    _fill_round(buf, 9)
    with buf.acquire() as batch:
        assert batch.data["_version"].shape == (T, 2 * N)
        assert batch.data["_version"][0].tolist() == [5] * N + [9] * N
        flat = batch.flat()[0]["_version"]
        assert torch.equal(flat, torch.tensor([5] * N + [9] * N).repeat_interleave(T))
        assert set(batch.meta) == {"_version", "_times_trained", "_usage"}


# ---------------------------------------------------------------------------
# Per-draw within a slot
# ---------------------------------------------------------------------------

def test_sample_successor_is_the_next_in_slot_step_or_the_boundary_s_T():
    # _replay declares a per-slot terminal_obs (s_T), so the algorithm's draw
    # bootstraps the last in-slot step off the boundary — every step anchors.
    buf = _replay()
    _fill_round(buf, 0)
    _fill_round(buf, 1)
    batch = draw_nstep(buf, 256, strategy=UNIFORM, n_step=1, next_keys=["obs"])
    t, env = batch["obs"][:, 0] // 10, batch["obs"][:, 1]
    in_slot = t < T - 1
    assert torch.equal(batch["next_obs"][in_slot][:, 0] // 10, t[in_slot] + 1)   # next step, same slot
    assert torch.equal(batch["next_obs"][in_slot][:, 1], env[in_slot])
    assert (t <= T - 1).all() and bool((t == T - 1).any())            # the last step IS an anchor now
    # With s_T stored, n_step up to T (whole slot + boundary bootstrap) is legal;
    # T + 1 still does not fit.
    draw_nstep(buf, 4, strategy=UNIFORM, n_step=T, next_keys=["obs"])
    with pytest.raises(ValueError, match="does not fit"):
        draw_nstep(buf, 4, strategy=UNIFORM, n_step=T + 1, next_keys=["obs"])


def test_nstep_stops_at_a_termination_inside_the_slot():
    buf = SlotBuffer(T, N, replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs(_specs())
    _fill_round(buf, 0, terminate_at=3)
    batch = reduce_windows(
        draw_nstep(buf, 512, strategy=UNIFORM, n_step=3, next_keys=["obs"]), gamma=0.9
    )
    t = batch["obs"][:, 0] // 10
    cut = (t <= 3) & (t + 3 > 3)  # window crosses step 3
    assert (batch["bootstrap_mask"][cut] == 0).all() and (batch["bootstrap_mask"][~cut] == 1).all()


def test_truncation_bootstraps_off_the_pre_timeout_observation():
    """The env auto-resets before emitting obs, so a truncated transition
    bootstraps off the state it started from — not the post-reset one."""
    torch.manual_seed(0)
    buf = SlotBuffer(T, N, replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs(_specs())
    _fill_round(buf, 0, truncate_at=3)
    batch = reduce_windows(
        draw_nstep(buf, 512, strategy=UNIFORM, n_step=1, next_keys=["obs"]), gamma=0.9
    )
    truncated = batch["truncated"]
    assert truncated.any()
    # Same observation, and the bootstrap still happens (mask 1).
    assert torch.equal(batch["next_obs"][truncated], batch["obs"][truncated])
    assert (batch["bootstrap_mask"][truncated] == 1.0).all()
    t = batch["obs"][:, 0] // 10
    plain = ~truncated & (t < T - 1)
    assert torch.equal(batch["next_obs"][plain][:, 0] // 10, t[plain] + 1)


def _final_specs():
    """``_specs()`` plus the per-step ``final_obs`` the collector writes under
    ``truncation_bootstrap: terminal_obs`` (the per-slot ``terminal_obs`` stays declared too:
    the two fields coexist by name and shape)."""
    return _specs() + [TensorSpec("final_obs", (2,))]


def _fill_round_final(buf, version=0, n=N, truncate_at=None):
    """One round whose ``final_obs`` at step ``t`` is ``[100 + t, env]``: the observation the
    step led to, distinguishable from the post-boundary row's ``obs`` (``[10·(t+1), env]``)."""
    envs = torch.arange(n, dtype=torch.float32)
    h = buf.begin_rollout(policy_version=version)
    for t in range(T):
        step = _step(t, n, truncated=(t == truncate_at))
        step["final_obs"] = torch.stack([100.0 + t + torch.zeros(n), envs], -1)
        buf.add_timestep(h, **step)
    buf.set_batch_tensor(h, "terminal_obs", torch.ones(n, 2) if n > 1 else torch.ones(2))
    buf.end_rollout(h)
    return h


def test_terminal_obs_truncation_bootstraps_from_the_stored_final_observation():
    """``truncation_bootstrap='terminal_obs'``: a time limit does not end the value and the
    target reads the observation the env emitted before it auto-reset (``final_obs`` at the
    truncated step's own row) — not the post-reset row."""
    torch.manual_seed(0)
    buf = SlotBuffer(T, N, replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs(_final_specs())
    _fill_round_final(buf, 0, truncate_at=3)
    batch = reduce_windows(
        draw_nstep(
            buf,
            512,
            strategy=UNIFORM,
            n_step=1,
            next_keys=["obs"],
            truncation_bootstrap="terminal_obs",
        ),
        gamma=0.9,
    )
    truncated = batch["truncated"]
    assert truncated.any() and (~truncated).any()
    t, env = batch["obs"][:, 0] // 10, batch["obs"][:, 1]
    assert torch.equal(batch["next_obs"][truncated][:, 0], torch.full((int(truncated.sum()),), 103.0))
    assert torch.equal(batch["next_obs"][truncated][:, 1], env[truncated])
    assert (batch["bootstrap_mask"][truncated] == 1.0).all()
    assert torch.allclose(batch["discount"][truncated], torch.full((int(truncated.sum()),), 0.9))
    # Non-truncated in-slot rows read their successor row as before.
    plain = ~truncated & (t < T - 1)
    assert torch.equal(batch["next_obs"][plain][:, 0] // 10, t[plain] + 1)
    # The default semantics are untouched on the same buffer.
    pre = draw_nstep(buf, 512, strategy=UNIFORM, n_step=1, next_keys=["obs"])
    assert torch.equal(pre["next_obs"][pre["truncated"]], pre["obs"][pre["truncated"]])
    # Asking for it without the per-step field is a loud error, before any draw.
    bare = SlotBuffer(T, N, replay_rules=ReplayRules(retention=RecycleOldest()))
    bare.create_from_specs(_specs())
    _fill_round(bare, 0, truncate_at=3)
    with pytest.raises(KeyError, match="final_obs"):
        draw_nstep(
            bare,
            8,
            strategy=UNIFORM,
            n_step=1,
            next_keys=["obs"],
            truncation_bootstrap="terminal_obs",
        )


def test_terminal_obs_nstep_window_reads_the_truncated_rows_final_observation():
    """``n_step = 3``: the truncated step sits *inside* the window, so the successor must come
    from that interior row's ``final_obs`` (offset ``K − 1``) — not the window start, not the
    post-boundary row — with the discount ``gamma ** K`` and the reward sum cut at the boundary."""
    torch.manual_seed(0)
    gamma = 0.5
    buf = SlotBuffer(T, N, replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs(_final_specs())
    _fill_round_final(buf, 0, truncate_at=2)  # obs = 10·t, reward = t; step 2 truncates
    batch = reduce_windows(
        draw_nstep(
            buf,
            1024,
            strategy=UNIFORM,
            n_step=3,
            next_keys=["obs"],
            truncation_bootstrap="terminal_obs",
        ),
        gamma=gamma,
    )
    start = (batch["obs"][:, 0] // 10).long()
    assert {0, 1, 2, 3, 4}.issubset(set(start.tolist()))
    assert torch.equal(batch["bootstrap_mask"], torch.ones(1024))
    for s, offset, reward in ((0, 3, 0 + gamma * 1 + gamma ** 2 * 2),
                              (1, 2, 1 + gamma * 2),
                              (2, 1, 2.0)):
        rows = start == s
        assert torch.equal(batch["next_obs"][rows][:, 0], torch.full((int(rows.sum()),), 102.0))
        assert torch.allclose(batch["discount"][rows], torch.full((int(rows.sum()),), gamma ** offset))
        assert torch.allclose(batch["nstep_reward"][rows], torch.full((int(rows.sum()),), reward))
    for s in (3, 4):                                    # boundary-free windows
        rows = start == s
        # obs[:, 0] = 10·t + env, so the successor row is read back as t = s + 3.
        assert torch.equal(batch["next_obs"][rows][:, 0] // 10, torch.full((int(rows.sum()),), float(s + 3)))
        assert torch.allclose(batch["discount"][rows], torch.full((int(rows.sum()),), gamma ** 3))
        assert torch.allclose(batch["nstep_reward"][rows],
                              torch.full((int(rows.sum()),), s + gamma * (s + 1) + gamma ** 2 * (s + 2)))


def test_nstep_terminal_obs_mode_keeps_the_full_offset_on_a_truncation():
    """Window r = 1, 2, 3 truncating on the second step: the reduction is the same under both
    modes (the reward stops at the boundary, discount gamma**2, bootstrap on); only the row the
    draw bootstraps from differs -- pre_timeout one row early (offset 1), terminal_obs the
    truncated step's stored final observation (offset 2) -- and both report the window as
    truncated."""
    rewards = torch.tensor([[1.0, 2.0, 3.0]])
    terminated = torch.zeros(1, 3, dtype=torch.bool)
    truncated = torch.tensor([[False, True, False]])
    steps, ended_terminated, ended_truncated = nstep_window_boundary(terminated, truncated)
    assert steps.item() == 2 and ended_terminated.item() is False and ended_truncated.item() is True
    nstep_reward, discount, mask, _ = compute_n_step_rewards(rewards, steps, ended_terminated, 0.5)
    assert torch.allclose(nstep_reward, torch.tensor([1.0 + 0.5 * 2.0]))
    assert torch.allclose(discount, torch.tensor([0.25]))
    assert mask.item() == 1.0
    for mode, expected in (("pre_timeout", 1), ("terminal_obs", 2)):
        assert (
            bootstrap_offset(steps, ended_truncated, truncation_bootstrap=mode).item() == expected
        )
    with pytest.raises(ValueError, match="truncation_bootstrap"):
        bootstrap_offset(steps, ended_truncated, truncation_bootstrap="x")


def test_a_draw_returns_the_window_rows_and_no_target():
    """The draw hands back what the ring holds -- the reward over the whole window, everything
    else at the anchor row, the bootstrap observation -- plus the boundary it searched to pick
    that observation's row, and none of the target's parts, which the algorithm's critic step
    reduces from them."""
    buf = SlotBuffer(T, N, replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs(_specs())
    _fill_round(buf, 0, terminate_at=5)
    batch = draw_nstep(buf, 64, strategy=UNIFORM, n_step=3, next_keys=["obs"])
    t = (batch["obs"][:, 0] // 10).long()
    # reward = t at every step of the window (``_step``), so the window is [t, t + 1, t + 2].
    assert torch.equal(batch["reward"], (t.unsqueeze(1) + torch.arange(3)).float())
    for key in ("action", "done", "terminated", "truncated"):  # anchor row
        assert batch[key].shape[0] == 64 and batch[key].dim() <= 2, key
    assert batch["terminated"].shape == (64,)
    # Step 5 terminates: a window anchored at 3, 4 or 5 keeps 3, 2 or 1 transitions.
    steps = torch.where(t + 2 >= 5, (6 - t).clamp(min=1), torch.full_like(t, 3))
    steps = torch.where(t > 5, torch.full_like(t, 3), steps)
    assert torch.equal(batch["window_steps"], steps)
    assert torch.equal(batch["window_terminated"], (t <= 5) & (t + 2 >= 5))
    in_slot = ~batch["window_terminated"] & (t + 3 < T)  # the rest bootstrap off the declared s_T
    assert torch.equal(batch["next_obs"][in_slot][:, 0] // 10, (t[in_slot] + 3).float())
    assert not {"nstep_reward", "discount", "bootstrap_mask", "nstep_log_prob"} & set(batch)


def test_a_sequence_draw_returns_the_span_and_no_target():
    torch.manual_seed(0)
    buf = SlotBuffer(T, N, replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs(_specs(rnn_windows=2))
    _fill_round(buf, 0)
    seq_length, burn_in, n_step = 2, 2, 3
    batch = draw_sequences(
        buf,
        32,
        strategy=UNIFORM,
        seq_length=seq_length,
        burn_in=burn_in,
        n_step=n_step,
        stride=seq_length,
    )
    span = burn_in + seq_length + n_step
    for key in ("reward", "terminated", "truncated", "done"):
        assert batch[key].shape == (32, span), key
    assert batch["obs"].shape == (32, span, 2) and "_rnn_actor_0" in batch
    assert not {"nstep_reward", "discount", "bootstrap_mask", "bootstrap_index"} & set(batch)


def test_construction_leaves_the_torch_stream_untouched():
    torch.manual_seed(11)
    before = torch.rand(3)
    torch.manual_seed(11)
    SlotBuffer(T, N).create_from_specs(_specs())
    assert torch.equal(torch.rand(3), before)


def test_same_seed_same_draws():
    def run():
        torch.manual_seed(7)
        buf = SlotBuffer(T, N, replay_rules=ReplayRules(retention=RecycleOldest()))
        buf.create_from_specs(_specs())
        _fill_round(buf, 0)
        return draw_nstep(buf, 64, strategy=UNIFORM, n_step=2, next_keys=["obs"])["obs"]
    assert torch.equal(run(), run())


def test_recent_returns_newest_rows_in_write_order():
    buf = _replay()
    _fill_round(buf, 0)
    _fill_round(buf, 1)
    rows = buf.recent(3, ["reward"])["reward"]
    assert rows.shape == (3, N) and rows[:, 0].tolist() == [5.0, 6.0, 7.0]
    assert buf.total_writes == 2 * T and buf.size == 2 * T and buf.num_transitions == 2 * T * N


# ---------------------------------------------------------------------------
# compute_n_step_rewards — the reduction over what draw_nstep / draw_sequences draw, against
# an oracle loop
# ---------------------------------------------------------------------------

def _reference_nstep(rewards, terminated, truncated, gamma):
    """Transparent per-row loop mirroring the docstring's definition."""
    batch, n = rewards.shape
    out = {"reward": [], "discount": [], "mask": [], "offset": []}
    for b in range(batch):
        total = 0.0
        for k in range(n):
            total += (gamma ** k) * float(rewards[b, k])
            if bool(terminated[b, k]):
                out["mask"].append(0.0)
                out["offset"].append(k + 1)
                break
            if bool(truncated[b, k]):
                out["mask"].append(1.0)
                out["offset"].append(k)
                break
        else:
            out["mask"].append(1.0)
            out["offset"].append(n)
        out["reward"].append(total)
        out["discount"].append(gamma ** (k + 1))
    return (torch.tensor(out["reward"]), torch.tensor(out["discount"]),
            torch.tensor(out["mask"]), torch.tensor(out["offset"]))


@pytest.mark.parametrize("n_step", [1, 2, 5])
def test_nstep_matches_reference_loop(n_step):
    torch.manual_seed(7)
    batch = 512
    rewards = torch.randn(batch, n_step)
    terminated = torch.rand(batch, n_step) < 0.15
    truncated = torch.rand(batch, n_step) < 0.15
    gamma = 0.97

    steps, ended_terminated, ended_truncated = nstep_window_boundary(terminated, truncated)
    nstep_reward, discount, mask, _ = compute_n_step_rewards(
        rewards, steps, ended_terminated, gamma
    )
    offset = bootstrap_offset(steps, ended_truncated, truncation_bootstrap="pre_timeout")
    want = _reference_nstep(rewards, terminated, truncated, gamma)
    assert torch.allclose(nstep_reward, want[0], atol=1e-6)
    assert torch.allclose(discount, want[1], atol=1e-6)
    assert torch.equal(mask, want[2])
    assert torch.equal(offset, want[3])


def test_termination_wins_when_a_step_is_both_terminated_and_truncated():
    rewards = torch.ones(1, 2)
    terminated = torch.tensor([[True, False]])
    truncated = torch.tensor([[True, False]])
    steps, ended_terminated, ended_truncated = nstep_window_boundary(terminated, truncated)
    _, discount, mask, _ = compute_n_step_rewards(rewards, steps, ended_terminated, 0.9)
    offset = bootstrap_offset(steps, ended_truncated, truncation_bootstrap="pre_timeout")
    assert ended_truncated.item() is False              # a termination, not a truncation
    assert mask.item() == 0.0
    assert offset.item() == 1
    assert torch.allclose(discount, torch.tensor([0.9]))


def test_nstep_rejects_non_bool_flags():
    rewards = torch.ones(2, 2)
    with pytest.raises(TypeError, match="must be bool"):
        nstep_window_boundary(torch.zeros(2, 2), torch.zeros(2, 2))
    with pytest.raises(TypeError, match="int64"):
        compute_n_step_rewards(rewards, torch.zeros(2), torch.zeros(2, dtype=torch.bool), 0.9)
    with pytest.raises(ValueError, match="windows"):
        compute_n_step_rewards(
            rewards, torch.ones(3, dtype=torch.int64), torch.zeros(3, dtype=torch.bool), 0.9
        )


def test_interior_window_reduction_drops_the_first_step():
    """The action at t is given, so its log-probability is not part of
    Q(s_t, a_t); the bootstrap step is covered by the target's own term."""
    values = torch.tensor([[1.0, 2.0, 4.0]])
    weights = torch.tensor([[1.0, 0.5, 0.25]])
    # 2*0.5 + 4*0.25 = 2.0; the 1.0 at k=0 is excluded.
    assert reduce_intermediate_steps(values, weights).item() == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# What the planner side leans on and nothing else would fail loud about
# ---------------------------------------------------------------------------

def test_release_frees_the_round_and_the_next_one_reads_like_a_fresh_buffer():
    # PPO acquires once per update. Under one round of capacity + free_after_use the
    # exit must free the round, clear the boundary fields, keep T/N, and leave
    # the reused view caches such that the NEXT round's views are byte-identical
    # to a legacy buffer that only ever saw that round (the cache-prune path).
    new = SlotBuffer(T, N)
    new.create_from_specs(_specs(2))

    def fill(buf, offset, version):
        h = buf.begin_rollout(policy_version=version) if isinstance(buf, SlotBuffer) else None
        args = (h,) if h is not None else ()
        for t in range(T):
            if t % (T // 2) == 0:
                buf.add_state_snapshot(*args, "_rnn_actor_0", torch.full((N, 1, 4), float(t + offset)))
            buf.add_timestep(*args, **_step(t + offset))
        buf.set_batch_tensor(*args, "terminal_obs", torch.full((N, 2), float(offset)))
        if h is not None:
            buf.end_rollout(h)

    fill(new, 0, 0)
    extra0 = {"advantages": torch.randn(T, N)}
    with new.acquire() as batch:
        batch.flat(extra0)
        batch.windows(4, extra0)
    assert (new.T, new.N) == (T, N)
    assert new.table.count(Status.EMPTY) == N
    with pytest.raises(NotEnoughUnits):
        new.peek()                            # nothing to read until the next round completes

    fill(new, 100, 1)
    old = LegacyOnPolicyBuffer(T, N)
    old.create_from_specs(_specs(2))
    fill(old, 100, 1)
    extra1 = {"advantages": torch.randn(T, N), "returns": torch.randn(T, N)}   # key set changes
    with new.acquire() as batch:
        for a, b in ((batch.data, old.get_data()),
                     *zip(batch.flat(extra1), old.get_flat_view(extra1)),
                     *zip(batch.windows(4, extra1), old.get_seq_view(4, extra1))):
            assert set(b) <= set(a), set(b) - set(a)
            for k in b:
                if isinstance(b[k], torch.Tensor):
                    assert torch.equal(a[k], b[k]), k
                else:
                    assert a[k] == b[k], k


def test_slot_metadata_broadcast_per_sample_is_uniform_within_every_window():
    # The buffer broadcasts per-slot metadata to per-sample (T, N) columns; the
    # planner loop reduces each window to one value and RAISES if a window is
    # not uniform. That holds because a sequence window never straddles slots
    # and window w maps to column w // windows_per_env — the env-major layout
    # both views promise. Pinned end-to-end: table -> broadcast -> views ->
    # _iter_minibatch_plan -> VersionStratifiedBatchSampler sees the slot's version.
    from test_minibatch_planner import _bare_ppo

    from dex_rl.algos.batch_samplers import VersionStratifiedBatchSampler

    buf = _replay(batch_rounds=2)
    _fill_round(buf, version=3)
    _fill_round(buf, version=7)
    with buf.acquire() as batch:
        n = batch.data["N"]
        assert n == 2 * N
        slot_version = torch.as_tensor(buf.metadata().version[batch.slots])
        assert slot_version.tolist() == [3] * N + [7] * N               # oldest round first
        flat, _ = batch.flat()
        assert torch.equal(flat["_version"], slot_version.repeat_interleave(T))   # env-major
        L = 4
        seq, _ = batch.windows(L)
        windows_per_env = T // L
        ppo = _bare_ppo({k: v.clone() for k, v in seq.items()}, seq_length=L,
                        minibatch_size=2 * L, planner=VersionStratifiedBatchSampler())
        seen = torch.zeros(windows_per_env * n, dtype=torch.int64)
        for epoch, idx in ppo._iter_minibatch_plan():     # would raise on a non-uniform window
            mb = ppo._gather_minibatch(epoch, idx)
            w = mb["_batch_idx"]
            assert torch.equal(mb["_version"],
                               slot_version[w // windows_per_env].unsqueeze(1).expand(-1, L))
            hist = torch.bincount((mb["_version"][:, 0] == 7).long(), minlength=2).tolist()
            assert hist == [1, 1]                                # 50/50 mix in every minibatch
            seen[w] += 1
        assert (seen == 1).all()


def test_a_whole_horizon_read_counts_as_one_full_pass():
    buf = SlotBuffer(T, N, replay_rules=ReplayRules(retention=KeepKUses(k=2)))
    buf.create_from_specs(_specs())
    _fill_round(buf, 0)
    with buf.acquire() as batch:
        assert (batch.data["_usage"] == 0.0).all()                 # untrained before the first read
    view = buf.metadata()
    assert view.times_trained.tolist() == [1] * N
    assert view.transitions_drawn.tolist() == [T] * N              # one pass = T transitions per slot
    assert buf.table.count(Status.COMPLETE) == N                   # kept: k=2 not reached
    with buf.acquire() as batch:
        assert (batch.data["_usage"] == 1.0).all()
    assert buf.table.count(Status.EMPTY) == N                      # second use frees


# ---------------------------------------------------------------------------
# Capacity is stated in slots and must be whole rounds
# ---------------------------------------------------------------------------

def test_capacity_and_batch_are_in_slots_and_default_to_one_round():
    buf = SlotBuffer(T, N)
    assert (buf.capacity_slots, buf.batch_slots) == (N, N)
    assert (buf.capacity_rounds, buf.batch_rounds) == (1, 1)
    buf = SlotBuffer(T, N, capacity_slots=3 * N, batch_slots=2 * N)
    assert buf.n_slots == 3 * N and buf.batch_rounds == 2


def test_capacity_slots_off_a_round_boundary_names_the_multiple():
    with pytest.raises(ValueError, match=f"multiple of slots_per_round={N}"):
        SlotBuffer(T, N, capacity_slots=2 * N + 1)
    with pytest.raises(ValueError, match=f"multiple of slots_per_round={N}"):
        SlotBuffer(T, N, capacity_slots=2 * N, batch_slots=N + 1)
    with pytest.raises(ValueError, match="capacity_slots"):
        SlotBuffer(T, N, capacity_slots=N, batch_slots=2 * N)


def test_boundary_fields_are_stored_env_major_at_any_n():
    """A collector writes boundary fields env-major ``(N, *shape)`` at any N and the buffer
    stores them that way -- a single env is a size-1 slot axis, as for every per-step row --
    under the per-step write contract: leading env axis when N > 1, declared size, declared
    dtype with the bool -> float promotion; a 0-dim scalar at one env is the one shape it
    conforms. This is what made the collector's ``num_envs == 1`` branches dead."""
    specs = [TensorSpec("obs", (3,)), TensorSpec("terminal_value", (), per_timestep=False),
             TensorSpec("terminal_obs", (3,), per_timestep=False)]
    for n in (1, 4):
        buf = SlotBuffer(horizon=2, slots_per_round=n, device="cpu")
        buf.create_from_specs(specs)
        handle = buf.begin_rollout(policy_version=0)
        buf.set_batch_tensor(handle, "terminal_value", torch.arange(n, dtype=torch.float32))
        buf.set_batch_tensor(handle, "terminal_obs", torch.zeros(n, 3))
        assert tuple(buf.get_batch_tensor("terminal_value").shape) == (n,)
        assert tuple(buf.get_batch_tensor("terminal_obs").shape) == (n, 3)
        if n == 1:   # a 0-dim scalar and a (1,) vector are the same one-env write
            buf.set_batch_tensor(handle, "terminal_value", torch.tensor(7.0))
            assert tuple(buf.get_batch_tensor("terminal_value").shape) == (1,)
            assert buf.get_batch_tensor("terminal_value").item() == 7.0
        else:        # the env axis must lead: a feature-major value is refused, not reshaped
            with pytest.raises(ValueError, match="shape"):
                buf.set_batch_tensor(handle, "terminal_obs", torch.zeros(3, n))
        with pytest.raises(ValueError, match="shape"):
            buf.set_batch_tensor(handle, "terminal_obs", torch.zeros(n, 5))
        with pytest.raises(KeyError, match="not declared"):
            buf.set_batch_tensor(handle, "last_done", torch.zeros(n))
        # The per-step dtype contract applies: no silent float64, bool promotes into a float field.
        with pytest.raises(TypeError, match="dtype"):
            buf.set_batch_tensor(handle, "terminal_obs", torch.zeros(n, 3, dtype=torch.float64))
        buf.set_batch_tensor(handle, "terminal_value", torch.ones(n, dtype=torch.bool))
        stored = buf.get_batch_tensor("terminal_value")
        assert stored.dtype == torch.float32 and torch.equal(stored, torch.ones(n))


def test_one_env_boundary_reads_agree_on_every_path():
    """At N == 1 the per-draw path (``gather_boundary``, hence ``draw_nstep``'s boundary
    bootstrap) indexes the stored slot axis and returns ``(k, *shape)``; the whole-horizon
    path (``peek``) drops the size-1 axis for one round like every per-step field and
    concatenates rounds otherwise. Pinned after a review found ``gather_boundary`` reading
    element 0 of a squeezed ``terminal_obs`` (and raising on a 0-dim ``terminal_value``)."""
    buf = SlotBuffer(T, 1, capacity_slots=2, batch_slots=1,
                     replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs(_specs())
    _fill_round(buf, 0, n=1)                                  # terminal_obs = ones(2), stored (1, 2)
    one = buf.peek().data["terminal_obs"]
    assert tuple(one.shape) == (2,) and torch.equal(one, torch.ones(2))
    term = buf.gather_boundary(torch.tensor([0]), ["terminal_obs"])["terminal_obs"]
    assert tuple(term.shape) == (1, 2) and torch.equal(term, torch.ones(1, 2))
    batch = draw_nstep(buf, 64, strategy=UNIFORM, n_step=1, next_keys=["obs"])
    t = batch["obs"][:, 0] // 10
    last = t == T - 1
    assert bool(last.any()) and torch.equal(batch["next_obs"][last], torch.ones(int(last.sum()), 2))
    assert torch.equal(batch["next_obs"][~last][:, 0] // 10, t[~last] + 1)
    _fill_round(buf, 1, n=1)
    two = buf.peek().data["terminal_obs"]
    assert tuple(two.shape) == (2, 2) and torch.equal(two, torch.ones(2, 2))
    # A scalar boundary field: (1,) per draw, 0-dim on the whole-horizon read.
    scalar = SlotBuffer(horizon=2, slots_per_round=1, device="cpu")
    scalar.create_from_specs([TensorSpec("obs", (2,)), TensorSpec("reward", ()),
                              TensorSpec("terminated", (), dtype="bool"),
                              TensorSpec("truncated", (), dtype="bool"),
                              TensorSpec("terminal_value", (), per_timestep=False)])
    h = scalar.begin_rollout(policy_version=0)
    for step in range(2):
        scalar.add_timestep(h, obs=torch.zeros(1, 2), reward=torch.zeros(1),
                            terminated=torch.zeros(1, dtype=torch.bool), truncated=torch.zeros(1, dtype=torch.bool))
    scalar.set_batch_tensor(h, "terminal_value", torch.tensor(3.5))
    scalar.end_rollout(h)
    value = scalar.gather_boundary(torch.tensor([0]), ["terminal_value"])["terminal_value"]
    assert tuple(value.shape) == (1,) and value.item() == 3.5
    assert tuple(scalar.peek().data["terminal_value"].shape) == () and scalar.peek().data["terminal_value"].item() == 3.5


def test_batch_slots_is_the_buffer_contract_every_whole_horizon_backing_declares():
    """A slot-granular consumer reads the acquisition width at the bind (under a recording the
    minibatch must cut the batch into whole minibatches). ``SlotBuffer`` declares it; a backing
    that does not says so by name instead of leaving the caller an ``AttributeError`` -- dex-scale's
    ``SharedSlotBuffer`` declares it on its side."""
    from dex_rl.core.buffer import Buffer

    buf = SlotBuffer(horizon=4, slots_per_round=2, capacity_slots=8, batch_slots=4)
    assert buf.batch_slots == 4 and buf.batch_rounds == 2
    assert SlotBuffer(horizon=4, slots_per_round=2).batch_slots == 2

    class WindowOnly(Buffer):
        declared_keys = frozenset()

        def create_tensor(self, *a, **k):
            pass

        def begin_rollout(self, *a, **k):
            pass

        def add_timestep(self, *a, **k):
            pass

        def end_rollout(self, *a, **k):
            pass

        def acquire(self):
            pass

    with pytest.raises(NotImplementedError, match="WindowOnly declares no batch_slots"):
        WindowOnly().batch_slots
