"""Buffer plugins — retention, flow control, sampling strategy — as user-extensible
families: declarations enforced at class definition, the composition check as a
pure function of those declarations, and a third-party plugin of every family
configured by dotted path into a running SlotBuffer."""
import itertools

import numpy as np
import pytest
import torch

from dex_rl.algos.off_policy.replay import draw_nstep
from dex_rl.buffers import (
    BUILTIN_FLOWS,
    BUILTIN_RETENTIONS,
    FreeAfterUse,
    KeepKUses,
    KeepUntilStale,
    MinFreshFraction,
    NoFlowControl,
    RecycleOldest,
    ReplayRatio,
    ReplayRules,
    SlotBuffer,
    build_strategy,
    check_composition,
    sampling,
)
from dex_rl.core.buffer import NotEnoughUnits
from dex_rl.core.flow_control import FlowControl
from dex_rl.core.replay_sampler import ReplaySampler, Requirements
from dex_rl.core.retention import READ_MODES, ZERO_COPY, Retention
from dex_rl.core.types import TensorSpec

pytestmark = pytest.mark.replay_buffer

T, N = 4, 2


# ── declarations are enforced at class definition, per family ─────────────

def _abstract_intermediate_then_concrete(base, declarations, abstract_impls):
    class _Partial(base):                        # leaves the abstract methods → allowed
        pass

    ns = dict(declarations, **abstract_impls)
    _Concrete = type("_Concrete", (_Partial,), ns)
    return _Concrete


def test_a_retention_that_forgets_a_declaration_fails_at_class_definition():
    with pytest.raises(TypeError, match=r"must declare \['has_victim_rule'\]"):
        class _Forgetful(Retention):
            retains = True
            legal_reads = READ_MODES
            frees_at_consume = True
            frees_on_draw = False

            def frees(self, slots, table):
                return slots


def test_an_abstract_retention_intermediate_may_defer():
    cls = _abstract_intermediate_then_concrete(
        Retention, dict(retains=False, has_victim_rule=False, legal_reads=READ_MODES,
                        frees_at_consume=True, frees_on_draw=False),
        dict(frees=lambda self, slots, table: slots))
    assert cls().retains is False


def test_a_flow_control_that_forgets_a_declaration_fails_at_class_definition():
    with pytest.raises(TypeError, match=r"must declare \['writer_backpressure_is_contract', 'bounds_replay_ratio'\]"):
        class _Forgetful(FlowControl):
            gates_learner = False

            def writer_may_claim(self, table, n):
                return True

            def learner_may_draw(self, table, n, within):
                return True


def test_an_abstract_flow_intermediate_may_defer():
    cls = _abstract_intermediate_then_concrete(
        FlowControl, dict(gates_learner=False, writer_backpressure_is_contract=False, bounds_replay_ratio=False),
        dict(writer_may_claim=lambda self, t, n: True, learner_may_draw=lambda self, t, n, w: True))
    assert cls().gates_learner is False


def test_a_strategy_that_forgets_requirements_fails_at_class_definition():
    with pytest.raises(TypeError, match=r"must declare \['requirements'\]"):
        class _Forgetful(ReplaySampler):
            def select(self, view, count, rng):
                return view.drawable()[:count]


def test_an_abstract_strategy_intermediate_may_defer():
    cls = _abstract_intermediate_then_concrete(
        ReplaySampler, dict(requirements=Requirements(granularity="slot", rotates_pool=True)),
        dict(select=lambda self, view, count, rng: view.drawable()[:count]))
    assert cls().requirements.granularity == "slot"


def test_every_builtin_declares_and_reads_its_own_parameters():
    # The declarations the check reads exist on every shipped plugin, and a
    # missing or unknown constructor parameter is a config error at build.
    for cls in BUILTIN_RETENTIONS:
        assert isinstance(cls.retains, bool) and isinstance(cls.has_victim_rule, bool)
        assert cls.legal_reads <= READ_MODES
        assert isinstance(cls.frees_at_consume, bool) and cls.frees_on_draw is False
    for cls in BUILTIN_FLOWS:
        assert isinstance(cls.gates_learner, bool) and isinstance(cls.writer_backpressure_is_contract, bool)
        assert isinstance(cls.bounds_replay_ratio, bool)
    for cls in sampling.BUILTIN_STRATEGIES if hasattr(sampling, "BUILTIN_STRATEGIES") else ():
        assert isinstance(cls.requirements.rotates_pool, bool)
    with pytest.raises(ValueError, match="alpha"):
        build_strategy({"type": "dex_rl.buffers.sampling.Prioritized"}, granularity="slot")
    with pytest.raises(ValueError, match="takes"):
        build_strategy({"type": "dex_rl.buffers.sampling.UniformWindows", "alpha": 1}, granularity="window")


# ── the composition check is a pure function of the declarations ──────────

_RETENTIONS = [FreeAfterUse(), KeepKUses(k=2), KeepUntilStale(max_version_gap=1), RecycleOldest()]
_FLOWS = [NoFlowControl(), ReplayRatio(target=1.0, tolerance_rounds=1),
          ReplayRatio(target=3.0, tolerance_rounds=3), MinFreshFraction(fraction=0.5)]
_STRATEGIES = [None, sampling.UniformWindows(), sampling.PrioritizedWindows(alpha=0.6),
               sampling.OldestFirst(), sampling.UniformReplay(), sampling.Prioritized(alpha=0.6),
               sampling.LeastTrainedFirst(), sampling.VersionWindow(max_version_gap=2),
               sampling.MixedFreshReplay(fresh_fraction=0.5)]


def _expected_legal(strategy, retention, flow, learner_read, granularity, staleness_tolerant):
    """Consumer and plugin restrictions, restated independently."""
    if learner_read not in retention.legal_reads:                                   # (a)
        return False
    if granularity == "window" and not retention.retains:
        return False
    gates = flow.gates_learner
    if strategy is not None:
        req = strategy.requirements
        if req.granularity != granularity:                                          # (b)
            return False
        if req.needs_retained_pool and not retention.retains:                       # (c)
            return False
        if retention.retains and not req.rotates_pool:                              # (e)
            return False
        gates = gates or req.gates_learner
    if granularity == "window" and retention.retains \
            and retention.frees_at_consume and not retention.frees_on_draw:          # (h)
        return False
    expires = strategy is not None and strategy.requirements.expires_units
    if gates and not (flow.writer_backpressure_is_contract                                   # (d)
                      or retention.frees_without_read(learner_read)
                      or (retention.has_victim_rule and expires)):
        return False
    target = getattr(flow, "target", None)
    if granularity == "slot" and not retention.retains and flow.bounds_replay_ratio \
            and target is not None and target > 1:                                   # (g)
        return False
    if granularity == "slot" and flow.bounds_replay_ratio and target is not None \
            and retention.max_slot_reads is not None and target > retention.max_slot_reads:
        return False
    if granularity == "slot" and retention.retains \
            and not (flow.bounds_replay_ratio or staleness_tolerant):                # (f)
        return False
    return True


@pytest.mark.parametrize("staleness_tolerant", [False, True])
@pytest.mark.parametrize("learner_read", sorted(READ_MODES))
@pytest.mark.parametrize("granularity", ["window", "slot"])
def test_composition_check_matches_the_rules_over_every_builtin_pairing(
        learner_read, granularity, staleness_tolerant):
    seen_illegal = seen_legal = 0
    for strategy, retention, flow in itertools.product(_STRATEGIES, _RETENTIONS, _FLOWS):
        replay_rules = ReplayRules(retention=retention, flow=flow)
        legal = _expected_legal(strategy, retention, flow, learner_read, granularity, staleness_tolerant)
        kwargs = dict(strategy=strategy, replay_rules=replay_rules, learner_read=learner_read,
                      consumer_granularity=granularity, staleness_tolerant=staleness_tolerant)
        if legal:
            check_composition(**kwargs)
            seen_legal += 1
        else:
            with pytest.raises(ValueError, match="buffer composition"):
                check_composition(**kwargs)
            seen_illegal += 1
    assert seen_legal and seen_illegal        # the product exercises both outcomes


def test_composition_errors_name_both_sides():
    with pytest.raises(ValueError, match="UniformWindows.*FreeAfterUse"):
        check_composition(strategy=sampling.UniformWindows(), replay_rules=ReplayRules(),
                          learner_read=ZERO_COPY, consumer_granularity="window")
    with pytest.raises(ValueError, match="MinFreshFraction.*wedges"):
        check_composition(strategy=None, replay_rules=ReplayRules(flow=MinFreshFraction(0.5)),
                          learner_read=ZERO_COPY, consumer_granularity="slot")
    assert isinstance(ReplayRules.from_config({"retention": "KeepUntilStale(max_version_gap=1)"}).retention,
                      KeepUntilStale)                                   # the call form is legal
    with pytest.raises(ValueError, match="KeepUntilStale.*legal_reads"):
        check_composition(strategy=None, replay_rules=ReplayRules(retention=KeepUntilStale(1)),
                          learner_read=ZERO_COPY, consumer_granularity="slot")
    with pytest.raises(ValueError, match="UniformReplay.*'window'"):
        check_composition(strategy=sampling.UniformReplay(), replay_rules=ReplayRules(retention=RecycleOldest()),
                          learner_read=ZERO_COPY, consumer_granularity="window")


def test_algorithms_run_the_check_at_construction():
    # PPO: whole-horizon consumer over a buffer whose flow control gates the
    # learner with nothing to release it -> refused before any rollout.
    from tests.fixtures import make_off_policy, make_ppo
    with pytest.raises(ValueError, match="single-process SlotBuffer.*MinFreshFraction"):
        make_ppo(4, 2, replay={"flow_control": {"type": "MinFreshFraction", "fraction": 0.5}})
    # Off-policy: the default UniformWindows needs a retained pool.
    with pytest.raises(ValueError, match="needs_retained_pool"):
        make_off_policy(4, 2, replay={"retention": "FreeAfterUse"})


# ── third-party plugins by dotted path, end to end ─────────────────────────

def _specs():
    return [TensorSpec("obs", (2,)), TensorSpec("action", (1,)), TensorSpec("reward", ()),
            TensorSpec("done", (), dtype="bool"), TensorSpec("terminated", (), dtype="bool"),
            TensorSpec("truncated", (), dtype="bool")]


def _fill_round(buf, version):
    h = buf.begin_rollout(policy_version=version)
    for t in range(T):
        buf.add_timestep(h, obs=torch.full((N, 2), float(version * 10 + t)), action=torch.zeros(N, 1),
                         reward=torch.zeros(N), done=torch.zeros(N, dtype=torch.bool),
                         terminated=torch.zeros(N, dtype=torch.bool), truncated=torch.zeros(N, dtype=torch.bool))
    buf.end_rollout(h)


def test_toy_plugins_resolve_by_dotted_path_and_run_the_buffer():
    from dex_rl.utils.imports import import_class
    from tests import toy_plugins
    assert import_class("tests.toy_plugins.ToyRetention", expected_base=Retention) is toy_plugins.ToyRetention

    # A window learner: the toy strategy and flow control over the ring.
    ring = ReplayRules.from_config({
        "retention": "RecycleOldest",
        "flow_control": {"type": "tests.toy_plugins.ToyFlow", "max_ahead": 3 * N * T},
    })
    strategy = build_strategy({"type": "tests.toy_plugins.ToyStrategy", "newest": N}, granularity="window")
    assert isinstance(ring.flow, toy_plugins.ToyFlow)
    check_composition(strategy=strategy, replay_rules=ring, learner_read=ZERO_COPY, consumer_granularity="window")
    buf = SlotBuffer(T, N, capacity_slots=4 * N, min_complete_slots=N, replay_rules=ring)
    buf.create_from_specs(_specs())
    with pytest.raises(ValueError, match="single-process SlotBuffer.*ToyFlow"):
        buf.check_composition(strategy, "window", min_draw_span=2)
    # Pacing remains a shared-table capability for independently scheduled hosts.
    buf.table.bind_strategy(strategy)
    for v in range(3):
        _fill_round(buf, v)
    with pytest.raises(NotEnoughUnits):                          # ToyFlow: three rounds ahead is the cap
        buf.begin_rollout(policy_version=3)
    batch = draw_nstep(buf, 64, strategy=strategy, n_step=1, next_keys=["obs"])
    assert (batch["obs"][:, 0] // 10 == 2).all()                # ToyStrategy: anchors from the newest round

    # A whole-horizon learner: the toy retention decides residency at consume.
    stale = ReplayRules.from_config({"retention": {"type": "tests.toy_plugins.ToyRetention", "versions_behind": 1}})
    assert isinstance(stale.retention, toy_plugins.ToyRetention)
    with pytest.raises(ValueError, match="never consumes"):     # consume-driven: not for a window learner
        check_composition(strategy=strategy, replay_rules=stale, learner_read=ZERO_COPY, consumer_granularity="window")
    buf2 = SlotBuffer(T, N, capacity_slots=4 * N, replay_rules=stale)
    buf2.create_from_specs(_specs())
    buf2.check_composition(sampling.LeastTrainedFirst(), "slot", staleness_tolerant=True)
    for v in range(3):
        _fill_round(buf2, v)
    with buf2.acquire() as b:
        assert b.data["_version"].unique().tolist() == [0]      # least-trained, oldest first
    assert buf2.metadata().complete.sum() == N                   # rounds 0 and 1 freed as stale, 2 kept
    _fill_round(buf2, 3)


def test_toy_strategy_is_refused_where_its_declarations_say_so():
    strategy = build_strategy({"type": "tests.toy_plugins.ToyStrategy", "newest": 1}, granularity="window")
    with pytest.raises(ValueError, match="ToyStrategy.*needs_retained_pool"):
        check_composition(strategy=strategy, replay_rules=ReplayRules(), learner_read=ZERO_COPY,
                          consumer_granularity="window")
    with pytest.raises(ValueError, match="granularity"):
        build_strategy({"type": "tests.toy_plugins.ToyStrategy", "newest": 1}, granularity="slot")


# ── KeepKUses: the escape hatch under claim pressure ───────────────────────

def test_keep_k_uses_does_not_wedge_the_writer_under_zero_copy():
    # Pool of 2 rounds, k=3: nothing frees at consume for a long time, so a
    # third claim must recycle the oldest READ, UNLEASED round (natural
    # victim rule) — never wait on a leased one, never take an unread one.
    replay_rules = ReplayRules(retention=KeepKUses(k=3))
    check_composition(strategy=sampling.LeastTrainedFirst(), replay_rules=replay_rules,
                      learner_read=ZERO_COPY, consumer_granularity="slot",
                      staleness_tolerant=True)
    buf = SlotBuffer(T, N, capacity_slots=2 * N, replay_rules=replay_rules)
    buf.create_from_specs(_specs())
    _fill_round(buf, 0)
    _fill_round(buf, 1)
    with pytest.raises(NotEnoughUnits):                 # both rounds unread: nothing to sacrifice
        buf.begin_rollout(policy_version=2)
    with buf.acquire() as b:                            # round 0 (oldest) read once, leased
        assert b.data["_version"].unique().tolist() == [0]
        with pytest.raises(NotEnoughUnits):             # leased -> the claim waits, never evicts it
            buf.begin_rollout(policy_version=2)
    assert buf.metadata().complete.sum() == 2 * N       # k=3 not reached: nothing freed
    _fill_round(buf, 2)                                 # recycles round 0: read, unleased, oldest
    assert sorted(buf.metadata().version[buf.metadata().complete].tolist()) == [1] * N + [2] * N


def test_keep_k_uses_waits_instead_of_evicting_under_writer_backpressure():
    from dex_rl.buffers.slot_table import SlotTable
    tab = SlotTable(4, horizon=T, round_slots=2, learner_read=ZERO_COPY,
                    replay_rules=ReplayRules(retention=KeepKUses(k=5),
                                      flow=ReplayRatio(target=1.0, tolerance_rounds=1)))
    for b in (0, 1):
        tab.claim(np.arange(2 * b, 2 * b + 2), b)
        tab.complete(np.arange(2 * b, 2 * b + 2))
    tab.account_draw(np.arange(4), T)                   # read once each; unleased
    with pytest.raises(NotEnoughUnits, match="recycled"):
        tab.claimable_block(2)                          # back-pressure is the contract: wait


# ── bare names: shipped built-ins are selectable without an import path ────

def test_builtins_resolve_by_bare_name_and_unknown_names_list_the_registry():
    from dex_rl.core.planner import EpochPermutation, MinibatchPlanner, build_planner
    from dex_rl.core.plugin import registered_builtins
    assert set(registered_builtins(Retention)) == {"FreeAfterUse", "KeepKUses", "KeepUntilStale", "RecycleOldest"}
    assert set(registered_builtins(FlowControl)) == {"NoFlowControl", "ReplayRatio", "MinFreshFraction"}
    assert {"UniformWindows", "OldestFirst", "LeastTrainedFirst", "VersionWindow"} <= set(registered_builtins(ReplaySampler))
    replay_rules = ReplayRules.from_config({"retention": "RecycleOldest", "sampling": "UniformWindows",
                                     "flow_control": {"type": "ReplayRatio", "target": 1.0, "tolerance_rounds": 1}})
    assert isinstance(replay_rules.retention, RecycleOldest) and isinstance(replay_rules.flow, ReplayRatio)
    assert isinstance(build_strategy("OldestFirst", granularity="slot"), sampling.OldestFirst)
    assert isinstance(build_strategy("UniformWindows", granularity="window"),
                      sampling.UniformWindows)
    assert isinstance(build_planner("EpochPermutation", shuffle=True), EpochPermutation)
    with pytest.raises(ValueError, match=r"not a registered Retention.*FreeAfterUse"):
        ReplayRules.from_config({"retention": "FreeAfterUsage"})
    with pytest.raises(ValueError, match="not a registered MinibatchPlanner"):
        build_planner("Stratified", shuffle=True)
    # A third-party class is still named by its dotted path, never registered.
    assert "ToyRetention" not in registered_builtins(Retention)
    assert issubclass(type(build_planner("VersionStratifiedBatchSampler", shuffle=True)), MinibatchPlanner)


def test_two_builtins_sharing_a_bare_name_fail_at_definition():
    from dex_rl.core.plugin import register_builtin
    class FreeAfterUse(Retention):                         # noqa: F811 — the collision is the point
        retains = False
        has_victim_rule = False
        legal_reads = READ_MODES
        frees_at_consume = True
        frees_on_draw = False

        def frees(self, slots, table):
            return slots
    FreeAfterUse.__module__ = "dex_rl.buffers.elsewhere"    # pretend it shipped inside dex_rl
    with pytest.raises(TypeError, match="share the bare name 'FreeAfterUse'"):
        register_builtin(FreeAfterUse, Retention)


def test_epoch_permutation_takes_shuffle_from_shuffle_data():
    from dex_rl.core.planner import build_planner
    assert build_planner("EpochPermutation", shuffle=False).shuffle is False
    assert build_planner({"type": "EpochPermutation", "shuffle": True}, shuffle=True).shuffle is True
    with pytest.raises(ValueError, match="disagrees with algo_cfg.shuffle_data"):
        build_planner({"type": "EpochPermutation", "shuffle": True}, shuffle=False)


def test_oldest_first_is_the_whole_horizon_default_under_free_after_use():
    from dex_rl.algos.ppo import PPO
    with pytest.raises(ValueError, match="REPLAY_DEFAULTS"):   # the sampler has one owner: the algorithm table
        build_strategy(None, granularity="slot")
    strategy = build_strategy(PPO.resolve_replay_config(None)["sampling"], granularity="slot")
    assert isinstance(strategy, sampling.OldestFirst)
    buf = SlotBuffer(T, N)                                # FreeAfterUse
    buf.create_from_specs(_specs())
    buf.check_composition(strategy, "slot")
    _fill_round(buf, 5)
    with buf.acquire() as b:
        assert b.data["_version"].unique().tolist() == [5]
    _fill_round(buf, 6)                                    # freed -> the next round is the only one
    with buf.acquire() as b:
        assert b.data["_version"].unique().tolist() == [6]
    with pytest.raises(ValueError, match="LeastTrainedFirst.*needs_retained_pool"):
        SlotBuffer(T, N).check_composition(sampling.LeastTrainedFirst(), "slot")


def test_fifo_over_a_retained_pool_livelocks_on_one_round_and_is_now_refused():
    # OldestFirst + RecycleOldest + NoFlowControl: nothing frees
    # at consume, so the oldest complete round stays complete and FIFO
    # re-selects it every acquire while fresh rounds pile up unread — the
    # learner runs at replay speed on one stale round. Reproduced here by
    # forcing the strategy past the check, then the check is asserted.
    buf = SlotBuffer(T, N, capacity_slots=3 * N, replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs(_specs())
    buf._consumer_strategy = sampling.OldestFirst()                      # bypass: the pre-fix path
    for v in (0, 1, 2):
        _fill_round(buf, v)
    seen, gaps = [], []
    for _ in range(3):
        with buf.acquire() as b:
            seen.append(int(b.data["_version"][0, 0]))
            gaps.append(int(buf.metadata().version.max()) - seen[-1])
    assert seen == [0, 0, 0]                                             # the same round, three times
    assert buf.metadata().times_trained[:N].tolist() == [3] * N          # counters do advance …
    assert gaps == [2, 2, 2] and buf.metadata().times_trained[N:].sum() == 0   # … while newer rounds go unread
    with pytest.raises(ValueError, match="rotates_pool=False.*LeastTrainedFirst"):
        SlotBuffer(T, N, capacity_slots=3 * N, replay_rules=ReplayRules(retention=RecycleOldest())
                   ).check_composition(sampling.OldestFirst(), "slot", staleness_tolerant=True)


def test_least_trained_first_rotates_a_retained_pool():
    buf = SlotBuffer(T, N, capacity_slots=3 * N,
                     replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs(_specs())
    buf.check_composition(sampling.LeastTrainedFirst(), "slot", staleness_tolerant=True)
    for v in (0, 1, 2):
        _fill_round(buf, v)
    seen = []
    for _ in range(3):
        with buf.acquire() as b:
            seen.append(int(b.data["_version"][0, 0]))
    assert seen == [0, 1, 2]                                             # every round once, oldest first
    assert buf.metadata().times_trained.tolist() == [1] * (3 * N)


def test_on_policy_over_a_retaining_policy_needs_a_replay_bound_or_a_tolerant_surrogate():
    from tests.fixtures import make_ppo
    retained = {"sampling": "LeastTrainedFirst", "retention": "RecycleOldest"}
    with pytest.raises(ValueError, match="ReplayRatio.*ppo_with_target"):
        make_ppo(4, 2, replay=retained)
    with pytest.raises(ValueError, match="single-process SlotBuffer.*ReplayRatio"):
        make_ppo(4, 2, replay={**retained, "flow_control": {"type": "ReplayRatio", "target": 1.0,
                                                         "tolerance_rounds": 1}})
    target = dict(policy_surrogate="ppo_with_target", target_tau=0.99, target_update_freq=1,
                  target_ratio_clip=1.0, surrogate_clip="standard")
    algo, _, _ = make_ppo(4, 2, replay=retained, **target)
    assert algo._use_target
    # The algorithm's own default under retention is LeastTrainedFirst, not FIFO.
    algo, _, _ = make_ppo(4, 2, replay={"retention": "RecycleOldest"}, **target)
    assert isinstance(algo.sampling, sampling.LeastTrainedFirst)
    algo, _, _ = make_ppo(4, 2)
    assert isinstance(algo.sampling, sampling.OldestFirst)


def test_copy_out_is_refused_on_the_single_process_buffer():
    with pytest.raises(ValueError, match="copy_out"):
        SlotBuffer(T, N, learner_read="copy_out")


# ── the shipped on-policy block: one round, stated without knowing num_envs ─

def test_on_policy_buffer_block_resolves_num_envs_to_one_round():
    # Shipped PPO/DAgger YAMLs write `capacity_slots: ${num_envs}`; the env count
    # arrives from the CLI, and resolve_env_info resolves the buffer block with
    # num_envs at the root exactly as it resolves ${obs_dim} in the graph.
    from dex_rl.algos.registry import assemble_buffer
    from dex_rl.config import TrainingRunConfig
    from dex_rl.utils.env import EnvInfo
    from tests.fixtures import make_policy_cfg

    exp = TrainingRunConfig(
        task="Isaac-Cartpole-Direct", num_envs=8, device="cpu", rollout_horizon=4,
        policy=make_policy_cfg(4, 1),
        algo_cfg={"replay": {"sampling": "OldestFirst", "retention": "FreeAfterUse",
                             "flow_control": "NoFlowControl"}},
        buffer={"capacity_slots": "${num_envs}", "batch_slots": "${num_envs}",
                "learner_read": "zero_copy"})
    exp.set_env_info(EnvInfo(obs_dim=4, action_dim=1, obs_space_shapes={"obs": (4,)})).resolve_env_info()
    assert exp.buffer["capacity_slots"] == 8 and exp.buffer["batch_slots"] == 8
    buf = assemble_buffer("ppo", exp=exp, device="cpu")
    assert isinstance(buf, SlotBuffer) and buf.n_slots == 8 and buf.batch_rounds == 1
    assert isinstance(buf.replay_rules.retention, FreeAfterUse) and isinstance(buf.replay_rules.flow, NoFlowControl)
    assert buf.learner_read == ZERO_COPY


def test_default_on_policy_assembly_refuses_a_batch_of_several_rounds():
    # default_train_loop completes one round per update, so batch_slots > num_envs
    # can never be acquired there; several rounds per batch is the shared host's.
    from dex_rl.algos.registry import assemble_buffer
    from dex_rl.config import TrainingRunConfig
    from dex_rl.utils.env import EnvInfo
    from tests.fixtures import make_policy_cfg

    exp = TrainingRunConfig(
        task="Isaac-Cartpole-Direct", num_envs=8, device="cpu", rollout_horizon=4,
        policy=make_policy_cfg(4, 1),
        algo_cfg={"replay": {"sampling": "OldestFirst", "retention": "FreeAfterUse",
                             "flow_control": "NoFlowControl"}},
        buffer={"capacity_slots": 16, "batch_slots": 16, "learner_read": "zero_copy"})
    exp.set_env_info(EnvInfo(obs_dim=4, action_dim=1, obs_space_shapes={"obs": (4,)})).resolve_env_info()
    with pytest.raises(ValueError, match="batch_slots=16 exceeds num_envs=8.*default_train_loop"):
        assemble_buffer("ppo", exp=exp, device="cpu")


# ── intake: min_complete_slots is the per-draw counterpart of batch_slots ──

def test_min_complete_slots_and_batch_slots_are_required_and_forbidden_by_granularity():
    from dex_rl.buffers.slot_buffer import split_buffer_block
    window, slot = sampling.UniformWindows(), sampling.OldestFirst()
    replay = ReplayRules(retention=RecycleOldest())
    with pytest.raises(ValueError, match="min_complete_slots is required"):
        SlotBuffer(T, N, capacity_slots=2 * N, replay_rules=replay).check_composition(window, "window")
    with pytest.raises(ValueError, match="batch_slots.*slot-granular"):
        SlotBuffer(T, N, capacity_slots=2 * N, batch_slots=N, min_complete_slots=N,
                   replay_rules=replay).check_composition(window, "window")
    with pytest.raises(ValueError, match="min_complete_slots.*whole-horizon"):
        SlotBuffer(T, N, min_complete_slots=1).check_composition(slot, "slot")
    with pytest.raises(ValueError, match="fewer than the 9 one sample spans"):
        SlotBuffer(T, N, capacity_slots=2 * N, min_complete_slots=1,
                   replay_rules=replay).check_composition(window, "window", min_draw_span=2 * T + 1)
    SlotBuffer(T, N, capacity_slots=2 * N, min_complete_slots=1, replay_rules=replay).check_composition(
        window, "window", min_draw_span=T)
    with pytest.raises(ValueError, match=r"min_complete_slots=0"):
        SlotBuffer(T, N, min_complete_slots=0)
    with pytest.raises(ValueError, match="algo_cfg.replay"):        # policy keys name their home
        split_buffer_block({"capacity_slots": 8, "retention": "RecycleOldest"})
    with pytest.raises(ValueError, match="unknown key"):
        split_buffer_block({"capacity_slots": 8, "bogus": 1})


def test_ready_to_draw_gates_the_learner_until_the_intake_threshold():
    buf = SlotBuffer(T, N, capacity_slots=3 * N, min_complete_slots=2 * N,
                     replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs(_specs())
    buf.check_composition(sampling.UniformWindows(), "window", min_draw_span=2)
    assert not buf.ready_to_draw()
    _fill_round(buf, 0)
    assert not buf.ready_to_draw() and buf.complete_slots == N
    _fill_round(buf, 1)
    assert buf.ready_to_draw()
    assert SlotBuffer(T, N).ready_to_draw()          # a whole-horizon consumer has no threshold


def test_off_policy_returns_early_until_ready_and_rejects_the_old_knob():
    from tests.fixtures import make_off_policy
    algo, _, buf = make_off_policy(4, 2, min_complete_slots=2 * 2)      # two rounds of 2 envs
    assert not buf.ready_to_draw()
    logs = algo.update()
    assert logs["warming_up"] == 1.0 and "q_loss" not in logs
    with pytest.raises(ValueError, match="moved to algo_cfg.replay.min_complete_slots"):
        make_off_policy(4, 2, warmup_transitions_in_algo_cfg=True)
    with pytest.raises(ValueError, match="replay_capacity has moved to buffer.capacity_slots"):
        make_off_policy(4, 2, replay_capacity_in_algo_cfg=True)


# ── a gate must never wait on a read it is itself preventing ───────────────

def test_a_version_gate_over_never_evict_unread_wedged_and_dead_data_now_frees_it():
    # VersionWindow(gap=0) reads only the newest version. Rounds v0, v1 are
    # complete and unread — unread BECAUSE the gate excludes them. Pre-fix the
    # writer could recycle only READ blocks, i.e. the freshest one, and the
    # stale unread rounds pinned two thirds of the pool forever. Bound, the
    # strategy's selectable() marks them dead and the oldest dead block goes first.
    from dex_rl.buffers.slot_table import SlotTable
    gate = sampling.VersionWindow(max_version_gap=0)
    tab = SlotTable(3 * N, horizon=T, replay_rules=ReplayRules(retention=RecycleOldest()), round_slots=N)
    for r, v in enumerate((0, 1, 2)):
        slots = np.arange(r * N, (r + 1) * N)
        tab.claim(slots, v)
        tab.complete(slots)
    chosen = gate.select(tab.view(), N, np.random.default_rng(0))     # only v2 is selectable
    assert sorted(chosen.tolist()) == list(range(2 * N, 3 * N))
    tab.account_draw(chosen, T)
    assert tab.claimable_block(N) == 2                                   # pre-fix: recycles the FRESHEST
    tab.bind_strategy(gate)
    assert tab.claimable_block(N) == 0                                   # dead v0 goes first
    assert not tab.recyclable_blocks(N)[2] or tab.recyclable_blocks(N)[0]
    # And the pairing is legal: VersionWindow expires units and RecycleOldest has a victim rule.
    check_composition(strategy=gate, replay_rules=ReplayRules(retention=RecycleOldest()),
                      learner_read=ZERO_COPY, consumer_granularity="slot", staleness_tolerant=True)


def test_a_flow_gate_over_a_read_only_victim_rule_is_refused():
    # MinFreshFraction stops the learner while the pool is stale; KeepKUses
    # frees only at the k-th read or recycles READ blocks; nothing expires
    # units. The stale unread blocks are unread because of the gate, and
    # never-evict-unread stops the writer: 100% blocked, 100% idle.
    with pytest.raises(ValueError, match="wedges.*ReplayRatio.*copy_out.*VersionWindow"):
        check_composition(strategy=sampling.UniformWindows(),
                          replay_rules=ReplayRules(retention=RecycleOldest(), flow=MinFreshFraction(0.5)),
                          learner_read=ZERO_COPY, consumer_granularity="window")
    # ReplayRatio makes writer back-pressure the contract: legal.
    check_composition(strategy=sampling.UniformWindows(),
                      replay_rules=ReplayRules(retention=RecycleOldest(),
                                        flow=ReplayRatio(target=1.0, tolerance_rounds=1)),
                      learner_read=ZERO_COPY, consumer_granularity="window")
    # The same gate over KeepKUses is refused one rule earlier: it never frees under a per-draw learner.
    with pytest.raises(ValueError, match="never consumes"):
        check_composition(strategy=sampling.UniformWindows(),
                          replay_rules=ReplayRules(retention=KeepKUses(k=2), flow=MinFreshFraction(0.5)),
                          learner_read=ZERO_COPY, consumer_granularity="window")
    assert RecycleOldest().frees_without_read("copy_out") and not RecycleOldest().frees_without_read("zero_copy")


# ── replayed rows contribute to the loss, never to statistics ──────────────

def _drive_one_rollout(algo, seed=0):
    from tests.helpers import end_rollout, rollout_step
    g = torch.Generator().manual_seed(seed)
    obs = {"obs": torch.randn(algo.num_envs, 4, generator=g)}
    for _ in range(algo.buffer.T):
        rollout_step(algo, obs, torch.randn(algo.num_envs, generator=g),
                     torch.zeros(algo.num_envs, dtype=torch.bool))
        obs = {"obs": torch.randn(algo.num_envs, 4, generator=g)}
    end_rollout(algo, obs)


def test_a_round_read_twice_advances_every_normalizer_exactly_once():
    from tests.fixtures import make_ppo
    replay = {"sampling": "LeastTrainedFirst", "retention": {"type": "KeepKUses", "k": 2}}
    algo, policy, buf = make_ppo(4, 2, num_envs=3, horizon=4, replay=replay,
                                 normalize_obs=True, normalize_value=True,
                                 policy_surrogate="ppo_with_target", target_tau=1.0,
                                 target_update_freq=1, target_ratio_clip=1.0, surrogate_clip="standard")
    _drive_one_rollout(algo)
    obs0 = float(policy.obs_normalizer.norms["obs"].count)
    val0 = float(algo.value_normalizer.count)
    algo.update()                                              # first read: every row fresh
    obs_count = float(policy.obs_normalizer.norms["obs"].count)
    val_count = float(algo.value_normalizer.count)
    assert obs_count == obs0 + 12.0 and val_count == val0 + 24.0    # T*N rows; values + returns
    assert buf.metadata().times_trained.tolist() == [1, 1, 1]  # kept: k=2
    weights_before = [p.detach().clone() for p in policy.parameters()]
    algo.update()                                              # second read of the SAME round
    assert float(policy.obs_normalizer.norms["obs"].count) == obs_count
    assert float(algo.value_normalizer.count) == val_count
    assert any(not torch.equal(a, b) for a, b in zip(weights_before, policy.parameters()))  # it still trained
    assert buf.metadata().complete.sum() == 0                  # k-th read freed the round


def test_fresh_row_masking_is_byte_identical_under_free_after_use():
    # Every acquired row is fresh under FreeAfterUse, so the mask must change
    # nothing: the same seeded update with the mask forced on (as a retaining
    # rule has it) gives the gated path's weights and statistics exactly.
    from tests.fixtures import make_ppo

    def run(force_mask: bool):
        torch.manual_seed(1)
        algo, policy, _ = make_ppo(4, 2, num_envs=3, horizon=4, normalize_obs=True,
                                   normalize_value=True, shuffle_data=True)
        assert algo._replay_retains is False                       # FreeAfterUse, recorded at bind
        algo._replay_retains = force_mask
        _drive_one_rollout(algo, seed=3)
        torch.manual_seed(2)
        algo.update()
        return ([p.detach().clone() for p in policy.parameters()],
                policy.obs_normalizer.norms["obs"].mean.clone(), algo.value_normalizer.mean.clone())

    a, b = run(True), run(False)
    assert all(torch.equal(x, y) for x, y in zip(a[0], b[0]))
    assert torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])


def test_a_non_retaining_rule_never_materializes_the_fresh_mask(monkeypatch):
    # FreeAfterUse reads no row twice, so the algorithm hands None to every
    # mask consumer (obs / value / critic normalizers, RND) and the mask
    # function is never reached; a retaining rule reaches it on the first update.
    from test_ppo_rnd import _expl_cfg, _fill_rollout, _make_algo

    import dex_rl.core.algorithm as core_algorithm
    from tests.fixtures import make_ppo

    def unreachable(batch):
        raise AssertionError("fresh_rows reached under a non-retaining rule")
    monkeypatch.setattr(core_algorithm, "fresh_rows", unreachable)

    algo, _, _ = make_ppo(4, 2, num_envs=3, horizon=4, normalize_obs=True, normalize_value=True)
    _drive_one_rollout(algo)
    algo.update()
    with_critic_and_rnd = _make_algo(_expl_cfg(), critic=True)
    _fill_rollout(with_critic_and_rnd, seed=0, critic=True)
    with_critic_and_rnd.update()

    replay = {"sampling": "LeastTrainedFirst", "retention": {"type": "KeepKUses", "k": 2}}
    retained, _, _ = make_ppo(4, 2, num_envs=3, horizon=4, replay=replay,
                              normalize_obs=True, normalize_value=True,
                              policy_surrogate="ppo_with_target", target_tau=1.0,
                              target_update_freq=1, target_ratio_clip=1.0, surrogate_clip="standard")
    assert retained._replay_retains is True
    _drive_one_rollout(retained)
    with pytest.raises(AssertionError, match="non-retaining"):
        retained.update()


def test_rnd_scores_a_replayed_round_without_advancing_its_statistics():
    from test_ppo_rnd import _expl_cfg, _fill_rollout, _make_algo

    from dex_rl.core.buffer import fresh_rows
    algo = _make_algo(_expl_cfg())
    _fill_rollout(algo, seed=0)
    data = dict(algo.buffer.peek().data)
    module = algo.exploration
    module.score_rollout(data)                                             # fresh: advances
    count = float(next(iter(module.obs_normalizer.norms.values())).count)
    assert count > 0
    data["_times_trained"] = torch.ones_like(data["_times_trained"])       # the same round, replayed
    bonus, _ = module.score_rollout(data, fresh=fresh_rows(data))
    assert float(next(iter(module.obs_normalizer.norms.values())).count) == count
    assert bonus.shape == data["reward"].shape and torch.isfinite(bonus).all()


def test_boundary_fields_belong_to_the_round_and_survive_a_re_read():
    # terminal_value / terminal_done close a ROUND; a retained round is read
    # again and must carry them again. Freed rounds drop theirs.
    specs = _specs() + [TensorSpec("terminal_value", (), per_timestep=False)]
    buf = SlotBuffer(T, N, capacity_slots=2 * N, replay_rules=ReplayRules(retention=KeepKUses(k=2)))
    buf.create_from_specs(specs)
    for v in (0, 1):
        h = buf.begin_rollout(policy_version=v)
        for t in range(T):
            buf.add_timestep(h, obs=torch.zeros(N, 2), action=torch.zeros(N, 1), reward=torch.zeros(N),
                             done=torch.zeros(N, dtype=torch.bool), terminated=torch.zeros(N, dtype=torch.bool),
                             truncated=torch.zeros(N, dtype=torch.bool))
        buf.set_batch_tensor(h, "terminal_value", torch.full((N,), float(v)))
        buf.end_rollout(h)
    with buf.acquire() as b:                                   # LeastTrainedFirst: round 0
        assert b.data["terminal_value"].tolist() == [0.0] * N
    with buf.acquire() as b:                                   # round 1, its own boundary
        assert b.data["terminal_value"].tolist() == [1.0] * N
    with buf.acquire() as b:                                   # round 0 AGAIN, boundary intact
        assert b.data["terminal_value"].tolist() == [0.0] * N and b.data["_times_trained"][0, 0] == 1
    assert 0 not in buf._boundary and 1 in buf._boundary      # k=2 freed round 0 and its fields


# ── declare before storage, then bind against the backing's actual rules ──


def _ppo_without_buffer(replay, **extra_cfg):
    from dex_rl.algos.ppo import PPO
    from tests.fixtures import apply_lr_cfg, apply_norm_cfg, make_policy

    cfg = {"obs_shape": (4,), "action_shape": (2,), "num_envs": 2, "device": "cpu",
           "minibatch_size": 8, "num_epochs": 1, "replay": replay, **extra_cfg}
    overrides = {}
    num_updates = apply_lr_cfg(cfg, overrides)
    apply_norm_cfg(cfg, overrides)
    return PPO(make_policy(4, 2), None, cfg, num_updates=num_updates, rollout_horizon=T)


def test_algorithm_declares_without_storage_and_binds_to_resolved_rules():
    from dex_rl.algos.ppo import PPO
    from neural_blocks.utils.yaml_load import load_yaml

    # The shipped YAML states no replay key: PPO's REPLAY_DEFAULTS (top of ppo/algo.py) resolve it.
    shipped = PPO.resolve_replay_config(load_yaml("configs/ant/dex_rl_ppo_cfg.yaml")["algo_cfg"].get("replay"))
    assert shipped == {"retention": "FreeAfterUse", "flow_control": "NoFlowControl", "sampling": "OldestFirst"}
    algo = _ppo_without_buffer(shipped)
    assert algo.buffer is None and algo.sampling is None
    specs = algo.tensor_specs()
    assert {"obs", "action", "terminal_value"} <= {spec.name for spec in specs}
    buf = SlotBuffer(T, N)
    algo.bind_buffer(buf)
    assert algo.buffer is buf
    assert isinstance(algo.sampling, sampling.OldestFirst)
    assert buf.table.strategy is algo.sampling

    retained = SlotBuffer(T, N, replay_rules=ReplayRules(retention=RecycleOldest()))
    invalid = _ppo_without_buffer(shipped)
    with pytest.raises(ValueError, match="rotates_pool=False.*LeastTrainedFirst"):
        invalid.bind_buffer(retained)
    assert invalid.buffer is None

    tolerant = _ppo_without_buffer(
        {"retention": "RecycleOldest"}, policy_surrogate="ppo_with_target", target_tau=0.99,
        target_update_freq=1, target_ratio_clip=1.0, surrogate_clip="standard")
    tolerant.bind_buffer(retained)
    assert isinstance(tolerant.sampling, sampling.LeastTrainedFirst)
    assert retained.table.strategy is tolerant.sampling


def test_staleness_tolerance_is_derived_from_the_surrogate_not_a_key(capsys):
    from tests.fixtures import make_ppo
    retained = {"sampling": "LeastTrainedFirst", "retention": "RecycleOldest"}
    target = dict(policy_surrogate="ppo_with_target", target_tau=0.99, target_update_freq=1,
                  target_ratio_clip=1.0, surrogate_clip="standard")
    make_ppo(4, 2, replay=retained, **target)                  # tolerant surrogate: legal, announced
    assert "surrogate tolerates stale rounds" in capsys.readouterr().out
    with pytest.raises(ValueError, match="ReplayRatio.*ppo_with_target"):
        make_ppo(4, 2, replay=retained)                        # plain PPO: refused
    with pytest.raises(ValueError, match="rotates_pool=False"):  # FIFO still refused, rule (e)
        make_ppo(4, 2, replay={"sampling": "OldestFirst", "retention": "RecycleOldest"}, **target)
    with pytest.raises(ValueError, match="unknown key.*staleness_tolerant"):
        make_ppo(4, 2, replay={**retained, "staleness_tolerant": True})   # not a knob
    make_ppo(4, 2, **target)                                   # FreeAfterUse: nothing announced
    assert "surrogate tolerates" not in capsys.readouterr().out


# ── LeastTrainedFirst over a pool the learner outpaces ─────────────────────

def test_least_trained_first_takes_the_min_then_rotates_the_equals_in_claim_order():
    from dex_rl.buffers.slot_table import SlotTable
    tab = SlotTable(9 * N, horizon=T, replay_rules=ReplayRules(retention=RecycleOldest()), round_slots=N)
    for b in range(9):
        slots = np.arange(b * N, (b + 1) * N)
        tab.claim(slots, b)
        tab.complete(slots)
        if b != 8:
            for _ in range(5):
                tab.account_draw(slots, T)                     # blocks 0..7 read 5x; block 8 fresh
    rng = np.random.default_rng(0)
    pick = lambda: int(sampling.LeastTrainedFirst().select(tab.block_view(N), 1, rng)[0])  # noqa: E731
    assert pick() == 8                                           # the min-trained round
    for _ in range(5):
        assert pick() == 8                                       # re-read until it catches up …
        tab.account_draw(np.arange(8 * N, 9 * N), T)
    order = []
    for _ in range(9):                                           # … then all nine are equal: rotate
        b = pick()
        order.append(b)
        tab.account_draw(np.arange(b * N, (b + 1) * N), T)
    assert order == list(range(9))                               # oldest claim first, no fixation


def test_a_learner_that_outpaces_the_writer_re_reads_the_freshest_round_and_is_warned(capsys):
    # LeastTrainedFirst x RecycleOldest x NoFlowControl, learner ~3x the
    # writer. Each round is read three times while it is the least-trained one,
    # then a fresh round arrives and the cycle restarts — correct by definition,
    # and exactly what ReplayRatio exists to bound. The construction-time warning
    # names that remedy.
    from tests.fixtures import make_ppo
    target = dict(policy_surrogate="ppo_with_target", target_tau=0.99, target_update_freq=1,
                  target_ratio_clip=1.0, surrogate_clip="standard")
    make_ppo(4, 2, replay={"sampling": "LeastTrainedFirst", "retention": "RecycleOldest"}, **target)
    out = capsys.readouterr().out
    assert "nothing bounds the replay ratio" in out and "ReplayRatio" in out
    check_composition(strategy=sampling.LeastTrainedFirst(), replay_rules=ReplayRules(
        retention=RecycleOldest(), flow=ReplayRatio(target=1.0, tolerance_rounds=1)),
        learner_read=ZERO_COPY, consumer_granularity="slot", staleness_tolerant=True)
    assert "nothing bounds the replay ratio" not in capsys.readouterr().out
    # the cycle itself on the buffer: three resident rounds read thrice each, one fresh
    buf = SlotBuffer(T, N, capacity_slots=4 * N, replay_rules=ReplayRules(retention=RecycleOldest()))
    buf.create_from_specs(_specs())
    buf.check_composition(sampling.LeastTrainedFirst(), "slot", staleness_tolerant=True)
    for v in (0, 1, 2):
        _fill_round(buf, v)
        for _ in range(3):
            with buf.acquire() as b:
                assert b.data["_version"].unique().tolist() == [v]      # reads 0, 1, 2 on the freshest
    _fill_round(buf, 3)
    with buf.acquire() as b:
        assert b.data["_version"].unique().tolist() == [3] and int(b.data["_times_trained"][0, 0]) == 0


# ── three spellings of a plugin block ─────────────────────────────────────

def test_the_three_plugin_spellings_build_the_same_plugin_and_bad_calls_are_refused():
    from dex_rl.core.plugin import normalize_block
    forms = ["ReplayRatio(target=1, tolerance_rounds=1)",
             {"type": "ReplayRatio", "target": 1, "tolerance_rounds": 1}]
    built = [ReplayRules.from_config({"flow_control": f}).flow for f in forms]
    assert all(isinstance(b, ReplayRatio) and b.target == 1.0 and b.tolerance_rounds == 1 for b in built)
    assert isinstance(ReplayRules.from_config({"retention": "RecycleOldest"}).retention, RecycleOldest)
    assert normalize_block("KeepUntilStale(max_version_gap=1)", "x") == {"type": "KeepUntilStale", "max_version_gap": 1}
    assert normalize_block("Foo(a=1.5, b='s', c=True, d=None)", "x") == {"type": "Foo", "a": 1.5, "b": "s", "c": True, "d": None}
    # a dotted path still resolves a third-party class, in mapping form
    assert isinstance(ReplayRules.from_config(
        {"retention": {"type": "tests.toy_plugins.ToyRetention", "versions_behind": 1}}).retention.__class__.__name__, str)
    for bad, why in [("pkg.mod.Cls(k=1)", "dotted path"), ("KeepKUses(2)", "positional"),
                     ("KeepKUses(k=f(1))", "literal"), ("KeepKUses(k=[1])", "literal"),
                     ("KeepKUses(**kw)", "kwargs"), ("KeepKUses(k=", "parse")]:
        with pytest.raises(ValueError, match=why):
            normalize_block(bad, "algo_cfg.replay.retention")


# ── ReplayRatio must admit the first claim and then converge ───────────────

@pytest.mark.parametrize("target", [1, 2, 3, 5])
def test_replay_ratio_cold_start_admits_the_first_claim_and_converges(target):
    # ReplayRatio(target=3, tolerance_rounds=1) never admitted the
    # writer's first claim (debt 3 rounds > slack 1) and the pool stayed empty.
    # The seed phase admits the first ceil(target) rounds unconditionally; then
    # a greedy writer/learner pair over a retaining pool settles at the target.
    from dex_rl.buffers.slot_table import SlotTable
    flow = ReplayRatio(target=float(target), tolerance_rounds=1)   # slack stays pure steady-state slack
    rounds = max(4, target + 1)
    tab = SlotTable(rounds * N, horizon=T, replay_rules=ReplayRules(retention=RecycleOldest(), flow=flow),
                    round_slots=N)
    round_t = N * T
    # Seed phase: exactly ceil(target) rounds are admitted with nothing trained …
    for r in range(target):
        assert tab.writer_may_claim(round_t), f"seed claim {r} refused"
        slots = np.arange(r * N, (r + 1) * N)
        tab.claim(slots, r)
        tab.complete(slots)
    assert tab.counters.inserted == flow.seed_transitions(tab)
    assert not tab.writer_may_claim(round_t) or target == 1  # … then the ratio gate engages
    inserted_rounds, trained_rounds = target, 0
    for _ in range(400):                                     # greedy: claim when allowed, else train
        claimed = False
        if tab.writer_may_claim(round_t):
            try:
                b = tab.claimable_block(N)
            except NotEnoughUnits:
                b = None
            if b is not None:
                slots = np.arange(b * N, (b + 1) * N)
                tab.claim(slots, inserted_rounds)
                tab.complete(slots)
                inserted_rounds += 1
                claimed = True
        if not claimed:
            if not tab.learner_may_draw(round_t):
                pytest.fail(f"wedged at inserted={inserted_rounds} trained={trained_rounds}")
            tab.account_draw(np.arange(N), T)                # one round's worth of training
            trained_rounds += 1
    assert inserted_rounds > target and trained_rounds > 0
    assert abs(trained_rounds / inserted_rounds - target) <= target / inserted_rounds * 2 + 0.05


def test_replay_ratio_above_one_needs_a_retaining_retention_for_a_whole_horizon_learner():
    with pytest.raises(ValueError, match="trained/inserted can never exceed 1.*target: 1.0"):
        check_composition(strategy=sampling.OldestFirst(),
                          replay_rules=ReplayRules(flow=ReplayRatio(target=3.0, tolerance_rounds=3)),
                          learner_read=ZERO_COPY, consumer_granularity="slot")
    check_composition(strategy=sampling.OldestFirst(),
                      replay_rules=ReplayRules(flow=ReplayRatio(target=1.0, tolerance_rounds=1)),
                      learner_read=ZERO_COPY, consumer_granularity="slot")
    check_composition(strategy=sampling.LeastTrainedFirst(),
                      replay_rules=ReplayRules(retention=RecycleOldest(), flow=ReplayRatio(target=3.0, tolerance_rounds=3)),
                      learner_read=ZERO_COPY, consumer_granularity="slot")
    check_composition(strategy=sampling.UniformWindows(),
                      replay_rules=ReplayRules(retention=RecycleOldest(), flow=ReplayRatio(target=3.0, tolerance_rounds=3)),
                      learner_read=ZERO_COPY, consumer_granularity="window")


def test_a_consume_driven_retention_is_refused_for_a_window_learner_not_silently_recycle_oldest():
    # TD3 with KeepKUses(k=16) reproduced the shipped RecycleOldest run to every
    # printed digit: frees() runs only at consume, which a per-draw learner never
    # calls. Refused at construction, naming the fix and the follow-up.
    for retention, read in ((KeepKUses(k=2), ZERO_COPY), (KeepUntilStale(max_version_gap=1), "copy_out")):
        with pytest.raises(ValueError, match="never consumes.*RecycleOldest.*not yet implemented"):
            check_composition(strategy=sampling.UniformWindows(), replay_rules=ReplayRules(retention=retention),
                              learner_read=read, consumer_granularity="window")
    check_composition(strategy=sampling.UniformWindows(), replay_rules=ReplayRules(retention=RecycleOldest()),
                      learner_read=ZERO_COPY, consumer_granularity="window")       # residency by victim rule
    check_composition(strategy=sampling.LeastTrainedFirst(), replay_rules=ReplayRules(retention=KeepKUses(k=2)),
                      learner_read=ZERO_COPY, consumer_granularity="slot", staleness_tolerant=True)
    from tests.fixtures import make_off_policy
    with pytest.raises(ValueError, match="never consumes"):
        make_off_policy(4, 2, replay={"retention": {"type": "KeepKUses", "k": 2}})
