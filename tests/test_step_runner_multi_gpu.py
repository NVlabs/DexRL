"""The recorded gradient step under DDP (two CUDA devices, one process per GPU, NCCL).

Torch's recipe for a DDP whose backward is recorded in a CUDA graph -- the wrap built on a side
stream (``DistributedContext.wrap_ddp``), at least eleven warm-up iterations before the recording
(``WARMUPS_DISTRIBUTED``) -- with the reducer's collectives and the hand all-reduces (``log_alpha``,
the shared trunk) inside the graph. Pinned: on every rank the recorded TD3 step computes what the
eager one does, bit for bit; the ranks hold identical parameters afterwards (the all-reduces ran);
the SAC temperature, all-reduced by hand inside the recording, stays in lockstep across ranks; the
shipped ``compile_mode: default`` under DDP (refused while the image shipped torch 2.5.1) trains at
compile's noise floor against eager with the ranks in lockstep; RND's predictor step (its own DDP
wrap) and the ``reward_std`` merge's collectives record with the rest and match eager bit for bit;
the recurrent update (LSTM actor + LSTM critic, ``td3_lstm``) records with its DDP-wrapped policy
and critics and matches eager bit for bit; PPO's update (``ppo``: the policy step with the
DDP-wrapped policy, the asymmetric critic's step with its own wrap, the statistics steps;
``ppo_lstm``: the recurrent pair) records and matches eager bit for bit with the ranks in lockstep;
``ppo_cc`` adds ``compile_mode: default`` to the recording: the networks are compiled inside their
DDP wraps and the steps' forwards stay eager, so dynamo never traces
``DistributedDataParallel.forward`` -- no graph break -- and the update lands at compile's noise
floor against eager; ``td3_cc`` is the same arrangement on the off-policy update, with the critic
step's n-step reduction compiled as a function inside the recording; pure-BC DAgger (``dagger_bc``)
records with a policy wrap that declares its trainable set -- the value head frozen, DDP's static
graph in place of the per-iteration search for unused parameters, whose host-side used-map the last
warm-up refuses -- while its eager twin keeps the search; and a process that replayed graphs holding
NCCL collectives leaves ``destroy_process_group`` (the graphs are retired first,
``StepRunner.retire``) -- in dex-rl's order, ``algo.close()`` then ``DistributedContext.close()``,
and in dex-scale's (``td3_bare_destroy``), ``algo.close()`` then
``torch.distributed.destroy_process_group()`` with no synchronize of the host's own, which the
runner's retire covers (the recorded 4-GPU teacher hung there before it did).
"""

import os
import queue
import socket

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

WORLD = 2
OBS_DIM, ACTION_DIM, NUM_ENVS = 6, 3, 4
CAPTURABLE_ADAM = {"type": "torch.optim.Adam", "lr": 1e-3, "capturable": True, "fused": True}
TD3 = dict(
    policy_loss="td3",
    policy_delay=2,
    target={
        "tau": 0.05,
        "update_freq": 1,
        "reduction": "min",
        "policy_source": "lagged",
        "action_noise": None,
    },
)
SAC = dict(
    policy_loss="sac",
    policy_delay=1,
    entropy={
        "enabled": True,
        "tune": True,
        "init_alpha": 0.2,
        "target_entropy": None,
        "n_step_correction": "none",
        "alpha_max": None,
        "optimizer": dict(CAPTURABLE_ADAM),
    },
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _snapshot(params) -> list[np.ndarray]:
    """The parameters as host copies, compared tensor by tensor in the parent (a sum of parameters
    cannot establish equality). NumPy arrays, pickled by value: a tensor put on the queue travels
    through shared memory that goes with the worker, and the parent reads after the workers exit."""
    return [p.detach().cpu().numpy().copy() for p in params]


def _assert_same(
    a: list[np.ndarray], b: list[np.ndarray], what, *, rtol: float = 0.0, atol: float = 0.0
) -> None:
    """Every parameter tensor of ``a`` equals its counterpart in ``b``: bitwise (the default), or
    within the elementwise tolerance a compiled or NCCL-ordered case is documented to hold."""
    assert len(a) == len(b), (what, len(a), len(b))
    for i, (x, y) in enumerate(zip(a, b)):
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if rtol == 0.0 and atol == 0.0:
            assert torch.equal(x, y), (what, i, (x - y).abs().max().item())
        else:
            torch.testing.assert_close(
                x, y, rtol=rtol, atol=atol, msg=lambda m, w=what, i=i: f"{w} parameter {i}: {m}"
            )


def _trunk_ignored(algo) -> bool:
    """The shared trunk's parameters are left out of the policy's DDP reducer (its gradient is
    stepped and all-reduced by ``trunk_opt_step`` and must keep one address across the steps): none of
    them sits in the reducer's gradient buckets and every other trainable policy parameter does.
    Read off the reducer itself; ``parameters_to_ignore`` is only DDP's copy of the list it was asked."""
    trunk = [p for p in algo.policy.module.parameters() if id(p) in algo._trunk_param_ids]
    rest = [
        p
        for p in algo.policy.module.parameters()
        if id(p) not in algo._trunk_param_ids and p.requires_grad
    ]
    held = [
        p
        for bucket in algo.policy.reducer._get_zeros_like_grad_buckets()
        for p in bucket.parameters()
    ]
    return (
        bool(trunk)
        and not any(t is p for t in trunk for p in held)
        and all(any(r is p for p in held) for r in rest)
    )


def _worker(rank: int, port: int, tests_dir: str, case: str, results) -> None:
    import sys

    sys.path.insert(0, tests_dir)
    from fixtures import fill_replay, make_off_policy, make_recurrent_off_policy

    from dex_rl.utils.distributed import DistributedContext
    from dex_rl.utils.optim import tensorize_lr

    os.environ.update(
        {
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": str(WORLD),
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
        }
    )
    ctx = DistributedContext.from_env()
    device = str(ctx.device)
    algo_cfg = dict(TD3 if case.startswith("td3") else SAC)
    extra = {}
    if case == "td3_rnd":
        # RND under reward_std with the keep-mask at 1.0: the mask is all ones whatever the generator
        # draws, so the step does not depend on the RNG stream and the recorded step is comparable to
        # eager; the module's optimizer is under the recording's contract too.
        from test_off_policy_rnd import _expl_cfg

        rnd = _expl_cfg(obs_dim=OBS_DIM, mode="reward_std", update_proportion=1.0)
        rnd["optimizer"] = dict(CAPTURABLE_ADAM)
        extra = dict(exploration=rnd, obs_keys_shapes={"obs": (OBS_DIM,)})
    if "trunk" in case:  # detached or joint; either way out of the policy's reducer
        extra = dict(shared_trunk=case.endswith("detached"), trunk_optimizer=dict(CAPTURABLE_ADAM))

    def build(cuda_graph: bool, compile_mode=None):
        torch.manual_seed(0)  # one init on every rank
        if case == "td3_lstm":
            algo, _, buffer = make_recurrent_off_policy(
                OBS_DIM,
                ACTION_DIM,
                NUM_ENVS,
                device=device,
                batch_size=8,
                gradient_steps=1,
                capacity_per_env=128,
                cuda_graph=cuda_graph,
                compile_mode=compile_mode,
                q_optimizer=dict(CAPTURABLE_ADAM),
                optimizer=dict(CAPTURABLE_ADAM),
                dist_ctx=ctx,
                **algo_cfg,
            )
            rows = 128
        else:
            algo, _, buffer = make_off_policy(
                OBS_DIM,
                ACTION_DIM,
                NUM_ENVS,
                device=device,
                batch_size=64,
                gradient_steps=1,
                capacity_per_env=256,
                cuda_graph=cuda_graph,
                compile_mode=compile_mode,
                q_optimizer=dict(CAPTURABLE_ADAM),
                optimizer=dict(CAPTURABLE_ADAM),
                dist_ctx=ctx,
                **algo_cfg,
                **extra,
            )
            rows = 64
        # Each rank fills its ring with its own data (fill_replay seeds itself from ``seed``), so
        # the cross-rank checks below can only pass if the collectives ran.
        fill_replay(
            buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=rows, device=device, seed=1000 + rank
        )
        if not cuda_graph:
            for optimizer in algo.optimizers().values():  # the recorded twin's lr operand kind
                tensorize_lr(optimizer)
        return algo

    def build_ppo(cuda_graph: bool):
        from test_ppo_cuda_graph import _build, _fill

        # ppo_cc: the recorded twin also compiles; under DDP that means the networks compiled in
        # place inside their wraps (the eager twin stays uncompiled, the comparison at compile's
        # noise floor).
        compiled = {"compile_mode": "default"} if case == "ppo_cc" and cuda_graph else {}
        algo = _build(cuda_graph, device, lstm=case.endswith("lstm"), dist_ctx=ctx, **compiled)
        if not cuda_graph:
            for optimizer in algo.optimizers().values():
                tensorize_lr(optimizer)
        # Each rank collects its own rollouts (seeded per rank and update): the cross-rank
        # checks pass only if the reducers' all-reduces ran inside the recording.
        algo.fill = lambda update, _algo=algo: _fill(_algo, seed=1000 + 10 * rank + update)
        return algo

    def build_dagger(cuda_graph: bool):
        from test_ppo_cuda_graph import _build_dagger, _fill

        # Pure BC, no critic: no loss reaches the value head, so DDP has to be told -- eagerly by its
        # per-iteration search (a host-side used-map the last warm-up, under sync-debug, refuses), under
        # a recording by the declared trainable set and its static graph.
        algo = _build_dagger(cuda_graph, device, actor_coef=0.0, critic=False, dist_ctx=ctx)
        if not cuda_graph:
            for optimizer in algo.optimizers().values():
                tensorize_lr(optimizer)
        algo.fill = lambda update, _algo=algo: _fill(_algo, seed=1000 + 10 * rank + update)
        return algo

    out = {}
    try:
        if case.startswith("ppo") or case == "dagger_bc":
            build = build_dagger if case == "dagger_bc" else build_ppo
            import torch._dynamo.utils as dynamo_utils

            eager = build(False)
            dynamo_utils.counters.clear()  # the recorded twin's compile is what is counted
            recorded = build(True)
            for update in range(3):
                for algo in (eager, recorded):
                    algo.fill(update)
                    logs = algo.update()
            if case.startswith("ppo"):
                out["eager_critic"] = _snapshot(eager.critic.graph.parameters())
                out["recorded_critic"] = _snapshot(recorded.critic.graph.parameters())
            else:
                out["ddp"] = {
                    name: (algo.policy.find_unused_parameters, algo.policy.static_graph)
                    for name, algo in (("eager", eager), ("recorded", recorded))
                }
                out["value_head_frozen"] = not any(
                    p.requires_grad for p in recorded.policy.module._value_head.parameters()
                )
            out["eager_actor"], out["recorded_actor"] = (
                _snapshot(eager.policy.parameters()),
                _snapshot(recorded.policy.parameters()),
            )
            out["steps"] = sorted(
                n.rsplit(".", 1)[-1]
                for n, r in recorded.step_runner.mode.recorders.items()
                if r.captured
            )
            out["graphs"] = {
                n.rsplit(".", 1)[-1]: int(r.graph is not None)
                for n, r in recorded.step_runner.mode.recorders.items()
            }
            if case == "ppo_cc":
                from dex_rl.utils.distributed import unwrap_ddp

                out["graph_breaks"] = dict(dynamo_utils.counters["graph_break"])
                out["networks_compiled"] = (
                    unwrap_ddp(recorded.policy)._compiled_call_impl is not None
                    and recorded.critic.graph._compiled_call_impl is not None
                )
                out["steps_eager"] = (
                    recorded.policy_opt_step.forward == recorded.policy_opt_step._forward
                )
            out["finite"] = all(torch.isfinite(torch.tensor(float(v))) for v in logs.values())
            recorded.close()
            eager.close()
            ctx.close()  # the learner's order: no synchronize of its own
            out["closed"] = True
            results.put((rank, out))
            return
        # td3_compile: the shipped pairing (compile_mode default under DDP), once refused for
        # torch 2.5.1 -- compiled forwards against the eager twin, at compile's noise floor.
        # td3_cc: the recording with compile_mode -- the networks compiled inside their wraps and
        # the critic step's n-step reduction compiled as a function -- against the eager twin.
        eager, recorded = (
            build(False),
            (
                build(False, "default")
                if case == "td3_compile"
                else build(True, "default")
                if case == "td3_cc"
                else build(True)
            ),
        )
        if case == "td3_cc":
            from dex_rl.utils.distributed import unwrap_ddp

            out["reduction_compiled"] = hasattr(
                recorded.reduce_windows, "_torchdynamo_orig_callable"
            )
            out["networks_compiled"] = unwrap_ddp(recorded.policy)._compiled_call_impl is not None
            out["steps_eager"] = (
                recorded.critic_opt_step.forward == recorded.critic_opt_step._forward
            )
        if "trunk" in case and rank == 1:
            # DDP does not own the trunk, so its wrap-time broadcast skipped it: the algorithm's own
            # rank-0 sync before the first step has to bring this rank's trunk and lagged copy back.
            with torch.no_grad():
                for algo in (eager, recorded):
                    for p in (*algo._trunk.parameters(), *algo._target_trunk.parameters()):
                        p.add_(0.5)
        for update in range(5):
            for algo in (eager, recorded):
                torch.manual_seed(100 + update)  # same draw for both twins on this rank
                logs = algo.update()
        out["eager_critic"], out["recorded_critic"] = (
            _snapshot(eager.q_critic.parameters()),
            _snapshot(recorded.q_critic.parameters()),
        )
        out["eager_actor"], out["recorded_actor"] = (
            _snapshot(eager._actor_parameters()),
            _snapshot(recorded._actor_parameters()),
        )
        if "trunk" in case:
            out["eager_trunk"], out["recorded_trunk"] = (
                _snapshot(eager._trunk.parameters()),
                _snapshot(recorded._trunk.parameters()),
            )
            out["trunk_ignored"] = _trunk_ignored(recorded)
        if case == "td3_rnd":
            out["eager_rnd"] = _snapshot(eager.exploration.predictor.parameters())
            out["recorded_rnd"] = _snapshot(recorded.exploration.predictor.parameters())
            out["rnd_metrics"] = all(
                k in logs for k in ("rnd_predictor_loss", "rnd_reward_mean", "rnd_reward_std")
            )
        if algo_cfg["policy_loss"] == "sac":
            out["alpha"] = float(recorded.alpha)
            out["alpha_finite"] = bool(torch.isfinite(recorded.alpha))
        out["steps"] = (
            sorted(
                n.removeprefix("OffPolicy._")
                for n, r in recorded.step_runner.mode.recorders.items()
                if r.captured
            )
            if recorded.step_runner.records
            else []
        )
        out["finite"] = all(torch.isfinite(torch.tensor(float(v))) for v in logs.values())
        recorded.close()  # retires the graphs before the group goes
        eager.close()
        if case == "td3_bare_destroy":
            # dex-scale's learner: algo.close(), then the group destroyed by hand, never
            # DistributedContext.close() -- so retire itself must leave no device work in flight.
            torch.distributed.destroy_process_group()
        else:
            ctx.close()  # dex-rl's loop: synchronizes, then destroys
        out["closed"] = True
    except BaseException as exc:  # a crash must surface as a verdict, not a timeout
        import traceback

        out["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    results.put((rank, out))


def _wrap_worker(rank: int, port: int, results) -> None:
    """Build a module on ``cuda:<rank>`` whose device has a stream of its own current, with ``cuda:0``
    current on every rank, wrap it, and read the parameters on that stream right after the wrap
    without synchronizing; rank 0 holds its stream with a long kernel before writing its values, so
    the construction broadcast completes late."""
    import torch.nn as nn

    from dex_rl.utils.distributed import DistributedContext

    os.environ.update(
        {
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": str(WORLD),
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
        }
    )
    out = {}
    try:
        ctx = DistributedContext.from_env()
        device = torch.device(ctx.device)
        torch.distributed.all_reduce(torch.zeros(1, device=device))  # the communicator, set up once
        torch.cuda.synchronize(device)
        own = torch.cuda.Stream(device=device)
        torch.cuda.set_stream(own)  # the module device's current stream is its own ...
        torch.cuda.set_device(0)  # ... and the host's current device is cuda:0 on every rank
        module = nn.Linear(256, 256).to(device)
        with torch.cuda.device(device), torch.no_grad():
            assert torch.cuda.current_stream(device) == own
            if rank == 0:
                torch.cuda._sleep(16_000_000_000)  # several seconds: rank 0's values arrive late
            for p in module.parameters():
                p.fill_(float(rank + 1))
        wrapped = ctx.wrap_ddp(module)
        with torch.cuda.device(device), torch.no_grad():
            seen = [p.clone() for p in module.parameters()]  # on the module device's own stream
        torch.cuda.synchronize(device)
        out["after_wrap"] = _snapshot(seen)
        out["final"] = _snapshot(wrapped.module.parameters())
        out["current_device_after"] = torch.cuda.current_device()
        ctx.close()
    except BaseException as exc:  # a crash must surface as a verdict, not a timeout
        import traceback

        out["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    results.put((rank, out))


@pytest.mark.skipif(torch.cuda.device_count() < WORLD, reason="needs two CUDA devices")
def test_a_wrap_on_a_device_other_than_the_current_one_broadcasts_and_keeps_the_current_device():
    """``wrap_ddp`` on a module whose device is not the host's current device, with that device's
    current stream a stream of its own: the construction broadcast reaches every rank (rank 0's
    parameters everywhere, read on that stream right after the wrap and after a synchronize) and
    the current device is left as the caller set it. The wrap orders its waits on the module
    device's current stream; DDP's construction itself closes the windows a wrong target would
    open (its shape check blocks the host and copies through the legacy default stream), so this
    pins the arrangement rather than the target -- the target is read in the code."""
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_wrap_worker, args=(rank, port, results)) for rank in range(WORLD)]
    for p in procs:
        p.start()
    try:
        outs = _collect(procs, results, WORLD)
    finally:
        for p in procs:
            p.join(timeout=120)
            if p.is_alive():
                p.terminate()
                p.join(timeout=10)
    for rank, out in sorted(outs.items()):
        assert "error" not in out, f"rank {rank}: {out['error']}"
        assert out["current_device_after"] == 0, (rank, out["current_device_after"])
        for key in ("after_wrap", "final"):
            for t in map(torch.from_numpy, out[key]):
                assert torch.equal(t, torch.full_like(t, 1.0)), (rank, key, t.flatten()[:4])


def _collect(procs, results, expected: int) -> dict:
    outs = {}
    while len(outs) < expected:
        try:
            rank, out = results.get(timeout=5)
            outs[rank] = out
        except queue.Empty:
            dead = [(i, p.exitcode) for i, p in enumerate(procs) if p.exitcode not in (None, 0)]
            if dead:
                # A rank that raised reports before its peer dies in the collective it left hanging.
                reported = {r: o.get("error", "ok")[:600] for r, o in outs.items()}
                raise AssertionError(f"rank(s) died before reporting: {dead}; reported: {reported}")
    return outs


@pytest.mark.skipif(torch.cuda.device_count() < WORLD, reason="needs two CUDA devices")
@pytest.mark.parametrize(
    "case",
    [
        "td3",
        "td3_bare_destroy",
        "td3_trunk_joint",
        "td3_trunk_detached",
        "td3_rnd",
        "td3_compile",
        "td3_cc",
        "sac",
        "td3_lstm",
        "ppo",
        "ppo_lstm",
        "ppo_cc",
        "dagger_bc",
    ],
)
def test_the_recorded_step_matches_eager_on_every_rank_and_keeps_the_ranks_in_lockstep(case):
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    port = _free_port()
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    procs = [
        ctx.Process(target=_worker, args=(rank, port, tests_dir, case, results))
        for rank in range(WORLD)
    ]
    for p in procs:
        p.start()
    try:
        outs = _collect(procs, results, WORLD)
    finally:
        for p in procs:
            p.join(timeout=120)
            if p.is_alive():  # a rank left blocking in a collective after its peer failed
                p.terminate()
                p.join(timeout=10)
    for rank, out in sorted(outs.items()):
        assert "error" not in out, f"rank {rank}: {out['error']}"
        if "trunk" in case:  # joint or detached: out of the policy's reducer
            assert out["trunk_ignored"], (rank, out)
        assert out["closed"] and out["finite"], out
        if case in ("td3_compile", "td3_cc"):
            # Compiled forwards (td3_compile) or compiled networks inside a recording (td3_cc):
            # TF32 compile noise against eager, at the elementwise floor the single-process
            # compiled cases hold.
            for k in ("critic", "actor"):
                _assert_same(
                    out[f"recorded_{k}"], out[f"eager_{k}"], (rank, k), rtol=1e-4, atol=1e-3
                )
            if case == "td3_cc":
                assert (
                    out["reduction_compiled"] and out["networks_compiled"] and out["steps_eager"]
                ), (rank, out)
            continue
        if case.startswith("ppo") or case == "dagger_bc":
            if case == "dagger_bc":
                assert out["steps"] == ["_obs_stats_step", "_policy_step"], (rank, out["steps"])
                # (find_unused_parameters, static_graph) of each twin's DDP wrap
                assert out["ddp"] == {"eager": (True, False), "recorded": (False, True)}, (
                    rank,
                    out["ddp"],
                )
                assert out["value_head_frozen"], rank
            else:
                assert out["steps"] == [
                    "_critic_stats_step",
                    "_critic_step",
                    "_obs_stats_step",
                    "_policy_step",
                ], (rank, out["steps"])
            assert all(n == 1 for n in out["graphs"].values()), (rank, out["graphs"])
            if case == "ppo_cc":
                # Compiled inside the DDP wraps: no graph break, the networks compiled, the steps eager;
                # a compiled forward against an eager twin lands at compile's noise floor (TF32).
                assert out["graph_breaks"] == {}, (rank, out["graph_breaks"])
                assert out["networks_compiled"] and out["steps_eager"], (rank, out)
                for k in ("critic", "actor"):
                    _assert_same(
                        out[f"recorded_{k}"], out[f"eager_{k}"], (rank, k), rtol=1e-4, atol=1e-3
                    )
                continue
            # Bitwise on the host's torch 2.7; the CI image's torch 2.11 / NCCL 2.28.9 orders the captured
            # all-reduce differently from the eager one on the feed-forward case (one float ULP).
            for k in ("actor",) if case == "dagger_bc" else ("critic", "actor"):
                _assert_same(
                    out[f"recorded_{k}"], out[f"eager_{k}"], (rank, k), rtol=1e-6, atol=1e-6
                )
            continue
        expected = ["actor_step", "critic_step", "target_step"] + (
            ["trunk_step"] if "trunk" in case else []
        )
        assert out["steps"] == sorted(expected), (rank, out["steps"])
        if case.startswith("td3"):  # deterministic at the mode: bitwise
            _assert_same(out["recorded_critic"], out["eager_critic"], (rank, "critic"))
            _assert_same(out["recorded_actor"], out["eager_actor"], (rank, "actor"))
            if "trunk" in case:
                _assert_same(out["recorded_trunk"], out["eager_trunk"], (rank, "trunk"))
            if case == "td3_rnd":
                _assert_same(out["recorded_rnd"], out["eager_rnd"], (rank, "rnd"))
                assert out["rnd_metrics"], (rank, out)
        else:
            assert out["alpha_finite"], out
    # DDP kept the ranks together: identical parameters after five updates on different data
    # (the trunk by the algorithm's own rank-0 sync and hand all-reduce, rank 1's perturbed first).
    keys = ["recorded_actor", "eager_actor"]
    if case != "dagger_bc":
        keys += ["recorded_critic", "eager_critic"]
    if "trunk" in case:
        keys += ["recorded_trunk", "eager_trunk"]
    for key in keys:
        _assert_same(outs[0][key], outs[1][key], ("ranks", key))
    if case == "sac":
        assert outs[0]["alpha"] == outs[1]["alpha"], (
            "the temperature's hand all-reduce did not run inside the recording"
        )
    if case == "td3_rnd":
        _assert_same(outs[0]["recorded_rnd"], outs[1]["recorded_rnd"], ("ranks", "rnd"))
