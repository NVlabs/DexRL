"""``algo_cfg.compile_mode`` — the guards, and that absence changes nothing.

The setting is opt-in because whether it pays is a property of the operating
point rather than of the algorithm: the gradient step is host-bound at a small
batch and device-bound at a large one, and only the first has anything for a
compiled region to remove. Measured on the shadow-hand C51 SAC config (RTX 6000
Ada, single rank, best of 3): 6.60 ms -> 3.84 ms at ``batch_size`` 256, and
19.96 ms -> 19.25 ms at the 16384 that config ships.
"""
import signal

import pytest
import torch
from fixtures import fill_replay, make_off_policy, make_recurrent_off_policy

OBS_DIM, ACTION_DIM, NUM_ENVS = 6, 3, 4


# ---------------------------------------------------------------------------
# Absent, the feature does not exist
# ---------------------------------------------------------------------------

def test_absent_compile_mode_leaves_the_updates_eager():
    """No setting, no wrapper — every update's forward is the plain method.

    The same shape as ``test_separate_critic_is_untouched`` for the shared
    trunk: an opt-in knob has to be provably off-path when it is not set, or
    every number measured without it is in question.
    """
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS)
    assert algo.compile_mode is None and algo.step_runner.compile_mode is None
    for step in algo.optimizer_steps.values():
        assert step.forward == step._forward  # compile(fn) returned fn itself

    fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=32)
    assert "q_loss" in algo.update()


def test_an_update_forward_returns_what_its_step_consumes():
    """``OptimizerStep.forward`` -- what ``compile_mode`` compiles -- is context -> losses without
    the step: the loss, the logs and the declared diagnostics, detached (the critic's ``q_values``
    for ``compute_training_diagnostics``, the actor's ``log_prob_pi`` for the temperature's step),
    and nothing else of the context -- for the critic's and the actor's alike."""
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS)
    fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=32)
    batch = algo._sample()
    batch.update(algo.reduce_windows(batch))

    critic_loss, critic_logs, critic_out = algo.critic_opt_step.forward(batch)
    assert critic_loss.ndim == 0 and critic_loss.requires_grad
    assert "q_loss" in critic_logs
    assert set(critic_out) == {"q_values"} and critic_out["q_values"].grad_fn is None

    actor_loss, actor_logs, actor_out = algo.actor_opt_step.forward(batch)
    assert actor_loss.ndim == 0 and actor_loss.requires_grad
    assert "actor_loss" in actor_logs
    assert set(actor_out) == {"log_prob_pi"} and actor_out["log_prob_pi"].grad_fn is None


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

def test_an_unknown_compile_mode_raises():
    """Checked against torch's documented set at construction rather than left
    for ``torch.compile`` to reject on the first gradient step, which is after
    the simulator has booted."""
    with pytest.raises(ValueError, match="not a torch.compile mode"):
        make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS, compile_mode="fast")


def test_compiling_does_not_move_the_recurrent_losses():
    """The recurrent window under ``torch.compile``: Dynamo traces the LSTM block's stepped loop
    and the critic's unroll over members with the burn-in prefix, so the compiled halves must
    return eager's losses (TD3 at the mode, as the feed-forward test). The Dynamo cache is
    cleared first: the compiled step method is one code object across every algorithm in this
    process, and past its recompile limit Dynamo falls back to eager silently."""
    torch._dynamo.reset()

    def build(compile_mode):
        torch.manual_seed(0)
        algo, _, buffer = make_recurrent_off_policy(
            OBS_DIM,
            ACTION_DIM,
            NUM_ENVS,
            policy_loss="td3",
            compile_mode=compile_mode,
            batch_size=8,
            capacity_per_env=128,
            target={
                "tau": 0.05,
                "update_freq": 1,
                "reduction": "min",
                "policy_source": "lagged",
                "action_noise": None,
            },
        )
        fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=128)
        return algo

    def loss_of(algo, half):
        torch.manual_seed(11)
        with torch.no_grad():
            loss, _, _ = getattr(algo, half).forward(batch)
        return loss

    eager, control, compiled = build(None), build(None), build("default")
    torch.manual_seed(7)
    batch = eager._sample()
    batch.update(eager.reduce_windows(batch))
    for half in ("critic_opt_step", "actor_opt_step"):
        expected = loss_of(eager, half)
        torch.testing.assert_close(
            loss_of(control, half),
            expected,
            atol=0,
            rtol=0,
            msg=lambda m, half=half: (
                f"{half}: two eager recurrent algorithms from one seed disagree. {m}"
            ),
        )
        torch.testing.assert_close(
            loss_of(compiled, half),
            expected,
            atol=1e-5,
            rtol=1e-5,
            msg=lambda m, half=half: f"{half} moved under torch.compile on the recurrent path. {m}",
        )
    metrics = compiled.update()
    assert all(torch.isfinite(torch.as_tensor(float(v))) for v in metrics.values())


@pytest.mark.parametrize("detach", [True, False])
def test_a_shared_trunk_compiles(detach):
    """The trunk's gradient accumulates across the compiled critic and (when not detached) actor
    backward -- autograd accumulates into ``.grad`` outside either compiled region -- and its
    step-only update steps it once; the pairing used to be refused as untested."""
    algo, _, buffer = make_off_policy(
        OBS_DIM, ACTION_DIM, NUM_ENVS, shared_trunk=detach, compile_mode="default"
    )
    fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=32)
    before = [p.detach().clone() for p in algo._trunk.parameters()]
    metrics = algo.update()
    assert "trunk_grad_norm" in metrics and "q_loss" in metrics
    assert any(not torch.equal(b, a) for b, a in zip(before, algo._trunk.parameters()))


# ---------------------------------------------------------------------------
# Behaviour
# ---------------------------------------------------------------------------

def test_compiling_does_not_move_the_losses():
    """Two algorithms from one seed, one batch: compiling must not change the
    numbers. The wall-clock win is worth nothing if the objective moved with it.

    TD3 with target smoothing off, because ``torch.compile`` does not reproduce
    eager's RNG stream: dynamo functionalizes the draw, so a reparameterized
    sample under one seed differs between the two even though both are correct.
    Here the target action is a mode and the actor objective takes the mode too,
    so the whole context is a deterministic function of the batch and a
    difference means what it says. The eager-vs-eager control runs first —
    without it a failure cannot distinguish "compiling changed the numbers" from
    "the RNG advanced between the two calls".
    """
    def build(compile_mode):
        torch.manual_seed(0)
        algo, _, buffer = make_off_policy(
            OBS_DIM, ACTION_DIM, NUM_ENVS, policy_loss="td3",
            compile_mode=compile_mode,
            target={"tau": 0.05, "update_freq": 1, "reduction": "min",
                    "policy_source": "lagged", "action_noise": None})
        fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=32)
        return algo

    def loss_of(algo, half):
        torch.manual_seed(11)
        with torch.no_grad():
            loss, _, _ = getattr(algo, half).forward(batch)
        return loss

    eager, control, compiled = build(None), build(None), build("default")
    torch.manual_seed(7)
    batch = eager._sample()
    batch.update(eager.reduce_windows(batch))

    for half in ("critic_opt_step", "actor_opt_step"):
        # One reference value, two comparisons against it. `loss_of` reseeds, so
        # calling it twice would return the same number — but naming the
        # reference once says which value both claims are about.
        expected = loss_of(eager, half)
        torch.testing.assert_close(
            loss_of(control, half), expected, atol=0, rtol=0,
            msg=lambda m, half=half: (
                f"{half}: two eager algorithms from one seed disagree, so the "
                f"comparison below cannot attribute a difference to compiling. {m}"))
        torch.testing.assert_close(
            loss_of(compiled, half), expected, atol=1e-5, rtol=1e-5,
            msg=lambda m, half=half: f"{half} moved under torch.compile. {m}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cudagraph trees are CUDA-only")
def test_cudagraph_trees_survive_the_update_split_into_steps():
    """``compile_mode: reduce-overhead`` runs each step's forwards and backwards as cudagraph-tree
    replays, and the steps of one gradient step share those buffers: the actor's backward
    accumulates into the critic's gradients, which the critic's compiled backward wrote. A step
    boundary declared between the steps hands the tree those buffers and torch raises on the
    next access (the smoke's reduce-overhead arm died on its first step). The schedule's
    ``step_runner.run_gradient_step()`` block declares the boundary once per gradient step, so three updates
    run and read their metrics."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    algo, _, buffer = make_off_policy(
        OBS_DIM,
        ACTION_DIM,
        NUM_ENVS,
        device="cuda",
        batch_size=64,
        gradient_steps=2,
        capacity_per_env=256,
        compile_mode="reduce-overhead",
    )
    fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=64, device="cuda")
    for _ in range(3):
        metrics = algo.update()
    assert "q_loss" in metrics and "actor_loss" in metrics
    assert all(torch.isfinite(torch.as_tensor(float(v))) for v in metrics.values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cudagraph trees are CUDA-only")
def test_the_fused_steps_under_cudagraph_trees_survive_the_gradient_step_boundary():
    """The same split under the device-side protocol: fused + capturable Adam on every optimizer,
    ``compile_mode: reduce-overhead`` and no recording. The protocol used to zero the gradients
    in place, as a recording must -- and the gradients a compiled backward hands over are the
    tree's replay outputs, so the second gradient step's zero touched an overwritten output and
    torch raised when gradients outlived the compiled step. The zeroing follows the mode
    now: three updates of TD3 at the mode run and report finite norms."""
    from dex_rl.core.optimizer_step import DeviceSideStep

    torch._dynamo.reset()
    torch.manual_seed(0)
    fused = {"type": "torch.optim.Adam", "lr": 3e-4, "capturable": True, "fused": True}
    algo, _, buffer = make_off_policy(
        OBS_DIM,
        ACTION_DIM,
        NUM_ENVS,
        device="cuda",
        batch_size=64,
        gradient_steps=2,
        capacity_per_env=256,
        policy_loss="td3",
        compile_mode="reduce-overhead",
        optimizer=dict(fused),
        q_optimizer=dict(fused),
    )
    assert (
        type(algo.critic_opt_step.protocol) is DeviceSideStep
        and not algo.step_runner.keeps_gradients
    )
    fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=64, device="cuda")
    for _ in range(3):
        metrics = algo.update()
    assert "q_loss" in metrics and "actor_loss" in metrics
    assert all(torch.isfinite(torch.as_tensor(float(v))) for v in metrics.values())
    assert float(metrics["critic_grad_skipped"]) == 0 and float(metrics["actor_grad_skipped"]) == 0


def test_a_compiled_update_runs_end_to_end():
    """The compiled halves have to survive the whole step, not just a forward:
    the losses they return are what ``backward_step`` differentiates."""
    algo, _, buffer = make_off_policy(OBS_DIM, ACTION_DIM, NUM_ENVS,
                                      compile_mode="default")
    fill_replay(buffer, NUM_ENVS, OBS_DIM, ACTION_DIM, rows=32)
    metrics = algo.update()
    assert "q_loss" in metrics and "actor_loss" in metrics
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())


def _distributed_compile_worker(rank: int, world_size: int, init_file: str,
                                out_path: str) -> None:
    """2-rank gloo worker: a compiled OffPolicy constructs under DDP."""
    import os

    torch.set_num_threads(1)                            # two ranks on one host: no thread pools to collide

    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}",
                            rank=rank, world_size=world_size)
    from dex_rl.utils.distributed import DistributedContext

    ctx = DistributedContext(device="cpu", local_rank=0,
                             global_rank=rank, world_size=world_size)
    try:
        make_off_policy(8, 2, 4, compile_mode="default", dist_ctx=ctx)
        verdict = "constructed"
    except ValueError as e:
        verdict = f"raised: {e}"
    if rank == 0:
        with open(out_path, "w") as f:
            f.write(verdict)
    dist.barrier()
    dist.destroy_process_group()


def test_compile_mode_constructs_on_a_distributed_run():
    """compile_mode + DDP-wrapped critics was refused while production shipped torch 2.5.1,
    where Dynamo's DDPOptimizer partitioned the compiled critic loss at bucket boundaries and
    dropped the critic forward's ``value`` key. The image pins a torch where the pairing
    trains right (measured on 2.7 and 2.11; ``tests/test_step_runner_multi_gpu.py`` compiles TD3
    under DDP against its eager twin), so construction goes through; the cudagraph-tree modes stay refused under DDP
    (``StepRunner``).
    """
    import multiprocessing as mp
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "rendezvous")
        out_path = os.path.join(tmp, "verdict.txt")
        procs = [mp.get_context("spawn").Process(
            target=_distributed_compile_worker,
            args=(rank, 2, init_file, out_path)) for rank in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=300)
        if not os.path.exists(out_path) and all(p.exitcode == -signal.SIGSEGV for p in procs):
            # Both ranks died inside torch before the rendezvous (gloo init on some CI
            # pods): a host fault, not the contract under test.
            pytest.skip("both ranks segfaulted before the rendezvous")
        assert os.path.exists(out_path), "worker wrote no verdict"
        verdict = open(out_path).read()
        assert verdict == "constructed", verdict
