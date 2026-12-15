"""Train an Isaac Lab task with a registered dex-rl algorithm.

Usage:
    python scripts/train.py --algorithm ppo --task Isaac-Ant-Direct --num_envs 4096

All hyperparameters come from the task's YAML config. Override via
``algo_cfg.optimizer.lr=1e-4`` or ``env.key=value``.

Camera rendering turns on automatically when the resolved env config carries Kit
camera sensors or the policy declares ``requires_cameras``; ``--enable_cameras``
forces it on.
"""

from __future__ import annotations

import sys

from dex_rl.utils.compat import patch_scipy; patch_scipy()  # noqa: E702

from isaaclab.app import AppLauncher

from dex_rl.utils.launch import (
    add_camera_arg,
    assert_usd_not_preloaded,
    build_train_parser,
    configure_training_cameras,
    register_task,
    restore_fatal_signal_traceback,
    setup_multi_gpu_args,
    validate_train_args,
)

# ---------------------------------------------------------------------------
# CLI (must run before AppLauncher boots Sim)
# ---------------------------------------------------------------------------
parser = build_train_parser()
AppLauncher.add_app_launcher_args(parser)
# After add_app_launcher_args: it rejects a parser that already declares it.
add_camera_arg(parser)
args_cli, extra_args = parser.parse_known_args()
validate_train_args(args_cli, extra_args, parser)
# AppLauncher consumes this to pick its headless-rendering experience, so the
# camera decision has to be made from the selected policy before it launches.
configure_training_cameras(args_cli, extra_args)

setup_multi_gpu_args(args_cli)
_is_multi_gpu = getattr(args_cli, "multi_gpu", False)

# AppLauncher defers CUDA setup until after Kit has started. launch_simulation
# resolves the distributed device first, creating a CUDA context before Kit
# boots, and a camera-enabled rank then faults inside Kit's interop plugin --
# state-only ranks never touch it, which is why only distillation broke.
sys.argv = [sys.argv[0]]
# Resolving the policy config above can import the task module, so check here
# rather than earlier: this is the last point before Kit loads its own USD.
assert_usd_not_preloaded()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
restore_fatal_signal_traceback()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Everything below runs after Kit is up, so importing USD here is safe.
    import torch

    from dex_rl.algos.dagger import DAgger  # noqa: F401
    from dex_rl.algos.off_policy import OffPolicy  # noqa: F401
    from dex_rl.algos.ppo import PPO  # noqa: F401  — registers the algorithm
    from dex_rl.algos.sapg import SAPG  # noqa: F401
    from dex_rl.collectors import LocalCollector
    from dex_rl.config import TrainingRunConfig
    from dex_rl.utils.distributed import DistributedContext
    from dex_rl.utils.env import EnvInfo, TrainingEnv, final_keys_from_declarations, make_isaac_env
    from dex_rl.utils.recovery import recover_own_run
    from dex_rl.utils.seed import set_seed
    from dex_rl.utils.training import run_sync_training

    # ── Distributed ──────────────────────────────────────────────────────
    if _is_multi_gpu:
        dist_ctx = DistributedContext.from_env(
            device=f"cuda:{args_cli.gpu}" if args_cli.gpu is not None else None)
    else:
        device = getattr(args_cli, "device", "cuda")
        if device.startswith("cuda"):
            torch.cuda.set_device(device)
        dist_ctx = DistributedContext(device=device)

    # ── Config ───────────────────────────────────────────────────────────
    # Importing the task module runs its gym registration, and for tasks that
    # reach Isaac Lab at import time it also pulls in USD. Doing that before Kit
    # loads its own copy leaves two allocators on one heap and aborts startup
    # with "free(): invalid pointer", so it has to wait until Kit is up.
    if args_cli.task:
        register_task(args_cli.task, args_cli.task_module)
    exp = TrainingRunConfig.from_args(args_cli, extra_args)
    # --resume_own_wandb_run: point args_cli.resume at this run's verified newest bundle (an
    # explicit --resume wins), checked against the seed requested before set_seed resolves it;
    # the adoption and full-state restore below then run as usual.
    own_run = recover_own_run(args_cli, exp)
    if args_cli.resume:
        # The checkpoint's recorded task overrides (its engine) and env block carry
        # over; this launch's own tokens and keys win per key. No record is an error.
        from dex_rl.utils.checkpoint import load_run_config_for_resume

        exp.adopt_recorded(load_run_config_for_resume(args_cli.resume, dist_ctx))
        if dist_ctx.is_rank0:
            print(f"[resume] adopted task overrides {exp.task_overrides} and env keys "
                  f"{sorted(exp.env or {})} from {args_cli.resume!r}; this launch's tokens won per key")
    exp.device = dist_ctx.device
    exp.seed = set_seed(exp.seed, rank_offset=dist_ctx.global_rank)

    # ── Environment ──────────────────────────────────────────────────────
    env, obs_groups = make_isaac_env(exp, extra_args)
    env_info = EnvInfo.from_env(env, obs_groups)
    exp.set_env_info(env_info).resolve_env_info()

    # ── Algorithm ────────────────────────────────────────────────────
    from dex_rl.algos.registry import assemble_algorithm, assemble_buffer
    # On-policy algorithms get a rollout buffer; off-policy ones register a
    # replay-ring assembler under the same call.
    algo = assemble_algorithm(
        exp.algorithm, exp=exp, dist_ctx=dist_ctx, resume=bool(args_cli.resume),
    )
    buffer = assemble_buffer(
        exp.algorithm,
        exp=exp,
        device=dist_ctx.device,
        decision_horizon=algo.decision_horizon,
    )
    algo.bind_buffer(buffer)

    # ── Collector ────────────────────────────────────────────────────
    collector = LocalCollector(
        TrainingEnv(
            env,
            obs_groups=obs_groups,
            clip_obs=exp.clip_observations,
            clip_actions=exp.clip_actions,
            passthrough_keys=algo.collection_passthrough_keys,
            pack_policy_obs=exp.pack_policy_obs,
            # Derived from what the algorithm declared: final_<key> per-step fields
            # (truncation_bootstrap: terminal_obs) are emitted by the wrapper.
            final_keys=final_keys_from_declarations(algo.buffer.timestep_keys),
        ),
        policy=algo.rollout_policy,
        buffer=algo.buffer,
        rollout_horizon=exp.rollout_horizon,
        num_envs=exp.num_envs,
        reward_normalizer=algo.reward_normalizer,
        # From the algorithm, not the config: every algorithm resolves its own
        # window length (PPO/DAgger from a flat field, off-policy from its
        # `recurrent` block), and the collector must snapshot recurrent state on
        # exactly that cadence or the snapshots index windows they don't belong to.
        seq_length=algo.decision_seq_length,
        metric_env_mask=(algo.ladder.local_block_ids == algo.ladder.num_global_blocks - 1 if isinstance(algo, SAPG) else None),
        snapshot_stride=algo.rollout_policy.decision_snapshot_stride,
        discount=algo.gamma,
        staleness=exp.algo_cfg.get("rollout_staleness", 0))

    # ── Train ────────────────────────────────────────────────────────
    run_sync_training(
        env=env, algo=algo, collector=collector, exp=exp,
        dist_ctx=dist_ctx, args=args_cli, log_dir_root="logs/dex_rl", own_run=own_run,
    )


if __name__ == "__main__":
    from dex_rl.utils.cleanup import close_app_on_exit

    # AppLauncher does not own shutdown; Kit's close can end the process, so the
    # error is reported and the status set before it runs.
    with close_app_on_exit(simulation_app):
        main()
