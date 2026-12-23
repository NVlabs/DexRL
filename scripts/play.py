r"""Play a trained policy in an Isaac Lab environment.

Algorithm (ppo/dagger) and config are auto-detected from the
checkpoint's saved ``configs/dex_rl_exp.yaml``.

Usage:
    python scripts/play.py --task Isaac-Ant-Direct \
        --checkpoint logs/.../nn/best_checkpoint.pth \
        --num_envs 4
"""

from __future__ import annotations

import sys

from dex_rl.utils.compat import patch_scipy; patch_scipy()  # noqa: E702

from isaaclab.app import AppLauncher, validate_launch
from dex_rl.utils.launch import (
    assert_usd_not_preloaded,
    build_play_parser,
    prepare_play_args,
    register_task,
    validate_play_limits,
)

# CLI before AppLauncher boots Sim
parser = build_play_parser()
AppLauncher.add_app_launcher_args(parser)
args_cli, extra_args = parser.parse_known_args()
validate_play_limits(args_cli)
prepare_play_args(args_cli)

sys.argv = [sys.argv[0]]
assert_usd_not_preloaded()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Post-Sim imports
import gymnasium as gym
import isaaclab_tasks  # noqa: F401

from dex_rl.utils.env import TrainingEnv, apply_env_block, detect_dims, load_obs_groups, parse_isaac_env_cfg
from dex_rl.utils.logger import print_architecture
from dex_rl.utils.play import interactive_viewers, print_header, print_summary, run_evaluation
from dex_rl.utils.policy_player import PolicyPlayer
from dex_rl.utils.dex_rl_cfg import apply_overrides, merge_task_overrides, task_override_tokens


def main() -> None:
    task_id = args_cli.task
    num_envs = args_cli.num_envs
    device = getattr(args_cli, "device", "cuda")

    # Config — registry, obs groups (PPO teacher uses its full obs).
    register_task(task_id, args_cli.task_module)
    run_cfg = args_cli._run_cfg
    obs_groups = run_cfg.get("obs_groups") or load_obs_groups(task_id)
    if args_cli._algorithm == "ppo" and obs_groups and "teacher" in obs_groups:
        obs_groups = dict(obs_groups)
        obs_groups["obs"] = obs_groups["teacher"]

    # Env: parse cfg, apply training-time env block, apply CLI overrides,
    # finalize obs groups, wrap. Matches the env construction in
    # ``create_isaac_env`` (train.py) — without these the play env was
    # diverging from the trained env on two fronts:
    #
    #   1. ``use_fabric=True`` — training uses Isaac Lab's Fabric backend
    #      for prim state queries. Under the default (USD) backend the
    #      same action can produce different downstream behavior. Tasks
    #      whose ``env_cfg.finalize`` rebuilds the graph mask this gap;
    #      tasks without that hook expose it.
    #
    #   2. ``run_cfg["env"]`` block from the saved YAML — at training,
    #      ``create_isaac_env`` applies this BEFORE the CLI overrides. The
    #      old play script skipped it entirely, so any knob present in the
    #      trained yaml but absent from the user's CLI silently reverted
    #      to env-cfg defaults — a real mismatch when the trained policy
    #      learned against those specific values.
    # The training run's recorded task overrides (Isaac Lab's ``physics=`` /
    # ``renderer=`` selectors) apply first; the bare CLI tokens dex-rl does not own
    # (the same rule as at training) replace them per key.
    task_tokens = task_override_tokens(run_cfg, extra_args)
    stray = [t for t in extra_args if "=" in t and not t.startswith("-")
             and "." not in t.partition("=")[0] and t not in task_tokens]
    if stray:
        parser.error(f"training-only scalars have no effect on play: {stray}")
    env_cfg = parse_isaac_env_cfg(
        task_id, device, num_envs, use_fabric=True,
        task_overrides=merge_task_overrides(run_cfg.get("task_overrides"), task_tokens))
    apply_env_block(env_cfg, run_cfg.get("env"))
    apply_overrides(env_cfg, extra_args, "env")
    if hasattr(env_cfg, "finalize") and obs_groups:
        env_cfg.finalize(obs_groups)
    validate_launch(env_cfg, args_cli)
    env = gym.make(task_id, cfg=env_cfg)
    try:
        # Rendering removes closed viewers from the live list. Retain the initial
        # set so closing the last window cannot be mistaken for headless play.
        has_gui = env.unwrapped.sim.has_gui
        visualizers = interactive_viewers(env.unwrapped.sim.visualizers, kit_has_gui=has_gui)
        if (args_cli.num_episodes == 0 and args_cli.max_steps == 0
                and not visualizers and not has_gui):
            raise ValueError("Unbounded playback requires an interactive viewer; set --num_episodes or --max_steps, "
                             "or use --viz kit without headless mode / --viz newton_gl with a display")

        def should_continue() -> bool:
            return simulation_app.is_running() and (
                not visualizers
                or any(not viz.is_closed and viz.is_running() for viz in visualizers)
            )

        obs_dim, act_dim, _ = detect_dims(env, obs_groups)
        # Policy — load_policy resolves wandb URIs internally.
        player = PolicyPlayer(args_cli.checkpoint, run_cfg,
                              device=device, num_envs=num_envs)
        wrapped = TrainingEnv(env, obs_groups=obs_groups,
                              clip_obs=player.runtime.clip_observations,
                              clip_actions=run_cfg.get("clip_actions"),
                              pack_policy_obs=run_cfg.get("pack_policy_obs", False))

        print_header(args_cli.checkpoint, task_id, num_envs, obs_dim, act_dim,
                     args_cli.num_episodes)
        print_architecture(player.policy, num_envs=num_envs,
                           obs_dim=obs_dim, act_dim=act_dim)

        returns, sum_extras, step = run_evaluation(
            player.runtime, wrapped, num_envs=num_envs, device=device,
            num_episodes=args_cli.num_episodes, max_steps=args_cli.max_steps,
            track_keys=args_cli.track,
            should_continue=should_continue,
        )
        print_summary(returns, sum_extras, step)
    finally:
        env.close()


if __name__ == "__main__":
    from dex_rl.utils.cleanup import close_app_on_exit

    # Kit's close can end the process, so the error is reported and the status set before it runs.
    with close_app_on_exit(simulation_app):
        main()
