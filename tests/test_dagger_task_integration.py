"""Integration test: DAgger surgery and one BC update on a registered distillation task.

Builds the student the way ``scripts/train.py`` does -- the task's DAgger yaml resolved through
the gym registry, the env, the algorithm assembly with the teacher checkpoint -- then checks what
the surgery seeded against that checkpoint, collects one rollout with teacher labels and runs one
BC update. The teacher is a run of the task's teacher config; its architecture comes from the
``dex_rl_exp.yaml`` saved next to the checkpoint.

Run with the Isaac Lab conda env, naming a distillation task and its teacher's checkpoint:

    python tests/test_dagger_task_integration.py \
        --task <DAgger task id> --task_module <its gym module> \
        --teacher_ckpt <teacher run>/nn/<checkpoint>.pth --num_envs 4 --enable_cameras
"""

import sys

from dex_rl.utils.compat import patch_scipy

patch_scipy()

# Isaac Lab imports SciPy, so install its compatibility patch first.
from isaaclab.app import AppLauncher  # noqa: E402

from dex_rl.utils.launch import (  # noqa: E402
    add_camera_arg,
    build_train_parser,
    configure_training_cameras,
    register_task,
)

parser = build_train_parser()
AppLauncher.add_app_launcher_args(parser)
add_camera_arg(parser)
args, extra_args = parser.parse_known_args()
if not args.task or not args.teacher_ckpt:
    parser.error("--task (a DAgger task id) and --teacher_ckpt are required")
args.algorithm = "dagger"
args.headless = True
configure_training_cameras(args, extra_args)
sys.argv = [sys.argv[0]]

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def main() -> int:
    # After Kit is up: the task module and torch pull in USD.
    import torch

    from dex_rl.algos.dagger import (  # noqa: F401  -- DAgger registers the algorithm
        DAgger,
        build_teacher_cfg,
    )
    from dex_rl.algos.registry import assemble_algorithm, assemble_buffer
    from dex_rl.collectors import LocalCollector
    from dex_rl.config import TrainingRunConfig
    from dex_rl.core.policy import OBS_NORMALIZER_MODULE
    from dex_rl.models.factory import build_policy, load_policy
    from dex_rl.utils.checkpoint import load_run_config, resolve_checkpoint
    from dex_rl.utils.distributed import DistributedContext
    from dex_rl.utils.env import (
        TASK_SLOTS,
        TEACHER_OBS_SLICES,
        EnvInfo,
        TrainingEnv,
        make_isaac_env,
    )
    from dex_rl.utils.normalization import parse_normalization_cfg

    register_task(args.task, args.task_module)
    exp = TrainingRunConfig.from_args(args, extra_args)
    dist_ctx = DistributedContext(device=exp.device)
    env, obs_groups = make_isaac_env(exp, extra_args)
    exp.set_env_info(EnvInfo.from_env(env, obs_groups)).resolve_env_info()
    print(f"\n[TEST] {args.task}: surgery from {exp.teacher_ckpt}")

    buffer = assemble_buffer(exp.algorithm, exp=exp, device=dist_ctx.device)
    algo = assemble_algorithm(exp.algorithm, exp=exp, dist_ctx=dist_ctx, buffer=buffer)
    assert exp.algo_cfg["perform_surgery"], "the task's config turns the surgery off"

    teacher_sd = torch.load(
        resolve_checkpoint(exp.teacher_ckpt), map_location="cpu", weights_only=False
    )["policy"]
    prefix = f"{OBS_NORMALIZER_MODULE}."
    teacher_norm = {k[len(prefix) :]: v for k, v in teacher_sd.items() if k.startswith(prefix)}
    assert teacher_norm, "the teacher checkpoint holds no obs normalizer"
    student_norm = {k: v.cpu() for k, v in algo.policy.obs_normalizer.state_dict().items()}

    # Obs statistics: by the env's columns of a packed teacher input, else by channel name.
    slices = exp.env_info.extras.get(TEACHER_OBS_SLICES)
    if slices is not None:
        roles = exp.algo_cfg["teacher_roles"]
        seeded = {c: span for c, span in slices.items() if span is not None}
        assert seeded, f"teacher_obs_slices {slices} seed no channel"
        for channel, (role, start, stop) in seeded.items():
            pack = roles.get(role, role)
            for stat in ("mean", "var"):
                assert torch.equal(
                    student_norm[f"norms.{channel}.{stat}"],
                    teacher_norm[f"norms.{pack}.{stat}"][start:stop],
                ), (channel, stat)
            assert torch.equal(
                student_norm[f"norms.{channel}.count"], teacher_norm[f"norms.{pack}.count"]
            ), channel
        print(f"  obs statistics seeded from the teacher's pack by column: {sorted(seeded)}")
    else:
        shared = [k for k in teacher_norm if k in student_norm]
        assert shared, f"teacher and student normalize no channel in common: {sorted(teacher_norm)}"
        for key in shared:
            assert torch.equal(student_norm[key], teacher_norm[key]), key
        print(f"  obs statistics seeded from the teacher by name: {len(shared)} tensors")

    def effective_log_std(head: torch.nn.Module) -> torch.Tensor:
        """The log-sigma a loaded head's stored ``log_std`` means. Heads store it in different
        spaces (a tanh over the bounds, or plain), and the loader converts between them, so a
        copy preserves this, not the raw parameter. A loaded head always holds its markers."""
        state = head.state_dict()
        raw = state["log_std"].cpu()
        if int(state["_free_log_std_space"]) == 1:
            lo, hi = state["_free_log_std_bounds"].tolist()
            return (lo + hi) / 2 + (hi - lo) / 2 * raw.tanh()
        return raw

    # Sigma: a copied row is the teacher's own; a student that does not copy keeps its init.
    own_log_std = algo.policy.action_head.log_std.detach().cpu()
    if exp.algo_cfg["copy_sigma"]:
        # The teacher as its loader reads the checkpoint: a marker-only checkpoint gets the
        # teacher config's bounds there, which the raw state dict does not carry.
        teacher_cfg, _ = build_teacher_cfg(exp)
        teacher_ckpt = resolve_checkpoint(exp.teacher_ckpt)
        teacher_run_cfg = load_run_config(teacher_ckpt)
        assert "algo_cfg" in teacher_run_cfg, (
            f"no recorded algo_cfg beside teacher {teacher_ckpt!r}"
        )
        teacher = load_policy(
            teacher_ckpt,
            teacher_cfg,
            num_envs=exp.num_envs,
            device=exp.device,
            frozen=True,
            normalization=parse_normalization_cfg(teacher_run_cfg["algo_cfg"]),
        )
        table = effective_log_std(teacher.action_head)
        rows = table if table.dim() == 1 else table[list(exp.env_info.extras[TASK_SLOTS])]
        own = effective_log_std(algo.policy.action_head)
        assert torch.allclose(own.reshape(rows.shape), rows, atol=1e-5), (
            "surgery did not copy the sigma"
        )
        print("  sigma copied from the teacher")
    else:
        fresh = build_policy(exp.policy, num_envs=exp.num_envs, device=exp.device)
        assert torch.equal(own_log_std, fresh.action_head.log_std.detach().cpu()), (
            "copy_sigma is false, but the student's sigma changed"
        )
        print("  sigma kept (copy_sigma: false)")

    collector = LocalCollector(
        TrainingEnv(
            env,
            obs_groups=obs_groups,
            clip_obs=exp.clip_observations,
            clip_actions=exp.clip_actions,
            passthrough_keys=algo.collection_passthrough_keys,
            pack_policy_obs=exp.pack_policy_obs,
        ),
        policy=algo.rollout_policy,
        buffer=algo.buffer,
        rollout_horizon=exp.rollout_horizon,
        num_envs=exp.num_envs,
        reward_normalizer=algo.reward_normalizer,
        seq_length=algo.seq_length,
    )
    next(iter(collector))
    data = dict(algo.buffer.peek().data)
    assert data["teacher_scale"].min() > 0, "teacher sigma must be positive"

    logs = algo.update()
    bc_loss = float(logs["bc_loss"])
    assert torch.isfinite(torch.tensor(bc_loss)), logs
    print(f"  one rollout with teacher labels, bc_loss={bc_loss:.4f}\n  PASS")
    env.close()
    return 0


if __name__ == "__main__":
    import traceback

    try:
        exit_code = main()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    # Kit's fast shutdown ends the process inside close(); the status has to go through it.
    simulation_app.close(exit_code=exit_code)
    sys.exit(exit_code)
