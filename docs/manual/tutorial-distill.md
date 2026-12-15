# Distill a vision policy from a teacher

Use a task-owned DAgger recipe to train a camera-based student from a compatible
teacher. This advanced walkthrough covers recipe inspection, teacher validation,
a two-update pipeline exercise and independent student playback.

Complete the [local tutorials](tutorials.md) first. The Ant checkpoint is not a
vision teacher simply because the algorithm flag changes: your selected task
must expose the teacher observations and provide a matching student recipe.

| Prerequisites | Resources | Completion criteria |
| --- | --- | --- |
| A native vision DAgger YAML, compatible teacher and task camera/augmentation assets | A GPU with room for the environment, cameras, teacher and student | Teacher playback, two completed student updates and bounded student playback |

This is a task-supplied workflow: DexRL provides the learning method and model
contracts, while your task package supplies the camera observations, student
recipe and assets. There is no bundled Ant vision-distillation recipe in this
tutorial. For a self-contained model exercise first, use the
[policy graph tutorial](tutorial-policy-model.md).

| Stage | Inputs | Evidence to keep |
| --- | --- | --- |
| Teacher evaluation | Teacher checkpoint, recorded graph and matching task observations | Exact checkpoint, environment choices and bounded playback result |
| Student training | Student camera inputs, teacher observations and a compatible DAgger recipe | Resolved student graph, teacher identity and two completed updates |
| Student evaluation | Student checkpoint and its recorded configuration | Playback with the student alone under the same evaluation conditions |

## 1. Select the task and exact teacher

Run from the DexRL checkout in the activated simulator environment. Set these
explicit inputs from your task package and teacher artifact:

```bash
TASK='YOUR_REGISTERED_TASK_ID'
TASK_MODULE='your_task_package.registration'
STUDENT_CONFIG='/absolute/path/to/task/dex_rl_dagger_cfg.yaml'
TEACHER_RUN='/absolute/path/to/teacher/run'
TEACHER_CKPT="$TEACHER_RUN/nn/ACTUAL_TEACHER_CHECKPOINT.pth"
test -f "$STUDENT_CONFIG"
test -f "$TEACHER_CKPT"
test -f "$TEACHER_RUN/configs/dex_rl_exp.yaml"
```

These placeholders are not bundled task names. Keep checkpoint attachments and
the teacher's recorded configuration together. Do not use a wildcard that might
expand to several checkpoints. The teacher must match the task's action space,
teacher observations and intended environment/curriculum settings.

Evaluate it before starting student training:

```bash
python scripts/play.py --task "$TASK" --task_module "$TASK_MODULE" \
    --checkpoint "$TEACHER_CKPT" \
    --num_envs 4 --num_episodes 5 --max_steps 20000 env.seed=123
```

Apply any required task-native selectors (`physics=NAME`, `renderer=NAME`) and
`env.*` overrides consistently to teacher playback, student training and student
playback. Valid names and fields belong to the task. `--teacher_ckpt` loads a
model; it does not copy the teacher's environment settings into a new student
configuration. Record the actual episode count, returns and observed behavior.

## 2. Inspect the student's recipe

`--algorithm dagger --distill_modality vision` selects the task's registered
`dex_rl_dagger_entry_point_cfg`. This walkthrough uses `--config_path` to select
the inspected YAML explicitly. [DAgger assembly](../../src/dex_rl/algos/dagger/assembly.py)
constructs the student and loads the teacher; its
[rollout policy](../../src/dex_rl/algos/dagger/rollout_policy.py) collects teacher
supervision at the states visited by the configured collection policy.

| Inspect | Required agreement |
| --- | --- |
| `obs_groups.obs` and `policy.obs_specs` | Student input keys match actual camera and state observations |
| `obs_groups.teacher` | The task supplies the teacher's trained input schema |
| `policy.graph` | Image encoders, fusion and action head have explicit compatible shapes |
| `policy.requires_cameras` | Camera-backed models declare their startup requirement |
| `algo_cfg.vision_obs_keys` | Names the actual image inputs |
| `embedding.augmentation` | Color, motion blur and background each explicitly opt in/out; enabled blocks declare every parameter |
| `algo_cfg.bc_weight`, `actor_coef` and auxiliary objectives | The student optimizes the intended supervised and optional RL losses |
| `algo_cfg.warmup` and encoder BatchNorm settings | Frozen parameters and running-statistic updates are separate choices |

Images must follow the encoder's layout and value range. Views entering one
multiview encoder must share its required shape. Enabled background augmentation
needs an existing JPEG directory (`pkg:<package>/<path>` or an absolute path)
and the task's mask fields. Missing enabled inputs raise; they do not silently
disable augmentation. Pretrained weights must be cached or downloadable.

Keep the teacher's native saved `policy.graph` available. A student's model
declaration cannot reconstruct a different teacher architecture.

## 3. Run two distillation updates

The example uses 192 environments, one rollout step, one epoch and one 192-row
minibatch. Use it only if the recipe supports this geometry: single-step action
prediction, one-step sequence training and environment-scaled local buffer
capacity. For action chunks or longer temporal context, preserve the recipe's
compatible geometry and shorten only the update budget.

```bash
python scripts/train.py --algorithm dagger --distill_modality vision \
    --task "$TASK" --task_module "$TASK_MODULE" \
    --config_path "$STUDENT_CONFIG" --teacher_ckpt "$TEACHER_CKPT" \
    --num_envs 192 --enable_cameras --seed 42 \
    --experiment_name vision_dagger_pipeline --no-wandb \
    rollout_horizon=1 algo_cfg.seq_length=1 \
    algo_cfg.num_epochs=1 algo_cfg.minibatch_size=192 \
    algo_cfg.num_updates=2
```

Append the task settings identified in step 1. `algo_cfg.num_updates=2` bounds the
loop; shortening a horizon alone does not. A short budget does not reduce camera,
model or simulator construction memory, and two updates do not establish a
useful distilled policy.

Inspect teacher/student construction, camera shapes and both updates. After
clean completion, select the actual run and inspect its artifacts:

```bash
ls -dt logs/dex_rl/vision_dagger_pipeline_*/
STUDENT_RUN='/absolute/path/to/logs/dex_rl/vision_dagger_pipeline_TIMESTAMP'
test -f "$STUDENT_RUN/configs/dex_rl_exp.yaml"
cat "$STUDENT_RUN/nn/final_checkpoint.txt"
```

The completion marker contains a checkpoint basename. Confirm two completed
updates and the intended resolved model, environment and teacher settings.
Preserve the first exception if a prerequisite fails, and address that input.

## 4. Evaluate the student without its teacher

```bash
STUDENT_CKPT="$STUDENT_RUN/nn/ACTUAL_STUDENT_CHECKPOINT.pth"
test -f "$STUDENT_CKPT"
python scripts/play.py --task "$TASK" --task_module "$TASK_MODULE" \
    --checkpoint "$STUDENT_CKPT" \
    --num_envs 4 --num_episodes 5 --max_steps 20000 env.seed=123
```

Playback reconstructs the student and required cameras from the saved config;
it does not need `--teacher_ckpt`. Keep task settings and the explicit evaluation
seed consistent with teacher playback. `--max_steps` counts total transitions:
20,000 permits at most 5,000 vector steps across four environments. Record which
limit ended playback, the completed episode count and observed behavior.

For a full experiment, restore the authored temporal/optimization settings,
choose a training budget and compare actual checkpoints. For a state student,
select `--distill_modality state` and its matching task recipe: this changes the
input and model contract, not just camera startup.

## Completion check

Before treating the pipeline as ready for a longer experiment, confirm:

- The teacher completed bounded playback on the intended task before training.
- The saved student configuration records the expected camera inputs, model,
  teacher source and two-update budget.
- The training output reached both updates, and the marker names a checkpoint
  actually present in that run's `nn/` directory.
- Student playback loaded that checkpoint without a teacher argument; record
  completed episodes and the limit that ended playback.

| Failure | Check before retrying |
| --- | --- |
| Teacher input or action shape mismatch | Use the teacher's original recorded graph and a task exposing its observation/action contract |
| Camera unavailable at startup | Runtime camera capability, `--enable_cameras`, the task's renderer selection and the policy's `requires_cameras` declaration |
| Missing image/mask or augmentation asset | The recipe's exact observation keys and enabled augmentation requirements |
| Student playback fails without the teacher | Preserve the student's own saved configuration and checkpoint attachments; do not substitute the teacher's run directory |

Two successful updates establish that the pipeline executes. They do not
establish a useful visual policy or teacher-level performance.

Continue with [configuration and models](configuration.md),
[DAgger's contract](algorithms.md#dagger) or
[camera requirements](installation.md#multiple-gpus-and-cameras). Documentation
checks parse CLI examples without running a simulator or claiming a training result.
