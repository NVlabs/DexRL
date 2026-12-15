<div id="train-with-dex-rl"></div>

# Train with DexRL

Run Ant PPO directly, inspect its artifacts and evaluate a checkpoint. This
small run verifies the learning pipeline; twenty updates are not a convergence
benchmark.

**Learning path · 2 of 3:** [installation](installation.md) → first policy →
[compare and continue](tutorial-iterate.md).

| You need | This example uses | You get |
| --- | --- | --- |
| A compatible Isaac Lab runtime and one NVIDIA GPU | 1,024 Ant environments, 16-step horizons, 20 PPO updates | A recorded configuration and trained checkpoint |

## 1. Prepare the runtime

Complete [installation](installation.md) in a compatible Isaac Lab environment.
Use that activated Python environment and run the commands below from the
**DexRL checkout**. Standalone training does not need a DexScale worker service.

## 2. Train a small PPO policy

### Tour the example before running it

The command below selects three pieces of source. Open them together to see
which layer owns each choice:

| Source | What to look for |
| --- | --- |
| [`scripts/train.py`](../../scripts/train.py) | Environment discovery, algorithm/buffer assembly, `LocalCollector`, then `run_sync_training` |
| [Ant task registration](../../configs/ant/__init__.py) and [config attachment](../../src/dex_rl/task_configs/__init__.py) | The `Isaac-Ant-Direct` task ID and its `dex_rl_entry_point_cfg` PPO YAML |
| [`configs/ant/dex_rl_ppo_cfg.yaml`](../../configs/ant/dex_rl_ppo_cfg.yaml) | A 16-step horizon, named policy blocks, local buffer and `algo_cfg` training settings |

Task registration selects a learning recipe; Isaac Lab still owns the robot,
observations, actions, rewards and resets. The model is a `[256, 128, 64]` MLP
encoder feeding a Gaussian action head and a value head. The YAML's `???`
dimensions are filled from the environment during setup. Its `_include` paths
reuse the packaged block definitions.

### Size and launch the run

Run from the **DexRL checkout**:

```bash
python scripts/train.py --algorithm ppo --task Isaac-Ant-Direct \
    --num_envs 1024 --seed 42 --experiment_name ant_ppo_quickstart \
    --no-wandb \
    algo_cfg.num_updates=20 algo_cfg.minibatch_size=8192
```

The task selects `configs/ant/dex_rl_ppo_cfg.yaml`. Its horizon is 16, so one
collection produces 16,384 transitions and two 8,192-row minibatches per epoch.
The CLI overrides only the budget and minibatch size; the task YAML retains
the model, optimizer, normalization and remaining PPO settings.

No physics or renderer preset is selected by this command. Isaac Lab uses the
task defaults in your installed revision; record the printed
`[env] physics engine:` line with that revision. DexRL records explicit
`physics=...` / `renderer=...` tokens when supplied, but does not turn an omitted
preset into a pinned engine choice. Keep the same runtime for training and
playback. If selecting a backend, use a preset declared by that task and carry
the same selection into the comparison experiment.

| Quantity | In this run | Meaning |
| --- | --- | --- |
| Environments | 1,024 | Parallel environment instances in this process |
| Horizon | 16 | Steps collected per environment before the update |
| Rows per update | 16,384 | `num_envs × rollout_horizon` |
| PPO epochs | 4 | Passes over that collected batch |
| Minibatch rows | 8,192 | Two minibatches per epoch |
| Update budget | 20 | Total target, set with `algo_cfg.num_updates` |

Look for environment creation, the model summary and successive training
updates. If startup fails, retain the first exception and check task registration
and your runtime versions before retrying. W&B is disabled for this example.
The pipeline should finish its bounded training loop and save a checkpoint;
there is no expected reward threshold for this exercise.

## 3. Inspect the saved run

Runs are written under `logs/dex_rl/`. Locate the directory corresponding to
`ant_ppo_quickstart`:

```bash
ls -dt logs/dex_rl/ant_ppo_quickstart_*/
```

Select the directory from this invocation, then list its actual checkpoints:

```bash
RUN_DIR='/absolute/path/to/logs/dex_rl/ant_ppo_quickstart_TIMESTAMP'
ls "$RUN_DIR/nn/"
test -f "$RUN_DIR/configs/dex_rl_exp.yaml"
```

Keep these artifacts together:

| Artifact | Why it matters |
| --- | --- |
| `nn/*.pth` | Policy and algorithm checkpoint state |
| `nn/final_checkpoint.txt` | Basename of the terminal checkpoint after normal completion; inspect the completed update count as well |
| `configs/dex_rl_exp.yaml` | Recorded model, task and learning configuration used to reconstruct the run |
| Checkpoint attachments and run logs | Additional saved state and evidence of what happened during training |

Periodic checkpoint filenames retain the most recently reported mean episode
reward when an update reports no new episode reward. `rew_nan` means either that
no episode reward has been reported to the checkpoint manager yet or that the
latest reported reward was explicitly NaN. An empty update does not replace a
known reward, and a NaN is not replaced with an earlier good value. Inspect the
reward logs to distinguish missing measurements from numerical divergence.
Best-checkpoint selection uses only the current update's metrics.

The standalone loop omits both episode reward and length on updates without a
completed episode. An ordinary standalone `--resume` restores training state but
does not restore the checkpoint manager's cached filename reward. A save before
the first newly completed episode can therefore use `rew_nan`, even when the
loaded checkpoint's filename had a finite reward. Hosts that explicitly restore
checkpoint selection state can retain that cached reward across a restart.

After normal completion, read the terminal checkpoint's filename:

```bash
cat "$RUN_DIR/nn/final_checkpoint.txt"
```

Use that filename for playback and confirm the output reached 20 updates. A
checkpoint establishes that state was written; the completion marker by itself
does not establish the intended budget or policy quality. Preserve an interrupted
run as a separate outcome instead of using it as the completed tutorial baseline.

Open the recorded YAML and check `algo_cfg.num_updates: 20`,
`algo_cfg.minibatch_size: 8192`, `algo_cfg.num_epochs: 4` and
`rollout_horizon: 16`. This expanded record captures the effective learning
configuration, including block includes and runtime dimensions.

## 4. Evaluate the exact checkpoint

```bash
CHECKPOINT="$RUN_DIR/nn/ACTUAL_CHECKPOINT.pth"
test -f "$CHECKPOINT"
python scripts/play.py --task Isaac-Ant-Direct \
    --checkpoint "$CHECKPOINT" \
    --num_envs 4 --num_episodes 5 --max_steps 20000 \
    env.seed=123
```

Playback loads the configuration saved beside the checkpoint. Preserve the run
directory structure when copying artifacts. Keep evaluation bounded with
`--num_episodes` or `--max_steps`; a short training smoke test will often produce
a weak policy.

`--max_steps` counts **individual environment transitions across the batch**:
with four environments, 20,000 transitions allow at most 5,000 vector steps.
It is neither a per-environment count nor a wall-clock timeout. `env.seed=123`
sets the evaluation environment seed explicitly; `play.py` has no training-style
`--seed` option and does not copy the saved run's top-level training seed into
the environment. Use the same evaluation seed when comparing artifacts.

Playback prints the selected checkpoint, task and model, followed by an
evaluation summary with the actual completed episode count and returns. The
first reached limit ends the loop; multiple environments can finish in the same
step. If the step cap is reached before an episode finishes, the output reports
`No episodes completed.` Preserve that outcome rather than recording an
unmeasured return. Closing a viewer can also end evaluation early.

To watch the policy interactively, add the Isaac Lab viewer option `--viz kit`
in an environment with a display. Viewer availability depends on your installed
simulator backend. Isaac Lab 3 uses viewer selection rather than a `--headless`
training flag.

## 5. Scale the local training loop

This section is optional. With two GPUs available, launch one simulator and
learning process per GPU:

```bash
torchrun --standalone --nproc_per_node=2 scripts/train.py \
    --multi_gpu --algorithm ppo --task Isaac-Ant-Direct \
    --num_envs 1024 --seed 42 --experiment_name ant_ppo_two_gpus \
    --no-wandb \
    algo_cfg.num_updates=20 algo_cfg.minibatch_size=8192
```

`--num_envs` is **per process**. Each rank collects into its own local buffer
and learners synchronize gradients. This state-only example does not exercise
camera interop; consult the matching runtime's requirements before adding cameras.

This command changes the total number of environments as well as the number of
learners. It demonstrates the launch pattern; it does not by itself compare
single-GPU and two-GPU sample efficiency at a fixed global batch size.

## If the example stops before training

| Symptom | Check |
| --- | --- |
| Task or learning YAML cannot be found | Complete the [import checks](installation.md#verify-imports-before-training) in the same environment, and confirm the task ID exists in your Isaac Lab revision |
| Override or model construction error | Use the native `algo_cfg`/`policy.graph` keys; compare the first exception with the selected YAML and [configuration guide](configuration.md) |
| GPU allocation failure | Check other GPU processes and the environment count; reducing only the update budget does not reduce the allocation |
| Playback cannot reconstruct the policy | Keep `configs/dex_rl_exp.yaml` and checkpoint attachments with the selected `nn/*.pth` artifact |

Change one condition at a time and keep the first error message. Do not use a
partial startup as evidence that an update or evaluation completed.

## Completion check and next step

Before moving on, confirm that you can identify:

- The actual run directory and the learning configuration it recorded.
- A checkpoint written by that run and the task/model needed to load it.
- The bounded playback outcome, including any early stop or failure.

Keep those artifacts for [tutorial 2: compare and continue an experiment](tutorial-iterate.md).
It makes one explicit PPO configuration change and distinguishes a fresh trial
from full-state continuation. To change the model itself, follow
[customize a policy graph](tutorial-policy-model.md): edit the encoder and heads,
check them on CPU and train a new graph. Read [standalone architecture](architecture.md)
to see how the components you just used share data and state.

Independent rollout workers are an optional execution path described in the
DexScale manual.

:::{dropdown} Source and validation scope
This walkthrough follows this repository's [launch parsers](../../src/dex_rl/utils/launch.py),
[training script](../../scripts/train.py) and [Ant PPO configuration](../../configs/ant/dex_rl_ppo_cfg.yaml).
The website links to the source revision used for its build. Documentation checks
parse commands and validate local links without launching a simulator. No training
result is claimed by those checks.
:::
