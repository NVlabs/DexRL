# Compare and continue an experiment

Make one controlled change to Ant PPO, evaluate the resulting checkpoints, then
continue a selected training state. You will practice the decisions an automated
experiment loop needs to make explicitly.

| Prerequisites | Resources | Completion criteria |
| --- | --- | --- |
| [First Ant run](quickstart.md), its run directory and checkpoint | One GPU; the same runtime and task revision as the baseline | Two identified artifacts, a recorded configuration difference, bounded evaluations and a restored training update count |

This tutorial changes **`algo_cfg.num_epochs` from 4 to 2**. Both initial trials
use the same task, model, seed, environment count, horizon, minibatch size and
20-update budget. This compares two settings at the same environment-interaction
budget, with different amounts of optimization. It is a workflow exercise rather
than a recommendation that two epochs learn better.

## 1. Identify the baseline artifact

Use the completed `ant_ppo_quickstart` run from tutorial 1. In your activated
runtime, from the `dex-rl` checkout, set its actual timestamped directory:

```bash
BASELINE_RUN='/absolute/path/to/logs/dex_rl/ant_ppo_quickstart_TIMESTAMP'
ls "$BASELINE_RUN/nn/"
cat "$BASELINE_RUN/nn/final_checkpoint.txt"
```

Use the terminal filename named by that marker and confirm the run output
completed 20 updates. Replace the filename below:

```bash
BASELINE_CKPT="$BASELINE_RUN/nn/ACTUAL_CHECKPOINT.pth"
test -f "$BASELINE_CKPT"
test -f "$BASELINE_RUN/configs/dex_rl_exp.yaml"
```

Open `configs/dex_rl_exp.yaml` and confirm `algo_cfg.num_epochs: 4`, the
20-update budget and the resolved Ant model. The saved configuration is the
record of what ran. If the baseline used different settings, restore those
settings in your comparison plan before interpreting a difference.

## 2. Make a small, inspectable recipe

Create a separate recipe from the bundled Ant YAML. The new directory stays at
the same depth under `configs/`, so the original `../blocks/...` includes
continue to resolve:

```bash
mkdir -p configs/tutorial_ant
cp -n configs/ant/dex_rl_ppo_cfg.yaml configs/tutorial_ant/ppo_two_epochs.yaml
```

Open `configs/tutorial_ant/ppo_two_epochs.yaml` and change the existing
`num_epochs` field **inside `algo_cfg`** from `4` to `2`. Keep all other YAML
values unchanged. The following is the field to edit, not a replacement for
the full file:

```yaml
algo_cfg:
  num_epochs: 2
```

Compare the files before starting the trial:

```bash
diff -u configs/ant/dex_rl_ppo_cfg.yaml configs/tutorial_ant/ppo_two_epochs.yaml
```

The expected difference is just `num_epochs: 4` → `num_epochs: 2`.
`diff` returns status 1 when files differ, which is expected here. `cp -n`
preserves an existing tutorial recipe; if you repeat the exercise, inspect its
contents rather than assuming it was reset.

### Train from your explicit YAML

Run the second trial from the same source and runtime. `--config_path` selects
your learning recipe; `--task` still selects the environment:

```bash
python scripts/train.py --algorithm ppo --task Isaac-Ant-Direct \
    --config_path configs/tutorial_ant/ppo_two_epochs.yaml \
    --num_envs 1024 --seed 42 --experiment_name ant_ppo_two_epochs \
    --no-wandb \
    algo_cfg.num_updates=20 algo_cfg.minibatch_size=8192
```

This starts a fresh policy and optimizer. The new run name identifies the trial;
the only learning-setting change from tutorial 1 is the epoch count. A shared
seed controls the configured random seed, but does not guarantee identical
trajectories across GPU execution, simulator versions or different updates.
If you selected a task preset or changed any `env.*` setting in tutorial 1,
apply it to this fresh trial too. A fresh trial has no parent artifact from which
to inherit those settings.

The command-line budget and minibatch size override the copied YAML, as they did
in tutorial 1. The two-epoch setting now comes from the file. With 16,384 rows
per update and 8,192-row minibatches, this makes four policy minibatch visits per
update instead of eight. It keeps collected experience fixed while changing
optimization work. See [configuration precedence](configuration.md#resolve-the-task-configuration)
when a value differs from what you expected.

When training exits, find the run and inspect its saved configuration:

```bash
ls -dt logs/dex_rl/ant_ppo_two_epochs_[0-9]*/
```

Confirm `algo_cfg.num_epochs: 2` in that run's `configs/dex_rl_exp.yaml` and
20 completed updates in its output. Preserve the full directory and select the
terminal checkpoint named by its marker:

```bash
TRIAL_RUN='/absolute/path/to/logs/dex_rl/ant_ppo_two_epochs_TIMESTAMP'
ls "$TRIAL_RUN/nn/"
cat "$TRIAL_RUN/nn/final_checkpoint.txt"
TRIAL_CKPT="$TRIAL_RUN/nn/ACTUAL_CHECKPOINT.pth"
test -f "$TRIAL_CKPT"
```

Both selected artifacts must represent the same completed training budget for
this comparison. A best-reward or periodic checkpoint may come from an earlier
update even when its containing run was configured for 20 updates.

## 3. Evaluate the exact checkpoints

Use the same task and limits for both evaluations. Run them sequentially so they
do not compete for the training GPU:

```bash
python scripts/play.py --task Isaac-Ant-Direct \
    --checkpoint "$BASELINE_CKPT" \
    --num_envs 4 --num_episodes 20 --max_steps 20000 \
    env.seed=123

python scripts/play.py --task Isaac-Ant-Direct \
    --checkpoint "$TRIAL_CKPT" \
    --num_envs 4 --num_episodes 20 --max_steps 20000 \
    env.seed=123
```

The step limit bounds environment interaction: 20,000 total transitions across
four environments allow at most 5,000 vector steps. It is not a per-environment
step count or a wall-clock timeout. The explicit `env.seed=123` seeds evaluation;
the playback script does not adopt the run's top-level training seed.
Check whether playback reached its episode target or stopped at the step limit;
compare the actual completed evaluation rather than treating the limit as a
measured episode count. Playback reconstructs the policy from each run's saved
configuration. Keep that configuration beside its checkpoint.

Record the evidence you observed:

| Record | Baseline | Two-epoch trial |
| --- | --- | --- |
| Exact terminal checkpoint and completed progress | Verify 20 updates | Verify 20 updates |
| Recorded `algo_cfg.num_epochs` | Verify 4 | Verify 2 |
| Source/runtime, task presets/settings, evaluation seed and limits | Record actual values | Confirm the same conditions |
| Completed evaluation and return summary | Copy the actual playback result | Copy the actual playback result |
| Behavior and failure cases | Observe the policy | Observe the policy |

Use a supported viewer such as `--viz kit` when you need to inspect motion on a
machine with a display. A weak twenty-update policy or a noisy evaluation is a
valid outcome. Use longer training and repeated, controlled evaluations before
concluding that a setting improves learning.

## 4. Continue the selected training state

To practice continuation, resume the two-epoch checkpoint with a **total target
of 40 updates**. Keep the compatible task, geometry and two-epoch setting:

```bash
python scripts/train.py --algorithm ppo --task Isaac-Ant-Direct \
    --config_path configs/tutorial_ant/ppo_two_epochs.yaml \
    --num_envs 1024 --seed 42 --experiment_name ant_ppo_two_epochs_continue \
    --no-wandb --resume "$TRIAL_CKPT" \
    algo_cfg.num_updates=40 algo_cfg.minibatch_size=8192
```

`--resume` restores the algorithm's saved training state, including optimizer,
scheduler and update progress. If the checkpoint completed 20 updates, a target
of 40 leaves 20 more updates. An earlier checkpoint leaves a larger remainder.
The process writes a new timestamped output directory; record its parent
checkpoint explicitly in your experiment notes.

Keep the authored recipe for continuation. The resume path carries forward the
recorded environment/task settings and restores algorithm state; it does not
replace every newly supplied learning setting with the parent run's YAML.
An update target no greater than the restored progress requests no additional
training.

Inspect the restored progress in the training output, then verify a new
checkpoint and recorded configuration under
`logs/dex_rl/ant_ppo_two_epochs_continue_*/`. The simulator is constructed for
this invocation: restoring learning state does not restore its physical state
or promise a trajectory-identical continuation.

## 5. Start a new trial from learned behavior

Use `--resume` to continue a compatible training state. To begin a new experiment
from learned behavior with fresh optimization and counters, choose
`--init_policy_ckpt` instead. Its default restores policy weights and observation
statistics. Changing optimizer settings in YAML while fully restoring an old
optimizer does not establish a fresh optimization experiment.

To exercise that distinction, start a new 20-update trial from the same
two-epoch checkpoint with a fresh optimizer at `0.0001`:

```bash
python scripts/train.py --algorithm ppo --task Isaac-Ant-Direct \
    --config_path configs/tutorial_ant/ppo_two_epochs.yaml \
    --num_envs 1024 --seed 42 --experiment_name ant_ppo_warm_start \
    --no-wandb --init_policy_ckpt "$TRIAL_CKPT" \
    algo_cfg.num_updates=20 algo_cfg.minibatch_size=8192 \
    algo_cfg.optimizer.lr=0.0001
```

Keep the original compatible graph and task settings. As for the fresh trial in
step 2, explicitly carry any task-native presets and `env.*` choices into this
launch. A policy warm-start is not an instruction to adopt the donor's entire
environment configuration.

This run starts its update counter and optimizer afresh while initializing policy
weights and observation statistics from the donor. Value statistics remain fresh
by default; the [initialization component contract](replay-and-checkpoints.md#continue-a-run-or-start-a-new-trial)
describes the optional additional scope. The new learning rate sets the initial
optimizer value; the recipe's adaptive scheduler may change it during learning.

| Evidence | Full resume in step 4 | Policy warm-start in step 5 |
| --- | --- | --- |
| Starting update count | Restored from the donor; 20 for the selected completed checkpoint | Fresh, starting at zero |
| Target budget | 40 total updates; 20 remain from that donor | 20 updates in the new trial |
| Optimizer and scheduler | Restored training state | Newly initialized from this recipe |
| Policy initialization | Restored as part of training state | Donor policy weights and observation statistics |
| What to keep | New run directory, parent checkpoint and restored-progress log | New run directory, donor checkpoint and recorded initialization/optimizer settings |

Inspect the new run's model load and update progress, then verify its recorded
configuration and terminal checkpoint as in step 2. This exercises two different
state-restoration choices; it does not establish that the changed learning rate
improves the policy.

## If the observed run differs from the plan

| What you observe | What to check before continuing |
| --- | --- |
| The trial still records four epochs | Confirm `--config_path` and the edited nested field; check for a later CLI override |
| The copied recipe cannot find a block include | Keep the shown directory depth, or use the portable `dexrl:` includes described in [configuration](configuration.md#wire-a-graph-of-named-blocks) |
| Resume exits without more updates | Compare the restored update count with the total `algo_cfg.num_updates` target |
| A saved policy fails to load after a model change | Treat graph/input changes as a compatibility decision; inspect [checkpoint restoration](replay-and-checkpoints.md#continue-a-run-or-start-a-new-trial) before reusing the artifact |

You are ready to move on when you can identify the actual config difference,
reproduce both bounded evaluations, and explain which state the continuation
restored. Read [standalone architecture](architecture.md) to trace that ownership,
or [replay and checkpoints](replay-and-checkpoints.md) for the detailed contracts.
The [cheat sheet](cheat-sheet.md) collects these commands for later use.
For an advanced workflow with a compatible manipulation teacher and camera
runtime, continue to [vision distillation](tutorial-distill.md). To change the
model, follow [customize a policy graph](tutorial-policy-model.md); its changed
weight shapes require a fresh graph rather than either restoration command above.

:::{note}
Commands and settings are checked against the documented source baseline. No
simulator run or learning result was produced for this tutorial's documentation
validation; the evidence table is for your measured results.
:::
