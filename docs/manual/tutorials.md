# DexRL tutorials

Turn DexRL's features into working experiments: train a policy, change its model,
compare learning recipes, continue saved state and train a student from a teacher.
Each tutorial ends with an artifact or a check you can inspect.

Each walkthrough follows the same pattern: prepare its inputs, tour the relevant
source and configuration, run a bounded experiment, inspect the result, then
adapt one choice. [How-to guidance](configuration.md) and
[concepts](architecture.md) are linked where you need more detail.

## Before you begin

Complete [installation](installation.md) and use the same activated runtime for
every command. The Ant tutorials use one GPU, the bundled PPO task and
no W&B account. Run them from the `dex-rl` checkout. Allow each training or
evaluation process to finish before starting the next on that GPU.

The budgets below are pipeline exercises. They do not establish task convergence
or a reliable comparison of learning methods.

## Pick a feature to try

| Feature | Hands-on tutorial | Result you can check |
| --- | --- | --- |
| Local training and playback | [Train your first policy](quickstart.md) | A completed 20-update run, its recorded YAML and bounded checkpoint playback |
| Composable policy graphs | [Customize a policy model](tutorial-policy-model.md) | An edited encoder and heads, a CPU graph check and a separately trained model |
| Configuration, full resume and policy warm-start | [Compare and continue](tutorial-iterate.md) | A controlled recipe difference; restored versus fresh optimization state |
| Vision distillation with DAgger | [Train a student from a teacher](tutorial-distill.md) | A task-supplied teacher/student workflow and independent student playback |
| Multiple local GPUs | [Launch with `torchrun`](quickstart.md#5-scale-the-local-training-loop) | A local environment/buffer per rank with synchronized learning |

The graph check in the model tutorial runs on CPU without starting Isaac Lab.
The teacher/student workflow requires additional task assets; the Ant checkpoint
does not supply them.

## Follow the learning sequence

| Step | Prerequisites | Work through | You are done when |
| --- | --- | --- | --- |
| 1. Prepare | A compatible Isaac Lab workspace and GPU runtime | [Install DexRL](installation.md) | Python resolves the intended DexRL, model and Isaac Lab packages |
| 2. Train and evaluate | Step 1 | [Your first Ant policy](quickstart.md) | Updates run, the run configuration and checkpoint exist, and bounded playback completes |
| 3. Make a controlled change | The completed 20-update artifact from step 2 | [Compare and continue an experiment](tutorial-iterate.md) | You can compare equal-budget artifacts with explicit evaluation conditions and distinguish resume from a new trial |
| 4. Change the model | An installed library for the CPU check; a working first run for training | [Customize a policy graph](tutorial-policy-model.md) | Both graph entry points pass the CPU check and the saved run records the new model |
| 5. Understand the execution | A completed first run | [Standalone architecture](architecture.md) | You can trace observations, policy actions, stored data, updates and checkpoint ownership |
| 6. Use two GPUs | Two compatible GPUs and a working single-GPU run | [The two-GPU exercise](quickstart.md#5-scale-the-local-training-loop) | Both ranks train, each owns its local environment/buffer, and you can identify the saved rank-zero artifacts |

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Tutorial 1 · Train your first policy
:link: quickstart
:link-type: doc

Tour the training script and Ant YAML, size a 20-update PPO run, inspect its
saved configuration and run bounded evaluation of an exact checkpoint.
+++
Begin tutorial →
:::

:::{grid-item-card} Tutorial 2 · Compare and continue
:link: tutorial-iterate
:link-type: doc

Copy and edit a task YAML, change the number of PPO epochs, compare two exact
checkpoints and continue one branch from saved training state.
+++
Continue learning →
:::

:::{grid-item-card} Tutorial 3 · Customize a policy model
:link: tutorial-policy-model
:link-type: doc

Change an encoder and both consuming heads. Exercise prediction and training
forwards on CPU, then train and evaluate the edited graph.
+++
Build your own model →
:::
::::

## Continue with a teacher and vision student

::::{grid} 1
:gutter: 3

:::{grid-item-card} Advanced tutorial · Distill a vision policy
:link: tutorial-distill
:link-type: doc

Use a compatible teacher to supervise a task-defined camera student.
Inspect the task-owned recipe and assets, run a two-update pipeline exercise,
then evaluate the student without its teacher.
+++
Vision distillation →
:::
::::

This tutorial requires a task-owned DAgger recipe, camera and augmentation
assets, and a compatible teacher for that task. Complete the first two local
tutorials to learn the workflow; their Ant checkpoint does not satisfy the
teacher prerequisite.

## Choose a direction after the tutorials

| Goal | Read next | Keep this boundary explicit |
| --- | --- | --- |
| Change observations or policy architecture | [Model tutorial](tutorial-policy-model.md) and [configuration guide](configuration.md) | The live observation/action schema must match the graph |
| Choose a learning method | [Algorithms](algorithms.md) | Each algorithm needs a compatible task YAML and data geometry |
| Understand retained experience and continuation | [Replay and checkpoints](replay-and-checkpoints.md) | Resident replay, optimizer state and simulator state have different lifetimes |
| Add a learning method or sampling rule | [Extending DexRL](extending.md) | Implement the owning core contract and validate it before training |
| Run independent collectors or persistent simulation | DexScale getting started | Worker placement and process lifecycle belong to the host |

Keep the [cheat sheet](cheat-sheet.md) beside your terminal once you know the
workflow. It provides commands and setting locations; the tutorials explain why
to use them.
