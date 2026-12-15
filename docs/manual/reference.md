# CLI and Python contracts

The standalone entry points are [`scripts/train.py`](../../scripts/train.py) and
[`scripts/play.py`](../../scripts/play.py). Both use pre-launch parsers in
[`dex_rl.utils.launch`](../../src/dex_rl/utils/launch.py), then compose Isaac Lab's
`AppLauncher` options before starting the simulator.

Use the [cheat sheet](cheat-sheet.md) for common command sequences and setting
locations. The [tutorials](tutorials.md) explain their prerequisites and expected
artifacts; this page provides the complete parser and contract reference.

## Training flags at a glance

| Flag | Purpose |
| --- | --- |
| `--task`, `--task_module` | Select and register the environment |
| `--algorithm` | Select the registered algorithm and task configuration family |
| `--config_path` | Use an explicit learning YAML |
| `--num_envs`, `--seed`, `--experiment_name` | Environment count per process and run identity |
| `--multi_gpu`, `--gpu` | Distributed launch/per-rank device selection |
| `--resume` | Continue compatible full training state |
| `--init_policy_ckpt` | Initialize a new run from a policy checkpoint |
| `--teacher_ckpt`, `--distill_modality` | DAgger teacher and state/vision recipe |
| `--enable_cameras` | Force camera capability; camera-backed configurations can enable it automatically |
| `--wandb`, `--no-wandb`, `--no-tensorboard` | Explicit logging choices |

`--task` is required by the post-parser validation even though the parser help
shows it as optional for AppLauncher composition. Unknown dash-prefixed flags
are errors. Learning overrides are bare `key=value` tokens; put the budget at
`algo_cfg.num_updates`. The standalone training script has no `--retries` flag.

The complete DexRL-owned parser help below is generated from the source parser
without importing the simulator. Isaac Lab's own flags, including viewer/backend
options, are additional and depend on the installed simulator revision.

::::{dropdown} Training parser help
```{literalinclude} generated/train-help.txt
:language: text
```
::::

## Playback

`--task` and `--checkpoint` are required by playback preparation. The saved
experiment configuration reconstructs the model and task settings; preserve it
with the weights. Use `--num_episodes` or `--max_steps` for bounded evaluation.
`--track` consumes following values as metric names, so put environment overrides
before that option.

`--best` selects a preferred artifact for a `wandb:` reference; it does not
change an explicit local checkpoint path. Unbounded playback requires an
interactive viewer. Viewer selection belongs to Isaac Lab's `--viz` options.

::::{dropdown} Playback parser help
```{literalinclude} generated/play-help.txt
:language: text
```
::::

## Python contracts

These are the extension boundaries. Assembly may compose implementation helpers
inside them without turning every helper into a separate plugin interface.

| Contract | Public behavior | Source |
| --- | --- | --- |
| `TrainingRunConfig` | Load/resolve run configuration against environment information | [config.py](../../src/dex_rl/config.py) |
| `Algorithm` | Update, tensor declarations/binding, checkpoint and host-integration hooks | [core/algorithm.py](../../src/dex_rl/core/algorithm.py) |
| `Policy` | `forward` for training, `predict` for collection, normalization and recurrent-state lifecycle | [core/policy.py](../../src/dex_rl/core/policy.py) |
| `Buffer` | Whole-batch acquisition, window draws, fresh publications and data access | [core/buffer.py](../../src/dex_rl/core/buffer.py) |
| `TensorSpec` | Field shape/type and temporal storage declarations | [core/types.py](../../src/dex_rl/core/types.py) |
| `ReplaySampler` / `Requirements` | Resident-data selection and composition requirements | [core/replay_sampler.py](../../src/dex_rl/core/replay_sampler.py) |
| `Retention` | Resident-slot retirement/recycling behavior | [core/retention.py](../../src/dex_rl/core/retention.py) |
| `FlowControl` | Intake/consumption pacing with validated refill requirements | [core/flow_control.py](../../src/dex_rl/core/flow_control.py) |
| `MinibatchPlanner` | Visit the acquired batch in declared minibatch order | [core/planner.py](../../src/dex_rl/core/planner.py) |

`LocalCollector`, `SlotBuffer` and `ComposedPolicy` are concrete implementations.
`SlotTable`, the logical window index and tensor-allocation helpers are deliberate
implementation composition. Algorithms consume `Buffer`; they do not discover
host internals through concrete class checks.

## Source and maintenance

This manual, its theme, figures and media, and its build and publishing pipeline
are contained in **this DexRL repository**. No DexScale checkout or documentation
export is needed. The [documentation contributor guide](../README.md) describes
the local build and independent publication.

Parser help is generated from the source at build time. Documentation checks
parse the examples without starting a simulator; they do not imply a training
result or a new GPU benchmark.
