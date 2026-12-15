# Standalone DexRL architecture

A standalone training process owns its environment, collector, local buffer,
algorithm and run artifacts. DexRL separates the contracts inside that process
so a learning definition can also be assembled by another host.

Use this page after [your first run](quickstart.md) to connect each observable
step—task creation, collection, updates and checkpoint writes—to its owner.

```{figure} assets/local-training.svg
:alt: One training process contains an Isaac Lab environment, LocalCollector, rollout policy, local SlotBuffer and Algorithm. Collection steps the environment and stores experience; updates read the buffer and change policy parameters; checkpoint utilities save the run.
:figclass: dex-diagram

The standard local loop collects a rollout, then updates. Arrows show data and
state ownership, not independent background processes.
{download}`Download the diagram <assets/local-training.svg>`.
```

## Follow startup from configuration to a ready buffer

[`scripts/train.py`](../../scripts/train.py) is the composition root for the
standalone workflow. It starts the simulator in the required import order and
then performs these steps:

| Stage | Owner | Result |
| --- | --- | --- |
| Select the run | Launch parser and `TrainingRunConfig` | Task, algorithm, YAML and explicit overrides |
| Create the task | Isaac Lab environment factory | A live environment with observation/action spaces |
| Resolve dimensions | `EnvInfo` and `TrainingRunConfig` | Concrete observation keys and model shapes |
| Assemble learning | Algorithm registry and model factories | Policy, optional critics, optimizer state and local buffer host |
| Bind declarations | `Algorithm.tensor_specs` and `bind_buffer` | Storage fields created and composition validated before collection |
| Attach collection | `TrainingEnv` and `LocalCollector` | Routed observations and the algorithm's rollout policy |
| Start training | `run_sync_training` | Logging, metadata, optional checkpoint restoration and the update loop |

Local assembly constructs the buffer host, then algorithm binding supplies and
validates its tensor schema. A distributed host may first construct an algorithm
without a buffer, obtain its declarations and allocate shared storage before
binding. Both paths keep model dimensions and data declarations in DexRL.

## Trace one collection and update

1. `TrainingEnv` exposes the task's configured observation groups and applies
   the declared raw observation/action handling.
2. `LocalCollector` calls the algorithm's rollout policy, steps the environment
   and records the declared experience, including recurrent state when required.
3. The local `SlotBuffer` makes complete data available under the selected replay
   rules. A horizon slot represents one environment's collected sequence.
4. `Algorithm.update()` acquires data and runs the learning method. Whole-horizon
   PPO/DAgger and off-policy window consumers choose different access patterns.
5. Optimization changes the learned networks. The next local collection uses
   the resulting rollout behavior; loggers record metrics and checkpoint utilities
   persist state at the configured boundaries.

The standard synchronous host performs collection and updates in sequence.
Replay rules that need an independently progressing producer must not wait on
that producer inside this loop. Binding validates those host requirements.

## Distinguish the model from its two uses

`ComposedPolicy` owns a [`neural_blocks`](neural-blocks.md) `BlockGraph`. Graph blocks define
encoders, fusion, action heads and value heads using named input/output tensors.
The policy adds RL-specific normalization and recurrent-state handling.

| Use | Entry point | Typical behavior |
| --- | --- | --- |
| Collection | `Policy.predict` through the rollout policy | Sample an action and emit the fields needed for training |
| Learning | `Policy.forward` | Score stored actions and build outputs for the loss |
| Playback | `PolicyPlayer` and its inference runtime | Reconstruct the saved policy and execute evaluation |

A teacher/student wrapper or recurrent policy may have additional state, so
call the declared rollout and policy interfaces rather than reaching into a
particular encoder. See [configuration and models](configuration.md) for the
explicit graph wiring.

## Keep data and optimization responsibilities separate

| Component | Owns | Does not decide |
| --- | --- | --- |
| `TensorSpec` declarations | Required fields, shapes and temporal storage requirements | GPU placement across external workers |
| `SlotBuffer` / `Buffer` | Data access and host storage semantics | Algorithm losses or return targets |
| `ReplaySampler` | Which resident data is selected | Minibatch order after acquisition |
| `Retention` and `FlowControl` | Data retirement and progress rules | Optimizer behavior |
| `MinibatchPlanner` | Order within the acquired training batch | Which data is resident in replay |
| `Algorithm` | Returns, losses, updates, targets and learning-state compatibility | Simulator construction or fleet scheduling |

Fresh-observation statistics use publication progress rather than counting
repeated replay samples. Reader schemas and recurrent snapshots follow the
algorithm's declarations. The [replay guide](replay-and-checkpoints.md) describes
the lifetime and context implications.

## Scale the local loop across GPUs

`torchrun --nproc_per_node=N` creates `N` training processes. Each owns a local
environment, collector, buffer and algorithm on its assigned device. In the
standard PPO path, ranks compute gradients from their local data and synchronize
through the distributed learning context. `--num_envs` is per rank.

This is different from starting independent rollout processes around one learner.
Algorithm-specific communication can add its own requirements—for example,
SAPG's donor transfers and fixed-cohort resume contract. A new algorithm must
declare and validate its supported distributed behavior.

## Understand which state survives an exit

| State | Lifetime / persistence |
| --- | --- |
| Environment and simulator physics | Owned by this invocation; closed at exit |
| Local replay contents | Owned by the buffer; do not infer persistence from a policy checkpoint |
| Model and optimizer state | Serialized according to the algorithm's checkpoint contract |
| Resolved run configuration | Recorded beside the checkpoint in `configs/dex_rl_exp.yaml` |
| Evaluation evidence | Recorded by the run or your comparison procedure |

`--resume` reconstructs the run and restores compatible learning state.
`--init_policy_ckpt` starts a new optimization run from selected learned
components. Neither option is a request to retain a live simulator between
standalone scripts.

## Choose the next layer

Stay with this local host when a synchronous learning loop fits your experiment.
Use DexScale when you need independent collectors,
persistent simulation workers or coordinated experiment operations. Its
`SharedSlotBuffer` implements DexRL's `Buffer` contract around shared storage;
the algorithm continues to own learning and replay declarations.

For implementation work, continue to [extending DexRL](extending.md) and the
[contract reference](reference.md). For practical commands, use the
[cheat sheet](cheat-sheet.md).
