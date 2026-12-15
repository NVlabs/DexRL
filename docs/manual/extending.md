<div id="extend-dex-rl"></div>

# Extend DexRL

Add learning behavior where it belongs: an algorithm defines optimization, a
policy defines model behavior, and a replay plugin defines data-selection rules.
Assembly connects concrete components. Hosts consume declared interfaces rather
than discovering a new algorithm's private attributes.

## Choose the extension boundary

| Change | Start from |
| --- | --- |
| New encoder, fusion or action/value head | Model blocks and their YAML presets |
| New loss or optimization schedule | Algorithm loss and optimizer-step declarations |
| New learning method | `Algorithm` plus registered assemblers |
| New resident-data selection | `ReplaySampler` and its `Requirements` |
| New retention or pacing rule | `Retention` or `FlowControl` |
| Different minibatch ordering | `MinibatchPlanner` |
| New simulator task | Task registration, observation schema and learning YAML |

## Add a task configuration

Register the environment with Isaac Lab/Gym and provide its DexRL YAML entry
point. Bundled registration lives in `dex_rl.task_configs`, which owns the
mapping to the sibling `configs/` data tree. Avoid importing a generic top-level
`configs` package from an external project.

For an external task, supply `--task_module` to import its registration. During
development, `--config_path` can select an explicit YAML without changing the
registered entry point. Declare observations and dimensions explicitly, then
verify a small local run before expanding environment count or changing host.

See the [task configuration source guide](../../configs/README.md) for filenames
and entry-point keys. Every registered model block needs a corresponding preset;
put architecture in that preset and graph wiring at its use site.

## Add an algorithm

Use the existing [PPO assembly](../../src/dex_rl/algos/ppo/assembly.py) and
[registration](../../src/dex_rl/algos/ppo/__init__.py) as a concrete example.
`register_algorithm` records the class and its algorithm/rollout assemblers.
An optional buffer assembler is needed only when the default local host is not
the right construction path.

The registry uses four distinct operations:

| Verb | Meaning |
| --- | --- |
| Build | Construct a model from configuration |
| Load | Restore model behavior from a checkpoint |
| Setup | Wire already constructed components |
| Assemble | Build the components for a run and set them up together |

An algorithm implements `update()` and returns named training metrics. A
whole-horizon implementation may also support `train_on(batch)` for hosts that
acquire the batch. Declare required storage with `tensor_specs(window_mode)`;
bind and validate it through `bind_buffer(buffer)` before collection begins.
Do not make algorithm code depend on a concrete local or shared storage class.

## Declare integration hooks explicitly

The current [`Algorithm`](../../src/dex_rl/core/algorithm.py) contract includes:

| Hook | Integration purpose |
| --- | --- |
| `tensor_specs`, `bind_buffer` | Data declarations and host compatibility |
| `networks`, `networks_for_sharing`, `optimizers` | Named model/optimizer ownership and inference publication |
| `prepare_checkpoint`, `checkpoint_state`, `restore_checkpoint` | Coordinated preparation and algorithm-owned state persistence |
| `validate_external_collection` | Refuse features that require local ordered collection |
| `reward_statistics_config`, `bind_reward_statistics` | Declared collector-statistics transport when needed |
| `prepare_modification`, `apply_modification` | Explicitly supported learner changes at a coordinated boundary |
| `validate_membership_change`, `prepare_membership_change`, `finish_membership_change` | Opt-in host-coordinated learner-membership changes |
| `close` | Release algorithm-owned resources |

Presence of a hook is not universal support: base modification methods refuse
unsupported edits, and membership support is explicitly declared and validated.
The host coordinates the operation; the algorithm owns its learning-state
constraints. Do not infer that a standalone script exposes every host operation
as a CLI flag.

## Add replay behavior

A custom [`ReplaySampler`](../../src/dex_rl/core/replay_sampler.py) inherits the
core ABC and declares `Requirements`. Its `select(view, count, rng)` reads CPU
metadata and returns indices into the supplied `SlotView`. Declare the columns
it needs, whether it requires retaining storage, whether it can gate learning,
and whether successive draws rotate through a retained pool.

For default/trailing windows, `window_starts` returns valid row starts on the
payload device within the host-supplied bounds and stride. Logical mode uses the
shared trajectory index for eligible anchors. The host owns locking and gathers;
the sampler does not reach into buffer storage or copy GPU results to the CPU
to choose rows.

Configure built-in plugins by their class names, and external plugins by dotted
class paths. A new retention or flow-control rule must declare its capabilities
so composition can reject deadlocks or incompatible semantics at binding.
Minibatch planners operate after acquisition; they do not replace replay
sampling.

## Validate the contract before a long run

Test configuration rejection, tensor declarations, policy shapes, replay
composition and checkpoint round trips without Isaac Sim where possible. For a
change to replay, use the repository's focused CPU selection:

```bash
python -m pytest -m replay_buffer -q -p no:cacheprovider
```

Check the complete CPU-visible suite in a matching dependency environment:

```bash
CUDA_VISIBLE_DEVICES= python -m pytest tests/ -q
```

Then qualify the actual task/model on the simulator with a bounded run. A CPU
contract test establishes that an interface behaves correctly; it does not
establish learning convergence, multi-host GPU behavior or task success.

Follow the repository's [development guidance](../../AGENTS.md) and shared
coding principles when changing implementation. This manual is maintained in
`dex-rl/docs/manual`; update the owning page alongside a public API change.
