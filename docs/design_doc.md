# dex-rl architecture

Dex-rl provides algorithms, policies, collectors and replay components that can
be assembled into a local or distributed training loop. Dex-scale hosts these
algorithms with independently scheduled rollout workers and shared GPU storage.
Algorithm code communicates through the declared interfaces in `dex_rl.core`;
assembly selects concrete implementations.

This document describes the current implementation. The
[design principles](DESIGN_PRINCIPLES.md) describe the extension rules, the
[config guide](../configs/README.md) defines the YAML interface, and
[replay window modes](replay_windows.md) covers coverage, memory and host limits.

## Package responsibilities

```text
dex_rl/
├── core/                 interfaces, records, TensorSpec and plugin construction
├── algos/
│   ├── registry.py       algorithm and assembler registration
│   ├── ppo/             PPO update and assembly
│   ├── dagger/          distillation update and rollout behavior
│   ├── off_policy/      SAC/TD3 updates and replay target assembly
│   ├── losses/          loss arithmetic
│   └── batch_samplers/  ordering within an acquired training batch
├── buffers/              local storage, shared slot semantics and window indexing
├── collectors/           local environment collection
├── models/               graph-backed policies, critics and construction
├── nn/blocks/            reusable neural-network graph blocks
├── config.py             resolved run configuration and environment dimensions
└── utils/                returns, normalization, distribution, checkpoints and logging
```

`build_*` constructs a component from configuration. `load_*` restores a
checkpoint. `setup` wires existing components into an algorithm. Registered
`assemble_*` functions build the appropriate components from a resolved run
configuration. These construction paths may know concrete types; a training
algorithm does not need to identify its buffer host.

## Component contracts

| Boundary | Interface and data |
| --- | --- |
| Host → algorithm | `Algorithm`: declaration, buffer binding, update, external-collection validation, named networks/optimizers, checkpoints and lifecycle |
| Algorithm / collector → buffer | `Buffer`, `Batch`, `RolloutHandle`, `TensorSpec` |
| Collector → inference | `RolloutPolicy.act()` returns a `RolloutRecord`; observation and recurrent-state hooks live on that wrapper |
| Inference / learning → policy | `Policy`: named tensor bus, `predict`, `forward`, `dist_param_keys`, normalizers and recurrent state |
| Collector → environment | `VecEnv` protocol: `reset` and `step` |
| Training loop → collector | `Collector`: iteration, statistics, reset and close |
| Update → minibatch ordering | `MinibatchPlanner.plan()` yields `(epoch, indices)` |
| Update → loss | `Loss` declarations and `LossRegistry` route tensor inputs and metrics |
| Buffer host → replay plugins | Core `ReplaySampler`, `Retention` and `FlowControl` declarations; buffer `SlotView` columns |

Core includes ABCs, structural protocols and concrete records. The purpose is an
explicit shared contract, not an abstract class for every internal helper.
Fields and operations required across a boundary belong on that contract. A host
must implement a supported capability or reject it explicitly; it must not
silently infer it from a concrete class name or a private attribute.

The core `Algorithm` also contains shared training helpers used by its subclasses;
it is not a dependency-free collection of signatures. Reusability is enforced at
the public component boundary. Internal helpers such as `SlotTable` and
`LogicalWindowIndex` are concrete shared implementations.

## Environment discovery and construction

Observation and action dimensions come from the live environment. The host
loads the native YAML, applies overrides, supplies environment information, and
resolves runtime shapes before building networks or tensor declarations.

The buffer setup order is:

1. Build the algorithm with `buffer=None` and an explicit `rollout_horizon`.
2. Read `algo.tensor_specs(window_mode)` to obtain the complete schema.
3. Allocate or attach the selected buffer host using that schema.
4. Call `algo.bind_buffer(buffer)` once, before collection or training.

Binding checks the horizon, sampling/retention/flow composition and the host's
capabilities, then initializes or verifies the declared fields. An already
allocated distributed host verifies the schema. It is not a placeholder that
captures declarations and becomes usable later. Dex-scale signals readiness
only after binding succeeds.

For a local caller, constructing an algorithm with a real `SlotBuffer` performs
the same declaration and bind steps. With a built `policy`, algorithm `cfg` and
adapted `env`, the basic loop is:

```python
from dex_rl import LocalCollector, PPO
from dex_rl.buffers import SlotBuffer

buffer = SlotBuffer(horizon=32, slots_per_round=4096, device="cuda")
algo = PPO(policy, buffer, cfg)
collector = LocalCollector(
    env, policy=algo.rollout_policy, buffer=buffer,
    rollout_horizon=32, num_envs=4096,
)

for _ in collector:
    logs = algo.update()
```

This is the default one-round, free-after-use host. Retained replay additionally
needs its declared replay rules, capacity and intake; use the resolved task
config and assembler for those settings.

## Policies and neural-network graphs

`Policy` defines training and inference over dictionaries of named tensors.
`ComposedPolicy` implements this contract using a `neural_blocks.BlockGraph`.
An encoder, action head, value head or auxiliary predictor is a graph block;
config wiring selects its inputs and outputs. The old Python backbone/head
constructor interface is removed.

```yaml
policy:
  obs_specs:
    obs: {shape: ['${obs_dim}'], dtype: float32}
  graph:
    encoder:
      _include: dexrl:blocks/encoders/mlp.yaml
      input_dim: ${obs_dim}
      hidden_dims: [64, 64]
      inputs: [obs]
      outputs: {embedding: emb}
    action_head:
      _include: dexrl:blocks/action_heads/gaussian.yaml
      input_dim: 64
      action_dim: ${action_dim}
      inputs: {emb: emb, action: action}
      outputs: {loc: loc, scale: scale, log_prob: log_prob, entropy: entropy}
      predict_inputs: {emb: emb}
      predict_outputs: {loc: loc, scale: scale, action: action, log_prob: log_prob, entropy: entropy}
    value_head:
      _include: dexrl:blocks/value_heads/linear.yaml
      input_dim: 64
      inputs: {emb: emb}
      outputs: {value: value}
```

Once dimensions are resolved, `models.factory.build_policy` constructs the
policy. `load_policy` restores parameters and normalizer state; the normalizers'
clips come from the run's recorded `algo_cfg.normalization`, since a clip is
configuration rather than checkpoint state. A separate
`Critic` can consume privileged observations; off-policy `QCritic` owns its Q
ensemble and target networks. The algorithm's declarations determine which
observation fields enter storage. Host writers fill only declared fields.

Recurrent state belongs to its network owner. The rollout wrapper exposes state
snapshots as declared fields; buffers place them on the snapshot grid. Algorithms
request snapshots through `Buffer.snapshot_at` rather than inspecting LSTM
internals. Network lifecycle methods release transient state owned by that
network.

## Buffer hosts and shared replay semantics

```text
Buffer                                  dex-rl interface
├── SlotBuffer                          standalone host
│   ├── Torch tensor storage
│   └── SlotTable                       shared replay implementation
└── SharedSlotBuffer                    dex-scale learner adapter
    └── SharedGPUStorage
        ├── TensorStore                 GPU allocation and CUDA IPC
        ├── SharedMetadata              process-shared CPU columns and lock
        ├── SlotManager                 scheduling, worker/shard coordination
        │   └── SlotTable               same dex-rl implementation
        └── P2PCopyProcess              optional remote-device write copies
```

`SlotTable` owns claim selection, legal state transitions, training accounting,
priorities and reset. Its mutations notify the logical index when configured.
Hosts call those operations under their own lock; they do not update the index
independently. Dex-scale does not construct a local `SlotBuffer` inside its host.

An algorithm sees `Buffer`; a dex-scale writer sees `SharedGPUStorage`. The
reader adapter handles the learner's leases and CUDA completion, while storage
owns allocations, IPC attachments and writer operations. This concrete
composition remains internal to the distributed host.

### Window layouts

One `buffer.window_mode` selects `default`, `logical` or `trailing`. Its default
is `default`. Dex-scale applies `task_args["buffer.window_mode"]` to the dex-rl
YAML before assembling both the algorithm and storage. Distributed capacity and
read mechanism remain in dex-scale's `NodeConfig.replay_buffer`; it cannot define a second window mode.

| Mode | Mechanism | Main constraint |
| --- | --- | --- |
| `default` | Windows stay inside a collected slot | Boundary rows can remain ineligible as loss anchors |
| `logical` | `LogicalWindowIndex` links fragments by stream and claim generation | Needs contiguous context; one learner shard per node in dex-scale |
| `trailing` | Selected TensorSpecs allocate future context rows | Publication waits for context; current algorithms support feed-forward SAC/TD3 |

These modes compose declarations and indexing. They do not introduce buffer
subclasses for each layout. The algorithm derives trailing lengths from its
target needs and declares only the actor/critic observation keys required for
bootstrap. Shared keys are stored once. The collector writes future rows and
publishes when every declared field is complete.

### Read and target ownership

Whole-horizon algorithms use `with buffer.acquire() as batch:`. `Batch.flat`
and `Batch.windows` provide training views. The context owns the read lifetime
and releases it on exit.

Off-policy algorithms use `draw_anchors`, `gather`, `gather_boundary` and
`snapshot_at`, then call `end_draw()` in `finally`. A logical draw's coordinates
may cross storage slots; only `gather` resolves them. A gathered tensor is private
only after its GPU copy completes, so shared source slots remain leased until
then.

`algos.off_policy.replay` draws reward windows and selects bootstrap inputs.
`utils.returns.compute_n_step_rewards`, called by the critic step, computes
discounted reward parts; the Q loss applies the network bootstrap. PPO/DAgger
compute GAE in their algorithm layer. No target formula lives in the buffer.

`done[t]` marks an episode start at observation `t` for recurrent resets and
on-policy masks. Off-policy return assembly reads separate `terminated[t]` and
`truncated[t]` transition-end fields. A physical slot boundary is not an episode
boundary. Fresh-statistics reads exclude duplicated trailing context and do not
increment training accounting.
Both hosts provide `Buffer.read_since(cursor, keys)` for newly published,
surviving nominal rows. The algorithm advances its cursor after updating
observation statistics; claims and replay draws do not advance it. See
[publication tracking and memory limits](replay_windows.md#observation-normalizer-progress).

### Sampling and minibatches

`algo_cfg.replay` configures replay sampling, retention, flow control and intake.
Their ABCs live in `core/replay_sampler.py`, `core/retention.py` and
`core/flow_control.py`; built-in implementations remain under `buffers`.
Replay samplers choose stored slots or window anchors. Retention decides when
data can be reclaimed. Flow control may pace either side only when the host can
make independent progress. The local host rejects gating/backpressure plugins.

`algo_cfg.planner` configures `MinibatchPlanner` for ordering inside an acquired
batch. `EpochPermutation` supplies the default epoch order.
`VersionStratifiedBatchSampler` balances the batch's policy-version mix across
minibatches; it does not correct a loss for stale behavior data.

Plugin declarations are checked during binding. Hosts also check intake,
publication delays and shard constraints. Passing these checks is not a
guarantee of throughput or convergence for an arbitrary plugin combination.
Both hosts pass `window_mode` and `boundary_keys` to the shared composition
checker, which rejects non-window consumers and per-slot boundary fields for
logical/trailing layouts.

## Device and process boundaries

Rollout payloads, model computation, gathers and minibatch ordering use the
configured Torch device. CPU metadata coordinates ownership under the shared
allocator lock without copying observation payloads back to CPU. The current
slot table and `ReplaySampler.select` use NumPy; logical indexing and local block
summaries use CPU Torch views. Neither representation makes concurrent mutations
atomic. `ReplaySampler.window_starts` chooses default/trailing row indices with
Torch on the payload device; the host supplies bounds and stride. Logical mode
instead selects complete eligible slot/start candidates through its index.

Local default/trailing draws own a private Torch row generator initialized on
the first draw. This leaves the policy's RNG untouched, but changes exact seeded
replay batches compared with the former NumPy row sampling. GPU row indices
stay on device; CPU accounting uses the selected slot IDs it already holds.

Changing writer attachments must not recreate owner storage. A sequential
detach finishes writes, abandons that client's unfinished claims, and closes
the client. A new logical incarnation prevents a reattached worker from joining
its new trajectory to old fragments. COMPLETE data and learner leases survive.
Overlapping old/new writer fencing and scheduler-driven migration are separate
capabilities; see the mode documentation before using them.

## Extension and verification

Add algorithm fields through `TensorSpec` and emit their values through the
rollout record/collector contract. Add a new target in the algorithm/loss layer.
Add replay behavior through sampler, retention or flow declarations, and
minibatch ordering through `MinibatchPlanner`. Register algorithm assemblers to
make host construction explicit. A capability missing from a shared interface
needs an interface change before a cross-component call is added.

Local CPU tests exercise replay semantics, declarations and composition. GPU/IPC
tests exercise publication, reads and teardown with independent clients.
Simulator runs verify integration; matched FPS/memory runs and reward studies
answer different questions. The fast replay suite is:

```bash
python -m pytest -m replay_buffer -q -p no:cacheprovider
```

Use [README.md](../README.md) for installation, runnable training commands and
the simulator environment. Open work is tracked in [TODO.md](TODO.md).
