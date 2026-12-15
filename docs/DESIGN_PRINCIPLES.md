# dex-rl design principles

Dex-rl owns algorithms and reusable replay semantics. Dex-scale supplies process
orchestration, shared memory, CUDA IPC and distributed read lifetimes. Assembly
chooses implementations; algorithms and collectors use declared interfaces.

## 1. Declare communication at component boundaries

The training interfaces live in `dex_rl.core`: `Algorithm`, `Buffer`, `Policy`,
`Collector`, `MinibatchPlanner`, `RolloutPolicy`, and their data types.
`VecEnv` is a structural protocol for environment adapters. Not every core class
is abstract: `RolloutPolicy` is an extensible inference wrapper, and `TensorSpec`,
`RolloutRecord`, `RolloutHandle` and `Batch` are shared data contracts.

Replay plugin ABCs are `core/replay_sampler.py::ReplaySampler`,
`core/retention.py::Retention` and `core/flow_control.py::FlowControl`. Their
built-ins live under `buffers`; the CPU `SlotView` schema stays there too.

Add a method or declaration to the owning interface before calling it across a
component boundary. Do not inspect concrete buffer classes, private attributes,
or an algorithm's network layout to discover an undeclared capability. Concrete
assembly may import implementations to construct them. Internal storage helpers
may compose concrete classes without introducing an ABC for each helper.

Hosts enumerate networks and optimizers through `Algorithm.networks()` /
`optimizers()`, validate independent collection with
`validate_external_collection()`, and delegate checkpoints to
`checkpoint_state()` / `restore_checkpoint()`. Readiness counters are part of
`Buffer`; distribution parameter keys are declared on `Policy`. Shared training
helpers still live on the core `Algorithm`, so `core` is not a signatures-only
package.

## 2. The buffer stores fields and serves rows

`SlotBuffer` stores a slot per environment horizon. Its shared `SlotTable` owns
claims, selection, accounting and retention. Dex-scale's `SharedSlotBuffer`
implements the same `Buffer` interface over shared storage; it does not wrap the
standalone `SlotBuffer`.

The buffer accepts row counts and `TensorSpec` declarations. It does not compute
GAE, n-step returns, bootstrap masks or loss targets. The main operations are:

| Purpose | `Buffer` contract |
| --- | --- |
| Declare storage | `create_from_specs(specs)` |
| Write a nominal horizon | `begin_rollout(policy_version)`, `add_timestep(handle, **fields)`, `set_batch_tensor(handle, name, value)`, `end_rollout(handle)` |
| Supply trailing context | `write_timestep(handle, row, **fields)`, then `complete_rollout(handle)` |
| Abandon an unpublished horizon | `abandon_rollout(handle)` |
| Read whole horizons | `with buffer.acquire() as batch:` |
| Draw window anchors | `draw_anchors(sampler, count, span=span, stride=stride)` |
| Gather selected data | `gather(rows, cols, keys)`, `gather_boundary(cols, keys)`, `snapshot_at(rows, cols)` |
| Finish a window read | `end_draw()` in `finally` after gathering |
| Read fresh statistics input | `read_since(cursor, keys)` |

`rows` and `cols` are coordinates owned by the active draw. In logical mode,
temporal offsets may cross physical slots; only the buffer resolves those
coordinates. The host retains leases until the corresponding GPU work finishes.
The distributed learner adapter rejects collector writes; its independently
scheduled writers use dex-scale's storage API.

## 3. Algorithms own targets and tensor declarations

On-policy algorithms call `utils.returns.compute_gae`. Off-policy algorithms draw
rows with `algos.off_policy.replay.draw_nstep` / `draw_sequences` (the transition
window, the bootstrap observation) and reduce them with `compute_n_step_rewards`
inside the critic step (`OffPolicy._reduce_windows`). The Q loss combines these
reward parts with the network bootstrap. New target arithmetic belongs in these
algorithm/loss layers, not in storage.

The algorithm declares which fields it needs. A per-slot `terminal_<key>` stores
one boundary observation; it can recover one additional in-slot anchor. It does
not supply several future transitions. Multi-step context is supplied by
`TensorSpec.trailing_steps` or logical continuity. Algorithms derive trailing
lengths and select actor/critic inputs; collectors fill those declared fields.

## 4. Compose replay behavior by declaration

Replay sampling chooses resident units; `MinibatchPlanner` orders an acquired
training batch. Retention decides residency, and flow control decides when a
writer or learner may progress. Their config lives in `algo_cfg.replay`;
`buffer` selects capacity, read mechanism and window mode. Reserve `policy` for
the control policy being trained.

`ReplaySampler`, `Retention` and `FlowControl` declare requirements checked when
an algorithm binds its buffer. Hosts additionally validate their scheduling,
intake, shard and window constraints. These checks reject unsupported
combinations; they do not prove liveness for arbitrary plugin implementations,
worker failure or an undersupplied runtime.

The shared composition check accepts `window_mode` and `boundary_keys` from each
host. Logical/trailing require window consumers and per-step context, so per-slot
boundary fields are rejected by the same rule in both hosts.

A plugin lives anywhere importable and is selected by dotted class path. Built-in
class names are also accepted. Extend its public contract rather than adding
class-name branches to a host. `ReplaySampler.select` uses the current NumPy slot
view and RNG. Its `window_starts` hook chooses default/trailing row starts with
Torch on the requested device and accepts an optional generator. This separates
CPU ownership decisions from GPU row sampling without an index readback. Logical
mode selects fully eligible slot/start candidates through the shared index;
it does not call `window_starts`.

## 5. Discover first, declare second, allocate third

Environment discovery supplies shapes before the algorithm declares tensors.
Build the algorithm with `buffer=None` and an explicit `rollout_horizon`, obtain
`algo.tensor_specs(window_mode)`, allocate the selected host, then call
`algo.bind_buffer(buffer)` before training. Binding validates composition and
initializes or verifies the schema. It is performed once.

This setup sequence does not expose a partially initialized buffer to readers
or writers. Dex-scale publishes readiness after declaration, allocation and
binding. Changing schema or window mode requires new storage.

## 6. Keep reusable semantics separate from host mechanisms

Dex-rl owns `SlotTable`, `LogicalWindowIndex`, canonical `TensorSpec` declarations
and return assembly. Dex-scale owns shared metadata locks, CUDA IPC, shard
routing, publication and completion waits. The local host can make progress on
one thread only; the distributed host can wait for another process. That
scheduling difference belongs in the host.

Payloads and minibatch ordering run on their configured Torch device. Small CPU
metadata operations coordinate claims and leases without reading GPU payloads
back. A Torch CPU view does not replace a process lock. GPU completion must
precede storage reuse, even if making that wait visible affects a benchmark.

An algorithm using supported `Buffer` operations and declared fields should run
on both hosts without a host-specific algorithm branch. A new storage capability
needs an interface change and implementations or explicit rejection in each
host. The current limits are listed in [replay window modes](replay_windows.md).

## 7. Fail at the boundary and keep verification scoped

Invalid declarations, missing required fields and unsupported combinations raise
with the relevant setting named. Do not hide them with fallback values or
compatibility aliases. Verify shared semantics with CPU tests and distributed
lifetime behavior with GPU/IPC tests; simulation, FPS and convergence each need
their own measurements.
