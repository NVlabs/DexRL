# Replay window modes

The host `buffer` block selects one layout. Sampling, retention, flow control and
intake remain in `algo_cfg.replay`.

Those retention and flow-control settings build `ReplayRules`. Buffer/table
constructors and members use `replay_rules`; `policy` refers to the learned
control policy, and `policy_version` records the version that collected data.

Python callers use the same names:

```python
from dex_rl.buffers import ReplayRules, SlotBuffer

buffer = SlotBuffer(
    horizon=4,
    slots_per_round=8,
    capacity_slots=128,
    replay_rules=ReplayRules.from_config({"retention": "RecycleOldest"}),
    window_mode="trailing",
)
```

Coming from develop: `dex_rl.buffers.OnPolicyBuffer` and `ReplayBuffer` are gone;
`dex_rl.buffers.SlotBuffer` is the one local buffer and takes `replay_rules` and
`window_mode`. Replay sampling plugins inherit `dex_rl.core.replay_sampler.ReplaySampler`
(which also owns `Granularity` and `Contiguity`); retention and flow plugins inherit
`dex_rl.core.retention.Retention` and `dex_rl.core.flow_control.FlowControl`, with the
built-ins in `dex_rl.buffers.retention` / `dex_rl.buffers.flow`. `dex_rl.buffers.slot_view`
defines the per-unit `SlotView`; `dex_rl.core.buffer` defines `META_COLUMNS` for acquired
batches and `NotEnoughUnits` for unavailable claims/draws. Slot selection uses CPU NumPy
metadata; row selection has a separate Torch contract described below.

```yaml
buffer:
  capacity_slots: 131072
  learner_read: zero_copy
  window_mode: trailing  # default | logical | trailing
```

| Mode | Stored context | Training windows |
| --- | --- | --- |
| `default` | Collected horizon | Must fit inside one slot |
| `logical` | Each fragment once | May span linked slots from the same stream |
| `trailing` | Horizon plus declared trailing rows | Read one complete slot |

Omission selects `default`. Invalid values raise errors. Changing modes requires a new
buffer. Python callers pass `window_mode` to `SlotBuffer`; its implementation is
`src/dex_rl/buffers/slot_buffer.py`, and the package export remains
`from dex_rl.buffers import SlotBuffer`.

## Setup and ownership

Environment discovery supplies observation/action shapes before the algorithm
declares storage. The algorithm can be built with `buffer=None` and an explicit
`rollout_horizon`; `algo.tensor_specs(window_mode)` then returns its fields,
including recurrent snapshots and selective trailing rows. Assembly allocates or
attaches storage from these specs and calls `algo.bind_buffer(buffer)` before
training. Existing callers that construct the algorithm with a real buffer use
the same declaration and binding methods.

`bind_buffer` checks horizon and replay composition once, initializes or verifies
the schema, then exposes the buffer. Whole-horizon sampling defaults come from
the backing's actual retention rules. A second bind is rejected. Dex-scale's
`SharedSlotBuffer` is constructed with attached GPU storage and a fixed schema;
it does not act as a temporary spec collector. The `algo_tensor_specs()` override
remains the extension point for algorithm-specific fields, including downstream projects.

Both hosts use the shared composition check with `window_mode` and declared
`boundary_keys`. Logical/trailing modes require window consumers and per-step
context; per-slot boundary fields are rejected. All window consumers require
retaining storage, independently of their sampler's retained-pool declaration.
Shared intake validation requires a positive threshold within the local or shard
capacity; hosts supply their geometry and check publication delays and flow seeds.

`Buffer.metadata()` provides a detached CPU snapshot. Shared hosts copy under
their allocator lock; internal sampling uses the live table within the locked
selection operation. Snapshot memory scales with capacity and is allocated only
for explicit inspection. Closing a buffer rejects later reads and writes and is
idempotent. An active whole-horizon acquisition must exit before close; outstanding
window copies retain their source leases until completion.

Hosts use `Algorithm.validate_external_collection()` before allocating a shared
buffer so algorithm-specific collection constraints stay with the algorithm.
Network and optimizer enumeration, checkpoint serialization and restoration use
declared `Algorithm` methods; a host does not inspect the concrete learner's
private training fields. `Buffer` declares the readiness counters used during
intake. See [design principles](DESIGN_PRINCIPLES.md) for the component boundaries.

Dex-rl's `SlotTable` owns claims, selection, accounting, priorities and reset.
`index_logical` binds trajectory metadata to that table: mutations update the
physical columns and index together under the host's lock. Callers do not send
separate index notifications. TensorSpecs and replay rules are shared too.

Dex-scale separates `SharedGPUStorage` (IPC allocation, writes and client
lifetimes) from `SharedSlotBuffer` (learner reads and CUDA completion). Storage
and its schema outlive writer attachments. Sequential detach/reattach supports
1/2/4-block claims: finish GPU writes, abandon unfinished claims, close the client,
then create a fresh client with a new logical incarnation. COMPLETE data and
learner leases survive. This does not fence an overlapping old client's writes
or provide a scheduler API for arbitrary worker migration.

## Default configs and explicit variants

Every shipped SAC/TD3 default config uses `window_mode: logical`; only the explicit
`*_trailing_cfg.yaml` variants below select `trailing`. Those operating points
were measured on the previous per-step ring, where a window could start on any
transition and cross collection boundaries; logical windows give the slot
buffer the same eligibility. The Ant, Shadow Hand FF and Shadow Hand LSTM SAC/TD3
operating points were since retuned for wall-clock throughput (October 2026):
Shadow Hand FF collects one step per round, shadow_hand_lstm 4, shadow_hand_lstm_asym 16,
cartpole 4 (its LSTM configs 16), Ant 2; `capacity_slots × H` equals the tuned
ring's transition count. `default` mode would have forced
`rollout_horizon >= n_step + 1` (or the recurrent span), a quarter of the
updates per environment step and up to four times the memory at the same slot
count, which is why the first slot-layout drafts moved the horizons.

The feed-forward Ant and Shadow Hand FF directories also ship
`_trailing_cfg.yaml` variants, selected by `--config_path`; they include the
default config and change only `buffer.window_mode`:

```bash
python scripts/train.py --task Isaac-Ant-Direct --algorithm sac \
  --config_path configs/ant/dex_rl_sac_trailing_cfg.yaml
```

`default` mode stays available for any config through the override
`buffer.window_mode=default`; it then applies the in-slot eligibility below.

| Profile under `default` | Rows eligible for loss per slot |
| --- | ---: |
| Cartpole SAC / TD3 (H=4, `n_step: 1`) | 3 of 4 (SAC and TD3) |
| Ant SAC / TD3 (H=2, `n_step: 5`) | none: a window needs `n_step + 1` rows |
| Shadow Hand FF SAC / TD3 (H=1) | none: a window needs `n_step + 1` rows |

FF counts are `H - n_step`; recurrent counts are the union of loss rows after
burn-in over legal snapshot-aligned starts. Trailing mode makes all H rows of a
completed FF slot eligible. Logical mode extends eligibility as subsequent
contiguous fragments arrive; it cannot recover missing history at the beginning
of a stream. None of these counts guarantees a random sampler visits every
eligible row before eviction.

Historical reward figures in the config headers were measured on the per-step
ring; the logical layout reproduces its sample population (anchor sets and
`nstep_reward` / `discount` / `bootstrap_mask` / `next_obs` match the ring bit
for bit on synthetic data; 2045 of 2048 rounds drawable at the pre-October-2026
shadow_hand_ff geometry, the ring's `size - n_step`) but the runs have not been re-measured on
this branch. Keep conditions matched when measuring FPS, memory, return and
updates per fresh transition.

### Cost of logical draws

Logical windows are not free on the host. At the pre-October-2026 shadow_hand_ff
geometry (8,388,608 slots, 4,096 environments per block, batch 16,384, `n_step: 3` so a
draw spans four fragments) with CUDA payloads, one draw (`draw_anchors` +
`gather` + `end_draw`) costs 3.4 ms of host time single-threaded
(`draw_anchors` 1.9, `end_draw` 1.1, `gather` 0.13) against the develop ring's
0.7 ms; per round at `gradient_steps: 2` the buffer path is 7.7 ms
(`begin` / `add` / `end_rollout` 0.77, `read_since` 0.19) against the ring's
1.6 ms. Before the index optimizations the same draw cost 11.8 ms (8.8 / 2.5 /
0.2; 24.9 ms per round): a 65k-query `torch.searchsorted` recomputing the
already-known `used` mask, two sorts to dedupe anchors and leased slots, three
per-slot column reads for validation and a numpy sort inside every lease
release. What remains is mostly memory latency: four cold random passes over
the per-slot columns per draw (lease acquire and release, `times_trained` and
`transitions_drawn` accounting) plus the `versions` gather, then about a
hundred small CPU ops in sampling and chain building. Those small ops make the
path thread-sensitive: at 1,048,576 slots a draw costs 3.4 ms at one thread,
3.3 at four and 6.6 at the default pool of 23 on a shared host (the ring: 0.24
at every count), so `DistributedContext.from_env` caps intra-op threads at four
unless `OMP_NUM_THREADS` is set (torchrun sets 1). On CPU payloads the payload
gather itself (about 8 ms at one thread, identical for the ring) dominates.
Host RSS is unchanged at +459 MB for the per-slot columns. `default` mode is
refused at these horizons (a window would exceed the slot), so the shipped
configs cannot fall back to the cheaper layout; the remaining per-slot passes
are filed in `docs/TODO.md`. Re-measure with `scripts/bench/bench_replay_draw.py`.

### Standalone metadata cost

Retained `default` and `trailing` buffers keep a small derived summary per local
environment block. Status and lease changes refresh only affected blocks.
Counts, recent-round lookup and built-in uniform sampling use these summaries;
they no longer scan every allocated environment slot per draw. Sampling remains
uniform over individual drawable slots. Partial blocks and individual leases still exclude exactly the affected
slots. Custom sampling plugins retain the full per-slot metadata interface.
They still pay O(pool) per draw: `PrioritizedWindows` materializes
`view().drawable()` and normalizes priorities over the whole pool (about 127 ms
per 16,384-anchor draw at 8,388,608 slots on CPU, versus 0.03 ms for
`UniformWindows` through the block index). Benchmark custom samplers at the
intended occupancy; no shipped config enables one. The shared dex-scale table
cannot carry a process-private summary, so its `within=shard` draw scales with
shard size (about 2 ms over a 2.1M-slot shard).

The summary uses CPU Torch because allocation, retention and sampling bookkeeping
run synchronously on the host. It holds no payload and requires no GPU readback;
observations, gathered batches and training remain on the configured device.
Its storage scales with `capacity_slots / num_envs`. There is no additional knob.
Logical buffers use their existing trajectory index. Shared-memory dex-scale
tables do not use a process-private summary, which other writers could invalidate.

Separately from the summary, every `SlotBuffer` commits `slot_table.COLUMNS` at
construction: 41 B per slot of per-slot metadata, plus 16 B per slot of publication
tracking whenever `algo_cfg.replay.min_complete_slots` is set (all SAC/TD3 configs, any
window mode). That is about 163 MiB at the shipped shadow_hand_ff 2,998,272 slots and
about 27 MiB at ant's 499,712; the previous ring buffer held three ints. Every column except
`priority` is read on the default path and the shared dex-scale table must present
exactly `COLUMNS`, so sizing columns lazily would be a cross-repo layout change.

### Choosing window starts

`ReplaySampler.select(view, count, rng)` chooses resident slot IDs using CPU
metadata. For `default` and `trailing`, both hosts then call
`window_starts(count, max_start=..., stride=..., device=..., generator=...)`.
Storage supplies the inclusive bound (`H - span` for default, `H - 1` for
trailing); the sampler returns int64 row indices on the payload device. The
default implementation samples uniformly on the stride grid. An override can
change that distribution without modifying either buffer host, but must keep
the shape, bounds, stride alignment and device contract and avoid GPU readback.
The bind probe checks shape, bounds, device and the stride grid once on the
host (the grid at the algorithm's configured stride); the draw path does not
re-check them.

The standalone buffer initializes its private Torch generator on the first
window draw. It leaves the policy's Torch RNG untouched and keeps row selection
separate from its NumPy slot-selection stream. Exact same-seed replay batches
differ from the previous implementation, which drew with `torch.randint` from the
policy's generator: the generator changed, not the library. Distribution/coverage
checks, rather than old index sequences, establish parity.
This generator is not created for whole-horizon reads.

Logical mode does not call `window_starts`: eligible starts and their leases can
differ within a fragment. The shared index selects complete eligible slot/start
candidates through `select`, then uploads the resulting address map.

### Observation-normalizer progress

Off-policy algorithms call `Buffer.read_since(cursor, keys)` in both hosts. It
returns a publication cursor and private tensors shaped
`[num_transitions, *field_shape]` for newly published nominal rows that remain
resident. Claims, replay draws and duplicated trailing context do not advance
observation statistics. Delayed or out-of-order completion is tracked when the
slot becomes COMPLETE; a distributed reader selects only its shard's payloads.
`rounds=True` folds the same rows into whole collection rounds,
`[num_rounds * horizon, num_envs, *field_shape]` in time-major per-env order,
for consumers of per-env time series (the exploration module's return filter);
a round that only partially survived retention is refused rather than folded.
Both hosts implement the fold: the local buffer over its own rounds, the shared
reader over writer claims of `slots` (= `envs_per_rollout`) grid-aligned slots on
its shard in publication order. What a whole round is lives in one place,
`SlotTable.read_publications(whole_rounds=N)`, which both hosts call: a shard
boundary inside a round is refused there like a partial round (the dex-scale
learner rejects such a shard geometry at boot for a run with a module). The
algorithm asks for the fold only with an exploration module configured, so a
host reading with the two-argument contract keeps serving plain runs and fails
loud on that one; the module's cross-rank merge runs once per update on every
rank, not behind the per-shard fresh-rows test.
The algorithm advances its cursor after updating its normalizers. Publications
evicted before the read are unavailable and skipped.

`SlotTable.complete()` updates the shared `PublicationIndex`. Its per-slot
ordinal rejects old journal entries after slot reuse. Cursor selection and
source leases are atomic under the distributed allocator lock, including slots
already leased by another reader. The host releases those leases after the GPU
copies finish, without incrementing training accounting. Local reads use the
same index with serial collection. The publication clock survives `clear()`;
cursors remain valid within that storage lifetime. Start at zero for newly
bound storage; do not restore a cursor onto another allocation.

Publication tracking is allocated for window consumers only. The CPU Torch
index stores one ordinal and one journal entry per slot, plus a clock:
`16 * capacity_slots + 8` bytes (128 MiB at 8,388,608 slots). Using a journal as
large as capacity avoids repeated overflow when collection rounds exceed 64K
slots. Ordinary reads inspect only new journal entries. After more than one
capacity of unread publications, recovery scans the reader's slot range and
orders surviving entries by publication.

In a CPU metadata microbenchmark, reading 8,192 new publications took about
0.10 ms at 64K, 1M and 8.4M slots. At 8.4M slots with 131K new publications,
the capacity-sized journal took 0.38 ms versus 3.00 ms with a 64K journal
(23 CPU threads); with one thread the comparison was 1.31 versus 14.60 ms.
These measurements exclude GPU gathers and training; they establish no
end-to-end FPS improvement. A cold or lagged reader can still gather all unseen
retained payloads into private GPU tensors. That temporary allocation is not
bounded by the journal and can be large.

## Trailing rows

`TensorSpec.trailing_steps` declares extra rows for that field. Allocation is
`[H + trailing_steps, slots, *shape]`; fields with zero trailing steps remain
`[H, slots, *shape]`. There is no separate trailing buffer or sampler.

Feed-forward SAC/TD3 derive the lengths from `algo_cfg.n_step`:

| Field used by the algorithm | Trailing rows |
| --- | ---: |
| Target actor/critic observation input | `n_step` |
| Reward, terminated, truncated | `n_step - 1` |
| Terminal observation `final_<key>` (`truncation_bootstrap: terminal_obs`) | `n_step - 1` |
| Stored behavior log-probability, when required by n-step entropy | `n_step - 1` |
| Action or unused observation field | 0 |

Shared actor/critic input keys are stored once. Asymmetric critics also declare
their inputs. Selection is by TensorSpec field, not inferred slices inside a
packed observation. SAC/TD3 require actor input to compute the bootstrap action.
Cached learned embeddings are not substituted for raw target-network inputs.

`LocalCollector` writes the normal horizon and keeps a list of unpublished
handles and offsets. Subsequent step records supply just the declared fields
through `write_timestep`; after the final trailing row it calls
`complete_rollout`. Thus the slot stays `FILLING` until its context is complete.
The same future step is a main row in the next horizon. Tails longer than H can
leave several horizons pending. Reset abandons these handles before new data is
collected. Completed slots retain their context after successor eviction.

The buffer validates claims and writes; it does not maintain a pending-tail
queue. All payload operations use Torch on the configured device. Fresh-step
accounting counts H rows, not duplicated context. Return/episode semantics and
bootstrap assembly remain in the algorithm.

Trailing mode currently requires feed-forward SAC/TD3, retaining replay and
ordinary per-step context fields. Capacity must cover intake, pending tails and
one active collection horizon. The pending count uses the longest actual
TensorSpec tail, even when it exceeds the consumer's minimum window span; local
allocation validates this before creating payload tensors. It does not solve recurrent burn-in coverage;
incomplete final tails remain untrained rather than being silently shortened.

## Logical windows

`LogicalWindowIndex` owns continuity, eligible starts and generation validation.
It is shared with dex-scale, with no dependency on that host. A new collector
stream, missing fragment, abandoned write or overwritten generation cannot be
bridged. A draw leases all source fragments until the GPU gathers complete.

Logical mode supports feed-forward and recurrent window consumers with per-step
context; slot-level bootstrap fields are rejected. Existing recurrent snapshot
cadence/alignment constraints remain. Retaining replay and enough capacity for a
complete logical window are required. Readiness depends on contiguous data, not
just the total number of complete rows. Replay-ratio accounting still measures
fetched rows, including burn-in/bootstrap context.

Logical storage holds one descriptor per allocation block of environments,
referencing the physical slots. Each writer incarnation and environment group
has an ordered ring of these references. A worker can claim one, two or four
blocks; its environment offsets remain distinct across successive claims.
Changing a worker's environment batch starts new streams. A new writer starts
fresh stream identities; attaching a reader reconstructs existing rings from
the shared descriptors. No payload moves during either operation.

Logical retention chooses a contiguous group of allocation blocks for each
claim. `RecycleOldest` uses logical claim age; the physical table enforces state
transitions and leases. Copy-out may recycle unread data and waits when the
oldest group is filling or leased. Zero-copy protects selectable unread data.
The capacity budget is shared across workers; it does not reserve a fixed quota
for each worker. A custom retention implements `claimable_fragment(replay,
blocks)` to choose the first block of an aligned group, or returns `None` to
pace the writer. Overriding physical retention alone cannot silently change
logical retention.

Claims and publications append block IDs to a bounded journal. Readers update
only those ring entries and the candidate counts of affected predecessors.
Uniform sampling weights blocks by their legal starts and chooses an environment
offset uniformly, so larger workers contribute proportionally more anchors.
Leases filter proposed windows exactly without rebuilding every block's counts.
Before leasing, a draw checks every block it touches against the shared
descriptors (state and claim), which each table mutation stamps in the same
lock; a block recycled, freed or abandoned since the reader's last sync raises
instead of being gathered. Under heavy contention, a bounded-memory streaming
pass finds available starts or reports that none exist; it never holds partial
leases while waiting.

Let `R = capacity_slots / allocation_block_slots`. Shared descriptors use
56 bytes per block plus a bounded journal (at most 2 MiB); reader arrays and
candidate caches also scale with R, not the number of environments. At 8,388,608
slots and 4,096 environments per block, R is 2,048 and shared logical storage is
about 144 KiB. Python ring entries add O(R) references. Initialization, reset,
journal overflow and new `(span, stride)` layouts cost O(R). Two cached layouts
cover readiness and recurrent snapshot alignment. Physical slot bookkeeping
and GPU payload storage retain their existing sizes.

The bounded steady-state path applies to `UniformWindows`. Custom sampling
plugins, including `PrioritizedWindows`, retain their existing full-metadata
contract and still materialize eligible starts for selection. Benchmark them
separately at the intended occupancy. Same-seed batches may change after an
index implementation change; the sampling distribution remains uniform over
eligible starts. If reducing capacity for a comparison, reduce it in both modes.

## Flow-control host requirements

The standalone `SlotBuffer` rejects flow or sampling plugins that can gate a
learner or backpressure a writer. `LocalCollector` and the learner run serially;
blocking would wait on their own future progress, and propagating
`NotEnoughUnits` would abort training. Use `NoFlowControl` with non-gating
sampling locally. The plugin rules remain shared with concurrent hosts such as
dex-scale, where waiting and timeouts belong to the host.

Concurrent hosts must also validate intake against ReplayRatio's
guaranteed seed: `ceil(target) * round_slots >= required_intake_slots`.
Required intake includes context/publication delay and shard placement, not
just `min_complete_slots * H >= span`. Increasing tolerance affects steady-state
slack; it does not extend the guaranteed seed. Unsupported intake fails at bind
before collection. This conservative check does not change ReplayRatio's gates.

Whole-horizon consumers that retire data at consume need a separate steady-state
refill check through `FlowControl.validate_refill`: require
`tolerance_rounds * round_slots >= target * required_intake_slots`, including
shard placement in the intake. A seed can satisfy the first batch while the
later writer budget cannot refill it. For `round_slots=4096`, an 8192-slot batch
and target 2, `KeepKUses(2)` therefore requires tolerance of at least 4. The host
rejects smaller tolerances instead of changing pacing or silently overriding
the configuration. A retention with a fixed `max_slot_reads` also rejects a
target above that limit at composition. These checks add no per-claim work or
GPU synchronization. Retention without consume-time retirement does not need
the refill bound; arbitrary sampler/expiry rules can have additional constraints.

## Distributed companion

Dex-scale reads this YAML's `buffer.window_mode` after applying its existing
`task_args`/CLI overrides. For example, `task_args={"buffer.window_mode": "trailing"}`
selects trailing for that experiment. `NodeConfig.replay_buffer.window_mode` is
rejected; distributed capacity/read settings still belong to `NodeConfig.replay_buffer`.
The resolved mode configures the algorithm and all shared-buffer participants.
Dex-scale owns physical field mapping, shared-memory metadata, locks, CUDA IPC
and copy completion.
Its collector fills trailing rows directly; published slots remain shard-local.
Trailing mode supports multiple learner shards. Logical mode currently requires
one learner shard per node. Distributed runs refuse the cudagraph-tree compile modes
(`reduce-overhead`, `max-autotune`); use `compile_mode: default`, optionally with
`cuda_graph` for the replayed step. Elastic learners need eager execution without
CUDA graphs from launch (`compile_mode: null`, `cuda_graph: false`): the host admits
even the initial learners through a membership change, which refuses a compiled or
recording step runner. Adding or removing collectors alone is not a membership change.

`SlotBuffer` and dex-scale's `SharedSlotBuffer` implement the same `Buffer`
interface. Dex-scale does not instantiate the standalone `SlotBuffer`; both call
the shared `SlotTable` operations.

## CPU/GPU boundary

Payload allocation, trailing writes and gathers use Torch on the configured
device. With CUDA buffers, observations and actions stay on GPU. Collector
pending-handle bookkeeping and process locks remain on CPU. Logical index math
uses Torch CPU operations over shared metadata so validation and leasing stay
atomic under the host lock without a CUDA synchronization. Only packed addresses
are uploaded; observation/action payloads never stage on CPU. The existing slot
lease column has a zero-copy CPU Torch view for duplicate-safe `index_add_`
updates. These writes remain under the distributed host's allocator lock.
Logical training resolves row coordinates on the payload device; full CPU
`LogicalDraw.rows` and `.columns` tables materialize only when diagnostics request
them. Standalone fresh-observation queries read logical block descriptors rather
than rescanning all environment slots. Default/trailing slot columns use a
pinned asynchronous upload on CUDA; their row starts are generated on the payload
device through `ReplaySampler.window_starts`. Minibatch ordering runs on the training
device; version stratification uses fixed-size scans without reading group counts
back to CPU. The slot table and `ReplaySampler.select` use NumPy metadata and RNG,
with zero-copy Torch views at those boundaries. The sampler's `window_starts`
uses Torch instead. Moving allocator decisions to GPU
requires a different synchronization protocol, not just a library replacement.

## Implementation boundaries

Local `SlotBuffer` owns collection and reads on one thread. Dex-scale has one
learner reader, `SharedSlotBuffer`, over `SharedGPUStorage`; custom consumers use its raw
`acquire_horizons()` context, while dex-rl uses the `Buffer` interface.
The context replaces separate wait/consume calls and releases the read on exit.
`GPUReplayBuffer` was removed; import the replacements from `dex_scale.replay_buffers`.
In dex-rl, `OnPolicyBuffer` and `ReplayBuffer` were removed (no aliases); use `dex_rl.buffers.SlotBuffer`.

Both hosts keep GPU payloads on device. The distributed reader holds source
leases until GPU reads finish because writers run independently: through the
copy for copy-out reads, or through the update for zero-copy reads.
Local default/trailing draws need no such leases; logical draws also coordinate
their address lifetime with the local CUDA stream. This timing belongs to the
host, while selection and accounting belong to `SlotTable`.

Modes compose existing mechanisms: trailing adds TensorSpec rows, logical adds
`LogicalWindowIndex`, and default uses in-slot windows. There are no per-mode
buffer subclasses. Algorithms own return assembly.

## Tests

```bash
python -m pytest tests/test_window_mode.py tests/test_logical_windows.py tests/test_logical_incremental.py tests/test_trailing_steps.py -q -o addopts=''
```
