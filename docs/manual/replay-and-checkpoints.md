# Replay and training state

Replay determines which experience can train the policy. Checkpoints determine
which learned state can continue into another process or experiment. Make both
choices explicit before changing the next trial.

For a hands-on checkpoint workflow, follow
[compare and continue an experiment](tutorial-iterate.md). The
[architecture page](architecture.md#understand-which-state-survives-an-exit)
places these state lifetimes in the standalone process.

## The local buffer contract

Algorithms declare their data with `TensorSpec` and read it through `Buffer`.
`SlotBuffer` implements the local host. `LocalCollector` writes the tensors
required by the rollout policy and algorithm, then optimization consumes that
experience.

One **slot** holds one environment's horizon. With `N` environments and a horizon
of `T`, one collection fills `N` slots with `N × T` nominal transitions.
`capacity_slots × T` is nominal payload capacity; context rows, recurrent
snapshots and temporary optimization tensors add memory.

For whole-horizon consumers, `buffer.batch_slots` controls the acquired batch.
For window consumers, omit that field and use the algorithm's draw size and
`algo_cfg.replay.min_complete_slots` intake. Capacity must fit the declared
geometry and context, not merely the eventual minibatch.

## Separate four replay decisions

| Decision | Contract / setting | Effect |
| --- | --- | --- |
| Sample | `ReplaySampler` / `algo_cfg.replay.sampling` | Select resident horizons or window anchors |
| Retain | `Retention` / `algo_cfg.replay.retention` | Retire or recycle resident data |
| Pace | `FlowControl` / `algo_cfg.replay.flow_control` | Decide when collection/consumption can proceed |
| Arrange | `MinibatchPlanner` / `algo_cfg.planner` | Visit an acquired training batch during optimization |

PPO/DAgger start from whole-horizon rules. SAC/TD3 start from uniform window
sampling and retaining storage. Each algorithm declares its defaults; configure
only intended differences and review the resolved configuration.

Standalone collection and optimization are sequential. Rules such as
`ReplayRatio` or freshness gates that need an independently advancing writer
cannot be transplanted into that loop. Composition validation rejects an
unsupported host/rule pairing before collection.

## Choose how windows cross horizon boundaries

| `buffer.window_mode` | Data behavior | Main consequence |
| --- | --- | --- |
| `default` | A draw stays within one physical slot | Starts without sufficient context are ineligible |
| `logical` | A logical index follows trajectory fragments across slots | Context can span physical boundaries without duplicating payload |
| `trailing` | Writers append the future rows declared by the algorithm | Extra storage and delayed publication until context is complete |

Window width includes algorithm context: return steps, recurrent sequence and
burn-in where applicable. Episode termination and time-limit truncation remain
distinct because bootstrapped targets treat them differently. Recurrent state
snapshots belong to the declared window starts.

The registered Ant SAC/TD3 recipes (`dex_rl_sac_cfg.yaml`, `dex_rl_td3_cfg.yaml`)
select logical windows; their `*_trailing_cfg.yaml` variants select trailing windows. Changing
layout changes eligibility and publication behavior; historical reward results
do not establish convergence of a changed window configuration. The detailed
[replay window design](../replay_windows.md) covers coverage, memory and
mode-specific restrictions.

## Advance normalizers from fresh experience

Observation statistics should advance from newly published nominal rows,
not repeated replay draws or extra trailing context. `Buffer.read_since`
provides publication progress scoped to one storage lifetime. A cursor from a
discarded buffer cannot be reused for a new allocation.

This distinction matters for retained experience: an item may train the model
many times while contributing once to fresh-observation statistics. Follow the
algorithm's declared normalization and exploration contracts rather than
updating normalizers inside a custom replay sampler.

## Keep the complete run artifact

| Artifact | Role |
| --- | --- |
| `nn/*.pth` | Algorithm-owned checkpoint state |
| `configs/dex_rl_exp.yaml` | Recorded model, task and learning configuration |
| Checkpoint attachments | Additional algorithm state referenced by the artifact |
| Logs and evaluation records | Evidence of training outcome and policy behavior |

Checkpoint presence means state was saved; it does not by itself establish a
successful training outcome. Restore using the algorithm's checkpoint API, which
owns its schema and compatibility checks. Physical simulator state is separate
from saved learning state.

## Continue a run or start a new trial

| Intent | Option | What it restores |
| --- | --- | --- |
| Continue the same training run | `--resume /path/to/checkpoint.pth` | Algorithm training state, optimizer/scheduler state and progress |
| Initialize a new trial from learned behavior | `--init_policy_ckpt /path/to/checkpoint.pth` | By default policy weights and observation statistics; fresh optimization and counters |
| Evaluate behavior | `scripts/play.py --checkpoint ...` | Inference reconstructed from the saved configuration and weights |

For example, continue Ant PPO with a larger total update budget:

```bash
python scripts/train.py --algorithm ppo --task Isaac-Ant-Direct \
    --num_envs 1024 --no-wandb \
    --resume /path/to/run/nn/checkpoint.pth \
    algo_cfg.num_updates=500 algo_cfg.minibatch_size=8192
```

The new budget is a total target, not an additional-update count. Checkpoint
optimizer/scheduler restoration remains authoritative. Warm starts have a
different purpose: a new trial keeps fresh optimization state. Advanced
`init_components` selections require compatible native checkpoint components;
they do not turn a warm start into full-state continuation.

Keep the recorded task selectors and environment configuration when resuming.
The run loader adopts them from the checkpoint, with explicit current overrides
taking precedence per key. Check the algorithm's supported distributed resume
and topology before changing world size; SAPG has the explicit
[versioned resume contract](algorithms.md#sapg).

## Use another host without changing ownership

DexScale's `SharedSlotBuffer` implements the same core contract around shared GPU
storage. Its host owns IPC, leases, client lifetimes and distributed allocation
changes. Those operations can have replay-reset and compatibility consequences
that do not arise in the local sequential loop. Consult the
DexScale learner lifecycle when using
that host rather than inferring its behavior from `--resume` here.
