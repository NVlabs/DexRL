# SAPG training and checkpoint contracts

## Corrected donor estimator

Select donor trajectories by their stored integer block IDs, including after row
permutations. Explicit per-collector coefficient lists are optional; the default
retains the current descending 50→0 ladder slice. Under xrank, the exploit band
stays on rank zero for reporting; explicit assignments validate that constraint.
One fresh local rollout remains
required, and external dex-scale collection remains refused.

Donor V(s,0), V(s',0), terminal bootstrap, advantage baselines and value-clipping
anchors are computed under the exploit block before the update. Stored behavior
log probabilities and recurrent states remain unchanged. On-policy rows retain GAE.
This corrects the previous acting-value estimator and changes future training;
frozen experiment results are not evidence for the new estimator's convergence.

Augmentation reuses shuffled output allocations. Cross-rank transfers scatter
only receiver shards. The terminal critic observation column is consumed by the
exploit bootstrap. Integer model inputs use ordinary embedding tables; float
coefficient values are mapped once when constructing the collector ladder.

## Observation and checkpoint boundaries

`pack_policy_obs: true` concatenates ordered `obs_groups.obs` at the environment
boundary. Existing `obs_groups` alone preserves named actor inputs. Live and final
observations use the same packing and raw clip. `clip_observations: 10` is separate
from `normalization.obs.clip: 5`. The SAPG rollout wrapper applies that same raw
bound to privileged critic observations; other algorithms retain their behavior.
SAPG's small playback wrapper supplies the exploit block ID. Deployment packs
its inputs at the host boundary; shared policy ABCs have no preparation hooks.

Use `python -m scripts._migration.convert_sapg_checkpoint SOURCE CONFIG OUTPUT_DIR`
once for pre-merge artifacts. Config must be resolved. The converter retains original
bytes, writes new parameter keys and integer graph wiring, removes obsolete tail
metadata, and records source/output SHA-256 hashes. Tensor row order is unchanged.
Exports are warm-start/inference only: optimizer and resume state are deliberately
removed rather than claiming trajectory-equivalent resume after an estimator change.
Runtime models and checkpoint loaders have no SAPG legacy migration paths.

## Reporting and warm starts

Collector metrics are exploit-only and per-rollout; there is no second collector
FIFO. EarlyStopMonitor retains its own window/plateau behavior. Hosts derive masks
from the ladder and use the generic collector mask argument.

Warm starts load policy weights by default.
`init_components` is the explicit opt-in extension to that decision for SAPG
finetuning: requesting critic/value-normalizer weights does not restore optimizer,
schedule, counter, or RNG continuation state.

`init_components` is the only warm-start selector. Default: policy only. Both
pretraining initialization and assembly finetuning explicitly select policy, critic
and value normalizer. Optimizers, counters, schedules and RNG remain fresh.

Keep sample-variance synchronized normalization with the centered second reduction:
subtracting squared means loses accuracy for large-offset observations. Keep critic
clip_eps, nonfinite-gradient safeguards, episode_cumulative aggregation and the
exploration batch-adaptation hook: the active recipe consumes them.

Distributed learner resume uses version-3 checkpoints with rank-ordered process
RNG state, the frozen world size and SAPG configuration. The shared synchronous
loop calls `prepare_checkpoint()` on every rank before rank-zero writes periodic,
best or final checkpoints. CPU two-rank tests cover distinct streams and optimizer
restoration; 16-rank interruption/restart remains unqualified. Physical
environment state is not checkpointed. Old single-rank version-2 checkpoints remain
supported; old distributed writer-only RNG checkpoints cannot be resumed.

Raw observation clipping is independent when `clip_observations` is authored,
including explicit null to disable it. For legacy configs/snapshots without the
field, resolve the enabled observation normalizer's clip;
a disabled obs normalizer contributes no raw clamp. Save that resolved value into
new snapshots so training, periodic evaluation and playback agree. SAPG recipes
explicitly set raw 10 and normalized 5.
