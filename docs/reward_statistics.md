# External reward statistics

Standalone collection updates `RewardNormalizer` in environment step order.
External OffPolicy hosts bind the core `RewardStatisticsSource` before
`validate_external_collection()`. Binding and checkpoint restore may run in either
order: a checkpoint restored first holds its `collector_reward_statistics` entry
until the bind adopts it, so history is never counted twice. A bind after a bind, or
a source without `session_id`, fails on every rank with the same message (the faults
travel inside the gathered declaration). Other algorithms retain their existing
restrictions on external running reward normalization.

The assembled external `RolloutPolicy.reward_statistics` exposes a core
`RewardStatisticsCollector` when running reward normalization is configured.
Feed it each raw reward and terminal/truncation mask exactly once, in collector
order. The collector owns its per-environment discounted-return accumulator;
the learner owns normalization and applies it to raw replay rewards.

The collector's `statistics_config` (`{mode, gamma}`) and the learner's
`reward_statistics_config` must agree; the host transport carries the declaration and
refuses a mismatch at startup (dex-scale: the statistics store manifest).

The host publishes cumulative float64 `[count, mean, M2, max_abs]` snapshots before
making the corresponding horizon drawable. Only one rank contributes each
collector population. All learner ranks merge the disjoint populations and
replace their authoritative moments; repeated snapshots do not count twice.
The host source must preserve contributions independently of replay eviction,
shard placement and allocation replacement. It must return zeros for ranks that
do not own contributions. Read failures become a shared collective failure.

`session_id` identifies the experiment across learner replacements. Checkpoints
store the baseline separately from cumulative session contributions. Resuming
the same session requires its cumulative source history; loading into a new
session treats all saved moments as a baseline for new collection. Collector
return accumulators persist only while those environment streams remain alive.
This does not checkpoint simulator state or recover unpublished steps after a
collector crash. Scalar normalization requires no channel.

Observation normalization and RND statistics still use their existing learner-side
publication reads. They have not been migrated to this collector-owned streaming
model. A mixed-task experiment uses one sample-weighted reward distribution,
not separate task normalizers.
