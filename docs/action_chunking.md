# Synchronous action chunks

Multi-action chunks support PPO, native synchronous SAPG and synchronous DAgger. SAC/TD3 retain
single-action collection and reject larger chunks; off-policy macro-action
replay requires separate integration work.

Multi-action SAC/TD3 integration belongs in follow-up work owned by the
off-policy algorithm maintainers. It must address replay transitions,
target/discount semantics, reset handling, and local/distributed collection.
Updating shared action metadata or single-action test fixtures does not
establish multi-action off-policy support.

## Actions and storage

Set `policy.graph.action_head.action_chunk_size` on the Gaussian action head.
Multi-action outputs and diagonal distribution parameters have event shape
`(chunk, action)`. Single-action policies retain `(action,)`, with no singleton
chunk axis. Full covariance uses a
joint Cholesky factor over the flattened event. Checkpoints retain the head's
chunk size.

The environment advances once per control action. The shared
`ActionChunkExecutor` handles local and dex-scale collection: one inference
produces a chunk, one buffer row records that decision, and control hooks run
for every physical step. Single-action execution bypasses chunk bookkeeping.

`rollout_horizon` and `algo_cfg.seq_length` count control steps and must contain
whole chunks. `decision_horizon` and `decision_seq_length` count buffer rows.
Feed-forward policies use one decision per training sample.
`minibatch_size` counts decision rows, including recurrent window rows; it must
fit the acquired batch, which can contain several rollout rounds on a
distributed host. `assemble_buffer(decision_horizon=...)` takes the algorithm's
resolved decision horizon.

Core assemblers also publish `decision_horizon`, `decision_seq_length` and
`decision_snapshot_stride` on the rollout policy. Hosts use these resolved
values and validate attached storage once. For PPO/DAgger, the snapshot stride
equals the sequence length; existing single-action off-policy overlapping
windows use their configured stride.

An explicit `minibatch_size: null` resolves when the algorithm binds its buffer,
from the bound batch's decision rows and decision sequence length; hosts do not
resolve it themselves.

## Returns and losses

For chunk length K, the decision reward is ∑[j = 0 … K − 1] γʲ rⱼ over valid
controls. Continuing decisions use γᴷ and λᴷ for GAE, preserving the configured
control-step discount and trace-decay interval. Timeout bootstrapping discounts
by the executed prefix length and uses the **decision-start value proxy**.
This preserves the existing approximation for auto-reset environments without
terminal observations; it does not evaluate the state immediately before a
timeout inside the chunk. Continuing decisions use the next decision's value.

Each environment's `action_valid_mask` is a contiguous prefix ending at its
first termination or truncation. Later controls send zero commands until the
shared decision boundary. Zero is a real action in an absolute action space;
the reset state can move during this padding. Padding contributes no policy
reward, auxiliary sample, BC action or per-environment training diagnostic.
Episodes that start and end entirely during padding are excluded from collected
episode statistics. The decision's done flag retains its first valid reset.
Ordinary per-environment diagnostics are averaged over all valid control
contributions, including the terminal control. Their contribution counts use
the same dashboard namespace as the metric, so distributed gates can weight
partial chunks and defer when there are no contributions. Scalar tensors are
snapshotted before the environment can reuse them. Global scalars remain
supported and include every physical control step: an already reduced scalar
cannot be separated into valid and padded environment contributions. Use
per-environment values for diagnostics that require reset masking.
Evaluation still measures physical steps.

`RolloutPolicy.act` returns borrowed consumed observations, including
`record.extras["critic_obs"]`; it no longer makes an intermediate critic copy.
Collectors must persist these inputs before `env.step` or any other observation
mutation. Both local and distributed collectors write them directly into rollout
storage before executing the action. Custom hosts must follow the same ordering
for single-action and chunked policies.

Evaluation and playback retain the shared chunk boundary for in-step episode
resets, including synchronized resets of every environment. Recurrent state
resets immediately and cached controls for reset rows become zero until fresh
observations arrive at the next boundary. An explicit environment reset instead
pairs with `PolicyRuntime.reset()` without a done mask, discarding the chunk and
restarting inference immediately.

PPO uses one joint likelihood ratio per decision. Its adaptive learning-rate
KL sums over the executed prefix. The BC KL objective averages over valid
control actions, keeping its weight in per-action units. All masked BC modes
normalize by the valid-control count across learner ranks, so different reset
rates do not give a rank's shorter prefixes extra weight. The local loss is
scaled for DDP gradient averaging; its rank average equals the pooled objective.
Single-action BC retains its unmasked mean. Review clipping,
entropy and KL thresholds when increasing chunk length. Diagonal rollout
likelihoods retain the sampled per-action statistics, including saturated tanh
draws; complete decisions retain the original joint sampling likelihood.
For diagonal multi-action heads, these sampled terms are a declared transient
prediction output: `per_control_log_prob` has shape `(…, K)`. Resolved wiring
derives its bus key from the mapped joint log-probability key unless explicitly
renamed. The executor consumes it before collection writes the row. Single-action
and full covariance heads do not emit this output. Prefix masking belongs to
execution, keeping policy prediction independent of environment reset state.
Variance-weighted BC uses the first batch/sequence sample's inverse variance
for each chunk offset and action coordinate, shared across the other samples.
Non-KL BC compares the student's base Gaussian parameters to the teacher's
stored base parameters, for both single-action and multi-action heads. This
deliberately corrects single-action truncated BC: previously it compared the
student's truncated moments to the teacher's untruncated parameters, producing
nonzero loss even for identical distributions. Tanh BC previously raised because
the transformed distribution has no analytic mean; parameter regression now
supports it. Unsquashed Gaussian BC retains its existing values. Use KL when the
objective should compare the complete transformed distributions.

## Native SAPG

SAPG uses PPO's decision rows for its on-policy trajectories and relabeled
donors. Donor TD targets use the folded decision reward and discount the next
exploit-coefficient value by γᴷ. A timeout instead uses the executed prefix
discount and the decision-start exploit value proxy. Terminations receive no
bootstrap. These rules also apply to donor shards transferred between ranks.
The single-action donor target is unchanged.

SAPG retains one full-horizon recurrent actor window and a feed-forward central
critic. Its capture admission check counts decision windows, including donor
augmentation and the planner's absorbed final minibatch. Existing restrictions
remain: no auxiliary heads, external collection,
retained replay or elastic membership.

The coefficient log-standard-deviation table supplies one flat row covering the
action head's full event. Derive its width from the head declaration using the
existing config resolver; the Gaussian head views that row as a chunk without
copying. For a graph with these block names, configure:

```yaml
policy:
  graph:
    action_head:
      action_dim: ${action_dim}
      action_chunk_size: 4
    action_head_log_std:
      action_dim: ${eval:'${policy.graph.action_head.action_dim} * ${policy.graph.action_head.action_chunk_size}'}
```

This fragment supplements the existing SAPG graph and wiring. Declare
`action_chunk_size: 1` for the single-action case; the derived table width and
action interface then retain their original dimensions. Existing single-action
configs can also keep their direct `action_dim: ${action_dim}` table declaration.

## Decision-level intrinsic rewards

PPO RND assigns one novelty bonus per policy decision, using the observation at
the next decision boundary. For multiple actions, an endpoint reached after a
reset or padded controls is excluded from the bonus, observation/reward
statistics and predictor training. Invalid values are sanitized before network
evaluation; fixed-size masks preserve CUDA graph compatibility. Statistics still
advance only for newly acquired rollout rounds.

The RND return filter discounts once per decision using `gamma ** K`, derived
from the algorithm's control-step gamma. An excluded endpoint adds zero novelty
but still discounts the previous return: physical time elapsed during that
decision. It contributes no sample to the running return statistic. All-invalid
initial rollouts emit zero bonus and defer divisor diagnostics until a valid
sample exists. Single-action and off-policy RND retain their existing unmasked
next-observation behavior, including post-reset observations.

## Teacher cadence and observation freshness

A DAgger teacher's chunk length must divide the student's. Each teacher call
runs at its own chunk boundary on the state just reached by the environment.
The control-step duration must match the teacher's training environment;
changing simulation decimation is not part of action chunking.

The optional environment capabilities are:

- `request_policy_observation(required)`: refresh the full student pack for
  the next student inference.
- `request_observation_keys(keys, camera=...)`: refresh only the teacher's
  declared inputs at an intermediate teacher boundary.
- `request_camera_observation(required)`: capture images independently of
  student feature packing, including evaluation video windows.

State teachers need no intermediate image capture or augmentation. Vision
teachers need fresh images at their own boundaries, declared by
`algo_cfg.vision_obs_keys`. Environments without selective access refresh the
whole pack for the teacher; environments without cadence hooks continue to
return fresh observations every step. Each optional capability is resolved
independently at construction. An environment that defers student-only producers
must still keep rewards, critic inputs and auxiliary geometry current.
Input snapshots survive reused simulator buffers until storage writes finish.

## Future auxiliary supervision

One student forward at decision t predicts a native `(…, K, D)` event for
multiple controls, or `(…, D)` for a single control.
Offset s predicts the state at t + s + 1: each prediction is one control step
ahead of its corresponding action. Recurrent decision time remains a separate
leading axis. No intermediate student forward or image capture is needed;
environments must refresh auxiliary geometry after every physical control.

Every `step()` supplies each declared `aux_<name>` through
`info['aux_info'][name]` with shape `(N, D)`. Missing or incorrectly shaped
labels raise. The shared executor copies each multi-action label before the
next control can mutate it; single-action targets retain the direct vector.
Future supervision does not require reset labels. Image augmentation and
teacher reset inputs retain their own reset-info requirements.

`aux_valid_mask` is a distinct bool `(…, K)` event for multiple controls, or
`(…)` for one control, declared only with auxiliary supervision. The terminating
or truncating control is invalid because automatic
reset labels belong to the next episode. Every subsequent padded slot is also
invalid. The action mask includes the resetting action; the auxiliary mask
excludes its label. Terminal-state target capture is not supported.

Each feature loss keeps its existing reduction: L2 vector norm, or the mean
over features for MSE, L1 and Huber. The loss is the **total usable prediction
error divided by the number of usable predictions**, across batch, time, chunk
and learner ranks. There is no chunk-length multiplier: grouping the same
predictions into chunks leaves their loss and gradients unchanged. Invalid
predictions contribute neither to the numerator nor the denominator; an entirely
invalid batch has zero loss. Coefficients are unchanged. Normalization pools only
valid sample/offset labels per feature,
retaining the inverse-standard-deviation weighting formulas. Invalid NaN labels
are excluded before arithmetic. Empty batches leave running statistics
unchanged and produce finite zero auxiliary gradients.
BC and auxiliary metrics are averaged across learners once at the update boundary,
so reported values reflect the same pooled objectives as their gradients. Reporting
retains the existing average over optimizer steps; other diagnostics remain local.
Distributed DAgger and PPO with registered auxiliary losses use one reporting
`all_reduce` per update, including single-action policies. Plain PPO without
auxiliary losses skips it. The collective uses the distributed context's current
membership; every rank participates with the same declared metric keys and shape.

MLP heads declare either legacy `output_dim` or explicit `output_shape`.
Auxiliary configs use `output_shape: "${chunk_shape:${policy.graph.action_head.action_chunk_size},D}"`
(substitute the concrete feature width for D). The resolver omits the singleton
axis. A legacy single-step auxiliary head retains `(D,)` without changing its
checkpoint keys, parameter shapes, weights or random state. Larger chunks
require a matching explicit shape and new head weights. The output view does
not copy; generic non-auxiliary vector heads retain their existing format.

Single-action policies use the post-step label and exclude reset-crossing labels
from the loss, usable prediction count and normalization statistics.
L2 uses a vector norm to keep zero-error gradients finite. Floating point
rounding can differ slightly from an explicit square/sum/square-root expression.

Hosts store the actual post-transform student observations and borrowed critic
inputs **before** stepping.
Local `SlotBuffer.pre_step` writes its portion durably, and `post_step` validates
the completed row and advances once. Shared storage retains its existing direct
copy or P2P ownership. Trailing context uses the same pre/post ordering. Policies
do not keep a redundant observation snapshot; consumers of `last_obs` must
finish copying before advancing the environment. The same lifetime applies to
`record.extras["critic_obs"]` and trailing context. Debug finite checks validate each
physical reward before normalization or metric accumulation.

## Useful follow-up: native macro execution

An environment-native `step_chunk` could reduce repeated Python dispatch and
synchronization costs by accepting a whole action chunk. It is out of scope for
these MRs and is not a merge requirement. A follow-up should measure the benefit
and preserve physical control duration, native teacher cadence, per-control
rewards and reset/timeout flags, padded commands, reached-state auxiliary labels,
and independently scheduled image capture. Increasing simulation decimation
alone does not satisfy that contract.

Deferred work is tracked in [TODO](TODO.md#action-chunking).
