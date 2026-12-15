# Live algorithm modification

A host can prepare a change with `Algorithm.prepare_modification(changes, checkpoint=…,
restore_training_state=False)` and apply the returned `Modification` through
`Algorithm.apply_modification`. Both calls must run on the training thread between
updates. Preparation validates supported paths and checkpoint structure without
changing training state. Distributed hosts must agree on validation and checkpoint
contents across all ranks before any application, and stop the cohort on an unexpected
application failure. These hooks do not themselves provide a command queue or collectives.

PPO accepts `num_epochs`, `num_updates`, `entropy_coef`, `value_coef`,
`bounds_loss_coef`, `clip_eps`, `max_grad_norm`, `target_tau`, and
`target_update_freq`. Target edits require an allocated target network. OffPolicy
accepts `gradient_steps`, `policy_delay`, `num_updates`, `max_grad_norm`,
`target.tau`, and `target.update_freq`. Both accept `optimizer.lr` when no scheduler
owns LR. Paths are relative to `algo_cfg`. Unsupported changes fail before application;
this is not a general configuration reload or network reconstruction API.

Checkpoint loading defaults to the `--init_policy_ckpt` scope: the policy's graph
weights and observation-normalizer statistics, because the weights were trained
under the donor's statistics. The value normalizer, optimizer state, counters and
critics are retained. The actor target is hard-snapped to the resulting policy state. Full
restore must be explicit and requires the current training state schema, including
optimizer layout. Replay and collector recurrent state are outside these hooks and
remain the host's responsibility. Callers should stage checkpoints on CPU.

A live `num_updates` must exceed completed updates (and PPO’s frozen-policy phase).
A `num_updates` change also moves the horizon of every linear or cosine LR ramp the
algorithm built from it (policy, critic, temperature), so the ramp and the loop budget
cannot drift apart. Explicit scheduler horizons (`T_max` or `lr_scheduler.num_updates`)
and separate critic budgets remain unchanged. A cosine ramp is re-anchored at its current
step on the new curve, including when the old ramp has reached its minimum. Adaptive
and constant schedules have no horizon. `clip_eps` reaches
the asymmetric critic's value clip. `max_grad_norm: .inf` switches clipping off, as the
config does. Setting `bounds_loss_coef` to zero removes that term. Zero `entropy_coef` or
`value_coef` sets its training weight to zero while retaining the diagnostic metrics.

Compiled execution rejects live changes. CUDA graph execution retires recordings
before mutation and records the next update again while retaining registered
training components. This costs time only when a change is applied; the algorithm's
ordinary update loop has no new polling or control work. A host changing update
budgets must also update its own loop budget.

Dex-scale exposes these hooks through `dex_scale learner modify RUN --config
experiment.py`, coordinates its learner cohort, and publishes loaded policy weights
through frozen blocking publication. See dex-scale's live modification documentation
for the supported workflow and hardware validation limits.
