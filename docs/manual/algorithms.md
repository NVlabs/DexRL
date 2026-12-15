# Choose an algorithm

An algorithm name selects learning behavior and a matching task configuration.
The task must provide the required observations, action space and model YAML;
changing `--algorithm` alone does not make every task support every method.

| Algorithm | CLI selection | Data and model requirements | Start from |
| --- | --- | --- | --- |
| PPO | `--algorithm ppo` | Whole horizons; actor and value prediction | [Ant PPO YAML](../../configs/ant/dex_rl_ppo_cfg.yaml) |
| DAgger | `--algorithm dagger` | Student observations and compatible teacher supervision | Task-specific vision or state distillation YAML |
| SAC | `--algorithm sac` | Retained replay windows, stochastic actor and Q ensemble | [Ant SAC YAML](../../configs/ant/dex_rl_sac_cfg.yaml) |
| TD3 | `--algorithm td3` | Retained replay windows, actor and Q ensemble | [Ant TD3 YAML](../../configs/ant/dex_rl_td3_cfg.yaml) |
| SAPG | `--algorithm sapg` | Synchronous collector with the configured exploration/exploitation ladder | Task-specific SAPG recipe and [design note](../sapg_design.md) |

The [algorithm registry](../../src/dex_rl/algos/registry.py) owns name resolution and
assembler registration. External algorithms can register their own class and
assemblers; the training parser deliberately does not hardcode an allowlist.

## PPO

PPO collects whole horizons and computes returns and advantages in the algorithm.
The policy may contain its value head or use a separate privileged critic. Start
with [the Ant quickstart](quickstart.md) before changing model or replay behavior.

The most common controls are:

| Setting | Purpose |
| --- | --- |
| `rollout_horizon` | Environment steps collected before the local update |
| `algo_cfg.num_updates` | Training budget |
| `algo_cfg.num_epochs` | Visits to the acquired batch per update |
| `algo_cfg.minibatch_size` | Rows used by each optimization minibatch |
| `algo_cfg.optimizer` | Optimizer class and parameters |
| `algo_cfg.lr_scheduler` | Schedule class and parameters, if configured |
| `algo_cfg.normalization` | Explicit observation, reward, value and advantage normalization |

Keep the batch, sequence length and minibatch geometry compatible. Target-anchored
surrogate variants are explicit algorithm settings with additional requirements;
they are not interchangeable with the task's default PPO objective. Refer to
[`PPOConfig`](../../src/dex_rl/algos/ppo/config.py) and the task YAML for the resolved
choice.

## DAgger

DAgger collects a student trajectory together with teacher supervision. Select
a task that registers its distillation YAML and supply `--teacher_ckpt`.
`--distill_modality vision` selects the vision recipe; `state` selects the
state-based recipe when the task provides one.

Work through [vision distillation](tutorial-distill.md) for the maintained
task-independent workflow, including recipe prerequisites, teacher validation, model
routing, a bounded training budget and student playback.

The teacher checkpoint must include its recorded configuration and expose inputs
compatible with the environment. A vision student also needs its camera fields,
encoder/fusion blocks and declared augmentation configuration. These are task
requirements, so the Ant PPO walkthrough is not a drop-in vision-distillation
example.

Distillation recipes can use behavior cloning alone or combine supervised and RL
losses. Inspect the task's `algo_cfg` rather than assuming that all DAgger runs
optimize the same objective. See
[DAgger assembly](../../src/dex_rl/algos/dagger/assembly.py) and
[configuration](configuration.md#route-observations-by-role).

## SAC and TD3

Both methods use the [off-policy implementation](../../src/dex_rl/algos/off_policy/algo.py).
Their actor objective, entropy behavior, target updates and return calculation
are configured explicitly. The `q_critic` block declares the Q ensemble and its
optimizer; the policy graph declares the actor.

| Setting | Meaning |
| --- | --- |
| `algo_cfg.batch_size` | Number of sampled items per draw |
| `algo_cfg.gradient_steps` | Optimization work per update |
| `algo_cfg.n_step` | Return context required by a sample |
| `algo_cfg.recurrent` | Sequence, burn-in and state behavior for recurrent recipes |
| `algo_cfg.replay.min_complete_slots` | Per-buffer intake required before learning begins |
| `buffer.capacity_slots` | Physical local replay capacity in horizon slots |
| `buffer.window_mode` | Physical-slot, logical-window or trailing-context layout |

Off-policy recipes omit whole-horizon `buffer.batch_slots`. Their sampling size
comes from `algo_cfg.batch_size`. Retaining storage and valid context are required
even when a custom sampler does not explicitly ask for a retained pool.

The linked Ant SAC/TD3 recipes select logical windows at their authored capacity and intake.
Reducing `algo_cfg.num_updates` does not shrink that allocation or the data needed
before the first update. Review [replay geometry](replay-and-checkpoints.md)
before using a smaller machine or changing the horizon.

## SAPG

SAPG combines exploration and exploitation through an explicitly configured
collector ladder and donor trajectories. Integer block IDs are model inputs;
the playback wrapper supplies the exploitation ID when the caller omits it.
Use a task's SAPG configuration rather than adding a coefficient to a PPO model.

The implementation requires a fresh local rollout and refuses independent
external collection. Its distributed resume uses version-3 checkpoints with
rank-ordered process RNG state, the recorded world size and compatible SAPG
configuration. This restores training state, not physical environment state.
Historical distributed checkpoints that saved only the writer's RNG state cannot
provide that resume contract.

The [SAPG design note](../sapg_design.md) details the donor estimator,
observation packing, compatible artifacts and completed validation. Its
large-rank interruption/restart qualification remains separate from CPU
checkpoint tests.

## Evaluate the behavior you intended to learn

Use the saved run configuration when playing a checkpoint. Keep task settings,
evaluation seeds/limits and checkpoint selection explicit across comparisons.
Reward is useful evidence, but changes to shaping or scale require checking task
success and failure behavior as well.

Continue with [configuration and model graphs](configuration.md),
[replay and checkpoints](replay-and-checkpoints.md), or
[extension contracts](extending.md) for a new method.
