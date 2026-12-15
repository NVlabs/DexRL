# Configure learning and policy models

A DexRL run combines a registered **task**, a declarative **learning
configuration** and a **host**. This page describes local training; host-specific
placement and process settings belong to that host's manual.

For a worked configuration change with evaluation and continuation, complete
[tutorial 2](tutorial-iterate.md). To edit a model and validate its forward paths,
follow [customize a policy graph](tutorial-policy-model.md).
Use the [cheat sheet](cheat-sheet.md#put-a-setting-in-the-right-place)
when you only need a setting's location.

## Resolve the task configuration

`--task` selects the Isaac Lab task and `--algorithm` selects its matching
DexRL YAML entry point. Use `--task_module` for an external registration module,
or `--config_path /path/to/config.yaml` to use an explicit learning YAML.

1. Load the YAML with DexRL's loader and expand `_include` directives.
2. Apply learning and environment overrides.
3. Create the environment and discover observation/action schemas.
4. Fill declared runtime dimensions and resolve OmegaConf references.
5. Assemble the policy, algorithm and buffer, validating their shared contract.

Use `load_yaml` through the [configuration/assembly path](../../src/dex_rl/utils/dex_rl_cfg.py);
plain `yaml.safe_load` does not expand includes. `???` is a mandatory
placeholder. A missing observation key or an unresolved dimension is an error
before collection rather than a request to guess a shape.

| Input | How it affects the run |
| --- | --- |
| `--task` and `--task_module` | Select and register the environment |
| `--algorithm` and optional `--distill_modality` | Select the registered learning YAML for that task |
| `--config_path` | Replace registered learning-YAML selection with an explicit file; the task is still required |
| `_include` | Expand a block preset relative to its file or registered include scheme; sibling values override preset values |
| Bare learning `key=value` arguments | Override the selected learning configuration before construction |
| YAML `env` plus CLI `env.*` | Configure the task; CLI leaves take precedence |
| Checkpoint restoration | Restore the state requested by resume or policy initialization after compatible assembly |

For a recipe you intend to keep, follow the [editable YAML exercise](tutorial-iterate.md#2-make-a-small-inspectable-recipe).
When moving a YAML outside its original directory, preserve the include targets
or change them to the portable `dexrl:` scheme. Copying the bundled Ant file
directly to `/tmp` leaves its relative `../blocks/...` paths pointing elsewhere.

The recorded YAML is a configuration record, not a substitute for checkpoint
state. In particular, full resume restores optimizer/scheduler state; a new
learning-rate value in the launch YAML does not reset that restored optimizer.

## Put each value in its owning section

| Section | Examples | Responsibility |
| --- | --- | --- |
| Run settings | `rollout_horizon`, `save_interval`, `evaluation` | Collection horizon, persistence and evaluation schedule |
| `algo_cfg` | `num_updates`, `optimizer`, `normalization` | Learning behavior and optimization |
| `policy` | `obs_specs`, `graph` | Actor model and its declared inputs |
| `critic` | Privileged observation model and optimizer | Separate state-value network for PPO/DAgger |
| `q_critic` | Graph, ensemble size and optimizer | Action-conditioned values for SAC/TD3 |
| `obs_groups` | Actor, critic and teacher input lists | Environment observation routing |
| `env` | Task-owned configuration fields | Environment construction |
| `buffer` | `capacity_slots`, `batch_slots`, `learner_read`, `window_mode` | Local storage mechanism |
| `algo_cfg.replay` | Sampling, retention, flow control and intake | Shared replay behavior |
| `algo_cfg.planner` | Minibatch planner | Ordering within an acquired training batch |

The training budget is **`algo_cfg.num_updates`**, not a top-level `num_updates`.
The optimizer and scheduler use dotted class paths with constructor parameters.
Normalization uses explicit nested blocks rather than flat `normalize_obs` or
`reward_scale` keys.

## Override a local run

Pass learning overrides as bare `key=value` tokens after the script flags:

```bash
python scripts/train.py --algorithm ppo --task Isaac-Ant-Direct \
    --num_envs 1024 --no-wandb \
    algo_cfg.num_updates=100 algo_cfg.minibatch_size=8192 \
    algo_cfg.optimizer.lr=0.0001
```

Environment overrides use `env.<field>=value`. Task-native selector tokens such
as `physics=NAME` and `renderer=NAME` are forwarded to the task's parser and
recorded; valid names come from the task's declared presets.

When switching optimizer or scheduler classes, replace the whole configuration
block. Changing only its `type` can leave arguments from the previous class.
Keep the recorded `configs/dex_rl_exp.yaml` with the resulting checkpoint so
later evaluation uses the actual resolved experiment.

### Update an older command

Use the current owning keys when adapting an older recipe:

| Intent | Current form |
| --- | --- |
| Limit training to a small run | `algo_cfg.num_updates=20` |
| Change the learning rate | `algo_cfg.optimizer.lr=0.0001` |
| Change an Ant encoder width | `policy.graph.encoder.hidden_dims=[256,128,64]` with matching downstream dimensions |
| Change the rollout length | `rollout_horizon=16`, with compatible batch and sequence settings |
| Stop once a reward target is reached | `score_to_win=VALUE`; this is not an update/time limit |

Top-level `num_updates`, `agent.params.config.*` and the old
`policy.backbone.*` layout do not describe the native configuration shown here.
Model fields are under the actual named block in `policy.graph`. A newly created
key can produce an `[override] note` in sections without owner-level key
validation; inspect it and the resulting graph instead of assuming the key was
used.

## Wire a graph of named blocks

A composed policy owns a `neural_blocks.BlockGraph`. `policy.graph` is a
mapping of stable block names to configurations. Block presets supply
architecture; the include site supplies graph wiring. The
[`neural_blocks` overview](neural-blocks.md) explains the framework itself.

This complete policy fragment follows the Ant model's encoder and heads:

```yaml
obs_dim: ???
action_dim: ???
policy:
  obs_specs:
    obs: {shape: ['${obs_dim}'], dtype: float32}
  graph:
    encoder:
      _include: dexrl:blocks/encoders/mlp.yaml
      input_dim: ${obs_dim}
      hidden_dims: [256, 128, 64]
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

`obs` is an environment input. The encoder's `embedding` output becomes `emb`
on the tensor bus; both heads read a width-64 embedding. In the training path,
the action head scores an already recorded `action`. In the prediction path,
it samples an action and returns the outputs needed for collection.

The `dexrl:` include scheme resolves presets from the DexRL source checkout's
`configs/` tree; importing `dex_rl` registers it. Use it in external task
repositories rather than relative paths into a neighboring checkout. Preserve stable graph names when you intend to restore
compatible weights or recurrent state.

## Route observations by role

`obs_groups` chooses which environment channels reach the actor, critic or
teacher. `policy.obs_specs` declares the actual actor keys and shapes. A
privileged state-value model declares `critic_obs` in `critic.obs_specs`.

For a camera-backed policy, declare `requires_cameras: true` on the policy and
wire the task's image channels explicitly. The current multiview image encoder
accepts an ordered list of equally shaped views. Views with different sizes use
separate encoder nodes and can feed the same fusion block. Do not hide image
dimensions or flatten images into an assumed state-vector width.

Recurrent blocks carry state across environment steps. The algorithm declares
the corresponding snapshots and sequence boundaries to the buffer. Changing
observation keys, action dimensions or recurrent state changes the contract and
requires a compatible model/data setup.

## Check the resolved run

Review the printed model summary and saved configuration after startup. Check
that the task selectors, observation keys, runtime dimensions, normalization and
training budget are the values you intended. Refer to
[`TrainingRunConfig`](../../src/dex_rl/config.py), the
[task-configuration guide](../../configs/README.md) and
[CLI reference](reference.md) for the source-owned definitions.

For optional migration to independent collectors, use
DexScale configuration; that host
supplies physical replay capacity and GPU placement while DexRL continues to
own algorithm and model definitions.
