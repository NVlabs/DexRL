# Customize a policy graph

Build a smaller Ant policy by changing its encoder and the two heads that consume
it. Validate the model on CPU, then train and evaluate a new checkpoint through
the same workflow as your first policy. No algorithm implementation changes are
needed: the model is a named graph in the learning recipe.

| Prerequisites | Resources | You will produce |
| --- | --- | --- |
| [DexRL installed](installation.md); complete the [Ant quickstart](quickstart.md) before the training steps | CPU for the graph check; one GPU and the same Isaac Lab runtime for training | An edited YAML, a passing graph check and a checkpoint with its recorded model |

## 1. Follow the data through the model

Open [`configs/ant/dex_rl_ppo_cfg.yaml`](../../configs/ant/dex_rl_ppo_cfg.yaml).
Its `policy.graph` contains three named blocks:

```{figure} assets/policy-graph.svg
:alt: Observations enter an MLP encoder with hidden widths 128, 64, and 32. Its width-32 embedding feeds both a Gaussian action head and a linear value head. Prediction samples actions; training scores recorded actions.
:figclass: dex-diagram

The model in this tutorial. Both heads must accept the encoder's final width.
```

| Block | Reads | Produces | Bundled preset |
| --- | --- | --- | --- |
| `encoder` | `obs` | `emb`, an embedding shared by both heads | [MLP encoder](../../configs/blocks/encoders/mlp.yaml) |
| `action_head` | `emb`; also `action` when training | Action distribution, log probability and entropy | [Gaussian action head](../../configs/blocks/action_heads/gaussian.yaml) |
| `value_head` | `emb` | One scalar `value` per sample | [Linear value head](../../configs/blocks/value_heads/linear.yaml) |

The graph keys identify the blocks. The input/output keys connect tensors between
them. For example, `outputs: {embedding: emb}` writes the encoder's `embedding`
result to the `emb` key read by both heads.

The action head has two entry points: `predict_inputs` / `predict_outputs` sample
an action during collection; `inputs` / `outputs` score an already collected
action during training. Preserve both sets of wiring when changing layer sizes.

## 2. Create a smaller model recipe

Run from the **DexRL checkout**. Keep the copied YAML at the same depth under
`configs/` so its relative preset includes still resolve:

```bash
mkdir -p configs/tutorial_ant
cp -n configs/ant/dex_rl_ppo_cfg.yaml configs/tutorial_ant/ppo_compact.yaml
```

Edit **only these three fields** in the copied file:

| Field in `policy.graph` | Bundled Ant model | Tutorial model |
| --- | --- | --- |
| `encoder.hidden_dims` | `[256, 128, 64]` | `[128, 64, 32]` |
| `action_head.input_dim` | `64` | `32` |
| `value_head.input_dim` | `64` | `32` |

Keep `encoder.input_dim: ${obs_dim}` and
`action_head.action_dim: ${action_dim}`. Those dimensions come from the environment;
the width you chose inside the model does not change the task's observations or
actions. Keep the observation specifications, bus wiring and all other settings.

```bash
diff -u configs/ant/dex_rl_ppo_cfg.yaml configs/tutorial_ant/ppo_compact.yaml
```

The diff should contain only those three changes. Exit status 1 means the files
differ, which is expected here. `cp -n` preserves an existing file, so inspect it
when repeating the exercise. For recipes outside this directory layout, use the
portable [`dexrl:` include scheme](configuration.md#wire-a-graph-of-named-blocks).

This is a model-editing exercise. A smaller model has fewer parameters; that
alone does not establish faster end-to-end training or better policy quality.

## 3. Check the graph before opening a simulator

The repository includes a {download}`CPU graph check <examples/check_policy_graph.py>`.
It uses the same configuration and policy constructors as the library, supplies
explicit synthetic dimensions, and exercises prediction and training forwards:

```bash
CUDA_VISIBLE_DEVICES= python docs/manual/examples/check_policy_graph.py \
    configs/ant/dex_rl_ppo_cfg.yaml
CUDA_VISIBLE_DEVICES= python docs/manual/examples/check_policy_graph.py \
    configs/tutorial_ant/ppo_compact.yaml
```

Both checks should report:

```text
CPU graph check passed: action (4, 3), log_prob (4,), value (4,)
```

The compact model should print fewer trainable parameters. The helper uses four
synthetic observations of width 12 and three action dimensions; these numbers
are deliberately independent of Ant. Actual task dimensions are discovered at
training startup. Passing this check establishes that the edited graph builds
and connects correctly for this input schema, not that the simulator, task or
learning recipe has been exercised.

The key steps are small enough to inspect directly:

```{literalinclude} examples/check_policy_graph.py
:language: python
:start-at:     experiment = TrainingRunConfig.from_dex_rl_cfg(
:end-at:         scored = policy({**observations, "action": prediction["action"]})
:dedent: 4
```

`load_yaml` expands block includes, `resolve_env_info()` resolves runtime
dimensions, and `build_policy_from_config()` constructs the graph-backed policy.
The prediction's sampled action is scored by the training forward; their log
probabilities must agree. The helper checks finite outputs as well as shapes.

If a check fails, fix the first error before starting training:

| Failure | Check |
| --- | --- |
| Included YAML cannot be found | Copy location and `_include` paths |
| Matrix dimensions do not match | Both heads' `input_dim` must match the encoder's final hidden width |
| Missing graph input or output | Preserve the named `obs`, `emb`, `action` and head outputs |
| An unresolved `???` or interpolation | Keep runtime dimensions declared; use the configuration resolver before building |

## 4. Train the new graph

Use the same task, environment count, seed and budget as the Ant quickstart.
Select the edited recipe explicitly:

```bash
python scripts/train.py --algorithm ppo --task Isaac-Ant-Direct \
    --config_path configs/tutorial_ant/ppo_compact.yaml \
    --num_envs 1024 --seed 42 --experiment_name ant_ppo_compact \
    --no-wandb \
    algo_cfg.num_updates=20 algo_cfg.minibatch_size=8192
```

If your first run selected task-native physics/renderer presets or `env.*`
settings, apply the same choices here. Start this changed graph as a **fresh
run**: the original model's weight shapes do not match the compact model, so
neither full resume nor the ordinary policy warm-start is a compatible load.

Inspect the model summary before the first update. After clean completion, select
this invocation's directory and check the recorded model:

```bash
ls -dt logs/dex_rl/ant_ppo_compact_*/
MODEL_RUN='/absolute/path/to/logs/dex_rl/ant_ppo_compact_TIMESTAMP'
test -f "$MODEL_RUN/configs/dex_rl_exp.yaml"
cat "$MODEL_RUN/nn/final_checkpoint.txt"
```

Open `configs/dex_rl_exp.yaml`. Confirm `[128, 64, 32]`, both head widths of
`32`, resolved observation/action dimensions and `algo_cfg.num_updates: 20`.
The training output should reach all 20 updates. Keep the recorded configuration
with the checkpoint: playback reconstructs this model from that record.

## 5. Evaluate the exact saved model

Replace the filename with the terminal checkpoint named by the marker:

```bash
MODEL_CKPT="$MODEL_RUN/nn/ACTUAL_CHECKPOINT.pth"
test -f "$MODEL_CKPT"
python scripts/play.py --task Isaac-Ant-Direct \
    --checkpoint "$MODEL_CKPT" \
    --num_envs 4 --num_episodes 5 --max_steps 20000 env.seed=123
```

Use the same task selectors as training. The 20,000-step limit counts total
environment transitions, allowing at most 5,000 vector steps with four
environments. Record the actual completed episodes and return summary. Twenty
training updates verify the pipeline; they do not demonstrate a competitive Ant
policy or an advantage over the larger model.

## Completion check and next steps

You should now be able to show:

- A three-field model diff and two passing CPU graph checks.
- A completed training run whose recorded graph contains the intended widths.
- Bounded playback of that run's exact checkpoint.

To compare or continue this model, reuse its `ppo_compact.yaml` and checkpoint;
adapt the [comparison and continuation workflow](tutorial-iterate.md) to those
paths. The compact checkpoint cannot load into the original larger graph.
For a different input modality, follow [vision distillation](tutorial-distill.md)
with its required camera task and teacher. The [model configuration guide](configuration.md)
explains observation routing and additional block choices; [extension contracts](extending.md)
cover adding new components.

:::{note}
Run the CPU graph helper separately from `make docs-check`, which checks command
syntax and documentation links without importing the learning runtime. Training
and playback still require your compatible Isaac Lab runtime and measured results.
:::
