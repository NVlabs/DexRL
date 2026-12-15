# DexRL cheat sheet

Run these commands from the `dex-rl` checkout in the activated simulator runtime.
Replace checkpoint paths with actual artifacts and keep their recorded
configuration alongside them. Use the [tutorial sequence](tutorials.md) for a
guided first run.

## Train, evaluate and continue

::::{tab-set}

:::{tab-item} First run
```bash
python scripts/train.py --algorithm ppo --task Isaac-Ant-Direct \
    --num_envs 1024 --seed 42 --experiment_name ant_ppo_quickstart \
    --no-wandb \
    algo_cfg.num_updates=20 algo_cfg.minibatch_size=8192
```
The bundled Ant horizon is 16: 16,384 rows per collection and 8,192-row
minibatches. This short budget checks the pipeline.
:::

:::{tab-item} Evaluate
```bash
python scripts/play.py --task Isaac-Ant-Direct \
    --checkpoint /path/to/run/nn/checkpoint.pth \
    --num_envs 4 --num_episodes 20 --max_steps 20000 \
    env.seed=123
```
Use the same task, evaluation seed and limits across comparisons. `--max_steps`
counts transitions across all environments: 20,000 allows 5,000 vector steps
with four environments. The first reached limit ends playback. Add a supported
`--viz` option for interactive inspection.
:::

:::{tab-item} Resume
```bash
python scripts/train.py --algorithm ppo --task Isaac-Ant-Direct \
    --num_envs 1024 --seed 42 --experiment_name ant_ppo_continue \
    --no-wandb --resume /path/to/run/nn/checkpoint.pth \
    algo_cfg.num_updates=40 algo_cfg.minibatch_size=8192
```
The budget is the total target. Restore compatible training state; keep the
task, model, geometry and intended learning settings consistent with the parent.
:::

:::{tab-item} New trial from a policy
```bash
python scripts/train.py --algorithm ppo --task Isaac-Ant-Direct \
    --num_envs 1024 --seed 42 --experiment_name ant_ppo_warm_start \
    --no-wandb --init_policy_ckpt /path/to/run/nn/checkpoint.pth \
    algo_cfg.num_updates=20 algo_cfg.minibatch_size=8192
```
By default, load policy weights and observation statistics while starting fresh
optimization and update counters. This is a new trial.
:::

:::{tab-item} Two GPUs
```bash
torchrun --standalone --nproc_per_node=2 scripts/train.py \
    --multi_gpu --algorithm ppo --task Isaac-Ant-Direct \
    --num_envs 1024 --seed 42 --experiment_name ant_ppo_two_gpus \
    --no-wandb \
    algo_cfg.num_updates=20 algo_cfg.minibatch_size=8192
```
Environment count is per rank. Each process owns its local simulator and buffer;
the learners synchronize gradients. See [camera interop](installation.md#multiple-gpus-and-cameras)
before adding cameras to a multi-GPU run.
:::
::::

## Put a setting in the right place

| Intent | Standalone setting | Important distinction |
| --- | --- | --- |
| Total learning budget | `algo_cfg.num_updates=100` | Not top-level `num_updates` or an additional-update count |
| PPO work per acquired batch | `algo_cfg.num_epochs=2` | Different from collecting more environment steps |
| PPO minibatch size | `algo_cfg.minibatch_size=8192` | Must fit the declared batch/sequence geometry |
| Optimizer configuration | `algo_cfg.optimizer` | Class and parameters; restored optimizer state remains authoritative on resume |
| Learning-rate schedule | `algo_cfg.lr_scheduler` | Replace the whole block when changing class |
| Local replay capacity | `buffer.capacity_slots` | Slots represent environment horizons, not individual transitions |
| Whole-horizon batch | `buffer.batch_slots` | Local collection must be able to supply it |
| Off-policy sample size | `algo_cfg.batch_size` | Window draw size; do not add whole-horizon `batch_slots` |
| Replay selection/retention | `algo_cfg.replay` | Distinct from `algo_cfg.planner` minibatch ordering |
| Model | `policy.obs_specs`, `policy.graph` | Explicit inputs and named blocks |
| Task construction | `env.<field>=value` | Task-owned fields must exist and be compatible |
| Playback seed | `env.seed=123` | Playback does not copy the top-level training seed; there is no play-side `--seed` flag |
| Playback interaction cap | `--max_steps 20000` | Aggregate environment transitions, not vector steps or elapsed time |
| Explicit task learning YAML | `--config_path /path/to/config.yaml` | Overrides registered learning-config selection |
| External task registration | `--task_module package.registration` | Imports the task's registration module |

The CLI accepts bare `key=value` overrides after its flags. Use the
[configuration guide](configuration.md) for schema and graph examples.

## Find and preserve the result

```bash
ls -dt logs/dex_rl/ant_ppo_quickstart_*/
```

| Keep | Why |
| --- | --- |
| `nn/*.pth` and paired attachments | Algorithm-owned saved state |
| `nn/final_checkpoint.txt` | Terminal filename after normal completion; verify completed progress before comparing budgets |
| `configs/dex_rl_exp.yaml` | Resolved model, task and learning settings |
| Training output and evaluation record | What completed and what behavior was measured |

A checkpoint file alone is not proof of convergence or successful completion.
Use exact artifact paths for evaluation. See [replay and checkpoints](replay-and-checkpoints.md)
for continuation and compatibility, or the [CLI reference](reference.md) for
complete parser help.
