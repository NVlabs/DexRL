# DexRL

<p align="right">
  <a href="https://www.nvidia.com/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/nvidia-logo-white.svg">
      <img src="docs/assets/brand/nvidia-logo.svg" alt="NVIDIA" width="144">
    </picture>
  </a>
</p>

![DexRL — the robot learning library, with Rizon–Sharpa lift, peg insertion and feet box lift in simulation](docs/assets/readme/dexrl-banner.svg)

**Define the learning. Train the policy. Keep the result.**

DexRL is a modular reinforcement learning library for robotics. Compose policy
graphs, choose learning and replay rules, train with Isaac Lab, and carry the
recorded configuration and checkpoints into evaluation or the next experiment.
Start on one GPU; use `torchrun` for a local learning loop on each GPU, or
DexScale for independent
collectors, shared GPU storage and live experiment operations.

DexRL was developed by the [Dex team](https://research.nvidia.com/labs/dex-robotics/) at NVIDIA.

[**Documentation**](https://nvlabs.github.io/DexRL/) ·
[**Get started**](docs/manual/installation.md) ·
[**Tutorials**](docs/manual/tutorials.md) ·
[**Architecture**](docs/manual/architecture.md) ·
[**Cheat sheet**](docs/manual/cheat-sheet.md)

## Features

**Build the learning method around your robot, observations and experiment.**

| Feature | What you can do | Try it |
| --- | --- | --- |
| **PPO, SAC, TD3, DAgger and SAPG** | Choose an algorithm and a compatible task recipe with explicit model and data requirements. | [Train your first Ant policy](docs/manual/quickstart.md) · [Algorithm guide](docs/manual/algorithms.md) |
| **Composable policy graphs** | Wire state and vision encoders, recurrent blocks, action heads and value prediction in YAML using the bundled `neural_blocks` framework. | [Customize a policy model](docs/manual/tutorial-policy-model.md) · [`neural_blocks` overview](docs/manual/neural-blocks.md) |
| **Teacher-to-student distillation** | Train a student from a compatible teacher with task-defined observations, cameras and supervised/RL objectives. | [Distill a vision policy](docs/manual/tutorial-distill.md) |
| **Explicit replay rules** | Choose replay sampling, retention, collection pacing and minibatch ordering independently; configure logical or trailing windows where the algorithm supports them. | [Replay and training state](docs/manual/replay-and-checkpoints.md) |
| **Action chunks** | Predict several control actions per inference with PPO, native synchronous SAPG or synchronous DAgger. | [Action chunking](docs/action_chunking.md) |
| **Repeatable evaluation and continuation** | Save the resolved run configuration, compare exact checkpoints, resume compatible training state or warm-start a new trial. | [Compare and continue](docs/manual/tutorial-iterate.md) |
| **Local multi-GPU learning** | Use `torchrun` with a local environment and buffer on each rank; move compatible methods to DexScale for independent collectors and live operations. | [Two-GPU walkthrough](docs/manual/quickstart.md#5-scale-the-local-training-loop) · [Execution architecture](docs/manual/architecture.md) |

### Start with a feature you can run

1. **Train and evaluate:** [20 Ant PPO updates and bounded playback](docs/manual/quickstart.md).
2. **Build your own policy:** [edit the graph, check its dimensions and train it](docs/manual/tutorial-policy-model.md).
3. **Keep improving:** [compare and continue a trial](docs/manual/tutorial-iterate.md), or [distill a vision student](docs/manual/tutorial-distill.md) when you have a compatible teacher and camera task.

[Browse every tutorial](docs/manual/tutorials.md) · [Open the configuration guide](docs/manual/configuration.md) · [Keep the cheat sheet handy](docs/manual/cheat-sheet.md)

Watch the project recordings:
[Rizon–Sharpa lift](docs/assets/media/rizon-physx-v4.mp4) ·
[Peg insertion](docs/assets/media/fmb-assembly.mp4) ·
[Feet box lift](docs/assets/media/barbox-gym.mp4).
These project recordings show learned policies in simulation; they are separate
from the short Ant exercise below. [Banner sources](docs/assets/readme/PROVENANCE.txt).

## Build any model from blocks with `neural_blocks`

DexRL ships `neural_blocks`, a general PyTorch framework for models built as
graphs of named blocks. It never imports `dex_rl`, so you can use it on its own.

- **Wire models in configuration.** Blocks read and write named tensors; the
  graph, its wiring and block sizes live in YAML, and presets compose through
  `_include`.
- **Wrap stateless modules.** A dotted class path such as `torch.nn.Linear` becomes
  a block with batched tensor inputs and outputs; use `StatefulBlock` for recurrent
  state. A dotted loss type wraps an `nn.Module` or callable as a `Loss` without
  a subclass. Register custom blocks with their own
  configuration class and a decorator.
- **Keep recurrent state in the block.** Stateful blocks keep their state off
  the tensor bus; the graph initializes, resets, detaches and snapshots it.
- **Reuse weights.** Share a block's weights under another wiring, or load and
  freeze a pretrained block from its configuration.
- **Check before you train.** Validate the graph's wiring and give prediction its
  own wiring beside the training forward.

[See what it offers and run a CPU example](docs/manual/neural-blocks.md) ·
[Read the full guide](docs/neural_blocks.md)

## Install

Install the simulator stack, then DexRL into the same environment. Choose a
local Python environment or the public Isaac Lab container for the first step;
DexRL installs the same way on both. The walkthrough uses the Isaac Lab 3 API
and the `Isaac-Ant-Direct` task.

Release 1.1.0 uses Linux x86_64, NVIDIA driver **580.65.06 or newer**, Python
3.12, Isaac Sim 6.3.0.0 and Isaac Lab v3.1.0. Install `git`, `git-lfs` and `uv`
first. The container route also needs Docker and the NVIDIA Container Toolkit.

### Install Isaac Sim and Isaac Lab

Choose one route. Both leave you in `~/dex-rl-release` with the simulator
environment active.

#### Local environment

Create a Python environment and install Isaac Sim and Isaac Lab:

```bash
mkdir -p ~/dex-rl-release
cd ~/dex-rl-release
uv venv --python 3.12 --seed env_isaaclab
source env_isaaclab/bin/activate
uv pip install "isaacsim[all,extscache]==6.3.0.0" \
    --extra-index-url https://pypi.nvidia.com \
    --index-strategy unsafe-best-match --prerelease=allow
git lfs install
git clone https://github.com/isaac-sim/IsaacLab.git IsaacLab
git -C IsaacLab checkout --detach v3.1.0
(cd IsaacLab && UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV" uv sync --frozen --inexact --no-dev \
    --extra isaacsim --extra sb3 --extra skrl --extra rl-games --extra rsl-rl \
    --extra ovrtx --extra fovi --extra video)
python -c 'from isaaclab.cli.prebundles import repoint_prebundle_packages; repoint_prebundle_packages()'
```

Isaac Lab's lock installs its dependencies, including PyTorch, into the active venv.

#### Container

Use the public Isaac Lab 3.1.0 image on
[NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-lab/tags), pinned by digest:

```bash
docker run --rm -it --gpus all --entrypoint bash nvcr.io/nvidia/isaac-lab:3.1.0@sha256:ebb5720b0da15bd47cc579541c08b05ec37fd7c82a19a91bb5e5ad4114dce478
```

Inside the container, activate its environment and create a workspace:

```bash
source "$VIRTUAL_ENV/bin/activate"
mkdir -p ~/dex-rl-release
cd ~/dex-rl-release
```

The image supplies the simulator dependencies. Files created inside this
container are removed when it exits.

### Install DexRL

On either route, run the remaining commands with the activated environment's
`python`. After installing DexRL, do not use `uv run` or repeat `uv sync` inside
the Lab checkout: they can
restore its locked versions over packages installed below.

Before launching Isaac Sim, review and accept NVIDIA's Isaac Sim EULA. For
unattended startup after accepting its terms, set `export OMNI_KIT_ACCEPT_EULA=YES`
in the shell that runs training.

From `~/dex-rl-release`, with the environment above still active, clone the
public release and install it:

```bash
git clone --branch release/1.1.0 https://github.com/NVlabs/DexRL.git dex-rl
cd dex-rl
uv pip install -e ".[gym,logging]" "setuptools>=64,<80" "wandb>=0.29,<0.30"
```

`setuptools>=64,<80` preserves Kit's `pkg_resources` dependency, and
`wandb>=0.29,<0.30` keeps the supported W&B API. DexRL itself needs Python 3.11
or newer.

Keep the checkout: task YAMLs are loaded from `configs/`, and the train/play
scripts run from this directory. A standalone wheel installation is unsupported.
DexRL's package dependencies do not provision Isaac Lab, select a CUDA toolkit or
qualify an arbitrary simulator stack. For the full Dex stack, follow the
[Dex installation guide](https://github.com/NVlabs/Dex#installation). Then follow
the [installation checks](docs/manual/installation.md).

| Install option | Adds |
| --- | --- |
| `python -m pip install -e .` | Core learning library and `neural_blocks` |
| `.[gym,logging]` | Environment adapter dependencies, W&B and checkpoint downloads |
| `.[vision]` | Image augmentation dependencies |
| `.[bench]` | Kernel benchmarks and optional `warp*` / `triton*` GAE implementations |

## Train your first policy

With one NVIDIA GPU and the compatible runtime active, run **20 PPO updates** on
1,024 Ant environments. This bounded exercise checks the learning pipeline;
longer training is needed to assess convergence. No DexScale service or W&B
account is needed.

```bash
python scripts/train.py --algorithm ppo --task Isaac-Ant-Direct \
    --num_envs 1024 --seed 42 --experiment_name ant_ppo_quickstart \
    --no-wandb \
    algo_cfg.num_updates=20 algo_cfg.minibatch_size=8192
```

The [bundled Ant recipe](configs/ant/dex_rl_ppo_cfg.yaml) collects 16 steps per
environment: 16,384 transitions per update, split into 8,192-row minibatches.
Isaac Lab uses the task's default physics preset unless you select one explicitly.

Find the run under `logs/dex_rl/ant_ppo_quickstart_*/`. Keep its
`configs/dex_rl_exp.yaml`, `nn/*.pth` checkpoints and attachments together.
After normal completion, `nn/final_checkpoint.txt` names the terminal checkpoint;
also check that the output reached the intended 20 updates.

Replace the path below with that exact checkpoint and evaluate it in the same
runtime:

```bash
python scripts/play.py --task Isaac-Ant-Direct \
    --checkpoint /absolute/path/to/run/nn/ACTUAL_CHECKPOINT.pth \
    --num_envs 4 --num_episodes 5 --max_steps 20000 \
    env.seed=123
```

Playback restores the saved model configuration. The first reached limit ends
evaluation; `--max_steps` counts transitions across all environments. Add
`--viz kit` when your simulator environment has a supported display.

The [complete Ant walkthrough](docs/manual/quickstart.md) explains source files,
run artifacts, evaluation and the two-GPU launch. Continue with
[customize a policy model](docs/manual/tutorial-policy-model.md) or
[compare and continue an experiment](docs/manual/tutorial-iterate.md), then
[distill a vision policy](docs/manual/tutorial-distill.md) when you have a
compatible task and teacher.

## How the pieces fit

![DexRL standalone training: Isaac Lab and LocalCollector produce experience in a local SlotBuffer; Algorithm updates train the policy and save the run](docs/manual/assets/local-training.svg)

Isaac Lab owns the task and simulator. DexRL owns policy graphs, algorithms,
replay declarations, optimization and learning state. The standalone script owns
the environment, collector, local buffer and training loop; collection and
updates run sequentially. With `torchrun`, each rank owns its local environment
and buffer, and the learning method coordinates the ranks.

DexScale hosts compatible DexRL
algorithms with independent simulation and learner processes. Its
`SharedSlotBuffer` implements the same `Buffer` contract as local `SlotBuffer`;
DexScale owns IPC, placement and process lifetimes. DexRL works without that
service, and **each repository owns its own documentation website**.

## Documentation

| Start here | Continue with |
| --- | --- |
| **Get started** | [Install and verify the runtime](docs/manual/installation.md) · [Train and evaluate Ant](docs/manual/quickstart.md) |
| **Tutorials** | [Learning sequence](docs/manual/tutorials.md) · [Customize a policy](docs/manual/tutorial-policy-model.md) · [Compare and continue](docs/manual/tutorial-iterate.md) · [Vision distillation](docs/manual/tutorial-distill.md) |
| **How-to guides** | [Choose an algorithm](docs/manual/algorithms.md) · [Configure learning and models](docs/manual/configuration.md) · [Extend DexRL](docs/manual/extending.md) |
| **Concepts** | [Standalone architecture](docs/manual/architecture.md) · [Model graphs with `neural_blocks`](docs/manual/neural-blocks.md) · [Replay and checkpoints](docs/manual/replay-and-checkpoints.md) |
| **Reference** | [Command and configuration cheat sheet](docs/manual/cheat-sheet.md) · [CLI and Python contracts](docs/manual/reference.md) |

For implementation details, see the [task YAML schema](configs/README.md),
[`neural_blocks` guide](docs/neural_blocks.md),
[action chunking](docs/action_chunking.md),
[replay window modes](docs/replay_windows.md) and
[design record](docs/design_record.md).

## Runtime and checkpoint notes

For **Isaac Lab 3 multi-GPU runs with cameras**, set the interop environment
before starting the process:

```bash
export NCCL_CUMEM_ENABLE=0
export NCCL_CUMEM_HOST_ENABLE=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
```

Do not enable `PYTORCH_CUDA_ALLOC_CONF=expandable_segments` in that camera runtime:
its CUDA virtual-memory mappings conflict with renderer interop. These settings
belong to the launcher and the compatible simulator stack; see
[camera setup](docs/manual/installation.md#multiple-gpus-and-cameras).

`--num_envs` is per process. Saved `runtime` metadata records the actual world
size and total environment count. When changing physics engines, preserve the
task's joint/body ordering through its `env.*` configuration; the
[task configuration guide](configs/README.md) covers native presets and overrides.

`--resume` continues compatible training state; `--init_policy_ckpt` starts a
new trial. Distributed resume support belongs to the algorithm, including
[SAPG's versioned contract](docs/sapg_design.md). Optional W&B own-run recovery
uses `--resume_own_wandb_run`; its required launch identity and verified artifact
contract are documented in the [design record](docs/design_record.md).

For an external robot host, use DexRL's
[`load_run_config` and `PolicyPlayer`](docs/manual/reference.md) to load the
recorded configuration and construct the inference wrapper. Call
`player.step(obs)` for deterministic actions and `player.reset(dones)` at episode
boundaries; the player handles action chunks, while the host owns sensing and
control. Checkpoint loading uses Python deserialization: use trusted checkpoints
and configurations.

## Development

Run the CPU unit suite in the prepared development environment:

```bash
CUDA_VISIBLE_DEVICES= python -m pytest tests/ -q
```

The documentation builds without a simulator or PyTorch. Follow
[build, preview and publish](docs/README.md) for the isolated docs environment,
local validation and publication. The
public GitHub release will use the included [GitHub Pages workflow](.github/workflows/docs-pages.yml)
to publish this repo's own manual on stable releases or manual dispatch; its URL
comes from the released repository's Pages settings. Hosting setup and the
remaining public-link preparation are covered in the publishing guide. The
[design principles](docs/DESIGN_PRINCIPLES.md) define extension boundaries.

## License

See the [NVIDIA License](LICENSE), [third-party notices](NOTICE) and
[third-party source attribution](THIRD_PARTY.md). Installation may download
additional third-party open source software; review its license terms before use.
The [banner provenance](docs/assets/readme/PROVENANCE.txt) records the source
robot imagery and original vector artwork.
