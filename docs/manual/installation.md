<div id="install-dex-rl"></div>

# Install DexRL

Install DexRL into the Python environment that runs your compatible Isaac Lab
workspace. The package provides the learning library; its bundled task YAMLs
are read from the source checkout, and the simulator, GPU dependencies and task
assets come from the workspace.

**Learning path · 1 of 3:** installation → [first policy](quickstart.md) →
[compare and continue](tutorial-iterate.md). This page is complete when the
intended packages resolve in your activated simulator environment; training is
the next step.

## Prerequisites

| Component | What to verify |
| --- | --- |
| NVIDIA GPU runtime | A compatible driver and CUDA-enabled PyTorch for the selected simulator stack |
| Isaac Lab | A task runs in the same Python environment you will use for training |
| Learning packages | Python 3.11 or newer and an editable `dex-rl` source checkout |
| Task dependencies | Registration module, assets and any external model packages required by the task |
| Repository access | The public [DexRL repository](https://github.com/NVlabs/DexRL) |

The walkthroughs use the **Isaac Lab 3 workspace API**, including the
`Isaac-Ant-Direct` task ID and native task presets. An older installation that
registers only `Isaac-Ant-Direct-v0` is not the same tutorial environment. Check
the workspace revision instead of changing the task name until a command
parses; the environment schema and preset API must also match.

The steps below install the versions release 1.1.0 uses. Installing the latest
commit of each repository independently does not establish simulator or
cross-package compatibility. For the full Dex stack, follow the
[Dex installation guide](https://github.com/NVlabs/Dex#installation). Ant is a useful first task because its native learning recipe is bundled here.

## Install Isaac Sim and Isaac Lab

Release 1.1.0 uses Linux x86_64, NVIDIA driver **580.65.06 or newer**, Python
3.12, Isaac Sim 6.3.0.0 and Isaac Lab v3.1.0. Install `git`, `git-lfs` and `uv`
first. The container route also needs Docker and the NVIDIA Container Toolkit.

Choose one route. Both leave you in `~/dex-rl-release` with the simulator
environment active.

### Local environment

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

### Container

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

On either route, run the remaining commands with the activated environment's
`python`. After installing DexRL, do not use `uv run` or repeat `uv sync` inside
the Lab checkout: they can
restore its locked versions over packages installed below. Before launching
Isaac Sim, review and accept NVIDIA's Isaac Sim EULA. For unattended startup
after accepting its terms, set `export OMNI_KIT_ACCEPT_EULA=YES` in the shell
that runs training.

## Install the packages

From `~/dex-rl-release`, with the environment above still active, clone the
public release and install it:

```bash
git clone --branch release/1.1.0 https://github.com/NVlabs/DexRL.git dex-rl
cd dex-rl
uv pip install -e ".[gym,logging]" "setuptools>=64,<80" "wandb>=0.29,<0.30"
```

`setuptools>=64,<80` preserves Kit's `pkg_resources` dependency, and
`wandb>=0.29,<0.30` keeps the supported W&B API.

Run the examples in this manual from the **DexRL checkout**. The
[`setup.py`](../../setup.py) package definition installs `dex_rl` and `neural_blocks` from `src/`.
Task YAMLs remain in the source checkout: a standalone wheel installation is
unsupported. Install `.[vision]` for image augmentation dependencies and
`.[bench]` for kernel benchmarks or non-default `warp*` / `triton*` GAE kernels. It does not install `scripts/train.py` and
`scripts/play.py` as console commands or provision Isaac Sim and a complete
training runtime. Keep the checkout for both configuration data and tutorial scripts. Verify the files before continuing:

```bash
test -f scripts/train.py
test -f scripts/play.py
```

The [repository README](../../README.md) records additional
simulator requirements.

Standalone training creates and closes its own environment. It does not need a
DexScale service or the persistent-worker stage-reuse setup. Follow the separate
DexScale installation guide
when introducing that runtime.

## Verify imports before training

Check where Python will import the installed packages without constructing a
simulator or initializing training. Run this outside both source checkouts so
the current directory cannot make an uninstalled package appear available:

```bash
cd /tmp
python -c 'import importlib.util; print(importlib.util.find_spec("dex_rl").origin)'
python -c 'import importlib.util; print(importlib.util.find_spec("neural_blocks").origin)'
python -c 'import importlib.util; print(importlib.util.find_spec("isaaclab").origin)'
python -c 'import importlib.util; print(importlib.util.find_spec("isaaclab_tasks").origin)'
cd /path/to/dex-rl
```

The paths should belong to the intended workspace, with `isaaclab` and
`isaaclab_tasks` from the same pinned installation. This checks package
resolution; it does not import all runtime dependencies or prove a task can
start. If a package is missing, fix that environment before starting a job.
Avoid importing task modules that create
USD/Isaac Lab objects before `AppLauncher`; the training script controls that
startup order for you.

Use the [Ant quickstart](quickstart.md) for the first simulator-backed check.
Its twenty-update budget checks the pipeline without requiring a long training
campaign.

## Multiple GPUs and cameras

`torchrun` launches one local environment/collector/learner process per rank.
`--num_envs` is per process, so memory and aggregate environment count grow with
the number of ranks. The state-only Ant example is the starting point for this
path.

For the Isaac Lab 3 camera runtime described by this source revision, set the
documented interop environment **before** launching a multi-GPU camera run:

```bash
export NCCL_CUMEM_ENABLE=0
export NCCL_CUMEM_HOST_ENABLE=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
```

These settings apply to that simulator/CUDA integration, not every possible
PyTorch application. Use its matching runtime instructions when changing those
dependencies. Camera-backed policies also need compatible renderers, camera
assets and the task's declared observation schema.

## Troubleshoot setup by boundary

| Symptom | Check first |
| --- | --- |
| Package import is missing or comes from an unexpected directory | Active Python environment and editable-install paths |
| Task cannot be found | Task ID, registration module and `--task_module` |
| No configuration for the selected algorithm | The task's matching YAML entry point, or explicit `--config_path` |
| `???` or observation key remains unresolved | Declared `obs_specs`, live environment schema and graph dimensions |
| CUDA/renderer failure before updates | Simulator dependencies, startup order, camera capability and GPU memory |
| Minibatches do not tile the batch | Environment count, horizon, sequence length and minibatch size |

Preserve the first exception and resolved configuration. Repeated launches with
the same invalid schema do not repair a dependency or geometry mismatch.

## Continue to your first policy

With the package paths verified, open [Train with DexRL](quickstart.md). You will
run twenty PPO updates, preserve the resulting configuration and checkpoint,
and complete bounded playback. Keep the [tutorial map](tutorials.md) for the
full sequence and the [cheat sheet](cheat-sheet.md) for later command lookup.
