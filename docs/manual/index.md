<div id="dex-rl"></div>

# DexRL

```{raw} html
<section class="dex-landing-hero" aria-label="Build with DexRL">
  <p class="dex-eyebrow">THE ROBOT LEARNING LIBRARY</p>
  <h2>From learning code<br>to robot skills.</h2>
  <p class="dex-hero-lead">Compose a policy. Train in Isaac Lab. Keep improving it. DexRL puts algorithms, model graphs, replay and checkpoints in one library, from your first local run to the learning methods you build next.</p>
  <nav class="dex-hero-actions" aria-label="Start using DexRL">
    <a class="dex-action-primary" href="installation/">Install DexRL <span aria-hidden="true">→</span></a>
    <a class="dex-action-secondary" href="quickstart/">Train your first policy</a>

  </nav>
  <p class="dex-hero-methods">PPO <span>·</span> SAC <span>·</span> TD3 <span>·</span> DAgger <span>·</span> SAPG</p>
</section>
<nav class="dex-package-strip" aria-label="Framework layers">
  <a href="https://isaac-sim.github.io/IsaacLab/"><b>Isaac Lab <span aria-hidden="true">↗</span></b> Simulate the world</a><i aria-hidden="true">→</i>
  <a href="https://nvlabs.github.io/Fabrics/"><b>Fabrics <span aria-hidden="true">↗</span></b> Shape the motion</a><i aria-hidden="true">→</i>
  <span aria-current="page"><b>DexRL</b> Define the learning</span><i aria-hidden="true">→</i>
  <a href="https://nvlabs.github.io/Dex/"><b>Dex <span aria-hidden="true">↗</span></b> Build, train and deploy the task</a><i aria-hidden="true">→</i>
  <a href="https://nvlabs.github.io/DexScale/dex-scale/"><b>DexScale <span aria-hidden="true">↗</span></b> Run it at scale</a>
</nav>

<section class="dex-manual-media" aria-label="Recorded robot learning demonstrations">
  <div class="dex-media-heading"><span>ROBOT LEARNING FROM THE PROJECT</span></div>
  <div class="dex-manual-showcase dex-lift-showcase">
    <figure>
      <video controls playsinline preload="none" poster="_static/media/rizon-physx-v4.webp" aria-label="Rizon-Sharpa grasping and lifting in PhysX simulation">
        <source src="_static/media/rizon-physx-v4.mp4" type="video/mp4">
        <a href="_static/media/rizon-physx-v4.mp4">Watch Rizon–Sharpa lift</a>.
      </video>
      <figcaption><strong>Rizon–Sharpa lift</strong><span>Dexterous manipulation through a geometric fabric.</span></figcaption>
    </figure>
  </div>
  <p class="dex-media-note">Recorded simulation policies from the project website, at their published playback speeds. These demonstrations use task-specific assets and training; the Ant tutorial below is a small, reproducible pipeline exercise.</p>
</section>
```

## Build your first learning loop

Start with a complete path: a compatible runtime, a bounded training run and
an exact checkpoint you can evaluate. Then change one choice and repeat.

::::{grid} 1 1 3 3
:gutter: 3
:class-container: dex-start-path

:::{grid-item-card} 01 · Prepare
:link: installation
:link-type: doc

Install the editable library in your Isaac Lab runtime and check that Python
resolves the intended packages.
+++
Install and verify →
:::

:::{grid-item-card} 02 · Train
:link: quickstart
:link-type: doc

Run Ant PPO on one GPU. Inspect the saved configuration and evaluate the
checkpoint from that exact run.
+++
Train your first policy →
:::

:::{grid-item-card} 03 · Improve
:link: tutorial-iterate
:link-type: doc

Edit a learning recipe, compare equal-budget trials and resume the training
state you choose to keep.
+++
Compare and continue →
:::
::::

After [installation](installation.md), run this from the **DexRL checkout**:

```bash
python scripts/train.py --algorithm ppo --task Isaac-Ant-Direct \
    --num_envs 1024 --seed 42 --experiment_name ant_ppo_quickstart \
    --no-wandb \
    algo_cfg.num_updates=20 algo_cfg.minibatch_size=8192
```

**Your first result:** a recorded learning configuration and checkpoint under
`logs/dex_rl/`. Twenty updates check the pipeline, not task convergence.
The [first-policy tutorial](quickstart.md#3-inspect-the-saved-run) walks through
the artifacts and bounded playback. Standalone training needs no DexScale service.

## Choose what to build next

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Shape the policy
:link: tutorial-policy-model
:link-type: doc

Edit an encoder and both heads in a named model graph. Check the model on CPU,
then train and evaluate it with the Ant tutorial.
+++
Customize a policy model →
:::

:::{grid-item-card} Learn from a teacher
:link: tutorial-distill
:link-type: doc

Follow the vision-distillation workflow with a compatible teacher, a
task-owned camera recipe and the required assets.
+++
Vision distillation tutorial →
:::

:::{grid-item-card} Choose how experience is learned
:link: algorithms
:link-type: doc

Compare the contracts and requirements of PPO, SAC, TD3, DAgger and SAPG before
selecting a compatible task recipe.
+++
Algorithm guide →
:::

:::{grid-item-card} Build a new learning method
:link: extending
:link-type: doc

Extend the owning algorithm, policy, buffer or replay contract. Keep learning
logic reusable across execution hosts.
+++
Extension guide →
:::

:::{grid-item-card} Compose any model from blocks
:link: neural-blocks
:link-type: doc

Wire encoders, heads and recurrent blocks as a configured graph with
`neural_blocks`, the standalone model framework that ships with DexRL.
+++
neural_blocks overview →
:::
::::

## See the system behind a run

Isaac Lab owns the task. DexRL collects experience, updates the policy and saves
learning state. In the standalone path, collection and optimization run
sequentially inside each local process.

```{figure} assets/local-training.svg
:alt: In one DexRL process, an Isaac Lab environment and LocalCollector write experience to a SlotBuffer; an Algorithm reads it to update the Policy, and the script saves configuration and checkpoints.
:figclass: dex-diagram

One process, one complete learning loop. Open the figure for a closer look,
or follow the [architecture walkthrough](architecture.md).
```

Use `torchrun` for [one local learning loop per GPU](quickstart.md#5-scale-the-local-training-loop).
When you need independently running collectors, shared GPU storage or live
experiment operations, DexScale
hosts the same learning contracts. See the stack overview
for the boundary between the packages.

## Find your way around

The manual follows the same progression throughout: get a run working, follow a
tutorial, adapt it with a how-to guide, then use the concepts and reference to go deeper.

```{rst-class} dex-doc-section
```

### Get started

Prepare your runtime and train your first local policy.

- [Installation and runtime checks](installation.md)
- [Train and evaluate Ant PPO](quickstart.md)

```{rst-class} dex-doc-section
```

### Tutorials

Follow complete experiments from source and configuration to measured results.

- [Tutorial sequence and prerequisites](tutorials.md)
- [Edit a recipe, compare and continue](tutorial-iterate.md)
- [Customize a policy graph](tutorial-policy-model.md)
- [Distill a vision policy from a teacher](tutorial-distill.md)

```{rst-class} dex-doc-section
```

### How-to guides

Choose a learning method, change its model or extend the library.

- [Choose an algorithm](algorithms.md)
- [Configure learning and policy models](configuration.md)
- [Extend DexRL](extending.md)

```{rst-class} dex-doc-section
```

### Concepts

Understand how collection, optimization, replay and saved state fit together.

- [Standalone architecture](architecture.md)
- [Model graphs with `neural_blocks`](neural-blocks.md)
- [Replay and training state](replay-and-checkpoints.md)

```{rst-class} dex-doc-section
```

### Reference

Find exact commands, setting locations and core Python contracts.

- [Command and configuration cheat sheet](cheat-sheet.md)
- [CLI and Python contracts](reference.md)

```{toctree}
:hidden:
:caption: Get started

installation
quickstart
```

```{toctree}
:hidden:
:caption: Tutorials

tutorials
tutorial-iterate
tutorial-policy-model
tutorial-distill
```

```{toctree}
:hidden:
:caption: How-to guides

algorithms
configuration
extending
```

```{toctree}
:hidden:
:caption: Concepts

architecture
neural-blocks
replay-and-checkpoints
```

```{toctree}
:hidden:
:caption: Reference

cheat-sheet
reference
```
