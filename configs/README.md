# DexRL task configs

For a guided example, start with [configuration and models](../docs/manual/configuration.md)
or [compare and continue an experiment](../docs/manual/tutorial-iterate.md).
This page describes the source-owned YAML contract.

Each sub-directory is a **task package** that pins a gym task ID to a
dex-rl native YAML. The dex-rl loader resolves the YAML at train time
via the gym spec. External environment repositories register their own agent
YAMLs directly in their gym specs; they need no bundled `configs/<task>/`
package here. A task with no matching entry point fails fast with a clear error.
`blocks/` contains generic graph presets, carries no `__init__.py`, and is skipped
by the task-package walk.

```
configs/
  ant/
    __init__.py            ← TASK_IDS = ("Isaac-Ant-Direct", …)
    dex_rl_ppo_cfg.yaml    ← PPO training config (auto-bound to
                              dex_rl_entry_point_cfg on gym spec)
    dex_rl_sac_cfg.yaml
    dex_rl_td3_cfg.yaml
  …
```

**Convention:** every `--task`-selectable YAML name maps to one gym-spec
kwarg key (see `_YAML_TO_ENTRY_POINT` in `src/dex_rl/task_configs/__init__.py`); variant YAMLs
outside that table (e.g. `dex_rl_sac_lstm_cfg.yaml`) are reachable only by
explicit `--config_path`:

| Filename | Gym kwarg | Selected when |
|---|---|---|
| `dex_rl_ppo_cfg.yaml` | `dex_rl_entry_point_cfg` | `--algorithm ppo` |
| `dex_rl_dagger_cfg.yaml` | `dex_rl_dagger_entry_point_cfg` | `--algorithm dagger` (default modality `vision`) |
| `dex_rl_dagger_state_cfg.yaml` | `dex_rl_dagger_state_entry_point_cfg` | `--algorithm dagger --distill_modality state` |
| `dex_rl_sac_cfg.yaml` | `dex_rl_sac_entry_point_cfg` | `--algorithm sac` |
| `dex_rl_td3_cfg.yaml` | `dex_rl_td3_entry_point_cfg` | `--algorithm td3` |

Runnable task configs use `dex_rl_*.yaml`. Shared `buffer_<algorithm>.yaml`
files are nested includes, validated through the configs that load them.
Config corpus tests discover the runnable files by this naming convention.

Any algorithm beyond PPO and DAgger resolves `dex_rl_<algorithm>_entry_point_cfg`
and does not fall back to the PPO YAML — an off-policy run must not silently
load an on-policy config that happens to parse.

Multiple task IDs that share the **exact same** YAML go into one
package as `TASK_IDS = (...)` — one YAML, many IDs. Different YAMLs
require separate packages.

---

## YAML schema

`buffer.window_mode` is shared by standalone and dex-scale. Dex-scale can
override it through `task_args["buffer.window_mode"]`; its distributed capacity
and read settings remain in `PerNode`.

The top-level keys consumed by `TrainingRunConfig.from_dex_rl_cfg`:

| Key | Purpose |
|---|---|
| `algorithm` | A registered algorithm name (`"ppo"`, `"dagger"`, `"sac"`, `"td3"`, `"sapg"`, or an extension). Self-describing — sanity-checked against the CLI value at load time. |
| `rollout_horizon` | Steps per rollout (env timesteps). |
| `algo_cfg.num_updates` | The algorithm's training budget: it bounds the loop and is the default LR-schedule horizon. Declaring it at the top level raises; override a Linear ramp with `algo_cfg.lr_scheduler.num_updates`, or Cosine with `algo_cfg.lr_scheduler.T_max`. |
| `save_interval`, `save_best_after` | Run-management knobs. |
| `save_interval_transitions` | Opt-in transition-threshold checkpoint cadence: a periodic save each time the persisted global count of collected transitions crosses the next multiple of this value (removing it on resume ignores the saved cursor; changing it is refused). Once set it replaces `save_interval`, which then fires nothing although it stays in the YAML and the recorded `dex_rl_exp.yaml`. `null` (the default) keeps the update-period cadence. |
| `evaluation` | Opt-in frozen-policy schedule and optional evaluation-video configuration. |
| `clip_actions` | Action clip applied by `TrainingEnv` (optional). |
| `policy` | Model graph and observation specs consumed by `build_policy`; camera-backed models declare `requires_cameras: true`. |
| `algo_cfg` | Algorithm hyperparameters — PPO/DAgger's optimizer/batch knobs, or the SAC/TD3 block (`target`, `entropy`, `recurrent`, `n_step`, …). |
| `critic` | Optional asymmetric critic config (`build_critic`) — PPO/DAgger. |
| `buffer` | Host mechanism: `capacity_slots` (a multiple of `num_envs`), `batch_slots` (whole-horizon consumers only), `learner_read` (`zero_copy` locally), and `window_mode` (`default`, `logical`, `trailing`; omission selects `default`). Defaults and mode variants share `buffer_<algorithm>.yaml` where present. See [replay windows](../docs/replay_windows.md). |
| `algo_cfg.replay` | Shared replay rules: `sampling`, `retention`, `flow_control`, and, for SAC/TD3, `min_complete_slots` (complete slots before the first draw). Optional except `min_complete_slots`: each algorithm declares its defaults in `REPLAY_DEFAULTS` at the top of its `algo.py` (PPO/DAgger: `OldestFirst` / `FreeAfterUse` / `NoFlowControl`, `LeastTrainedFirst` under a retaining rule; SAC/TD3: `UniformWindows` / `RecycleOldest` / `NoFlowControl`; a SAC/TD3 YAML without `retention` used to fail the composition check and now takes `RecycleOldest`), a YAML states only what differs, and the resolved block is written back into `algo_cfg` for snapshots and W&B. Standalone requires non-gating sampling and flow (`NoFlowControl`); `ReplayRatio` and `MinFreshFraction` need independently scheduled writers/learners. `ReplayRules` builds the retention and flow plugins, and composition checks reject unsupported combinations before collection. |
| `algo_cfg.planner` | How the update cuts its batch into minibatches: `EpochPermutation` (the default; one permutation per epoch) or `VersionStratifiedBatchSampler` (each minibatch's policy-version mix tracks the batch's under a dex_scale data plane); a third-party `MinibatchPlanner` by dotted path. Planners take `shuffle` from `shuffle_data`; restating it is accepted only when it agrees. Rejected at construction if it does not visit every sample once per epoch while a feature that needs the permutation is active. |
| `q_critic` | Off-policy Q ensemble (graph, `num_critics`, its own `optimizer`/`lr_scheduler`) — required for SAC/TD3. |
| `aux` | DAgger-only. |
| `embedding` | DAgger-only. A vision student (`algo_cfg.vision_obs_keys` set) must declare `embedding.augmentation` with all of `color`, `motion_blur`, `background` — each carries `enabled` and, once enabled, every parameter (nothing is defaulted); `background.dir` is `pkg:<package>/<relpath>` or an absolute path and must be an existing directory holding `*.jpg` images (checked at parse time). Validated at assembly when `teacher_ckpt` is set; a teacher-less actor-only fine-tune builds no transform and does not read the block. See `docs/design_record.md`, *embedding.augmentation is required for vision DAgger*. |
| `obs_groups` | Optional `{"obs": [...], "states": [...], "teacher": [...]}` overriding env introspection. |
| `state_obs_keys` | Optional list of the flat state keys whose widths form `${state_obs_dim}`, for a multi-modal student whose non-state keys are not all `algo_cfg.vision_obs_keys` (a tactile map with its own encoder). Omitted, `state_obs_dim` is every policy key outside `vision_obs_keys`. The graph can reference the same list (`concat_state: {inputs: ${state_obs_keys}}`). See `docs/design_record.md`, *Runtime dims are ??? at the config top level*. |
| `task_overrides` | Optional list of bare `key=value` tokens for the task's own config parser (Isaac Lab's `physics=NAME` / `renderer=NAME`), forwarded unchanged and recorded on the run config; dex-rl interprets none of them. Bare CLI tokens that name neither a run-config key nor a spelled YAML key are routed here. |
| `env` | **Per-task env-cfg overrides** (see below). |

Replay `sampling` selects stored data. The `planner` arranges that acquired data
into training minibatches. Version stratification is a batch sampler, available as
`planner: VersionStratifiedBatchSampler` or the dotted class path
`dex_rl.algos.batch_samplers.VersionStratifiedBatchSampler`. These replace the
pre-release `StratifiedByVersion` name and `dex_rl.algos.planners` import path;
the `algo_cfg.planner` key and third-party `MinibatchPlanner` interface stay the same.

Replay extensions inherit the core contracts `ReplaySampler`
(`dex_rl.core.replay_sampler`), `Retention` (`dex_rl.core.retention`) or
`FlowControl` (`dex_rl.core.flow_control`). Their built-ins remain in
`dex_rl.buffers.sampling`, `retention` and `flow`. Configure a built-in by class
name or an external plugin by dotted class path. A new plugin declares its
requirements; the buffer host validates composition and scheduling at bind time.
`SlotView` is the CPU metadata schema in `dex_rl.buffers.slot_view`, not a buffer
implementation or a replacement for the algorithm-facing `Buffer` contract.
For default/trailing windows, a sampler's `window_starts` method chooses row
indices on the payload device; storage provides its bounds and stride. Logical
mode selects eligible slot/start candidates through the shared index instead.
No extra config knob selects these paths: they follow `buffer.window_mode`.

### Learning-rate schedules and KL diagnostics

`algo_cfg.kl_threshold` is not a PPO field. KL-adaptive learning rates use
`algo_cfg.lr_scheduler.kl_threshold`, with
`type: dex_rl.utils.lr_scheduler.AdaptiveLRScheduler`; this adjusts LR rather
than stopping an update at a KL cutoff.

Changing only a scheduler's `type` preserves its other fields. A Linear block's
explicit `num_updates` is not accepted by Adaptive, so replace the whole block
when switching scheduler classes:

```bash
python scripts/train.py --algorithm ppo --task=Isaac-Ant-Direct \
    'algo_cfg.lr_scheduler={type: dex_rl.utils.lr_scheduler.AdaptiveLRScheduler, kl_threshold: 0.016, lr_min: 1e-6, lr_max: 1e-3}'
```

For dex-scale Python configs, assign `task_args["algo_cfg.lr_scheduler"] =
{"type": "dex_rl.utils.lr_scheduler.AdaptiveLRScheduler", "kl_threshold": 0.016}`;
separate dotted `.type` and `.kl_threshold` overrides merge into the old block
and leave incompatible fields behind.

The factory supplies the algorithm's training budget only to Linear's
`num_updates` and Cosine's `T_max` when those fields are omitted. Other explicit
kwargs are validated by the selected scheduler.

`Train/approx_kl` and `Train/kl_vs_behavior` estimate drift from the behavior
policy that collected the actions for every PPO surrogate, including
`ppo_with_target` and `decoupled`. `Train/clip_frac` follows the ratio that the
selected surrogate clips. `kl_vs_behavior` previously appeared under
`Loss/kl_vs_behavior`; historical runs retain their logged keys. When comparing
older target-surrogate runs, check their metric definitions before applying a
behavior-KL threshold.

### Freshness flow control

`MinFreshFraction(fraction=0.5)` waits until half the complete pool is within one
policy version of its newest data. It needs independently scheduled writers and
learners and a way to replace stale data while the learner waits. `FreeAfterUse`
cannot do that: it frees slots only after a learner read, so composition rejects
the pairing before collection.

For a concurrent host, `RecycleOldest` with `learner_read: copy_out` supplies the
release path by allowing stale unread slots to be overwritten. A retaining rule
alone is insufficient: under `zero_copy`, unread slots remain protected unless
a sampler expires them and the retention has a victim rule (for example,
`VersionWindow(max_version_gap=1)` with `RecycleOldest`). Retained whole-horizon
PPO also requires a staleness-tolerant surrogate. Standalone `SlotBuffer`
supports `NoFlowControl`; it cannot wait for a concurrently scheduled writer.

### Periodic in-distribution evaluation

Periodic evaluation is opt-in. Its cadence and duration are expressed as
multiples of the live environment episode length, so changing a PPO or DAgger
rollout horizon does not change the actual evaluation cadence or duration:

```yaml
evaluation:
  enabled: true
  frequency_episodes: 2.0
  duration_episodes: 1.0
  early_episodes: []
  video:
    enabled: true
    type: observations     # observations | viewport
    num_timesteps_to_record: -1
    upload_to_wandb: true
    observations:
      recorder_type: null
      num_envs_to_record: 3
      modality_priority: [rgb, depth, albedo, mask]
      image_keys: null
      reward_component_keys: null
    viewport:
      resolution: null
      origin_type: null
      env_index: null
      eye: null
      lookat: null
```

At each crossed `frequency_episodes` boundary, dex-rl runs exactly
`duration_episodes` through the same `PolicyRuntime` and `EvaluationRunner` used
by standalone play. Episode multiples resolve against
`env.max_episode_length` and may be fractional when they map to an integer
number of environment steps. Rollout boundaries may quantize when an evaluation
starts, but the schedule compares cumulative environment steps and therefore
does not drift. The live student runs deterministically in eval mode; no learner
update follows these steps. `early_episodes` adds absolute early-run boundaries
to the regular cadence, with coincident boundaries deduplicated.

When `video.enabled=true`, the host records every scheduled evaluation; there
is no independent video cadence. `num_timesteps_to_record=-1` records the full
evaluation, while a positive value caps a clip in environment timesteps.
Playback FPS derives from `1 / env.step_dt`. Observation recording writes one
reward-panel video per selected environment under `Video/obs_env_n`; the host's
optional dotted `recorder_type` supports specialized observation layouts.
Viewport recording writes one reward-free simulator view under
`Video/viewport`; its nested fields optionally override the environment's
viewer configuration.

Evaluation bypasses the collector and does not write the training buffer,
update normalization statistics, advance the optimizer or learning-rate
schedule, or run a DAgger teacher. Metrics are aggregated under `Eval/`,
including `Eval/Info/<key>` and `Eval/Env/ep_rew_mean`. Evaluation simulator
steps are included in `Perf/env_steps`.

Because this first pass reuses the training environment, evaluation consumes
its random-number stream and may advance environment-owned curriculum or ADR
state. The collector is reset afterward, so rollout-local reward statistics are
unavailable until a fresh training episode completes; the final training
metrics are captured before that reset and remain available for logging and
checkpoint selection. A separately constructed evaluation environment is
deferred together with held-out evaluation settings.

### The `env:` block

Anything you put under `env:` is forwarded to the Isaac Lab env_cfg
dataclass via the same `apply_overrides` machinery the CLI's
`env.foo=bar` overrides use. Use it for per-task env settings that
don't belong in the algorithm config, such as the robot's joint and body
ordering in a direct environment:

```yaml
algorithm: ppo
rollout_horizon: 16
env:
  robot: {joint_ordering: physx, body_ordering: physx}
policy:
  requires_cameras: false
  …
```

The YAML's `env:` block applies first; CLI `env.*=value` wins last.

---

## Training against a config

### Standard: resolve via the task ID

`TrainingRunConfig.from_args` looks up the dex-rl YAML through the
gym spec, so the train command stays compact:

```bash
python scripts/train.py --algorithm ppo \
    --task Isaac-Ant-Direct --num_envs 4096
```

The loader prints which path it resolved:

```
[config] Using dex-rl native YAML: /…/configs/ant/dex_rl_ppo_cfg.yaml
```

### Ad-hoc: bypass the registry with `--config_path`

For experiments where you'd rather not register a package, point at
any dex-rl YAML directly:

```bash
python scripts/train.py --algorithm ppo \
    --task Isaac-Ant-Direct \
    --config_path /tmp/my_experiment_cfg.yaml \
    --num_envs 4096
```

`--config_path` skips the gym-spec lookup; the file you point at is
read verbatim and passed to `from_dex_rl_cfg`. Everything else
(`--algorithm`, `--distill_modality`, CLI overrides) works the same.

### CLI overrides

Hydra-style `prefix.key=value` tokens are dispatched per top-level
YAML namespace:

```bash
python scripts/train.py --algorithm ppo --task <id> \
    algo_cfg.optimizer.lr=1e-4 \
    algo_cfg.minibatch_size=8192 \
    critic.minibatch_size=8192 \
    policy.graph.encoder.lstm_units=2048 \
    env.robot.joint_ordering=physx
```

Override prefixes are the top-level mappings the YAML spells (`algo_cfg`,
`policy`, `critic`, `q_critic`, `aux`, `embedding`, `obs_groups`, ...) plus
`env` and `evaluation`, which are known without a section. An override that
cannot take effect raises before anything is applied: a prefix that is not a
section of this YAML (`q_critic.*` on a PPO config), a bare key naming a
section, or a renamed prefix (`privileged_critic.*` -> `critic.*`). A bare
`key=value` whose key is neither a run-config key nor a scalar the YAML spells
is a **task override**: Isaac Lab's own preset selectors (`physics=newton_mjwarp`,
`renderer=isaacsim_rtx`) are recorded under `task_overrides` (a YAML may spell
the list; a CLI token replaces its key) and forwarded to `parse_env_cfg(overrides=)`
unchanged, where Isaac Lab validates them. `env.*` tokens are recorded in the
`env:` block (created when the YAML has none) and applied to the env cfg as
dotted leaf paths, so `env: {robot: {joint_ordering: physx}}` and
`env.scene.robot.joint_ordering=physx` mean the same. Below a known section the pass is
lenient: a missing block or leaf is created and one `[override] note` names
the path. dex_scale checks the tokens it forwards with the same
`unknown_overrides` predicate (`src/dex_rl/utils/dex_rl_cfg.py`). Pinned by
`tests/test_override_strictness.py`.
Key paths nest, so a single augmentation part can be switched
per run: `embedding.augmentation.background.enabled=false`.

**Top-level scalar overrides** — bare `key=value` (no dot) for fields
that aren't nested under a dict prefix:

```bash
python scripts/train.py --algorithm ppo --task <id> \
    rollout_horizon=16 \
    score_to_win=1e12
```

Reachable scalars: `rollout_horizon`, `save_interval`,
`save_interval_transitions`, `save_best_after`, `clip_actions`, `algorithm`, `score_to_win`.
Set the training budget with `algo_cfg.num_updates=500`; it is not a top-level scalar.

### Vision DAgger smoke test (full override example)

Minimal-batch end-to-end pipeline check — useful for validating the
DAgger student build + teacher load + vision encoder + BC update
without committing to a long run:

```bash
python scripts/train.py --algorithm dagger \
    --task=<DAgger task id> --task_module <its gym module> \
    --teacher_ckpt /path/to/teacher/nn/best_*.pth \
    --num_envs=192 --enable_cameras --seed=-1 \
    rollout_horizon=1 \
    algo_cfg.seq_length=1 \
    algo_cfg.num_epochs=1 \
    algo_cfg.minibatch_size=192 \
    algo_cfg.optimizer.lr=1e-4 \
    score_to_win=1e12
```

---

## How to add a new task

Task configs are authored natively in the dex-rl schema: write the YAML
under `configs/<task_pkg>/` and drop a tiny `__init__.py` next to it.
`dex_rl.task_configs.register_task_configs()` walks these task packages,
so adding the directory is enough — no central registry to edit.
`dex_rl.utils.launch.register_task()` calls it after importing task modules
on every invocation, including when the config package was imported earlier.

### 1. Write the YAML

Start from the closest shipped config for the same algorithm (e.g.
`configs/shadow_hand_lstm/dex_rl_ppo_cfg.yaml` for a recurrent PPO task),
save it as `configs/<task_pkg>/dex_rl_<algorithm>_cfg.yaml` and adapt it;
[YAML schema](#yaml-schema) lists the top-level keys. Runtime-derived values
stay out of the file: the dims (`obs_dim: ???`, `action_dim: ???`, …) are
filled by `TrainingRunConfig.resolve_env_info()` at train time, and
`num_envs`, `device` and `seed` come from the CLI.

### 2. Add the package `__init__.py`

```python
# configs/<task_pkg>/__init__.py
TASK_IDS = (
    "IsaacContrib-Reorient-Cube-Shadow-OpenAI-LSTM-Direct",
    "Isaac-Reorient-Cube-Shadow-OpenAI-LSTM-Direct",  # IsaacLab before #6418 (2026-08-11)
)
```

Registration reads `TASK_IDS` and patches each gym spec's `kwargs` to point
at the `dex_rl_*_cfg.yaml` files next to that `__init__.py`, using owned
entry points such as `dex_rl.task_configs.ant:dex_rl_ppo_cfg.yaml`.
The owned package searches the bundled `configs/` data directory directly;
it neither imports nor replaces a foreign top-level `configs` package.
The top-level `configs` package is data only; never import it by name.
Only IDs already registered by IsaacLab are bound; listing a legacy spelling
supports older runtimes but does not recreate an environment ID on newer ones.

### 3. (Optional) DAgger variants

A task with both vision- and state-based distillation names each DAgger
YAML by its target gym kwarg: `dex_rl_dagger_cfg.yaml` (vision) and
`dex_rl_dagger_state_cfg.yaml` (state). At train time:

```bash
# state-based
python scripts/train.py --algorithm dagger --distill_modality state \
    --task <id> --teacher_ckpt <path>

# vision-based (default)
python scripts/train.py --algorithm dagger \
    --task <id> --teacher_ckpt <path>
```

### 4. Verify

The config corpus test checks the structure of every shipped
`configs/<task>/dex_rl_*.yaml` and, without Isaac Lab, builds each task's
`dex_rl_ppo_cfg.yaml`, the `dex_rl_ppo_sigma_*` examples and the SAC / TD3
configs. The PPO + RND configs build in `tests/test_ppo_rnd.py`; other PPO
variants get the structural checks only:

```bash
pytest tests/test_per_task_configs.py tests/test_ppo_rnd.py -q
```

To eyeball the resolved config without booting Isaac Sim:

```python
from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg
from dex_rl.config import TrainingRunConfig

cfg = load_dex_rl_cfg(config_path="configs/<task_pkg>/dex_rl_ppo_cfg.yaml",
                      algorithm="ppo")
exp = TrainingRunConfig.from_dex_rl_cfg(
    cfg, task_id="<id>", algorithm="ppo",
    num_envs=4, device="cpu", seed=42,
)
print(exp.algo_cfg, exp.policy)
```

For an end-to-end check, just train — the loader prints the YAML it
resolved before training starts.

---

## Related files

- `src/dex_rl/task_configs/__init__.py` — owns task-package imports and explicit registration.
- `configs/__init__.py` — package marker only; importing it registers nothing. Register through
  `dex_rl.task_configs.register_task_configs()` after task imports, or `register_task()`
  (`src/dex_rl/utils/launch.py`).
- `src/dex_rl/utils/dex_rl_cfg.py` — runtime loader (`load_dex_rl_cfg`,
  `_resolve_dex_rl_entry_point`, `apply_overrides`).
- `src/dex_rl/config.py` — `TrainingRunConfig.from_args` dispatch.
- `tests/test_per_task_configs.py` — the config corpus test.
