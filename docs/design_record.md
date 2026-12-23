# dex-rl design record

One entry per rule: `- **Title.** <rule>, because <reason>.`, then the detail indented beneath
it, then `binds: <paths>` as its last line. A `scope: repo` entry binds every path; its title and
rule are copied word for word into the root `AGENTS.md` "Design rules"
(`tests/test_design_rules.py`). A merge request is judged against the entries binding its paths;
a departure it does not declare under *Departures from the design record* is a major fixed in it.
A rule changes here first, in the merge request that changes the code. A replaced entry stays as
a *Superseded by* line binding nothing; its text is in this file's history.

## Repo-wide

- **No silent fallbacks.** A missing or wrong value raises where it is read, naming the key, instead of continuing on a substituted default or as a no-op, because a silently wrong config costs a run before anyone sees it.
  **1. No silent fallbacks.** Concrete cases that must raise:
  - `obs_specs` missing from a policy config → `ValueError`
  - `critic_obs` key absent from env → `ValueError` in `resolve_env_info`
  - `obs_groups.states` key absent from the live observation → `ValueError` at `ObsConfig.extract`
  - A `???` field still unset when `OmegaConf.to_container` is called → raises `MissingMandatoryValue`

  **Misconfiguration → explicit error, not silent no-op** — the user should be told
  immediately, not silently continue.
  scope: repo. binds: `src/dex_rl/config.py`, `src/dex_rl/utils/dex_rl_cfg.py`

- **Config defaults have one source.** An optional algorithm or host config field's default lives on its config dataclass and is filled into the caller's dict once; a required field has no default and is validated, never fabricated, because a second `cfg.get(key, default)` drifts from the first (`minibatch_size` was 64 in one place and 512 in another).
  **Config defaults have one source: the dataclass.** `PPOConfig` and `DAggerConfig` (both on
  the `UpdateBlockConfig` base) carry the only default for every optional field; `__init__`
  fills the caller's dict in place exactly once (`cfg.setdefault`, so `exp.algo_cfg` stays
  the effective config that `save_metadata` records) and `_parse_cfg` reads resolved values —
  never `cfg.get(key, default)`, which is a second default that drifts (`minibatch_size` was
  64 in one place and 512 in another). Required fields (`optimizer`) carry no default and are
  validated, never fabricated: a missing critic optimizer once trained the critic at 3e-4
  silently. Target-surrogate knobs are excluded from the fill so their absence keeps meaning
  "required when that surrogate is selected". A renamed key raises through
  `reject_renamed_keys` instead of being dropped by a known-field filter and reverting to a
  default nobody chose. Two tolerant reads remain by design for now (`num_updates`,
  `amp_dtype`); the required-or-raise migration in `docs/TODO.md` owns them.

  Config keys are declared in YAML; a Python `.get` default departs from this entry, and
  a new key lands in the run snapshot. A block's defaults have their single source in its
  preset instead (*Every block has an architecture-only preset*).
  scope: repo. binds: `src/dex_rl/algos/ppo/config.py`, `src/dex_rl/algos/off_policy/config.py`

- **Configs load through load_yaml and OmegaConf.** Config files load through `load_yaml`; `${...}` resolves through OmegaConf and arithmetic through `${eval:'...'}`, never a custom string substitution, because `yaml.safe_load` misses `_include` and a string walker is a second resolver that drifts.
  **2. No custom string interpolation.**
  `${obs_dim}` etc. are OmegaConf interpolations resolved by
  `OmegaConf.to_container(..., resolve=True)`. Do not re-introduce string-walking
  substitution.

  **3. Config loading uses `load_yaml`, not `yaml.safe_load`.**
  `neural_blocks.utils.yaml_load.load_yaml` resolves `_include` directives before
  returning the dict. Use it everywhere a dex-rl config file is loaded.
  `yaml.safe_load` misses `_include` and must not be used on config files.

  **8. Arithmetic in configs uses `${eval:'...'}` resolver.**
  `${eval:'${critic_obs_dim} + 2048'}` — not `${critic_obs_dim + 2048}` (OmegaConf
  does not support arithmetic in standard `${}` syntax).
  The `eval` resolver is registered in `src/dex_rl/__init__.py` at import time.
  scope: repo. binds: `src/neural_blocks/utils/yaml_load.py`, `src/dex_rl/__init__.py`

- **An override that cannot take effect raises.** `apply_dex_rl_overrides` refuses every token it cannot apply, naming it, and an algorithm refuses a key outside its config surface; a host sharing the token stream filters with `unknown_overrides`, because an override that no-ops trains a config nobody asked for.
  **An override that cannot take effect raises; nothing is dropped silently.**
  `apply_dex_rl_overrides` (`src/dex_rl/utils/dex_rl_cfg.py`) refuses, naming the tokens, any
  override it cannot apply to the loaded YAML: a bare `key=value` naming a mapping section,
  a prefixed token whose head is not a mapping in the YAML (a typo, or a real section
  this config lacks: `q_critic.*` on a PPO YAML — a default prefix absent from the YAML raises
  too), and a path that cannot be walked (`algo_cfg.seq_length.x`, a scalar where a mapping was
  named; once a printed "could not apply"). A bare `key=value` is dex-rl's when its key is a run
  scalar (`RUN_CONFIG_TOP_LEVEL_KEYS`, the scalars `TrainingRunConfig.from_dex_rl_cfg` reads and a
  YAML may omit — `score_to_win`, `save_interval`, …, pinned against the reader's source) or a
  scalar the YAML spells; any other bare key is a task override (`TASK_OVERRIDES_KEY`, next
  paragraph), so a typo'd bare dex-rl key fails in the task parser, still loud. `env.*` and
  `evaluation.*` are known unconditionally: an `env.*` token is recorded in the YAML's `env:` block
  (created when the YAML has none, so the snapshot carries it) and applied to the env cfg by the
  builders through `apply_env_block`, which flattens the block to dotted leaf paths and never sets
  a nested dict over an `ArticulationCfg`; `evaluation` materializes its default. The membership test is one pure function,
  `unknown_overrides(cfg, tokens)`, that dex_scale calls on the same dict before forwarding
  its `config_overrides` (after lifting its `variant_keys`) — one definition, two hosts. The
  pass used to let unknown tokens no-op "because the stream is shared"; that is how the hand-submitted
  OSMO workflow templates (since retired) shipped eight rl_games-era `agent.params.config.*` tokens
  that set nothing and a dead bare `distill_modality=` (a CLI flag, not a YAML key).
  `tests/test_override_strictness.py` checks the override contract against shipped configs.
  **Below a known section the pass creates what it is told to, and the algorithm judges.** An unknown
  leaf (`algo_cfg.minibatch_sizee=1`) or a missing block on the walk (`algo_cfg.replay.sampling=…` on a
  YAML with no `replay:`) is created silently; the YAML alone cannot tell a typo from a legally omitted
  knob. What can is the algorithm: each declares its config surface (`CONFIG_CLASS` fields plus
  `EXTRA_CONFIG_KEYS` and the run's `RUNTIME_CONFIG_KEYS`; external variants add the registry's
  `variant_keys`; a subclass inherits its parent's surface, `EXTRA_CONFIG_KEYS` unioning along the
  MRO, and declares only the keys it or its run config adds — a subclass declares its own
  knobs), and `TrainingRunConfig` calls `validate_config_keys` at construction, so
  `algo_cfg.optimizr` dies at config load naming the surface while `algo_cfg.replay.*` is just the
  algorithm's own block being set. Nested blocks are judged by their owners the same way (`replay` by
  `ReplayRules.REPLAY_KEYS`, plugins by their builders, `normalization` by `parse_normalization_cfg`
  and `RewardNormalizer.from_config`). Sections with no owner check yet (`policy`,
  `critic`, `q_critic`, `aux`; `OWNER_CHECKED_SECTIONS` lists the ones that have it) keep the
  printed notice for a created path until the graph builder validates their surface. Strict where
  the YAML decides (top-level key / prefix) and strict where the reader decides (its declared
  surface); a notice only where nobody decides yet.
  scope: repo. binds: `src/dex_rl/utils/dex_rl_cfg.py`, `tests/test_override_strictness.py`

- **A container finds a block by its declared bus key.** Code that needs the block of a role resolves it by the bus key the block declares (`one_block`), never by scanning the graph for a class, because class scans accepted a head writing another key and missed a block of another class writing the right one.
  **A container finds a block by the bus key it declares, never by scanning the graph for a
  class.** `src/dex_rl/core/roles.py`: `one_block(graph.blocks, key, owner=...)` returns the one
  `(name, block)` whose declared `outputs` write `key` and refuses zero or several by name
  (`optional=True` admits a graph without one); `blocks_writing` is the primitive under it. The
  value head is the block writing `value` (`VALUE_KEY` in `core/types.py`): `Critic` resolves it
  once, so `critic.py` imports no value-head class; `ComposedPolicy` resolves it to find the
  critic encoder; and `QCritic` resolves every member's head and refuses a trunk block writing
  `value`. The class scans this replaced accepted a head of the right class writing another key
  and missed a block of another class writing the right one. `tests/test_block_roles.py` guards
  the six `ROLE_SITES` files (`critic.py`, `composed.py`, `q_critic.py`, `ppo/algo.py`,
  `core/algorithm.py`, `utils/checkpoint.py`) against a re-introduced
  `isinstance(<loop var>, <...>ValueHeadBlock)` scan, `critic.py`, `composed.py`, `ppo/algo.py`
  and `checkpoint.py` against any import from `dex_rl.nn.blocks.value_heads`, every module of
  `src/dex_rl/core` against a runtime import of `dex_rl.nn` (a `TYPE_CHECKING` import is
  admitted), and pins that every shipped graph resolves to the block the scans found.
  scope: repo. binds: `src/dex_rl/core/roles.py`, `tests/test_block_roles.py`

- **Bookkeep at initialization.** The blocks a policy or critic needs are resolved and cached at construction; inference and training paths never loop over `blocks` to find one, because a lookup per step is hot-path cost that construction pays once.
  **Bookkeep at initialization, not in hot paths** — things like `action_head`,
  `value_head`, `actor_encoder`, `critic_encoder` are cached at `_validate_graph`
  time. Never loop over `self.blocks` at inference/training time to find a block.
  `get_hidden_states()` / `rnn_components()` must be O(1) lookups, not O(n) scans.
  scope: repo. binds: `src/dex_rl/models/policies/composed.py`, `src/dex_rl/models/critics/critic.py`

- **Every block has an architecture-only preset.** Every registered block has a YAML preset under `configs/blocks/` with concrete defaults or `???`; wiring fields are `???` there and set at the usage site, because wiring is a graph-level concern and the preset is the one source of a block's defaults.
  **4. Block presets contain architecture only, not wiring.**
  Presets declare architectural parameters with concrete defaults or `???` when no
  universal default exists. Wiring fields (`inputs`, `outputs`) are always `???` in
  presets — they are graph-level concerns and always specified at the `_include` usage
  site. `predict_inputs` / `predict_outputs` are optional and omitted from presets
  entirely; add them at the usage site only when predict behaviour differs from forward.

  **Block presets for every registered block.**
  Each block in `src/dex_rl/nn/blocks/` has a corresponding YAML preset in
  `configs/blocks/<subdir>/`, named in snake_case (`encoders/lstm.yaml` for `LSTMEncoderBlock`);
  `tests/test_value_head_presets_complete.py` matches presets by their `type:`. Required fields use
  `???` (OmegaConf mandatory placeholder). Fields with a universal default carry it
  here, its single source. New blocks must get a preset file.

  A block's preset is the single source of its defaults, which the block's config fields
  require rather than repeat (`sigma_mode`, `interlayer_norm`); a dataclass default that
  duplicates a preset departs from this entry, and a block whose dataclass still restates
  its preset is debt, not precedent.
  scope: repo. binds: `configs/blocks/`, `tests/test_value_head_presets_complete.py`

- **Two checkpoint verbs.** `--resume` continues this run from its own checkpoint with the full training state; `--init_policy_ckpt` starts a new run warm-started through `warm_start_from_checkpoint` at assembly, because continuing and seeding are different operations, and a warm start applied at assembly reaches every host.
  **Two checkpoint verbs.** `--resume <ckpt>` continues THIS run from one of its
  own checkpoints: `run_sync_training` restores the full training state
  (`restore_checkpoint`) and the loop picks up at the saved update. It is a host
  verb — dex_scale resumes through its own `load_checkpoint`.
  `--init_policy_ckpt <ckpt>` starts a NEW run whose policy is warm-started from
  ANOTHER run's checkpoint. The flag is registered in `add_algo_args` beside
  `--teacher_ckpt`, not in the shared run-arg group, so a host that composes only
  `add_run_args` never accepts a flag it does not honour. It is a run-config field,
  `TrainingRunConfig.init_policy_ckpt` (beside `teacher_ckpt`), applied once in
  `assemble_algorithm` by `warm_start_from_checkpoint`
  (`src/dex_rl/utils/checkpoint.py`) so every host that assembles an algorithm
  honours it — `scripts/train.py` via `from_args`, dex_scale via
  `from_dex_rl_cfg` (the token is lifted from `config_overrides` through
  `all_variant_keys()`, where `RUN_VARIANT_KEYS` publishes it). Never wire it
  into one host's training loop. Scope: the checkpoint's `policy` entry (or a
  bare policy state_dict) minus its value statistics, with every other key
  required — graph weights plus the obs-normalizer statistics; a lagged target
  actor is then hard-snapped to it (construction would have deep-copied it from
  these weights). The value statistics are the pooled value normalizer's keys
  (`_value_norm_module.*`; `Policy.value_statistics_keys(state)` lists them for a state dict,
  the one rule the scope, the `value_normalizer` component and the live load share). The
  critic and the value statistics stay fresh by default.
  Use `init_components: [policy, critic, value_normalizer]` to restore those components
  from a compatible parent; the default is policy only. `value_normalizer` selects the
  policy's value statistics as listed above; a run without a pooled normalizer refuses it by
  name. `critic` restores the whole `priv_critic` state. Every requested component is
  validated before any is loaded. Optimizers, schedules, counters and RNG stay fresh.
  There is one warm-start API and spelling: `warm_start_from_checkpoint` and
  `init_components`. No legacy critic-init flag or wrapper is accepted.
  **`--resume` supersedes `--init_policy_ckpt` by ordering, not by a rule:** the
  warm start is applied at assembly, the host's full-state resume runs after it
  and overwrites it, and nothing in the run config reads `--resume`. Both flags
  legitimately coexist on one command line (a cluster retry re-runs the launch
  command, which still carries `--init_policy_ckpt`, with `--resume` appended);
  the persisted run config keeps recording the seed source.
  `init_components: [policy, critic, value_normalizer]` explicitly extends that scope to the value statistics and privileged
  critic graph; their required checkpoint keys must be present. Optimizers and schedules
  remain fresh. `--init_policy_perturb` accepts a JSON mapping with `shrink`, `noise_std`,
  `seed`, `modules` and `unpin_log_std`; it is validated before assembly. Without a warm
  checkpoint it requires an explicit PPO resume, and applies once after restoration.
  Other algorithms refuse that resume-only combination. These fields may also be authored
  in YAML or passed as dex-scale task_args. Bounded free sigma checkpoints carry a storage
  marker; legacy plain log-sigma is converted on load.

  A policy rebuilt for inference takes its observation and value clips from the saved
  run's parsed `normalization` block (`restore_normalizers` in
  `src/dex_rl/models/factory.py`).
  scope: repo. binds: `src/dex_rl/utils/checkpoint.py`, `src/dex_rl/utils/launch.py`, `src/dex_rl/models/factory.py`

- **Generic libraries stay generic.** `neural_blocks` never imports `dex_rl` and carries no consumer or training-methodology fact; a consumer need goes in the consumer or a general extension point, because a consumer fact couples the library to one consumer (`src/neural_blocks/AGENTS.md` is its guide).
  scope: repo. binds: `src/neural_blocks/`

- **dex-rl does not depend on its consumers.** dex-rl imports, names and consumes no internals of dex or any other consumer; a consumer-specific mention already in dex-rl is removed when touched, never extended, because dex depends on dex-rl, never the reverse, and a consumer fact in the library ties every other consumer to that one.
  A change that teaches dex-rl a consumer's type, path, runtime or task name departs
  from this entry. In force since 2026-09-29. At develop 821e8ce1 `src/dex_rl` imports
  nothing from dextrah and names it 31 times in 14 files (`utils/env.py`,
  `utils/obs_config.py`, `utils/launch.py`, `utils/image_augmentation.py`,
  `utils/training.py` among them); those mentions, and the ones quoted in this record's
  moved text, are debt to remove, not precedent for new coupling.
  scope: repo. binds: `src/dex_rl/`, `scripts/`

- **Behaviour changes are declared.** A change that reaches a pre-existing task's behaviour or a shipped config's operating point says so in its MR description; a refactor changes neither, because a silent change makes every comparison against that task's earlier runs wrong.
  Since 2026-09-23, in every repo: a new task, recipe or algorithm does not change the
  behaviour of pre-existing tasks unless the MR description says so, and a shared-code
  edit whose effect reaches an existing task departs from this entry. In dex-rl a refactor
  MR is a pure refactor, a changed operating point in any shipped config is disclosed, and
  an inaccurate MR description is a blocker.
  scope: repo. binds: `src/dex_rl/`, `configs/`

- **One path per mechanism.** A seam, flag or hook with no consumer in the same MR is removed; a second mechanism beside an established one is stated in the MR description and agreed in review, because two ways to build or configure the same thing drift apart and each reader learns only one.
  dex-rl's established paths include `Loss` / `LossRegistry` for losses, declared bus keys
  for roles (*A container finds a block by its declared bus key*), `@optimizer_step` for
  steps and the dotted-path resolver for classes; a hand-written loss, a class scan, a
  parallel step, resolver or config seam beside them is such a second mechanism. An
  undeclared one is fixed in its MR, never deferred to a follow-up.
  This rule holds in every repository; a one-off deferral is not a precedent.
  scope: repo. binds: `src/dex_rl/`, `configs/`, `scripts/`

## Design principles

- **Action chunks own an event axis.** Single-action heads keep vector events and multi-action heads expose `(K, A)` events at the action head and executor; generic buffers and hosts consume declared specs, because one owner of the chunk axis keeps buffers, losses and hosts generic.
  **Action chunks own an event axis at the action head and executor.** Single-action
  heads retain vector events; multi-action heads expose `(K, A)` events. Generic
  buffers and hosts consume declared specs. Diagonal Gaussian math stays native;
  full covariance uses a stride-compatible view of the event. Public horizons and
  recurrent sequence lengths are control counts; assembly resolves decision rows
  once. Multi-action training supports PPO and synchronous DAgger. SAC/TD3 retain
  their single-action contract.

  Auxiliary heads declare their event shape in the graph (`chunk_shape` resolves
  the optional chunk axis). Targets are the next state reached by each executed
  control, excluding resets and padded controls. Losses average usable predictions
  across batch, time, chunk and learner ranks, with no chunk-length multiplier.
  Collectors write borrowed actor/critic
  inputs before advancing the environment. See `docs/action_chunking.md` for the
  timing, ownership, teacher cadence and timeout contracts.
  binds: `src/dex_rl/collectors/action_chunks.py`, `src/dex_rl/utils/action_chunks.py`, `docs/action_chunking.md`, `src/dex_rl/nn/blocks/action_heads/base.py`, `src/dex_rl/nn/blocks/action_heads/gaussian.py`, `src/dex_rl/core/types.py`

- **Optional PPO reflection loss.** `algo_cfg.mirror_loss` is off by default; enabled, it names a task-owned `PolicyReflection` and runs original and reflected inputs in one DDP forward; only original rows enter PPO, value, aux, KL, because the mirror term regularizes symmetry without inventing rollout samples or behaviour log-probabilities.
  **Optional PPO reflection loss.** `algo_cfg.mirror_loss` is disabled by default.
  When enabled, its explicit `type` names a task-owned `PolicyReflection` subclass
  and `weight` is positive. Reflect raw observations before normalization and pair
  original/reflected inputs in one DDP forward. Only original rows enter PPO,
  value, auxiliary and KL terms; the mirror mean regresses against a detached
  reflected original mean. No synthetic behaviour log-probabilities or rollout
  samples are introduced. The paired forward doubles the policy minibatch, so an
  enabled `mirror_loss` roughly doubles the policy forward/backward cost per update;
  it is not a regression of the default path, which is unchanged. Currently supported:
  feed-forward vector observations, an internal value head, and unsquashed Gaussian
  actions. Tests live in `tests/test_ppo_mirror.py`, including two-rank CPU gradient
  parity.
  binds: `src/dex_rl/algos/losses/mirror.py`, `src/dex_rl/algos/ppo/algo.py`, `src/dex_rl/algos/ppo/config.py`, `src/dex_rl/core/symmetry.py`, `tests/test_ppo_mirror.py`

- **Blocks are single-purpose and compose by shape.** Each block does one thing and composes by tensor shape (dim 0 batch, optional dim 1 time, the rest features); bus key names are only wiring, because single-purpose stages can be swapped independently.
  **Blocks should be single-purpose and reusable.**
  Each block does exactly one thing. Avoid bundling multiple distinct operations into
  one block — split them so each stage can be independently swapped.

  **Blocks must be composable via compatible tensor shapes.**
  Bus key names are just wiring — rename them freely in the config. What matters is
  that the tensor shapes passing between blocks are compatible:

  - **dim 0** is always the batch dimension `(N,)`
  - **dim 1**, when present, is optionally the time/sequence dimension `(N, T, ...)`
  - **remaining dims** are the feature dimensions
  binds: `src/dex_rl/nn/blocks/`

- **dexrl scheme for cross-repo includes.** Another repository includes dex-rl presets through `_include: dexrl:<path>`, resolved under `config_root()`, never through `../` paths, because a relative path across repository boundaries breaks when either checkout moves.
  **5. `dexrl:` scheme for cross-repo includes.**
  `_include: dexrl:blocks/encoders/lstm.yaml` resolves to
  `blocks/encoders/lstm.yaml` under `dex_rl.config_data.config_root()` (the repo-root
  `configs/` of the source checkout dex-rl is installed from) via the scheme registered
  in `src/dex_rl/__init__.py`. Use `dexrl:` in any external repo
  that needs to include dex-rl presets. Do not use fragile `../` relative paths
  across repo boundaries.
  binds: `src/dex_rl/__init__.py`, `src/dex_rl/config_data.py`

- **obs_specs always explicit.** Every policy config declares its observation keys in `obs_specs` with `???` shapes that `resolve_env_info` fills; a declared key the env lacks raises, because the env is the one source of observation shapes.
  **6. `obs_specs` always explicit with `???`.**
  Every policy config declares obs keys in `obs_specs` with `???` shapes:
  ```yaml
  obs_specs:
    obs: ???          # single-key flat-obs envs
    # or for dict-obs:
    proprio_noisy: ???
    object_state_noisy: ???
  ```
  `resolve_env_info` fills `???` from `info.obs_space_shapes`. A declared key
  absent from the live env raises `ValueError`.
  binds: `src/dex_rl/config.py`, `configs/`

- **Runtime dims are ??? at the config top level.** `obs_dim`, `action_dim`, `critic_obs_dim` and `state_obs_dim` are `???` at the top level, filled by `resolve_env_info` against one OmegaConf root that refuses an unanswered interpolation by key, because the env is the one source of its dimensions.
  **7. Runtime dims declared as `???` at config top level.**
  ```yaml
  obs_dim: ???
  action_dim: ???
  critic_obs_dim: ???   # only for configs with critic
  state_obs_dim: ???    # multi-modal students: the flat state keys' width (see state_obs_keys)
  ```
  These are filled by `resolve_env_info`, which resolves `policy`, `critic`, `q_critic`,
  `buffer` and `algo_cfg` against one OmegaConf root: these dims, `num_envs`, every other
  top-level scalar the yaml spells (`num_tasks: 32` makes `${num_tasks}` resolve in all five
  sections) and `${exploration_obs_dim}` (below). An interpolation the root does not answer
  is refused by key.
  `state_obs_dim` is every policy obs key outside `algo_cfg.vision_obs_keys` unless the
  config declares a top-level `state_obs_keys: [..]` list — required once a policy has
  non-state keys that are not vision keys (a tactile map with its own encoder), because
  `vision_obs_keys` also selects the image-augmentation targets and cannot absorb them.
  `state_obs_keys` is a run-config field: each listed key must be in `obs_groups.obs` with
  an env shape and appear once; `null` (also what a recorded run config writes for an
  undeclared list) selects the complement rule, and `state_obs_dim: ???` with neither rule
  raises naming both keys.
  Author the list in the task YAML — a `--set` / dex-scale `task_args` bare token overrides
  a spelled key, an unspelled one is routed to the task parser as a task override. Reference
  the same list from the graph, `concat_state: {inputs: ${state_obs_keys}}`, so the wiring
  and the width cannot drift.
  binds: `src/dex_rl/config.py`, `configs/`

## Architecture decisions

- **Multiview image blocks.** `ImageEncoderBlock` emits one token sequence per view and every view wired into one encoder shares one `(C, H, W)`; views of different sizes take one encoder node each, because one backbone call over same-sized views keeps one set of batch statistics, and per-view nodes keep their own weights and BatchNorm.
  **Multiview image blocks: one token sequence per view; unequal sizes take one encoder node per view.**
  `ImageEncoderBlock` (preset `configs/blocks/encoders/image_encoder.yaml`; `model: resnet18`
  names the backbone) takes list wiring, one image bus key per view in order, and emits one
  `(B, TOKENS_PER_VIEW, embed_dim)` token tensor per view;
  `MultiviewFusionBlock` (`configs/blocks/fusion/multiview_fusion.yaml`) fuses N such sequences with
  cross-view attention (tokens attend to the other views and CLS, never their own view).
  Every view wired into one encoder shares one `(C, H, W)`: the views are concatenated into a
  single backbone call (the stereo blocks' long-standing behaviour — train-time batch statistics
  and eval-time running estimates are computed over the same mixture of views), a single view
  passes straight through, and unequal sizes raise at policy construction. Views of different
  sizes take one encoder node each — own weights and BatchNorm statistics per view — wired to
  the same fusion block (dextrah's left + wrist student is the worked example).
  `bn_running_stats: update` is
  the long-standing behaviour; `frozen` pins the running statistics (affine parameters still train),
  is applied at construction and on every `train()` call, and is also valid with `pretrained: false`
  when the statistics are restored from a checkpoint (with neither, BatchNorm normalizes by its
  initial mean 0 / variance 1); `follow_freeze` pins them only while the block's parameters are frozen
  (a frozen backbone is then one function on the rollout and on the learner minibatch, which on-policy
  training needs) and lets them follow the enclosing module's mode after an unfreeze; it needs
  `freeze: true`, because the pin is read from the live `requires_grad` state and a block frozen only
  by a later freeze pass (`algo_cfg.warmup`) would be pinned on the learner's module but not on a copy
  of the policy taken before that pass. `freeze: true` freezes parameters only. `MultiviewFusionBlock.dropout` (0.1, the DAgger
  student's) is set to 0.0 for on-policy training so the rollout and learner forwards are the same function.
  The stereo names (`ResNetStereoEncoderBlock` / `StereoFusionBlock`) are gone; configs use the
  multiview presets with list wiring, and run snapshots written against the stereo names are
  rewritten by `_migrate_snapshot_blocks` (type rename, dict wiring translated by role name;
  a recorded interim `dispatch` field — MR-branch runs only — is dropped when `batched` and
  refused when `per_view`, a shared-encoder-per-view mode that was retired before release).
  binds: `src/dex_rl/nn/blocks/encoders/image_encoder.py`, `src/dex_rl/nn/blocks/fusion/multiview.py`, `configs/blocks/encoders/image_encoder.yaml`, `src/dex_rl/utils/checkpoint.py`

- **Bundled task configs use an owned import namespace.** `dex_rl.task_configs` owns task registration and searches `config_root()` directly; nothing imports a `configs` package by name, edits `sys.path` or replaces another project's module, because a shared `configs` module name collides with other projects' modules.
  **Bundled task configs use an owned import namespace.**
  `dex_rl.task_configs` owns registration and YAML entry points. It searches the
  config tree `dex_rl.config_data.config_root()` names (the repo-root `configs/` of the source
  checkout; it is not installed, so dex-rl runs from a checkout) directly; never import a
  `configs` package by name, change `sys.path`, or replace another project's cached module.
  `register_task()` calls registration explicitly after task imports on every call,
  so earlier imports cannot hide tasks registered later. Keep the data layout and
  `dexrl:` includes stable.
  binds: `src/dex_rl/task_configs/__init__.py`, `src/dex_rl/config_data.py`, `src/dex_rl/utils/launch.py`

- **Registry metadata validates its declared family.** An external algorithm's `config_family` names an implemented config-entry layout (`ppo`, `dagger`), and the registry's metadata queries raise on an unregistered name, because a free-form family or an unknown name would load another algorithm's config entry.
  The queries are `get_algorithm_config_family` and `algorithm_requires_teacher`;
  `get_config_class` keeps its deliberate default, `TrainingRunConfig`, for an algorithm
  that registers no config class of its own.
  binds: `src/dex_rl/algos/registry.py`

- **Graph configs are dicts.** `policy.graph` and `critic.graph` are `{name: block_cfg}` dicts built through `BlockGraph.from_config`, because the key is the block's stable identity for state snapshots, auxiliary keying and weight sharing.
  **Graph configs are dicts, not lists.**
  `policy.graph` and `critic.graph` are `{name: block_cfg}` dicts, not
  lists. Dict key is the block's stable identity — used for state snapshots, aux
  keying, and weight-sharing. Build graphs via
  `BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"]))`.
  Use `build_block_from_dict` (not `build_block`) for single-block construction.
  Never loop over `graph.blocks` without `.values()` — `nn.ModuleDict` iterates keys.
  binds: `src/neural_blocks/core/graph.py`, `src/dex_rl/models/build.py`

- **ComposedPolicy has a BlockGraph.** `ComposedPolicy` holds its `BlockGraph` as a submodule, adds only RL concerns and requires `obs_specs`, because lifecycle delegation through one graph keeps the graph the one owner of state.
  **`ComposedPolicy(Policy)`** — has-a `BlockGraph`, not is-a.
  `self._graph: BlockGraph` is a registered submodule. `ComposedPolicy` adds
  RL-specific concerns only: obs normalization, action head / encoder bookkeeping,
  graph validation. Lifecycle delegation (`get/set_state`, `reset_state`, etc.)
  goes through `self._graph`. Shared policies have no SAPG migration or input-preparation hooks.

  `TrainingRunConfig.pack_policy_obs` opts into ordered `obs_groups.obs` concatenation
  at `TrainingEnv`/`ObsConfig`; the default retains named actor inputs. The same packing
  applies to final observations. `clip_observations` controls raw clipping (SAPG 10),
  separately from normalized observation clipping (SAPG 5). Legacy dict configs and
  snapshots without this field retain the enabled obs-normalizer clip; explicit null
  disables raw clipping. New snapshots persist the resolved raw value. Integer tensors are not
  raw-clipped. `SapgPlaybackPolicy` supplies the exploit integer block ID when omitted
  at inference. Deployment packs at its host boundary. SAPG model blocks use ordinary
  `nn.Embedding` tables and int64 IDs; legacy floating IDs never enter model forwards.
  Convert pre-merge artifacts explicitly with `scripts/_migration/convert_sapg_checkpoint.py`.
  Exports preserve parameter rows and statistics, retain original artifacts, and are
  warm-start/inference only because the corrected donor estimator changes training.

  **`obs_specs` required in `ComposedPolicy`** — raises `ValueError` if absent.
  No silent fallback to `obs_keys`-based shape inference.
  binds: `src/dex_rl/models/policies/composed.py`, `src/dex_rl/utils/obs_config.py`, `src/dex_rl/utils/env.py`, `src/dex_rl/algos/sapg/models.py`

- **Critic has a BlockGraph.** `Critic` holds a DDP-wrapped `BlockGraph` mirroring `ComposedPolicy`, and `critic.obs_specs` must declare `critic_obs`, because a state-value critic is one graph, and a Q-function is a sibling class rather than a mode.
  **`Critic`** — has-a `BlockGraph` (`self.net`, DDP-wrapped; `self.graph` is the
  bare module for IPC/checkpoint), mirroring `ComposedPolicy`. Named for what it is
  — a state-value critic; "privileged" / "asymmetric" describe the *config block*
  that wires it (`critic:`), not the class. A Q-function needs an action
  input and a different target, so it would be a sibling class, not a mode of this
  one.

  **`critic.obs_specs` required** — must include `critic_obs` key.
  Raises `ValueError` if absent or if `critic_obs` key is missing.
  binds: `src/dex_rl/models/critics/critic.py`

- **Observation Dicts are read by role.** Every top-level entry of an observation `Dict` is a role whose children are channels in one flat namespace; a mapping below a channel raises, because dex-rl does not guess a deeper layout, and one role rule serves the space and the live observation.
  **Observation Dicts are read by role, one level deep.** Every top-level entry of an env's
  observation `Dict` (the declared space or the live `reset()` / `step()` dict) is a role
  (`policy`, `critic`, `teacher`, …): a Dict role contributes its children as channels, a leaf
  role one channel named after itself, and every role lands in one flat channel namespace
  (`flatten_role_space` in `src/dex_rl/utils/env.py`, `flatten_role_obs` in `obs_config.py`). A
  mapping below a channel raises — dex-rl does not guess a deeper layout. A name two roles
  declare is legal at the space level when the shapes agree (the first role owns it) and at
  runtime only when it is the same tensor object; two tensors raise naming the manager-based
  cause (`concatenate_terms=False` computing one term in two groups) and the remedy. A channel a
  role names but whose leaf declares no shape raises where a width or a key shape is read; a group
  key that names a Dict role rather than its channels raises naming them, at the space readers and
  again at the runtime split (`ObsConfig.flatten`, which `extract` and `TrainingEnv` go through, so
  a role the declared space lacks is judged at the first `reset()`); a name the space carries
  nowhere adds 0 (a Direct env declares its policy channels alone).

  A `states` key the live observation carries nowhere raises at the runtime split naming it,
  so it fails at the first `reset()` instead of training the critic without it. An env's
  `final_obs` report, which has no critic counterpart, takes the policy half alone
  (`ObsConfig.extract_policy`).

  `obs_groups` default from the roles when no YAML names them: `policy`
  → `obs`, `critic` → `states`, `teacher` → `teacher`, and `TrainingEnv.obs_groups`, re-derived
  from the resolved config when the wrapper was built without groups, carries the same three, so
  a host reading the wrapper's groups sees the teacher channels the raw probe reports; no
  `policy` role, no default, and
  `resolve_obs_config` has no second role rule behind that default (a space without a `policy`
  role is a plain env). A bare `ObsConfig` (no policy keys) splits a role-keyed dict by role at
  runtime: the `policy` role's channels are the policy observation, the other roles' channels reach
  it only as the critic split, a teacher key or a declared passthrough key, a role-keyed dict without
  a `policy` role raises naming the roles and the `obs_groups` remedy, and a flat dict is forwarded
  whole as before. The legacy `obs` alias `extract` adds beside a lone `policy` channel is a
  property of the resolved config (`ObsConfig.emits_obs_alias`: `policy` the sole policy key and no
  teacher key named `obs`): a teacher key named `obs` claims the name, the wrapper forwards that
  channel under it, and no alias exists on that wrapper — not in the step observation, not in
  `final_obs`, and a passthrough `obs` is not dropped on its account — so a teacher never reads the
  student's tensor where the widths happen to agree. A requested passthrough `obs` is judged by
  the wrapper at construction against what the env declares: a channel named `obs` in any role
  of the declared space (or among the resolved critic / teacher keys) keeps the request, the
  forwarded channel takes the name in `extract` and the alias yields to it, and a declared
  channel missing at `reset()` or in `final_obs` raises there rather than aliasing (`extract`
  stays strict); only where nothing declares one is the request dropped and the alias serves,
  as on a flat-obs env. The space
  probe's degeneracy test reads the `policy` role's channels of the space it selected, so a
  zero-width channel of another role does not force the `reset()` probe and a leaf pair
  `{policy: Box(P), critic: Box(0)}` keeps its declaration. A flat Dict and a
  `{policy: Box, critic: Box}` pair are their own flattening: each top-level key is a
  one-channel role and the channel keeps the key's name. `make_isaac_env` requires non-empty
  `obs_groups` for an env cfg exposing `finalize()`; `create_isaac_env` falls back to the task YAML
  for a falsy `obs_groups`, skips `finalize()` when that resolves to `None` and calls `finalize({})`
  only when the YAML itself declares an empty mapping, so the same cfg that raises in
  `make_isaac_env` builds an unfinalized env there — one shared check in both factories is an open
  follow-up.
  binds: `src/dex_rl/utils/env.py`, `src/dex_rl/utils/obs_config.py`

- **Shared update machinery lives on Algorithm.** Minibatch iteration, BPTT state handling, the analytical KL and the critic and buffer wiring live on `Algorithm`, because a new algorithm inherits them instead of re-deriving them.
  **Shared update machinery lives on the `Algorithm` base class.** Minibatch
  iteration, per-window BPTT state save/restore (`_set_policy_rnn_state`,
  `_bptt_window_state`), the analytical-KL snapshot/compute, and the critic +
  recurrent buffer wiring sit on `Algorithm` — one place, so a new algorithm
  (off-policy included) inherits them instead of re-deriving them. PPO, DAgger and
  OffPolicy inherit `Algorithm` directly. `bind_buffer` builds whole-horizon
  sampling from the resolved `algo_cfg.replay` (`OldestFirst`, or `LeastTrainedFirst`
  when the retention rule retains; `REPLAY_DEFAULTS` at the top of each algorithm file);
  OffPolicy supplies its window strategy the same way. It checks composition
  once, initializes or verifies the declared fields, then assigns `algo.buffer`.
  Each algorithm declares `consumer_granularity`, `min_draw_span` and tolerance from
  its loss: PPO's target-based surrogate, DAgger's pure cloning loss, or OffPolicy's
  replay objective. The composition check prints the accepted-staleness and
  unbounded-replay notices for whole-horizon consumers when applicable.
  binds: `src/dex_rl/core/algorithm.py`

- **Environment discovery precedes storage declaration.** Assembly resolves env information, builds the algorithm with `buffer=None`, reads `algo.tensor_specs`, allocates storage and then calls `algo.bind_buffer`, because storage is sized from declarations that only the built algorithm knows.
  **Environment discovery precedes storage declaration.** Assembly resolves env
  information, builds the algorithm with `buffer=None` and an explicit
  `rollout_horizon`, reads `algo.tensor_specs(window_mode)`, allocates/attaches storage,
  then calls `algo.bind_buffer(buffer)` before training. Constructors with a real
  buffer still perform that same declaration/bind sequence. The no-argument
  `algo_tensor_specs()` override remains available to custom algorithms;
  declarations are captured before DDP/compile can change recurrent state.
  `rollout_horizon` sizes recurrent snapshots independently of storage. A bind rejects
  duplicate binding and horizon mismatches. Dex-scale constructs `SharedSlotBuffer`
  with attached storage and schema; it does not use a placeholder buffer to capture
  specs or defer checks. Writer attachment lifetimes remain independent of the
  learner's one-time bind. See [replay window modes](replay_windows.md).

  The helpers are grouped under banners that state what each needs, so the line to
  cut along is already drawn if a replay-based algorithm ever needs one:
  forward-pass helpers depend only on `self.policy`; `_init_critic`
  builds the state-value `Critic` (a Q-critic needs its own builder); the
  rollout-buffer helpers require a `(T, N)` buffer plus `seq_length` /
  `minibatch_size` / `num_epochs` / `shuffle_data` / `_flat_view` / `_rnn_initials`.
  binds: `src/dex_rl/core/algorithm.py`, `src/dex_rl/utils/launch.py`

- **One vocabulary for the update schedule.** Both update blocks (`algo_cfg` and `critic`) use `num_epochs` and `minibatch_size`, defined once on `UpdateBlockConfig`, because two spellings of one schedule drift.
  **One vocabulary for the update schedule: `num_epochs` + `minibatch_size`.**
  Both update blocks (`algo_cfg` and `critic`) use these names, defined
  once on `UpdateBlockConfig`.

  An explicit `minibatch_size: null` (actor or critic) resolves in `Algorithm.bind_buffer`
  for slot consumers to `batch_slots * T / num_epochs` decision rows of the bound per-rank
  batch (`T` is the decision horizon; SAPG donors excluded). A `num_epochs` that does not
  divide the batch's windows (rows at `seq_length` 1) is refused naming the valid counts.
  The value is written into `algo_cfg` / `critic`, so `dex_rl_exp.yaml` records it. An omitted
  key takes the dataclass default.
  binds: `src/dex_rl/algos/ppo/config.py`, `src/dex_rl/core/algorithm.py`

- **micro_batch_size bounds a gradient step's memory without changing the step.** An update block's optional `micro_batch_size` cuts each minibatch into equal parts of whole sequences whose gradients accumulate before the one optimizer step, because a minibatch's forward and backward pass can be larger than a GPU holds while the update must stay the whole minibatch's.
  Optional on both update blocks (`None`: the minibatch in one forward), in `minibatch_size`'s
  unit and dividing it. The on-policy schedule (`Algorithm._policy_epochs` / `_critic_epochs`)
  gathers and runs a minibatch's steps once per micro-batch inside the minibatch's one
  `run_gradient_step` block, under `StepRunner.minibatch_part(part, parts)`; every
  `OptimizerStep` run there (the policy's, the exploration predictor's, the critic's) weights
  its loss `1 / parts`, accumulates the gradient and steps after the last part, the earlier
  parts' backwards kept rank-local (`DistributedContext.gradient_sync`, DDP's `no_sync`).
  Every quantity that is defined over the whole minibatch is computed once, before the
  minibatch is split, and handed to its parts: the schedule computes it on the host from the
  update's view and adds it to each part's step inputs under `WHOLE_MINIBATCH_PREFIX`
  (`Algorithm._whole_minibatch_inputs`, called only for a minibatch that is cut, so a
  minibatch taken whole runs as before). The observation statistics advance over the whole
  minibatch before its first forward, a part's rows at a time: the same statistics for
  finite rows, while a row that is not finite leaves out its part's rows where the minibatch
  taken whole leaves out all of it (`RunningNorm.update` judges each call's rows, and
  `normalizer_skipped_batches` then counts parts). A masked mean (`AuxLoss`, `BCLoss` under action chunks)
  divides by the minibatch's usable count pooled over the ranks, and `AuxLoss`'s running
  target statistics advance once over all of it (`Loss.whole_minibatch`; the registry
  refuses two terms that hand one entry key). The policy's schedule asks its terms; the
  critic's hands its micro-batches nothing, its terms being means over rows, so a term of
  the critic's registry that overrides the hook is refused at the bind under
  `critic.micro_batch_size`, read off the term's class.
  `normalization.advantage.scope: minibatch` standardizes by the planned minibatch's moments,
  pooled across its rows. The exploration predictor's keep-mask is drawn once for the minibatch
  and its mean taken over the rows kept in all of it (`IntrinsicRewardModule.whole_minibatch`).
  The pre-step distribution params are written back per part, and the minibatch reports the
  mean of its parts' metrics (`utils/microbatch.py`). `tests/test_micro_batches.py` pins the
  parameters after each of these against the whole-minibatch update. What a forward computes
  over the rows it is given stays each part's: batch statistics inside a module (a train-mode
  BatchNorm) or a loss (the policy's `explained_variance`
  metric), a draw made inside a forward (dropout), and `BCLoss`'s inverse-variance weights,
  read off the first row, which its contract holds constant across the batch. Refused at
  the bind: a batch whose shorter last minibatch the micro-batch does not cut,
  `compile_mode` / `cuda_graph` (a compiled or recorded step's gradient is one replay's
  output), an fp16 GradScaler on the block's own step, SAPG (its planner absorbs the batch's
  tail into the last minibatch), and the decoupled surrogate's `behave_weight_threshold` (the
  rows its hard mask keeps, and so their count, are decided inside each forward). Refused at
  construction: the policy's `micro_batch_size` on several ranks beside a `static_graph` DDP
  wrap of the policy (`algo_cfg.warmup`, DAgger's `cuda_graph`), whose first backward after
  each wrap must synchronize; a membership change that grows a one-rank cohort into that
  case is refused the same way (`validate_membership_change`).
  binds: `src/dex_rl/algos/ppo/config.py`, `src/dex_rl/core/algorithm.py`, `src/dex_rl/core/optimizer_step.py`, `src/dex_rl/core/step_runner.py`, `src/dex_rl/core/losses.py`, `src/dex_rl/utils/microbatch.py`, `src/dex_rl/utils/distributed.py`, `src/dex_rl/algos/losses/common.py`, `src/dex_rl/algos/losses/policy.py`, `src/dex_rl/algos/ppo/algo.py`, `src/dex_rl/algos/dagger/algo.py`, `src/dex_rl/algos/exploration/base.py`, `src/dex_rl/algos/exploration/rnd.py`, `src/dex_rl/models/critics/critic.py`, `tests/test_micro_batches.py`

- **build_loss_context forward pass pattern.** PPO and DAgger build the policy loss context by saving rollout state, running the full graph with the stored action, restoring state and adding aux targets explicitly, because the rollout's recurrent state must survive the learner's forward.
  **`build_loss_context` forward pass pattern** — PPO and DAgger both use (inside their
  `@optimizer_step("policy", ...)` context builder, `build_policy_context`; the observation
  statistics advance in a step of their own, `_obs_stats_step`, before it on epoch 0):
  1. Save rollout RNN state (`get_hidden_states` / `get_critic_hidden_states`)
  2. Load per-window BPTT initial state (`_set_policy_rnn_state(batch)`)
  3. Inject action: `bus["action"] = batch[pg_key]`
  4. Run `policy.forward(bus)` — full graph, produces `log_prob`, `entropy`, `value`, `loc`, `scale`, aux predictions
  5. Restore rollout state — so the next env step starts from the right point
  6. Build ctx: pop renamed keys from `out` (log_prob_new, entropy, value_new, emb), then `ctx.update(out)` for remaining forward outputs (loc/scale for BoundsLoss, aux predictions for AuxLoss), then explicit batch fields
  7. Add aux targets explicitly: `ctx[entry["target_key"]] = batch[entry["target_key"]]` — NOT `ctx.update(batch)`
  binds: `src/dex_rl/algos/ppo/algo.py`, `src/dex_rl/algos/dagger/algo.py`, `src/dex_rl/core/algorithm.py`

- **Buffer slot pre-declaration is strict.** `add_timestep` raises for an undeclared key, so `algo_tensor_specs` declares everything the collector writes, because an undeclared write is a wiring error, not data.
  **Buffer slot pre-declaration is strict** — `add_timestep` raises `KeyError` for
  any undeclared key. `algo_tensor_specs` must pre-declare everything the collector
  writes: action/log_prob/value/dist-params (from `predict_bus_specs`), `critic_obs`
  (from `critic.obs_specs`), and `aux_*` target keys (shape inferred from
  `predict_bus_specs[prediction_key]`).
  binds: `src/dex_rl/core/algorithm.py`, `src/dex_rl/buffers/slot_buffer.py`, `src/dex_rl/core/buffer.py`, `src/dex_rl/algos/ppo/algo.py`, `src/dex_rl/algos/dagger/algo.py`, `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/algos/sapg/algo.py`

- **aux_prediction_losses entries require all fields.** Every `aux_prediction_losses` entry sets `prediction_key`, `target_key`, `loss_type`, `loss_coef` and `normalize` explicitly, because no auxiliary loss default is universal.
  **`aux_prediction_losses` config entries require all fields** — no defaults. Every
  entry must have `prediction_key`, `target_key`, `loss_type`, `loss_coef`, and
  `normalize` explicitly set.
  binds: `src/dex_rl/algos/losses/common.py`

- **obs_keys_shapes set by resolve_env_info.** `resolve_env_info` derives `obs_keys_shapes` and the diagnostic shapes from the resolved `policy.obs_specs`, because the rollout side's normalizers must match the resolved specs.
  **`obs_keys_shapes` set by `resolve_env_info`** — derived from resolved
  `policy.obs_specs`. Needed by `attach_inference_normalizers` (distributed rollout
  side) to build a matching `RunningNormDict`. Also sets `obs_shape`, `action_shape`,
  `critic_obs_shape` for diagnostic logging.
  binds: `src/dex_rl/config.py`, `src/dex_rl/models/factory.py`

- **W&B run identity.** An explicit `--wandb_run_id` beats `OSMO_WORKFLOW_ID`, which beats caller name plus timestamp; a resolved id is also the run name with `resume: allow`, because a resubmitted process must re-attach to the same run under a stable name.
  **W&B run identity.** Precedence: explicit `--wandb_run_id` > `OSMO_WORKFLOW_ID` >
  caller name + timestamp. Hosts pass per-worker identities through `--wandb_run_id`.
  Whenever an id is resolved it is also the run *name*
  and `resume: "allow"` is set, so a resubmitted or re-entered process re-attaches
  to the same run and the UI name never drifts from the id a consumer resolves by.
  `--wandb_run_id` exists for hosts that run several dex-rl processes inside one
  OSMO task (dextrah's launcher chains: `<workflow_id>-bc`, `<workflow_id>-ppo`).
  It is per-invocation: CLI only (a `run_id` in the YAML `wandb:` block is
  rejected) and it cannot be combined with an explicit `--wandb_run_name`.
  `--wandb_tags` takes a comma-separated list, optionally inside one bracket pair
  as a YAML recipe list renders; quotes or nested brackets are rejected. Both
  flags reach standalone (`run_sync_training`) runs only — a dex_scale-driven
  learner attaches to dex_scale's own `wandb.init`, which owns identity and tags
  for scaled runs. The id rule is one function, `logger.effective_run_id`; a feature that
  must find the run again uses `effective_run_identity` (entity from the config, else
  `WANDB_ENTITY`), which raises without online W&B, a project, an entity or a stable id.
  binds: `src/dex_rl/utils/logger.py`

- **Training control is host-owned.** `TrainingController.after_rollout` receives a frozen `RolloutInfo` and returns a `ControlResult` with an explicit `StopAction`; the driver reduces it across ranks, because a controller that sees no live algorithm or collector serves every host loop.
  **Training control is host-owned.** `training_control.py` provides a
  `TrainingController` ABC and reusable `TrainingControlDriver`, independent of
  `LocalCollector`, algorithms and any specific host loop. `after_rollout` is the
  one abstract callback. It receives a frozen `RolloutInfo` (training-only clock,
  episode count and immutable episode-value sequences), and returns `ControlResult`
  with a metrics mapping and explicit `StopAction`: `CONTINUE`, `STOP_AND_SAVE` or
  `STOP_WITHOUT_SAVE`. The callback receives no live algorithm or collector and no
  output-parameter metrics dictionary. Host controllers own any resources they need.
  The driver coordinates snapshot/callback errors, reduces the action across ranks
  (any rank's stop overrides `CONTINUE`; save wins between the two stop kinds),
  and validates metric ownership. Hosts without episodes may omit the snapshot's
  episode fields, which default to zero/empty. Other lifecycle hooks
  are genuinely optional concrete defaults; a controller with saved host state
  must implement its restorer. Abstract methods cannot silently inherit Protocol
  ellipsis bodies. Resume updates must be non-negative integers identical across
  ranks; the driver broadcasts rank zero's value and rejects disagreements.

  The synchronous loop is one driver consumer. A host with its own loop supplies
  its own snapshot factory and uses the same callback/decision/resume machinery;
  it need not construct a `LocalCollector`. Population selection, exploit, process
  restart, and ADR remain in Dextrah. Dextrah publishes a restart request in its
  callback and restores the donor in the replacement process; the callback does
  not replace the live learner's weights. Hosts pass `training_controller` and,
  when needed, a separate `checkpoint_selection_store`.

  Known budget/score completion skips the entire callback, including input
  preparation and side effects. Evaluation can discover completion afterward and
  takes precedence over a controller's stop request. All ranks finish the current
  update and logging before an explicit stop. `STOP_WITHOUT_SAVE` skips periodic
  and final saves; `STOP_AND_SAVE` performs normal checkpoint completion. Terminal
  episode extras are opt-in: the synchronous loop enables collection only with a
  controller, and direct collector users may enable the constructor flag. Without
  a consumer, those terminal lists are neither accumulated nor copied.
  binds: `src/dex_rl/utils/training_control.py`

- **Checkpoint selection persistence is optional and separate.** A host may pass a `CheckpointSelectionStore` apart from the controller; selection history persists only with an actual checkpoint save, because selection state is filesystem I/O that belongs to a save, not to every score update.
  **Checkpoint selection persistence is optional and separate.** Hosts may pass a
  `CheckpointSelectionStore` (`load`/`persist`) independently of the controller.
  The loop compares `CheckpointManager.selection_revision` around `step()` and
  persists selection history with actual best, periodic or final checkpoint saves.
  Filename reward and EMA updates remain in memory until the next save; they do
  not trigger filesystem I/O on their own. Periodic and terminal filenames use the
  latest observed reward (including zero); before any observation it stays NaN.
  Only an absent reward key retains that value. Explicit NaN replaces it, so a
  diverged observation cannot be displayed as a previously healthy reward.
  The standalone loop uses `completed_episode_count` to distinguish an explicit
  non-finite return from an empty rollout, whose collector may retain an older mean.
  It omits both episode reward and length when that count is zero, and does not
  reuse the cached reward for best selection. An ordinary standalone `--resume`
  restores learner state without restoring this cache; filename reward remains
  NaN until a new episode completes. A host that restores selection state keeps
  filename reward and EMA history from its saved selection snapshot. A final save that reuses the
  same periodic file does not repeat persistence. The revision is in-memory only;
  selection state version 1 stays readable. A restored last-save tuple has no local file
  path, so it cannot suppress a final save in a new run directory.

  `CheckpointManager.selection_state()` / `restore_selection_state()` transfer best-score,
  bucket smoothing and last-reward history when an elastic host changes reporting
  ownership. File paths and periodic-file reuse remain host-local; the new owner
  saves its own next checkpoint without a completion marker during handoff.
  binds: `src/dex_rl/utils/training_control.py`, `src/dex_rl/utils/checkpoint.py`, `src/dex_rl/utils/logger.py`

- **Checkpoint restoration separates storage from coordination.** Storage helpers have no distributed context or barriers; the training host coordinates loading, local restore and collective host restore, because a storage call inside a collective deadlocks peers that fail differently.
  **Checkpoint restoration separates storage from coordination.**
  `CheckpointManager.load(path, algo)` remains callable statically or on an
  instance and accepts an explicit local `extra_state_restorer` callback.
  Storage helpers have no distributed context or rank barriers; a training
  host coordinates file loading, local learner restoration and collective host
  restoration separately. `run_sync_training` does so with `distributed_phase`.
  The `extra_state` mapping is host-owned; dex-rl preserves the opaque `pbt` run
  config solely for recorded-config reproduction. Its existing key is retained
  so recorded host recipes/configs remain valid; standalone dex-rl does not
  interpret population policy.
  binds: `src/dex_rl/utils/checkpoint.py`, `src/dex_rl/utils/training.py`

- **Distributed phase boundaries.** `distributed_phase` agrees `BaseException` across ranks around local work, never around an operation that can leave peers in unmatched collectives, because a rank failing alone must not leave its peers waiting in a collective.
  **Distributed phase boundaries.** `distributed_phase` agrees `BaseException`,
  including `KeyboardInterrupt` and `SystemExit`, preserves the originating
  exception and reports a phase-specific failure on peers. It must surround local
  work, not an operation whose failure may leave peers inside unmatched collectives.
  The default loop agrees validation and logging before rank-zero checkpoint I/O,
  allowing peers to start their next rollout while the checkpoint is written.
  Checkpoint-eligible updates have a second agreement after every rank completes
  that rollout, before score/controller/learner collectives; even a rank with a
  save error must join collection's collectives. Terminal stops and exhausted
  iterators drain immediately before final-save work. Eligibility depends only
  on shared save config and update: with best saving enabled after its gate, a
  completion agreement is needed even when the score does not produce a file.
  Ineligible non-evaluation updates use one failure agreement. Scheduled evaluation needs a
  separate validation agreement, then agrees local evaluation/recorder/reset
  failures before reducing metrics. Controller phases are
  opt-in; single-rank phase checks perform no collective. An exception inside
  `algo.update()` propagates directly to teardown without a new collective.
  Hooks own the ordering and error agreement inside their own collectives.
  Generic `all_gather_object` returns picklable values by rank without host-specific
  window policy or float conversion. Controller metrics cannot overwrite framework
  keys, including `Eval/*`, `Train/early_stopped` and absent-on-empty episode keys.
  binds: `src/dex_rl/utils/distributed.py`, `src/dex_rl/utils/training.py`

- **Terminal checkpoint marker and cleanup.** `save_final` writes a checkpoint without a marker and `mark_complete` writes `nn/final_checkpoint.txt` only after normal completion, because consumers need completion evidence, not the newest file or an exit code.
  **Terminal checkpoint marker and cleanup.** `save_final` writes a checkpoint but
  no marker. `mark_complete(path)` atomically writes `nn/final_checkpoint.txt` only
  after normal completion. Consumers requiring completion read that marker, not
  the newest checkpoint or exit code alone. A resumed already-complete run skips
  collection and still writes its final checkpoint/marker in the new directory.
  binds: `src/dex_rl/utils/checkpoint.py`

- **Checkpoint attachments follow their checkpoint.** A checkpoint's `checkpoint_attachment_writer` sidecars are written beside it and follow it through best-copy, upload and prune; a writer returning another suffix set or a missing file raises, because an attachment separated from its checkpoint resumes a run with another save's state.
  `Logger.save_checkpoint` has one attachment-aware signature that `CompositeLogger`
  forwards unconditionally, and the own-run recovery manifest records each attachment's
  digest.
  binds: `src/dex_rl/utils/checkpoint.py`, `src/dex_rl/utils/logger.py`

- **Hosts can suspend checkpoint pruning without changing retention configuration.** `CheckpointManager` serializes pruning scans and deletions with an optional host guard, because a pending learner replacement must retain its selected checkpoint and rank shards.
  `CheckpointManager(pruning_guard=...)` enters the host's context while scanning
  and pruning periodic files. Yielding `False` keeps every file and returns all
  surviving updates, so the coordinator preserves their rank shards too. The host
  serializes its lifecycle transition with that context and releases the pause
  when the selected checkpoint is no longer needed. The default has no guard;
  `keep_last` and the coordinator's collective sequence remain unchanged.
  binds: `src/dex_rl/utils/checkpoint.py`, `src/dex_rl/utils/checkpoint_coordinator.py`

- **One checkpoint protocol for every host.** `CheckpointCoordinator` holds the checkpoint protocol once; the default loop and a host with its own loop call the same object, because each host re-deriving the protocol diverges in its collectives.
  **One checkpoint protocol for every host (`CheckpointCoordinator`).** `src/dex_rl/utils/checkpoint_coordinator.py`
  holds the checkpoint protocol below once; `default_train_loop` / `run_sync_training` call it, and a host
  with its own loop (such as dex-scale's learner) can call the same object: `resume(ref, resolve=..., extra_state_restorer=...)`
  at its resume point, `agree_startup(restored=...)` before the first update (`restored` is the
  `"<update>:<digest>"` of an own-run recovery bundle, else `None`; `default_train_loop` runs it itself when it
  builds the coordinator; a coordinator passed in is the caller's to agree), per update `settle()` (the previous save's
  outcome) + `advance(collected)` + `periodic(update, metrics, loop_state, on_saved=...)` (after
  `ckpt_mgr.prepare_step` reported a save due), and at the end `settle()` then
  `final(completed_epoch, loop_state, saving=..., completed=..., on_saved=...)`. The
  host builds the `CheckpointManager` on every rank (it holds the cadence predicate; only rank 0 writes),
  gets the transition provider and counter from `make_transition_counter`, and keeps any collective restore
  of its own state outside the coordinator. `group=` routes the coordinator's object collectives and failure
  votes onto a process group the host owns (e.g. a CPU Gloo control group); it must hold the context's ranks
  with the same numbering and cannot be combined with a host collective backend. Without it the coordinator
  uses the default group and the same agreement collectives the loop used before. Collectives inside an
  algorithm's own hooks are the algorithm's.
  binds: `src/dex_rl/utils/checkpoint_coordinator.py`, `src/dex_rl/utils/training.py`, `src/dex_rl/utils/checkpoint.py`

- **Rank-shard checkpoints are a declared capability.** An algorithm with rank-local checkpoint state sets `writes_rank_shards` and overrides every shard hook; the base hooks raise, because a mistyped override must fail loud instead of skipping its shards.
  **Rank-shard checkpoints are a declared capability.** An algorithm with rank-local checkpoint
  state sets `Algorithm.writes_rank_shards = True` and overrides `rank_shard_checkpoint(generation,
  shared_path)`, `preflight_rank_shard(resume_path, state, start_update)`,
  `restore_rank_shard(resume_path, start_update)` and `prune_rank_shards(kept_generations)`; the base methods raise
  `NotImplementedError`, so a renamed or mistyped override fails loud instead of skipping its
  shards, and the loop never probes with `hasattr`. Every rank calls the hook at the same point,
  once per shared file rank 0 actually wrote (`CheckpointManager.written_path`: a periodic file, or a
  terminal file `save_final` wrote), with the path on rank 0 and `None` elsewhere. Rank 0's write
  outcome and that path reach every rank in one broadcast before the hook, which owns a fixed,
  matched collective sequence and raises the same error on every rank; every rank then votes its
  outcome (`agree_phase_status`), so a peer that failed after its last hook collective fails every
  rank. With the capability `run_sync_training` builds the manager with `prune_on_save=False`,
  the coordinator refuses a manager built without it (a host that builds its own passes it), and
  rank 0 calls `prune_periodic()` only after an all-OK vote, so a failed shard commit leaves the previous
  generation resumable. `prune_periodic()` returns the generations whose shared file is present afterwards
  (read back, so a file whose unlink failed is still listed); rank 0 broadcasts that list and every rank
  prunes its OWN shards to it (`prune_rank_shards`, outcome voted), which keeps node-local shard storage
  bounded on every node. `keep_last=0` keeps every file and prunes no shard. Shards are bound to the saving
  run's rank layout: a shard writer's checkpoints record `rank_layout: {world_size}` in the training-loop
  state, and a resume at a different world size is refused before anything is restored (a checkpoint
  without the record leaves the check to the algorithm's preflight). When the run ends on a save boundary `save_final` hands back that periodic
  file, writes nothing, and the hook is not called a second time. Shard retention follows the
  periodic files only, so `save_best` is refused with rank shards (a `best_*` copy would outlive its
  generation's shards), as are a `training_controller` and a `checkpoint_selection_store` (both
  observe a checkpoint before its shards commit). Every rank agrees the final hook's outcome before rank 0 writes the marker, so a peer
  whose hook failed after its last collective stops completion instead of leaving a marker that
  names a checkpoint missing its shard. On resume every rank first runs `preflight_rank_shard` against
  the loaded shared state, inside one agreed phase and before anything is restored, so a shard refusal on
  any rank leaves every receiver unchanged; `restore_rank_shard` then runs after the shared learner
  state is restored and before the cadence cursor is validated. The other schedule hooks are
  declared with no-op defaults and called unconditionally: `drain_pending_schedule(final=...)` on
  every rank before further collection, `schedule_digest()` gathered and compared across ranks at
  startup, and `global_transitions()`, a zero-argument method returning the owned non-negative count
  or `None` (the loop then counts). A distributed hook ends with
  `DistributedContext.agree_phase_status`, the explicit per-rank status vote (`PhaseStatus` /
  `PhaseOutcome`) the loop's boolean agreements predate.
  binds: `src/dex_rl/core/algorithm.py`, `src/dex_rl/utils/checkpoint_coordinator.py`, `src/dex_rl/utils/training.py`, `src/dex_rl/utils/checkpoint.py`, `src/dex_rl/utils/distributed.py`

- **Interrupts and teardown keep the run's outcome.** `KeyboardInterrupt` exits non-zero through the shared loop; `close_on_exit` preserves an active exception, and teardown attempts every closer without collectives, because a swallowed interrupt or cleanup error reports a failed run as finished, and a collective in teardown hangs on ranks that already left.
  `KeyboardInterrupt` propagates as a non-zero exit through the shared synchronous
  loop, standalone `scripts/train.py`, and hosts using that loop. `close_on_exit`
  closes the environment while preserving an active exception. The standalone
  train and play scripts use `close_app_on_exit` for the simulator: on a failing
  body it prints the traceback, flushes stderr and calls `close(exit_code=1)` before
  re-raising, because Kit's fast shutdown ends the process inside `close`.
  Teardown attempts every closer, logs failures, and never introduces
  collectives; after a successful loop the first cleanup failure propagates.
  binds: `src/dex_rl/utils/cleanup.py`, `src/dex_rl/utils/training.py`, `scripts/train.py`, `scripts/play.py`

- **Transition-threshold checkpoint cadence.** `save_interval_transitions` saves when the persisted global transition count crosses the next interval multiple; the count rides in every checkpoint, because a cadence measured in collected data survives resume and world-size changes.
  **Transition-threshold checkpoint cadence (`save_interval_transitions`).** Opt-in; periodic saves
  fire when the persisted global transition count `T` crosses the next multiple of the
  interval. An algorithm whose `global_transitions()` returns a count owns `T`
  and keeps precedence. Any other algorithm gets the loop-owned `TrainingTransitionCounter`: it advances by
  each completed update's COLLECTED transitions (`rollout_horizon × num_envs × world_size`,
  evaluation segments excluded; for an off-policy algorithm that is not the gradient steps × batch it
  trains on), rides in every checkpoint's training-loop state as
  `training_transitions` beside `early_stop`, and is restored before the cadence cursor is
  validated against it. It never reads replay occupancy, so saturation, a cold replay after resume
  or a different world size only change the next increment, never the saved sum. A checkpoint past
  update 0 without the count, or with a malformed one, is refused under the opt-in cadence.
  At startup every rank's schedule digest (`save_interval`, `save_interval_transitions`, `save_best`,
  `save_best_after`, cursor, algorithm schedule, count) is compared in one exchange that does not depend
  on the mode, so ranks configured differently refuse
  instead of entering different collectives. Only rank 0 writes; when the periodic threshold gate was due
  (the same predicate on every rank) rank 0's committed cursor reaches every rank with the save outcome,
  so a failed save advances no rank's cursor and a best-only save broadcasts nothing. Resuming with the
  opt-in removed ignores the saved cursor (one rank-0 line) and follows `save_interval`; changing the
  interval value is refused.
  binds: `src/dex_rl/utils/checkpoint_coordinator.py`, `src/dex_rl/utils/checkpoint.py`

- **Full learner state and LR reapplication.** PPO and DAgger delegate critic state to `Critic.checkpoint_state`/`restore_checkpoint`, and every requested LR role is validated before any optimizer changes, because a partial LR change leaves optimizers inconsistent.
  **Full learner state and LR reapplication.** PPO and DAgger delegate critic state
  to `Critic.checkpoint_state`/`restore_checkpoint`. Existing `priv_critic*` keys
  retain their meaning; optional update/scheduler/scaler keys are additive. A
  saved critic scheduler disabled in the resumed config is skipped with an
  explicit warning, retaining the restored optimizer LR, as in policy resume.
  PPO and DAgger preserve their own optional `grad_scaler` state too. Loading saved
  scaler history with AMP scaling disabled emits a warning and discards it; an
  enabled target restores it. Older weights-only or weights-plus-optimizer
  checkpoints still load; missing history cannot be reconstructed.
  Role-based LR reapplication preserves tensor learning rates and supports
  constant LR or dex-rl's Adaptive/Linear schedulers through their public APIs.
  Stock torch schedulers still support ordinary resume, but reject LR mutation
  because they lack a public current-LR setter. Every requested role, scheduler
  and finite, nonnegative LR is validated before any optimizer is changed. Default
  role selection excludes optimizer-less exploration modules; explicitly requesting
  such a role raises.
  binds: `src/dex_rl/models/critics/critic.py`, `src/dex_rl/algos/ppo/algo.py`, `src/dex_rl/utils/optim.py`

- **RND resume and initial input validation.** RND's constant-observation checks run during the first ten merge boundaries only, and its mask stream restores per backend, because the startup check must issue the same collectives on every rank and cost nothing afterwards.
  **RND resume and initial input validation.** Constant-observation wiring checks
  run during the first ten training merge boundaries only. Membership-only merges
  pass `startup_check=False` on every rank: they still merge statistics but neither
  repeat the observation check nor consume its budget. Ordinary checkpoint resume
  restarts this window because its data plane is rebuilt. A joiner under a host
  backend instead inherits the saved phase to match surviving ranks. Fresh/replayed round counts may
  differ by rank, so fresh-stat advancement defers distributed validation to the
  common merge boundary; all ranks use the same startup window. This adds one
  failure-flag all-reduce per merge during that window and none afterward; it does
  not monitor later data-plane corruption. Single-rank initial faults raise before
  advancing statistics. RND stores optional mask-RNG state/backend fields. Same-
  backend single-rank resume restores the stream; CPU/CUDA changes deterministically
  seed a native stream from the saved state's SHA-256 digest and log the transition.
  Distributed restore retains rank-local constructor-seeded streams. Existing
  reward-normalizer checkpoint state already includes both `G` and `G_max`;
  regressions protect their restoration, without changing that schema.
  binds: `src/dex_rl/algos/exploration/rnd.py`

- **W&B config snapshots are additive.** `build_wandb_run_config` keeps the legacy root fields, and a host may add `agent` and `env` sections but not replace a root key, because downstream tools read the legacy fields.
  **W&B config snapshots are additive.** `build_wandb_run_config` preserves the
  legacy root algorithm/task/algo fields used by downstream tools. A host that
  owns the finalized environment config may supply the resolved `agent` and `env`
  sections through `wandb_config_sections`; attempting to replace a root key
  raises.
  binds: `src/dex_rl/utils/logger.py`

- **Standalone runtime metadata comes from the live distributed context.** `with_runtime_metadata` records world size and env counts as reporting output, recomputed at each start, because runtime topology is not a config knob.
  **Standalone runtime metadata comes from the live distributed context.**
  `with_runtime_metadata` adds `runtime.world_size`, `num_envs_per_process` and
  `total_num_envs` to copied logging/snapshot dictionaries. `make_loggers` records
  it in W&B and `run_sync_training` saves it in `configs/dex_rl_exp.yaml`; hosts
  use the same helper for their own agent snapshots. `num_envs` remains the local
  count needed to reload a config. Runtime metadata is reporting output, not a
  config knob, and is recomputed when a saved run starts with a different process
  count. This uniform-rank summary is for synchronous training; disaggregated
  hosts own their topology metadata.
  binds: `src/dex_rl/utils/logger.py`, `src/dex_rl/utils/training.py`

- **Launch-scoped fields keep their authored form in snapshots.** `TrainingRunConfig.LAUNCH_SCOPED_FIELDS` print as authored with the resolved value under `runtime.resolved`, and loaders resolve them from the new launch, because a recorded run must reload at another `--num_envs`.
  **Launch-scoped fields keep their authored form in snapshots.** `TrainingRunConfig.LAUNCH_SCOPED_FIELDS`
  (`num_envs`, `device`, `buffer.capacity_slots`, `buffer.batch_slots`) are properties of the launch, not
  of the experiment. `to_dict()` prints a `buffer` key authored as `${num_envs}` as that expression and
  records the concrete value under `runtime.resolved.buffer`; a literal appears once. No loader reads
  that record: training resume and policy playback drop `runtime` and resolve the expressions from the
  new launch, so `dex_rl_exp.yaml` reloads at another `--num_envs` and the buffer is sized for it.
  Network shapes are experiment facts and stay concrete in the main tree.
  binds: `src/dex_rl/config.py`

- **Snapshots load through every rebuild seam.** A run-snapshot migration (`_migrate_snapshot_blocks`) runs at every seam that rebuilds from a saved config: `load_run_config` and the explicit-dict path of `factory.load_policy`, because an old run that loads through one seam and fails or builds differently through another has two meanings.
  `load_run_config` migrates the run's own `dex_rl_exp.yaml`; `factory.load_policy`
  migrates a copy of a caller-supplied `policy_cfg` (`PolicyPlayer`, the algorithms'
  `load_policy`, deploy scripts and hosts that read the snapshot themselves). A
  migration covered at one seam only is a defect.
  binds: `src/dex_rl/utils/checkpoint.py`, `src/dex_rl/models/factory.py`, `src/dex_rl/utils/policy_player.py`

- **Capture declarative env config before gym.make.** Hosts that need the resolved env config read it in `on_env_cfg_finalized`, right before `gym.make`, because Isaac Lab mutates env-cfg fields into runtime objects during construction.
  **Capture declarative env config before `gym.make`.** Isaac Lab mutates env-cfg
  fields such as `observation_space` into runtime Gym objects during construction.
  Hosts that need a stable resolved snapshot or construction setup from final config
  values use `make_isaac_env` or `create_isaac_env`'s `on_env_cfg_finalized` hook.
  It runs after YAML/CLI overrides and, when obs groups resolve, finalization,
  immediately before `gym.make`; callback errors propagate. In particular,
  seed-dependent setup must read that final config's seed rather than the
  launcher's seed, which overrides may replace.
  binds: `src/dex_rl/utils/env.py`

- **Cameras follow the policy model.** Camera rendering turns on when the selected policy model declares `policy.requires_cameras`, read before AppLauncher in training and from the saved run config in play, never from the algorithm family, because a vision policy run without rendering trains or acts on blank images without failing.
  A run config without a `policy` mapping raises (`model_requires_cameras`).
  `--enable_cameras` and an enabled viewport evaluation video turn rendering on too. A
  task whose config cannot be resolved before launch (its module imports Isaac Lab)
  keeps the caller's `--enable_cameras`: a DAgger vision run without it is refused, any
  other prints that rendering stays off.
  binds: `src/dex_rl/utils/launch.py`, `scripts/train.py`, `scripts/play.py`

- **TactileFilmCNNEncoderBlock.** `TactileFilmCNNEncoderBlock` takes per-finger maps and FK anchors into one embedding and requires a unit-interval float map, because `binary_threshold` is read on that scale and rescaling belongs to the observation pipeline.
  **`TactileFilmCNNEncoderBlock`** — per-finger tactile maps `(B, F, H, W)` plus FK anchors
  `(B, F, A)` → one embedding (`inputs: {tactile, anchor}` → `outputs: {embedding}`; a
  leading time axis folds like the other encoders). One conv tower shared across fingers,
  FiLM from Fourier features of the anchor, then flatten-and-project; the submodule names are
  the checkpoint layout, pinned by its test. The map must
  arrive as a unit-interval float — an integer tensor raises, because `binary_threshold`
  is read on that scale and rescaling belongs to the observation pipeline, not the block.
  binds: `src/dex_rl/nn/blocks/encoders/tactile_film_cnn.py`

- **ConcatBlock outputs.** `ConcatBlock` takes `*args` and returns a plain tensor, so its outputs are list-spec, because a dict-spec output names a field the block does not return.
  **`ConcatBlock` uses `*args` and list-spec outputs** — returns plain Tensor,
  outputs must be list-spec `[bus_key]` not dict-spec `{embedding: bus_key}`.
  binds: `src/dex_rl/nn/blocks/fusion/concat.py`

- **Block hierarchy.** `EncoderBlock`, `FusionBlock` and `HeadBlock` are the only block bases in a `ComposedPolicy` graph, heads last, because `_validate_graph` relies on the roles these bases declare.
  **Block hierarchy** — `EncoderBlock`, `FusionBlock`, `HeadBlock` (→
  `ActionHeadBlock`, `ValueHeadBlock`, `MLPHeadBlock`) are the only valid block
  base types in a `ComposedPolicy` graph. `ComposedPolicy._validate_graph` enforces
  this at construction. Heads must come last.
  binds: `src/dex_rl/models/policies/composed.py`, `src/dex_rl/nn/blocks/`

- **Gaussian action-head sigma modes.** `sigma_mode` selects `free`, `fixed`, `predicted_diagonal`, `predicted_full` or `external_diagonal`, and `sigma_mode` / `log_std_bounds` come from the preset with no dataclass default, because the preset is the single source of their values.
  **Gaussian action-head σ modes** — `GaussianActionHeadConfig.sigma_mode`
  selects how the std is produced:
  - `free` — learnable state-independent `log_std` vector.
  - `fixed` — constant, non-learnable `fixed_sigma` (positive scalar or
    length-`action_dim` list); non-persistent buffer (config is the single source,
    never restored from a checkpoint). For TD3-style fixed action noise.
  - `predicted_diagonal` — `sigma_layer` predicts per-dim log-σ from the embedding.
  - `predicted_full` — `sigma_layer` predicts a Cholesky factor `L`; full covariance
    `Σ = LLᵀ` via `MultivariateNormal`. Emits `scale_tril` **instead of** `scale`,
    so wire `outputs: {scale_tril: <key>}` at the usage site; the `(A, A)` matrix is
    stored in the buffer for analytical KL.
  - `external_diagonal` — a separate block supplies `log_std` with the same shape as
    `loc`; wire it explicitly in forward and predict inputs. The producer owns its
    initialization and bounds, so the head requires neutral scale controls. It has
    no unused free-sigma parameter. SAPG uses `SapgCoefficientLogStdBlock` for a
    state-independent row per coefficient, not a state-predicted variance.

  Action heads expose `distribution_context_keys` and `distribution_from_context`
  for additional declared inputs. PPO/DAgger analytical KL and BC losses forward
  that context; the KL snapshot keeps its existing FP32 arithmetic. Off-policy
  updates forward it too, but reject external conditioning with a detached shared
  trunk rather than permit an unchecked gradient path through the producer.

  `sigma_mode` and `log_std_bounds` are **required config fields with no dataclass
  default** — the block preset (`configs/blocks/action_heads/gaussian.yaml`) is the
  single source of truth for their values (`sigma_mode: free`,
  `log_std_bounds: [-.inf, .inf]`), matching how `log_std_init`/`mean_activation`
  work. Every construction path that doesn't `_include` the preset (inline dict
  fixtures, direct `GaussianActionHeadConfig(...)`) must supply them explicitly.
  `fixed_sigma` stays optional (`None` default) — it is only consulted by `fixed`
  mode and validated fail-loud in `__init__`, so its absence for other modes is not
  a misconfiguration. Predicted modes zero-init `sigma_layer` weights and set its
  bias to `log_std_init` (diagonal entries for full-cov) so σ starts at
  `exp(log_std_init)`, matching `free`; `sigma_layer` sets `preserve_bias = True`
  (public — read cross-module by `Policy._zero_biases`) so the init isn't clobbered.
  `log_std_bounds: [min, max]` clamps log-σ for predicted modes. The block default is
  **neutral (`[-.inf, .inf]`, no clamp)** so the default `free` behaviour is
  unchanged; the predicted-mode example configs opt into a finite range
  (`[-5, 2]`, a SAC-style stability guard — unclamped predicted σ can NaN-diverge
  late in training). The free vector uses a smooth tanh rescale under finite bounds and
  refuses one-sided bounds; fixed sigma ignores these bounds.
  KL stays distribution-agnostic: `_compute_kl` rebuilds each distribution via
  `distribution_from_params` and reshapes every stored param to its own snapshot
  shape (`loc` is `(A,)`, full-cov `scale_tril` is `(A, A)`).
  binds: `src/dex_rl/nn/blocks/action_heads/gaussian.py`, `configs/blocks/action_heads/gaussian.yaml`, `src/dex_rl/core/policy.py`, `src/dex_rl/algos/sapg/models.py`, `src/dex_rl/core/algorithm.py`

- **Gaussian action-head mean initialization.** `mean_init: default|zero` controls the whole mean projection, defaulting to `default`, because resolved configs and checkpoints keep their initialization.
  **Gaussian action-head mean initialization** — `mean_init: default|zero` controls
  the full mean projection. `default` retains PyTorch's `Linear` weight
  initialization; `zero` zeros both weights and bias so every initial action mean is
  zero. The field defaults to `default` for resolved-config and checkpoint
  compatibility. Role-selective initialization belongs in specialized action heads.
  binds: `src/dex_rl/nn/blocks/action_heads/gaussian.py`

- **MLPEncoderBlock LayerNorm placement and first activation.** `interlayer_norm` and `first_activation` are required fields sourced from the preset and checked strictly, because every resolved run config then records them and truthy spellings cannot slip through.
  **`MLPEncoderBlock` LayerNorm placement and first activation** — `interlayer_norm:
  false|true|first` and `first_activation`. `true` normalizes after every linear (the FastSAC /
  FlashSAC arrangement); `first` after the first linear only, and `first_activation` (e.g. `tanh`)
  swaps the first layer's activation — together they give a normalized first layer
  (`Linear → LayerNorm → Tanh`, then bare `Linear → ReLU`). Both are required kw-only fields with no
  dataclass default — the preset (`false` / `null`) is the single source, like `sigma_mode` — so every
  resolved run config records them, and `_migrate_snapshot_blocks` fills pre-preset snapshots; existing
  configs and checkpoints build the same network. The `interlayer_norm` check is strict: `1`, `0`, `None`,
  `"true"` and numpy bools are rejected rather than read by truthiness.
  binds: `src/dex_rl/nn/blocks/encoders/mlp.py`, `configs/blocks/encoders/mlp.yaml`, `src/dex_rl/utils/checkpoint.py`

- **Network weight initialization.** `weight_init: default|orthogonal` is declared per network and filled into the run config; `orthogonal` raises on an unflagged all-zero Linear, because an initialization scheme applies to one network, and a deliberate zero init must not be overwritten silently.
  **Network weight initialization: `weight_init: default|orthogonal`** — declared per network, on
  `policy`, `q_critic`, `critic` and `algo_cfg.exploration`, because that is the unit an
  initialization scheme applies to (`net.apply`). An omitted key means `default`, filled into the run
  config's own section in place so the saved run config records the effective value — `policy` by
  `ComposedPolicy`, `critic` / `q_critic` by the algorithm's `_init_critic` / `_init_q_critic` (the
  constructors get a copy and do not mutate their argument), `algo_cfg.exploration` by
  `_resolve_exploration_cfg`, written back by `_init_exploration`. `default`
  keeps PyTorch's `Linear` initialization with the zero biases dex-rl has always applied; `orthogonal`
  re-initializes every `nn.Linear` it reaches with orthogonal weights (gain 1) and a zero bias — encoder
  MLPs (the LSTM block's MLP too), MonoCNN's `fc`, the value and action heads, MultiviewFusionBlock's input /
  output projections and FFN (ImageEncoderBlock holds no Linear) — and skips every `nn.MultiheadAttention` whole (its `in_proj` is a bare Parameter,
  so touching only `out_proj` would half-initialize it); recurrent cells and convolutions are not
  Linear and stay untouched. It runs where the zero-bias pass already runs (`ComposedPolicy.__init__`,
  `QCritic._build_graph` before the Polyak target is copied, `Critic.__init__`, RND's graph builder
  before the target is frozen and broadcast) — never as an algorithm-level re-initialization, which
  would have to re-sync every target copy after the fact. A Linear that a block initialized
  deliberately opts out with `preserve_weight = True` (the Gaussian head's `mean_init: zero` mean layer
  and its predicted-σ layer), the weight-side twin of `preserve_bias`. The contract is dex-rl's: blocks
  from the neural-networks repo (registered into `neural_blocks`) have not adopted it (their `GatedResidualBlock.gate_proj` is
  zero-weight with a `gate_init` bias), so the pass **raises** on a Linear whose weights are all zero and
  carries no flag — zero weights are the standard deliberate initialization, never PyTorch's default —
  instead of overwriting it silently. Consequence: `weight_init: orthogonal` cannot be combined with a
  gated `GatedResidualBlock` (`use_gate: true`, its default) until neural-networks adopts the flag;
  `use_gate: false` is the config-side workaround. A value-bearing init that is not all-zero is not
  detected, which is why the contract belongs in the block author's view too. A block that loads its
  weights from a `checkpoint:` keeps them — weights only: the zero-bias pass still zeroes its biases and
  keys missing from the file stay at PyTorch's init — and a frozen block without one is initialized like
  any other. Helpers live in `src/dex_rl/utils/weight_init.py`; an unknown mode raises naming the config path.
  binds: `src/dex_rl/utils/weight_init.py`, `src/dex_rl/models/policies/composed.py`, `src/dex_rl/models/critics/critic.py`, `src/dex_rl/models/critics/q_critic.py`, `src/dex_rl/core/algorithm.py`, `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/algos/exploration/base.py`, `src/dex_rl/algos/exploration/rnd.py`

- **No new public methods on concrete blocks.** Concrete blocks add no public methods beyond the `Block` interface, because block-specific behaviour reached through the interface keeps containers generic.
  **No new public methods on concrete blocks** — concrete block classes should
  not introduce public methods beyond what `Block`/`StatefulBlock`/`BlockGraph`
  defines. Behavior that only applies when a specific block type is present should
  go through the existing interface (e.g., `freeze`, `unfreeze`, `is_frozen` from
  `BlockConfig`/`Block`).
  binds: `src/dex_rl/nn/blocks/`, `src/dex_rl/algos/sapg/models.py`

- **Shape probes preserve construction state.** The construction-time shape probe (`infer_predict_bus_specs`) runs in eval mode under `no_grad`, clears recurrent state and restores every module's training flag and the CPU RNG, on success or failure, because a probe that moved the RNG or flattened mixed train/eval modes would change the networks built after it.
  Each module's own flag is restored, never `graph.train(mode)`, which would flatten
  intentionally mixed modes; recurrent state is cleared, not restored to what it held
  before the probe.
  binds: `src/dex_rl/utils/bus_shapes.py`

- **Vision and schedule knobs.** Each vision and schedule knob lives under one named key (`algo_cfg.vision_obs_keys`, `optimizer.block_lr_scales`, `algo_cfg.warmup`), because a knob with one home cannot be set two ways.
  **Vision and schedule knobs (reference).** Where each lives and what it means:
  - `algo_cfg.vision_obs_keys`: the image keys the rollout policy augments (`embedding.augmentation`,
    through the base `RolloutPolicy`'s `obs_transform`). No `algo_cfg.image_aug`.
  - `optimizer.block_lr_scales {block: scale}` (per-block lr groups; `lr_scale` on the param
    group, kept by the schedulers; a resumed lr is restored through the scheduler's
    `set_current_lr`), `algo_cfg.warmup {block: update}` (encoder unfreeze schedule).
  - checkpoint refs `wandb:entity/project/run#best[:group]` / `#latest` resolve against the remote
    at load.
  binds: `src/dex_rl/algos/ppo/config.py`, `src/dex_rl/algos/ppo/algo.py`, `src/dex_rl/utils/image_augmentation.py`, `src/dex_rl/utils/optim.py`, `src/dex_rl/utils/checkpoint.py`

- **Recorded keys of features this release does not carry.** Seven keys the multi-task builds recorded stay readable only at their off value and any other value raises naming the key, because the schemas are closed key sets and a feature the release lacks must fail loud, never run without it.
  **Recorded keys of features this release does not carry.** Run configs and snapshots written
  by the multi-task builds record seven keys at their off value, and the schemas are closed key
  sets, so the keys stay readable at exactly that value: `algo_cfg.task` (`null`),
  `critic.losses` (`null`), `critic.task_weighted` (`false`), `critic.successor_monitor`
  (`null`), `critic.normalize_skip_last` (`0`), `normalization.advantage.group_by` (`pooled`) and
  the Gaussian head's `num_sigma_blocks` (`null`). Any other value raises naming the key and saying
  the feature is not in this release; there is no stand-in and no migration. Two removed inputs
  were never recorded at an off value and are refused whenever present:
  `exploration.reward_normalization.per_task`, and a checkpoint's `task` entry (refused by
  `Algorithm.restore_checkpoint` before anything is restored).
  `tests/test_release_prune_guard.py` pins each refusal and that the removed modules, symbols and
  blocks stay gone (`tests/release_prune_removed.txt`).
  binds: `src/dex_rl/algos/ppo/config.py`, `src/dex_rl/core/algorithm.py`, `src/dex_rl/algos/exploration/rnd.py`, `src/dex_rl/nn/blocks/action_heads/gaussian.py`, `src/dex_rl/utils/normalization.py`, `tests/test_release_prune_guard.py`, `tests/release_prune_removed.txt`

- **algo_cfg.warmup validation.** A `warmup` schedule names policy blocks and an unknown name raises when the distributed config is built, because the error must arrive before the update where the schedule fires.
  **`algo_cfg.warmup` validation** — the schedule maps graph node names to the update
  they unfreeze at (`warmup: {stereo_resnet: 5000}`); a name that is not a policy block
  raises `KeyError` when the algorithm builds its distributed config, not at the update
  where the schedule would fire. Warmup freezes parameters only: BatchNorm running
  statistics keep updating unless the block's `bn_running_stats` is `frozen`.
  binds: `src/dex_rl/core/algorithm.py`

- **Plugin type names.** `type:` is a dotted class path for third-party classes and a bare registered name, call form or mapping for dex-rl built-ins, because shipped configs read as intent, and bare names resolve from a registry without import.
  **`type:` is a dotted class path for third-party classes and a bare class name for dex-rl
  built-ins registered by the family base.** Three spellings, all equivalent: the bare name
  (`retention: FreeAfterUse`), the call form for a built-in with parameters
  (`retention: KeepKUses(k=2)`, `flow_control: ReplayRatio(target=1.0, tolerance_rounds=1)` —
  parsed with `ast`, never evaluated: a bare callee, keyword arguments only, literal values only),
  and the mapping (`retention: {type: KeepKUses, k: 2}`, the only form for a third-party dotted
  path). Shipped configs use bare names or the call form to express intent without
  coupling to import paths. Bare names are resolved from the registry
  `src/dex_rl/core/plugin.py` fills in each family base's `__init_subclass__` (instantiable classes
  defined inside `dex_rl`; two built-ins with one bare name fail at definition), never by
  import, and an unknown one raises listing the registered names. Dotted paths still go through
  `import_class(expected_base=...)`. **Optimizers and LR schedulers wrap torch classes and stay
  dotted** — the rest of this entry is about them:
  binds: `src/dex_rl/core/plugin.py`, `src/dex_rl/utils/imports.py`

- **Optimizer and LR scheduler are config-driven.** `optimizer` and `lr_scheduler` are nested blocks whose `type:` is always a dotted class path checked by `import_class` before construction, because an unexpected class must never execute its constructor, and `lr` has one home.
  **Optimizer + LR scheduler are config-driven (nested, fail-loud).** `algo_cfg`
  (and `critic`) declare an `optimizer` block (`type` + `lr` required;
  extra keys — `weight_decay`, `eps`, `betas`, `alpha`, `momentum` — are forwarded
  generically to the class) and an optional `lr_scheduler` block.

  **`type:` for optimizer / lr_scheduler is ALWAYS a dotted class path — no short aliases.**
  - optimizer: any `torch.optim.Optimizer` subclass, e.g. `type: torch.optim.Adam`,
    `type: torch.optim.SGD`.
  - lr_scheduler:
    - `type: dex_rl.utils.lr_scheduler.AdaptiveLRScheduler` — KL-driven; reads
      `kl_threshold`, `schedule_type: legacy|standard`, `lr_min`, `lr_max`. Fed `kl`
      mid-update.
    - `type: dex_rl.utils.lr_scheduler.LinearLRScheduler` — decays to `lr_min` over
      `num_updates`.
    - any `torch.optim.lr_scheduler.LRScheduler` subclass (per-update, parameterless
      `step()`), e.g. `type: torch.optim.lr_scheduler.CosineAnnealingLR`,
      `...ExponentialLR`.
    - `null`/absent → constant LR.

  A bare alias (`type: adam`) raises. **Safety:** dotted paths resolve through
  `src/dex_rl/utils/imports.import_class`, which verifies the class is a subclass of the
  expected base (`torch.optim.Optimizer`, or `_BaseLRScheduler`/`LRScheduler`)
  **before** instantiating it — so naming an unexpected `type` can never execute that
  class's constructor. Reuse `import_class` (not ad-hoc `importlib`) for any new
  config-driven class loading.

  Built via `src/dex_rl/utils/optim.build_optimizer` + `src/dex_rl/utils/lr_scheduler.build_lr_scheduler`.
  Schedulers fall into two families distinguished by `issubclass`: dex-rl's own
  (`_BaseLRScheduler` subclasses — get `dist_ctx` for the multi-GPU LR broadcast;
  `AdaptiveLRScheduler` is fed `kl`) and stock torch **per-update** (parameterless
  `step()` once at end-of-`update()`; deterministic across ranks, no broadcast). Value
  normalization (`float`/`lower`) lives in the scheduler classes' `__init__`, not the
  factory, so behaviour is identical however they're constructed. `lr` lives in the
  optimizer block (single source of truth).
  A config lacking an `optimizer` block fails loud at build.
  binds: `src/dex_rl/utils/optim.py`, `src/dex_rl/utils/lr_scheduler.py`, `src/dex_rl/utils/imports.py`

- **num_updates is the algorithm's budget.** `algo_cfg.num_updates` bounds the loop and is the default LR horizon; a top-level `num_updates` raises, because the budget varies by algorithm and the ramp and loop must not drift apart.
  **`num_updates` means one thing: the algorithm's training budget, declared in
  `algo_cfg`.** It bounds the loop (`training.py`: `if update >= exp.num_updates - 1`,
  derived from the algo) and is the default horizon `build_lr_scheduler` uses for
  linear/cosine — so the ramp and the loop cannot drift apart. A run that genuinely
  wants a different ramp says so unambiguously in
  `algo_cfg.lr_scheduler.num_updates` for Linear or `algo_cfg.lr_scheduler.T_max`
  for Cosine, which `build_lr_scheduler` already honours. A type-only override
  preserves the previous scheduler's kwargs; replace the whole `lr_scheduler`
  block when switching classes with incompatible fields (for example, Linear's
  explicit `num_updates` is invalid for Adaptive). Do not silently drop those kwargs.

  The budget belongs to the algorithm because it varies by algorithm: the same task
  trains PPO for 30k updates and DAgger for 100k. Declaring it at the shared top
  level meant a config switching algorithms carried the wrong one, so top-level
  `num_updates` **raises**. Every shipped config used to carry both spellings, kept
  equal by hand; one that set only the `algo_cfg` value decayed over one horizon
  while stopping at another.
  binds: `src/dex_rl/utils/lr_scheduler.py`, `src/dex_rl/utils/training.py`, `src/dex_rl/config.py`

- **Observation RMS advances only on the first epoch.** PPO, SAPG, DAgger and the critic advance observation statistics on epoch 0 only, because a fixed schedule keeps the statistics from counting rows twice.
  **Observation RMS advances only on the first epoch.** PPO, SAPG, DAgger and the
  state-value critic share that fixed schedule; there is no `obs_stats_update` knob.
  Config parsing consumes the old `first_epoch` spelling for saved-config compatibility
  and rejects other values. Value-target statistics keep their existing cadence.
  Actor and critic planners reuse one validated metadata dictionary per update;
  the cache is discarded when the update view is released.
  binds: `src/dex_rl/core/algorithm.py`

- **Preemption of the shipped 16-rank SAPG recipe.** Synchronous checkpoints carry every rank's RNG state, and resume requires the same SAPG configuration and world size, because learner continuation needs each rank's own stream.
  **Preemption of the shipped 16-rank SAPG recipe.** Synchronous checkpoints collect
  Python, NumPy, Torch CPU and the rank-local CUDA RNG on every rank before the
  rank-zero writer serializes version 3. Resume requires the same SAPG configuration
  and world size, restores each rank's own stream, and retains learner optimizers,
  schedules, normalizers and update counters. Version-2 single-rank checkpoints remain
  readable; old distributed checkpoints with only the writer's RNG are refused.
  Environment/collector physical state is not serialized: this is learner continuation,
  not bitwise simulator-trajectory replay. Warm starts remain distinct and reset
  optimizer/scheduler/counter/RNG state. Two-rank CPU tests cover RNG and optimizer
  restore; 16-rank interruption/restart remains unqualified.

  Every shipped multi-rank recipe stays resumable after preemption: a guard that refuses
  `world_size != 1` on a shipped recipe is not admitted.
  binds: `src/dex_rl/algos/sapg/`, `src/dex_rl/utils/checkpoint.py`

- **SAPG execution integration.** SAPG runs on the shared `StepRunner`/`OptimizerStep` path with no weaker fallback for conditioning or optimizer guards, because one execution path keeps the guards' contracts.
  **Execution integration.** SAPG uses the shared `StepRunner`/`OptimizerStep` path;
  its actor checkpoint scaler is the same `_scaler` bound to `policy_opt_step`.
  Critic planning, conditioning-aware KL, first-epoch RMS cadence and raw RND
  cache reindexing stay at their shared schedule/component boundaries. An explicit
  critic `fail_on_nonfinite_grad` remains an abort before optimizer mutation for
  unscaled gradients. Its host-side abort refuses `algo_cfg.cuda_graph`; an enabled
  GradScaler retains overflow skipping. Critic precision overrides remain independent
  of actor autocast. Neither inference conditioning nor optimizer guards may silently
  fall back to a weaker contract.
  binds: `src/dex_rl/algos/sapg/`

- **SAPG curiosity keeps environment and conditioned inputs separate.** Collectors pass extra env fields through `collection_passthrough_keys` and `critic_obs` keeps the env width, with the coefficient a separate declared input, because a conditioned copy of the observation would duplicate storage and blur ownership.
  **SAPG curiosity keeps environment and conditioned inputs separate.** Collectors use
  `Algorithm.collection_passthrough_keys` for extra environment fields and
  the environment wrapper for packed horizon-end observations.
  `critic_obs` retains the environment width; SAPG's critic consumes it together
  with the already-stored `sapg_coefficient` as separate declared graph inputs.
  The terminal critic column supplies the exploit bootstrap; no duplicate conditioned critic column is declared. `Critic.resolved_config`
  records its planner/defaults and requested precision for the algorithm's saved config.
  An absent critic `num_updates` stays absent so a reload inherits the new algorithm
  budget; an authored critic horizon remains explicit. `amp: null` preserves actor
  precision inheritance rather than recording a CPU/device-specific resolution. Direct
  critic construction still leaves its input mapping untouched.
  SAPG rejects nonzero `algo_cfg.entropy_coef` (the ladder owns entropy weighting) and
  requires `normalization.advantage.cross_rank` to agree with `sapg.xrank`.

  `RunningNorm` owns local and synchronized batch-moment updates. Defaults remain
  population variance, local updates, and input-dtype outputs. SAPG selects sample
  variance, synchronized updates and FP32 outputs. Coefficients are separate integer
  inputs, so normalizers have no passthrough-tail mode. The offline converter removes
  historical tail metadata while preserving mean/variance/count.

  Collector episode statistics are per-rollout. `EarlyStopMonitor` owns its own window.
  Hosts derive SAPG's exploit-only mask from `algo.ladder.local_coefficient_ids == 0`
  and pass the generic mask to `LocalCollector`. Donors are selected by stored block IDs,
  not physical row position. Their V(s,0), V(s',0), horizon bootstrap and value-clipping
  anchors are recomputed under the exploit block before updating; actor likelihoods
  and recurrent states remain from collection. On-policy rows retain GAE.
  binds: `src/dex_rl/algos/sapg/`, `src/dex_rl/utils/running_norm.py`, `src/dex_rl/collectors/local.py`, `src/dex_rl/core/algorithm.py`

- **Normalization is a nested block.** `algo_cfg.normalization` has `obs`, `reward`, `value` and `advantage` sub-blocks, each off unless `enabled: true` and then requiring every parameter, because an enabled sub-block with a silent default trains something nobody chose.
  **Normalization is a nested `algo_cfg.normalization` block (clean break).**
  ```yaml
  normalization:
    obs:       {enabled, clip, ignore_keys}                            # policy obs RunningNormDict
    reward:    {enabled, mode: scalar|return_std|reward_std, scale | g_max, clip}   # reward_std is unclamped (no floor)
    value:     {enabled, mode: running, clip, update_from: returns|values_and_returns}
    advantage: {enabled, scope: rollout|minibatch, cross_rank}
  ```
  Parsed by `src/dex_rl/utils/normalization.parse_normalization_cfg`; the flat `normalize_obs` /
  `normalize_value` / `obs_clip` / `value_clip` / `reward_scale` / `ignore_keys_normalize_input`
  fields are replaced by it. **Contract (principle #1 — no silent fallbacks):** every
  sub-block has an `enabled` switch that **defaults to `False`** (the one sanctioned default) — an
  omitted block / sub-block is simply off (advantage too: it is *not* on-by-default). Off is expressed
  via `enabled: false`, never `mode: none`. Once a sub-block is `enabled: true` **all** of its behaviour
  parameters are *required* and raise if missing — nothing is silently defaulted:
  - obs:       `clip` (`null` = no clipping)
  - reward:    `mode` (`scalar` | `return_std` | `reward_std`) + its params (`scale` / `g_max`; `reward_std` has only the optional `clip`; `scale` is scalar-only and rejected under the running-std modes; `clip` / `g_max` are rejected under `scalar`) — validated in `RewardNormalizer.from_config`; `mode` is **not** defaulted to `scalar`
  - value:     `mode` (`running`), `clip` (`null` = no clipping), `update_from`. The block is a closed
               key set (`enabled`, `mode`, `clip`, `update_from`): a misspelled key raises.
  - advantage: `scope`; `group_by` (recorded, `pooled` only — see the recorded keys above),
               `cross_rank`. Closed key set.

  `eps` is a fixed internal constant (`ADVANTAGE_EPS` / `RETURN_STD_EPS`), not a config knob —
  `advantage.eps` / `reward.eps` raise. The return-accumulator discount comes from the algo discount —
  `reward.gamma` is rejected.

  Any other key outside this layout raises, naming the key and the keys the level takes, whether or
  not its sub-block is enabled: a misspelled `enabled` would otherwise leave the sub-block off.
  `RewardNormalizer.from_config` checks the `reward` keys too, so `exploration.reward_normalization`
  (its `per_task` block aside) gets the same check under its own name.
  binds: `src/dex_rl/utils/normalization.py`, `src/dex_rl/utils/reward_norm.py`

- **Collector-owned reward statistics for external OffPolicy hosts.** An external collector feeds `RewardNormalizer` and the learner installs the merged moments wholesale through one bound source, because mixing wholesale and delta merges counts history twice.
  **Collector-owned reward statistics for external OffPolicy hosts.** `RewardNormalizer`
  is a `RewardStatisticsCollector`: an external collector feeds it ordered steps and
  exports cumulative `[count, mean, M2, max_abs]` moments; the learner binds one
  `RewardStatisticsSource` (`OffPolicy.bind_reward_statistics`) and installs the globally
  merged moments wholesale with `replace_moments` — never together with the delta-based
  `merge_across_ranks`. The checkpoint stores the baseline separately from the session's
  cumulative source so a restore counts history once; bind and restore may run in either
  order (a restore before the bind parks the entry for it). Rank-local bind faults travel
  inside the gathered declaration so no rank raises before the collective.
  binds: `src/dex_rl/utils/reward_norm.py`, `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/core/reward_statistics.py`

- **RewardNormalizer splits collector statistics from learner application.** Reward statistics update at the collector and the transform applies learner-side in `rollout_rewards`, because the buffer stores raw rewards and GAE sees normalized ones.
  **`RewardNormalizer` (`src/dex_rl/utils/reward_norm.py`) — collector-stats / learner-apply split.**
  `scalar` (replaces the old `reward_scale`) or `return_std` (running std of the per-env
  discounted-return accumulator `G = γ(1−done)G + r`; `reward / max(√var, G_max/g_max)`; no mean
  subtraction). `normalize()` before any counted batch is refused by name through the one host
  flag the first counted update sets; a non-finite step is decided on the device, and the filter
  skips the batch and keeps the poisoned return in `G` / `G_max`. The accumulator's discount `γ` is the **algo discount** (single source — `reward.gamma`
  is rejected, not a separate knob). Stats update at the collector (`update_stats`, per step; the buffer
  stores RAW rewards); the transform applies learner-side in `rollout_rewards`, which feeds GAE — so
  `return_std` advantages use normalized rewards. The same split serves future off-policy SAC/TD3. The
  algo owns it (in `checkpoint_state`; merged cross-rank at the start of `update()` before GAE).
  `value.mode=running` is the rl_games-style value-target normalizer (unchanged), independent of reward
  normalization. `reward_std` divides by the running std of the rewards *themselves* (no accumulator,
  `done` ignored, no floor); it exists for the RND bonus stream, where the statistic is defined on
  whatever batch is scored, and it accepts flat sampled batches for that reason. It is **unclamped**: with no floor, a
  stream that sits near zero for long (a sparse extrinsic reward) is divided by a near-zero std once it moves; an
  extrinsic block that needs a bound uses `return_std` with `g_max`.
  binds: `src/dex_rl/utils/reward_norm.py`, `src/dex_rl/utils/running_norm.py`

- **Minibatch composition is a MinibatchPlanner.** `Algorithm._iter_minibatch_plan` and `_gather_minibatch` own minibatch mechanics and a `MinibatchPlanner` selected by `algo_cfg.planner` owns composition, because which samples and in what order is a policy that varies independently of the gather.
  **Minibatch composition is a `MinibatchPlanner`, selected by `algo_cfg.planner`.**
  `Algorithm._iter_minibatch_plan` and `_gather_minibatch` own the *mechanics* of a
  minibatch — the gather, the per-window RNN initials, `_batch_idx` / `_epoch` — and
  delegate *composition* (which samples, in what order) to a
  `dex_rl.core.planner.MinibatchPlanner`, which yields
  `(epoch, idx)` pairs and nothing else. This is the data plane's Plane 2: dex_scale's
  Plane 1 decides which slots reach the learner; the planner decides how they are cut
  into minibatches. The two are decoupled — dex_scale only hands over a batch.

  - **Absent block = the algorithm's default, written back for the snapshot.** `EpochPermutation`
    (one fresh permutation per epoch, or the identity order, following `shuffle_data`) is
    what no `planner` block means and is byte-identical to the loop it replaced, pinned by an
    oracle test; shipped configs omit it and `TrainingRunConfig` writes it into `algo_cfg`. Any planner whose
    constructor takes `shuffle` (both shipped ones do) gets it from `shuffle_data` (which also
    decides the slice fast path); `build_planner` accepts a restated `shuffle` only when it
    agrees and raises naming the planner otherwise. The flat/sequence split stays derived from
    `seq_length`: a planner handles both from the `(total, chunk)` the algorithm computes
    and never re-derives window counts from `seq_length` itself.
  - **Present block = a non-default composition.** `type:` is a dotted class path resolved
    through `import_class(expected_base=MinibatchPlanner)` — the subclass check runs
    before instantiation, same as `optimizer` / `lr_scheduler` / `exploration`; remaining
    keys are constructor kwargs. First shipped: `dex_rl.algos.batch_samplers.VersionStratifiedBatchSampler`,
    which keeps every minibatch's policy-version histogram close to the batch's by
    systematic sampling — one random offset per version group, so each group's sort keys
    form a regular grid. The guarantee is: each version's count in a minibatch is within
    `1 + G·share` of proportional (`G` distinct versions, `share` that version's fraction),
    growing with `G` and never with the batch size.
    It is *not* "within one sample per version" unconditionally — the chunk boundary is a
    count, not a key — and the test pins the provable bound over many seeds and shapes.
    Every `SlotBuffer` read carries `_version`, so under `LocalCollector` (one version per
    round) it runs and reduces to a plain permutation; a view assembled without the buffer
    lacks the column and fails loud at the first update.
    Concrete batch samplers live in `dex_rl.algos.batch_samplers`; the config key
    remains `algo_cfg.planner` and third-party plugins still implement
    `MinibatchPlanner`. `VersionStratifiedBatchSampler` replaces the pre-release
    `StratifiedByVersion` name and `dex_rl.algos.planners` import path. Its grouping
    uses fixed-size Torch scans on the batch device, avoiding `nonzero`'s CUDA size
    synchronization. It preserves the distribution and coverage contract, not the
    old sampler's exact seeded permutation.
  - **`covers_all_once` is load-bearing.** Two features key on `_batch_idx` being a
    permutation of the view each epoch: the target/proximal log-prob snapshot (filled at
    epoch 0, read at later epochs — a skipped sample is read *uninitialized*) and in-place
    dist-param writeback (later minibatches read it as the reference). RND is not one:
    it trains on whichever rows a minibatch visits. Each algorithm declares the features
    it has active in `requires_full_coverage`; `_init_planner` raises **at construction**
    if the planner's `covers_all_once` is `False`, naming them. A future `FilterRefill` /
    `PrioritizedIS` must make those features coverage-tolerant and drop them from the
    set, not silence the check.
  - **Per-epoch work keys on `_epoch` transitions, never on a minibatch count.** PPO and
    DAgger used to detect epoch boundaries by counting `_minibatches_per_epoch()`
    minibatches, an arithmetic the loop did on its own that every planner had to agree
    with silently. The obs-normalizer freeze, the cross-rank normalizer merge, the per-epoch
    LR step and the target pre-pass now fire on the `_epoch` stamp the loop yields, so a
    planner owns how many minibatches an epoch has. What the loop does enforce is that
    epochs arrive in order `0..num_epochs-1` and never interleave; `_minibatches_per_epoch`
    is gone, do not bring it back.
  - **Metadata columns ride every acquired horizon batch.** Both buffer hosts broadcast
    per-slot `_version` (int64), `_times_trained` (int64) and `_usage` (float32,
    `transitions_drawn / horizon`, an unbounded diagnostic) to `(T, N)` columns; the schema is
    `dex_rl.core.buffer.META_COLUMNS`, which the planner imports rather than restates.
    Whole-horizon batch metadata is uniform within each slot, so the planner's sequence
    view reduces it to one value per window. This does not describe cross-slot logical
    windows, which can span policy versions and use the off-policy draw path. A planner
    that needs a column and finds it absent (a view assembled without the
    buffer) raises naming the column and its owner — never a silently uniform plan. `VersionStratifiedBatchSampler` changes composition only; no loss reads
    `_version` yet, so it is not a staleness correction.
  binds: `src/dex_rl/core/planner.py`, `src/dex_rl/algos/batch_samplers/`, `src/dex_rl/core/algorithm.py`, `src/dex_rl/config.py`

- **Replay rules are the algorithm's.** Retention, flow control and sampling live in `algo_cfg.replay`; the host `buffer:` block keeps only mechanism, because every host must read one copy of the rules.
  **Replay rules are the algorithm's (`algo_cfg.replay`); the host `buffer:` block is
  mechanism.** Retention and flow control decide what the algorithm learns from and how often
  (`ReplayRatio` *is* the update-to-data ratio; `MinFreshFraction` is a batch staleness gate),
  so they live beside `sampling` in one block every host reads identically — one source instead
  of a copy in the dex-rl YAML and another in dex_scale's `PerNode`. The host block keeps what
  only the host knows: `capacity_slots`, `batch_slots` (whole-horizon consumers), `learner_read`
  and `window_mode`. A replay-rule key in the host block raises naming `algo_cfg.replay`;
  an unknown key in either block raises listing the legal set. Shipped configs write the host
  `buffer:` block in full (it has no algorithm-side default) and state only the `algo_cfg.replay`
  keys that differ from the algorithm's `REPLAY_DEFAULTS`; `tests/test_per_task_configs.py`
  refuses a restated default. `TrainingRunConfig` resolves the block at construction and the
  algorithm constructor does the same for a bare dict, so every snapshot carries the rules in force.

  As shipped — PPO (`configs/cartpole/dex_rl_ppo_cfg.yaml`):
  ```yaml
  buffer:                            # host mechanism; one round = num_envs slots
    capacity_slots: ${num_envs}      # one round: lockstep
    batch_slots: ${num_envs}         # slots consumed per update
    learner_read: zero_copy          # copy_out: multi-process hosts only
    window_mode: default             # window modes require a window consumer
  algo_cfg:
    # replay rules and planner: PPO defaults (src/dex_rl/algos/ppo/algo.py REPLAY_DEFAULTS); set only what differs
    # -> sampling OldestFirst (LeastTrainedFirst under a retaining rule), retention FreeAfterUse,
    #    flow_control NoFlowControl, planner EpochPermutation
  ```
  SAC (`configs/cartpole/dex_rl_sac_cfg.yaml`):
  ```yaml
  buffer:
    capacity_slots: 262144           # 64 rounds of 4096 envs, x T=4 = 1,048,576 transitions
    learner_read: zero_copy
    window_mode: default             # logical | trailing
  algo_cfg:
    replay:                          # sampling / retention / flow_control: OffPolicy defaults
      min_complete_slots: 1250       # complete slots before the first draw = 5000 transitions / T=4
    # -> sampling UniformWindows, retention RecycleOldest, flow_control NoFlowControl
    #    (src/dex_rl/algos/off_policy/algo.py REPLAY_DEFAULTS); min_complete_slots has no default
  ```
  Every algorithm declares its replay defaults in a documented `REPLAY_DEFAULTS` table at the
  top of its implementation file; `Algorithm.resolve_replay_config` merges an explicit
  `algo_cfg.replay` over it and the constructor writes the result back into `algo_cfg`, so
  `dex_rl_exp.yaml` snapshots and the W&B config show the rules in force even when the YAML
  omitted the block. The standalone assemblers resolve through the same classmethod.
  Fast test set for all of it: `python -m pytest -m replay_buffer -q -p no:cacheprovider`.

  - **Capacity and intake are in slots.** One round = one horizon from every env = `num_envs`
    slots. `capacity_slots` and `batch_slots` are multiples of `num_envs`, validated by
    `SlotBuffer` where `num_envs` is known (the error names the multiple). On-policy configs
    write `capacity_slots: ${num_envs}` — `resolve_env_info` resolves the `buffer` block with
    `num_envs` at the root, as it resolves `${obs_dim}`; replay configs write the literal with the
    arithmetic in the comment, so the transition count is env-count-invariant.
    `min_complete_slots` is the per-draw counterpart of `batch_slots`: COMPLETE slots the buffer
    must hold before the learner draws — **required** for a window-granular algorithm (SAC/TD3)
    and **forbidden** for a slot-granular one (PPO's intake *is* its batch), `batch_slots` the
    reverse, both enforced by `Buffer.check_composition`. Intake is not pacing: once met, flow
    control paces and retention decides residency. `Buffer.ready_to_draw()` is the predicate;
    `OffPolicy.update()` returns early (metrics `warming_up`, `warmup_frac`) until it holds, and
    a multi-process host waits on the same predicate. `check_composition(..., min_draw_span=)`
    carries the algorithm's structural minimum in steps (`n_step + 1`, or
    `burn_in + seq_length + n_step`) and raises unless `min_complete_slots × T` covers it.
  - **The whole-horizon default strategy is `OldestFirst`** — storage-order FIFO, exactly the
    on-policy read under `FreeAfterUse`; `LeastTrainedFirst` walks a retained pool. PPO/DAgger
    build `algo_cfg.replay.sampling` at `"slot"` granularity and hand it to
    `Buffer.check_composition`, which the backing records for `acquire()`.
  - **Slot-table correctness constraints.** `times_trained` is
  int64 (slot column and the broadcast `_times_trained`): under retaining replay a slot is read
  without bound, and an int32 count that wrapped negative made `recyclable_blocks`' `read = max > 0`
  false forever — the writer wedged on a block it could never recycle. `_usage` stays float32 as a
  diagnostic (exact to 2^24 full passes; eviction never reads it). **`ReplayRatio`'s
  steady-state gates must overlap:** this requires draws of at
  most `2·tolerance_rounds·round` transitions; a window learner whose `batch_size × span` exceeds
  that (8192 × 2 at 256 envs × T=4 with `tolerance_rounds=1`) would stall both gates at once, so
  `learner_may_draw` raises at the first such draw naming the bound and the two remedies. Startup
  also needs enough guaranteed seed for intake and context publication, checked by the host.
  Whole-horizon reads use the learner gate too. For a consume-retiring rule, hosts also call
  `FlowControl.validate_refill(required_slots=..., round_slots=..., retention=...)` at bind:
  ReplayRatio requires `tolerance_rounds * round_slots >= target * required_slots` so small
  writer claims cannot exhaust the budget before another whole batch exists. `required_slots`
  includes shard placement. This conservative bound does not change either pacing gate or
  silently increase tolerance. Retention's optional `max_slot_reads` declares a fixed whole-slot
  read cap (`FreeAfterUse=1`, `KeepKUses=k`); composition rejects targets above it. Arbitrary
  sampler gates, expiry and failures still need their own progress guarantees.
  **A leased unit is never re-selected:** `SlotView.leased`
  (optional, filled by the table from `lease != 0`, any-slot for a block) is excluded by
  `drawable()` / `drawable_mask()`, which every strategy builds from — never from `complete`
  directly; `complete` keeps its meaning so `version_now` still sees a round being trained on.
  `draw_anchors` refuses while a whole-horizon batch is held (one read in flight per buffer,
  whichever path). **`KeepUntilStale` frees by version, by definition:** intersecting `frees` with
  the strategy's `selectable` would make it free nothing under `UniformReplay` (silently
  `RecycleOldest`, the class rule (h) refuses); what holds is that it never frees a leased unit,
  and with a `VersionWindow` of the same gap it frees exactly the units the window stopped
  selecting. Tests: `tests/test_hardening_*.py`, `tests/test_replay_ratio_boundaries.py`, and the
  lease / gated-strategy / PER rows of `tests/buffer_knob_table.py`.

  - **`learner_read`** is `zero_copy` locally (a read is a view held under lease for the update;
    `copy_out` raises on the single-process buffer with the reason) and exists so the host block
    reads the same on every host.
  binds: `src/dex_rl/core/algorithm.py`, `src/dex_rl/buffers/`, `configs/`, `src/dex_rl/algos/ppo/algo.py`, `src/dex_rl/algos/dagger/algo.py`, `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/config.py`, `src/dex_rl/core/buffer.py`, `src/dex_rl/core/flow_control.py`

- **Replayed rows contribute to the loss, never to statistics.** `fresh_rows(batch)` is the one mask of never-trained rows; observation normalizers, value targets and RND's observation and return statistics advance over it alone, because a replayed round counted again weighs twice in every running mean.
  - **Replayed rows contribute to the loss, never to statistics.** `fresh_rows(batch)`
    (`src/dex_rl/core/buffer.py`) is the one mask — `_times_trained == 0` — and every normalizer
    advances over it alone: the policy and privileged-critic observation `RunningNorm`s
    (`advance_obs_stats(..., fresh)`, once per epoch-0 minibatch), the value-target normalizer
    (`normalize_value_targets(..., fresh=)`), and RND's observation and return statistics
    (`score_rollout(data, fresh=)` advances over each entirely-fresh `num_envs`-wide round of the
    batch in claim order, scores a replayed round with the current statistics and refuses a
    partially fresh one — its per-env accumulator needs whole ordered columns). The algorithm owns
    the mask: `Algorithm._fresh_rows` records `replay_rules.retaining` at bind and hands every
    consumer `None` under a non-retaining rule, so `FreeAfterUse` — which reads no row twice —
    never materializes it; pinned byte-identical against the forced-mask path. A round read
    twice under `KeepKUses` weighs once in every running mean — pinned by the normalizer counts
    advancing exactly once. Before this series the one-epoch path left the policy normalizer in `train()` after its last
    minibatch, so the next rollout and `estimate_value` advanced it and epoch 0 then counted the
    same rows again; `num_epochs: 1` runs (the FMB DAgger BC / distill configs) do not reproduce
    across the merge.
  binds: `src/dex_rl/core/buffer.py`, `src/dex_rl/core/algorithm.py`, `src/dex_rl/utils/running_norm.py`, `src/dex_rl/utils/returns.py`, `src/dex_rl/algos/exploration/rnd.py`

- **Buffer.write_priorities.** The learner writes one priority per drawn slot through `Buffer.write_priorities`, because prioritized strategies read the table, not the learner.
  **`Buffer.write_priorities(slots, priorities)`** is the learner's write-back for
    `Prioritized` / `PrioritizedWindows`: a `Batch` names its units in `.slots`, the learner
    writes one priority per slot after computing them, the strategies read `priority ** alpha`.
    The local buffer writes the table column; a host writes its shared column.
  binds: `src/dex_rl/core/buffer.py`, `src/dex_rl/buffers/slot_table.py`, `src/dex_rl/buffers/sampling.py`

- **A gated learner needs a release without a read.** Under `copy_out`, `RecycleOldest` overwrites its unleased block read or not; `MinFreshFraction` requires such a release path, so `FreeAfterUse` is rejected with it, because a flow gate waiting for fresh rows while retention waits for a read stalls writer and learner.
  - **`RecycleOldest` under `copy_out` is a classic ring:** the cursor overwrites its block
    whenever it is unleased, read or not (the sacrifice is counted in `discarded_unread`), which
    is what makes `frees_without_read("copy_out")` honest and gives a gated learner a release
    without a read. Never-evict-unread is the zero_copy natural variant's rule only.
  - **`MinFreshFraction` needs a release path without a learner read.** `FreeAfterUse`
    cannot provide it and is rejected. A retaining rule alone is insufficient:
    use `RecycleOldest` with `copy_out`, or an expiring sampler plus a retention
    victim rule. Independently scheduled writers and learners are required;
    standalone uses `NoFlowControl`. See `configs/README.md` for the combinations.
  binds: `src/dex_rl/buffers/retention.py`, `src/dex_rl/buffers/flow.py`, `src/dex_rl/buffers/compose.py`

- **Adding a plugin.** A plugin subclasses its family base, assigns every declaration and is named by dotted path, because nothing in dex-rl changes to admit one.
  **Adding a plugin, in three steps.** Subclass the family base anywhere importable
  (`Retention`, `FlowControl`, `ReplaySampler`, `MinibatchPlanner`); assign every declaration the base
  annotates (the class refuses to exist otherwise) and implement the abstract methods; name it in
  the config by dotted path — `retention: {type: mypkg.replay.MyRetention, k: 3}`. Nothing in
  dex_rl changes; `check_composition` reads the declarations, and `tests/toy_plugins.py` is the
  worked example of all three families.

  `tests/test_buffer_plugins.py` covers built-in composition rules and the dotted-path
  examples in `tests/toy_plugins.py`. An extension using a new storage capability must
  declare that capability and have both hosts implement it or reject it explicitly.
  binds: `src/dex_rl/core/plugin.py`, `tests/toy_plugins.py`, `src/dex_rl/core/retention.py`, `src/dex_rl/core/flow_control.py`, `src/dex_rl/core/replay_sampler.py`, `src/dex_rl/core/planner.py`

- **Replay sampling has an explicit core contract.** `core/replay_sampler.py` owns `ReplaySampler` and its types, concrete samplers live in `buffers/sampling.py`, because plugins depend on the contract, not a host.
  **Replay sampling has an explicit core contract.**
  `core/replay_sampler.py` owns `ReplaySampler`, its `Requirements`, and the
  `Granularity`/`Contiguity` types. Concrete samplers live in `buffers/sampling.py`;
  `build_strategy` keeps its existing helper name. `buffers/slot_view.py` owns
  `SlotView`, the CPU per-unit columns that samplers read. `core/buffer.py`
  owns per-sample `META_COLUMNS` alongside `Batch`, and `NotEnoughUnits` for a
  claim or draw that cannot proceed yet. Buffer annotations import sampler types
  and the slot view under `TYPE_CHECKING`.
  `core/metadata.py` is removed; its former exports have no compatibility aliases.
  `ReplaySampler.select` still chooses resident units from CPU NumPy metadata.
  `window_starts(count, max_start=..., stride=..., device=..., generator=...)` chooses
  the row inside each default/trailing slot with Torch on the payload device.
  Its default is uniform on the stride grid; plugins can override row selection
  without editing either host and must not read GPU results back to the CPU.
  Logical mode instead selects complete eligible slot/start candidates through
  `select`, because availability can differ by row. `MinibatchPlanner` orders an
  acquired training batch.
  binds: `src/dex_rl/core/replay_sampler.py`, `src/dex_rl/buffers/sampling.py`, `src/dex_rl/buffers/slot_view.py`, `src/dex_rl/core/buffer.py`

- **Cross-component calls use declared core contracts.** Callers go through `Buffer`, `Policy`, `RolloutPolicy`, `Collector` and `Algorithm` methods, never private fields or class names, because hosts must not depend on an implementation.
  **Cross-component calls use declared core contracts.** Algorithm/collector callers
  use `Buffer`, `Policy`, `RolloutPolicy`, `Collector` and shared records; replay
  plugins use the core ABCs. `Algorithm.optimizers()` exposes named optimizers for
  host diagnostics, `validate_external_collection()` owns algorithm-specific
  collection restrictions, and `checkpoint_state()` / `restore_checkpoint()` own
  serialization; `restore_checkpoint` hands the state to `restore_training_state` and refuses a
  restore that read none of the checkpoint's keys (an unknown layout would otherwise resume
  nothing while reporting success). Buffer readiness properties and `Policy.dist_param_keys` are
  declared by their interfaces. Hosts do not inspect private algorithm fields or
  concrete class names for these operations. Assembly imports concrete implementations
  to construct them. The core `Algorithm` still includes shared training helpers;
  `SlotTable` and logical indexing remain concrete implementations internal to buffer
  hosts. Do not add a second ABC for every helper to make the diagram look uniform.
  binds: `src/dex_rl/core/`

- **Replay behavior is three plugin families.** Retention, flow control and sampling are plugin families composed by declaration and checked by `check_composition`, because hosts must not branch on a plugin's class.
  **Replay behavior is three plugin families, composed by declaration.** The ABCs are
  `dex_rl.core.retention.Retention`, `dex_rl.core.flow_control.FlowControl` and
  `dex_rl.core.replay_sampler.ReplaySampler`. Their built-ins live in
  `buffers/retention.py`, `buffers/flow.py` and `buffers/sampling.py`. Users subclass the
  core contract and select it by dotted path in `algo_cfg.replay`; built-in class names
  are also accepted. Constructor errors name the config block. A `TypeError` raised
  inside a plugin constructor propagates unchanged.

  - **Declarations drive composition.** Each instantiable subclass assigns its required
    declarations, checked by `core/plugin.require_declarations`. Retention supplies
    allocation/eviction hooks, flow supplies pacing predicates, and sampling supplies
    selection plus `Requirements`. Hosts must not branch on a plugin's class name.
  - **`buffers/compose.check_composition` checks shared replay rules.** Read mode must
    be legal for retention; sampling must match consumer granularity and retention;
    retained sampling must rotate the pool. A learner gate needs a declared path that
    can release it without requiring the very read it prevents. Window consumers cannot
    use a retention that only frees at whole-horizon consume. Replay-ratio targets above
    one require a consumer/retention combination that can train a transition repeatedly.
    Retained whole-horizon reads additionally require a bounded replay ratio or an
    algorithm-declared staleness-tolerant loss. Staleness tolerance is derived from the
    surrogate, not configured a second time. These checks do not establish liveness for
    arbitrary custom hooks; hosts separately validate startup, intake and scheduling.
    Both hosts also pass `window_mode` and declared `boundary_keys` to this shared
    check: logical/trailing require window consumers and per-step context, rejecting
    per-slot boundary fields. Keep these mode/field rules in the shared checker.
  - **Binding resolves the sampler once.** `Algorithm.bind_buffer` passes the resolved
    sampler, consumer granularity and minimum span to `Buffer.check_composition`. The
    buffer uses its actual `replay_rules` and `learner_read`. The whole-horizon default is
    `OldestFirst` for free-after-use and `LeastTrainedFirst` for retained replay. Explicit
    samplers override those defaults. Window consumers default to `UniformWindows`.

  Window consumers require retaining storage independently of the sampler's
  `needs_retained_pool` flag: window draws never consume whole slots.
  `buffers.compose.check_window_retention` owns this rule for binding and direct
  draws. `validate_replay_intake` owns the shared threshold rules; each host supplies
  its local capacity and horizon. Local trailing capacity uses the longest actual
  `TensorSpec.trailing_steps`, checked before payload allocation, including when
  that context is longer than the consumer's minimum draw span.
  binds: `src/dex_rl/core/retention.py`, `src/dex_rl/core/flow_control.py`, `src/dex_rl/buffers/compose.py`, `src/dex_rl/core/replay_sampler.py`, `src/dex_rl/buffers/retention.py`, `src/dex_rl/buffers/flow.py`, `src/dex_rl/buffers/sampling.py`, `src/dex_rl/core/algorithm.py`, `src/dex_rl/core/buffer.py`

- **Draw-path guardrails.** Sampler ids are validated on the host before upload and `window_starts` is probed once at bind, because an id reaching the GPU gather surfaces only as an asynchronous CUDA fault.
  **Draw-path guardrails (host-side, perf-neutral).** `SlotTable.select_windows` and
  `select_blocks` validate a sampler's ids against the sampler's own view (the shard window on
  the shared host) before they are offset and uploaded (`validate_slot_ids`): an id
  that reached the GPU gather would surface only as an asynchronous CUDA fault, reported by
  whatever kernel or NCCL watchdog ran next. `compose.probe_window_starts` calls a sampler's
  `window_starts` once at bind and checks dtype, device, range and stride-grid alignment on the
  host, so the per-draw path (`snapshot_at` included) stays sync-free; both hosts call it at
  stride 1 and a recurrent `OffPolicy.bind_buffer` probes again at its configured stride.
  `OffPolicy.update` gates its gradient loop on `DistributedContext.all_ranks` (a one-element MIN all-reduce) so no rank skips its DDP
  allreduces alone, and broadcasts the target policy, shared trunk and critic targets from rank 0 once before the first gradient step
  (each rank deep-copies its own init, so ranks otherwise bootstrap from different targets until Polyak washes it out). `SlotBuffer` records one CUDA event per read (`_mark_read` in `end_draw`, `read_since`, `recent` and `acquire`'s exit) and `begin_rollout` waits on it, so a recycled or freed round's write is ordered after the reads that touched it without a host sync. `SlotTable.abandon` returns the transitions `claim` counted as inserted. `SlotTable.sweep_leases(within)` releases every lease in a range through `release()` (block and logical mirrors stay consistent) for a host whose reader is gone; leases carry no owner, so the host decides when a range has none. `default_train_loop` decides a `score_to_win` stop with one `any_bool` MAX all-reduce so no rank leaves its peers in a collective.
  binds: `src/dex_rl/buffers/slot_table.py`, `src/dex_rl/buffers/compose.py`, `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/buffers/slot_buffer.py`, `src/dex_rl/utils/training.py`

- **Landing order for compose helpers.** A change adding or renaming a `buffers.compose` helper lands in dex-rl first and removals land in dex-scale first, because dex-scale imports them and pins dex-rl.
  **Landing order for compose helpers.** dex-scale imports `check_composition`,
  `check_window_retention`, `validate_replay_intake` and `probe_window_starts` from
  `buffers.compose`. A change that adds or renames one lands in dex-rl first and the dex-scale
  installed `dex_rl` revision advances before the dex-scale MR merges; removals land in dex-scale first.
  binds: `src/dex_rl/buffers/compose.py`

- **Buffer snapshots, close and sampling state are explicit.** `Buffer.metadata()` returns a detached snapshot, a closed buffer refuses reads and writes, and the replay-sampling RNG streams export, validate and load without payload, because a host holding a live view, or a restore that touched contents, would read state nobody chose.
  `Buffer.metadata()` returns a detached CPU snapshot. Internal sampling still
  uses the live `SlotTable.view()` under the host's lock. Closing a buffer is
  terminal for reads and writes, idempotent, and refused while a whole-horizon
  acquisition is active. Outstanding window copies finish before their leases end.
  `SlotBuffer.storage_description()` lists every payload tensor (per-step, snapshot, per-round
  boundary) with shape, dtype, device and backing-storage identity and returns no tensor, for
  occupancy evidence. `sampling_rng_state()` exports the two replay-sampling streams (the numpy
  slot/logical stream and the lazy payload-device window stream with its seed in `[0, 2**63)`), no
  payload; `validate_sampling_rng_state()` checks a state without changing anything and
  `load_sampling_rng_state()` adopts it after the same checks. Restoring the streams continues the
  draw sequence over the same table contents; it does not restore the contents.
  binds: `src/dex_rl/core/buffer.py`, `src/dex_rl/buffers/slot_buffer.py`, `src/dex_rl/buffers/slot_table.py`

- **Read counts and version staleness are separate.** `LeastTrainedFirst` equalizes read counts but bounds no staleness, and `ReplayRatio` pacing needs independently scheduled writers and learners; standalone rejects it, because equal use counts say nothing about a selected round's age, and one loop cannot pace itself.
  - **Read counts and version staleness are separate.** `LeastTrainedFirst` equalizes use
    counts but does not bound how stale a selected round can be or how quickly a learner
    can re-read it. Binding reports accepted staleness and an unbounded replay ratio for
    relevant whole-horizon combinations. `ReplayRatio` pacing needs independently
    scheduled writers and learners; standalone rejects it.
  binds: `src/dex_rl/buffers/sampling.py`, `src/dex_rl/buffers/flow.py`, `src/dex_rl/buffers/compose.py`

- **A task's own presets are its parser's tokens.** Bare selectors such as `physics=` and `renderer=` pass to the task parser unchanged and are recorded on `task_overrides`, never dex-rl fields, because Isaac Lab owns and validates its presets.
  **A task's own presets are its parser's Hydra tokens, forwarded and recorded, never dex-rl fields.**
  Isaac Lab 3 selects the physics engine and the camera renderer through bare selectors
  (`physics=newton_mjwarp`, `renderer=isaacsim_rtx`). dex-rl passes them to
  `parse_env_cfg(overrides=)` unchanged (`utils/env.parse_isaac_env_cfg`), records them on
  `TrainingRunConfig.task_overrides` so `dex_rl_exp.yaml` says which engine a run used and
  `play.py` / `--resume` reuse it (a bare CLI token replaces the recorded one per key), and has no
  flag, field or validator of its own for them: Isaac Lab lists a task's presets on an unknown
  name, and its `Camera` raises when RTX cameras run without Isaac Lab's `--enable_cameras`.
  `create_isaac_env(task_overrides=)` forwards only what it is given and applies `env.*` from
  `env_overrides`; a host takes the tokens from the YAML dict it loaded through
  `load_dex_rl_cfg(extra_args=)` (dex-scale's rollout adds the worker's selection, winning per
  key). The routing rule is `task_override_tokens`, used by the override pass and by `play.py`, so
  a host never re-decides which bare keys are dex-rl's; `check_task_overrides` requires the YAML
  or recorded list to be `key=value` strings. For a dex-scale-hosted run the learner's record
  carries the experiment's bare tokens only: the worker's `--physics` / `PerNode.physics` is merged
  at the rollout and lives in `dex_scale_launch_config.yaml`, so `play.py`'s reuse of
  `task_overrides` cannot reproduce a per-worker engine. `--resume` requires the checkpoint's
  recorded `dex_rl_exp.yaml` (a relocated checkpoint fails loud) and prints what it adopted. A
  misspelled bare dex-rl key takes the task route and fails in the task parser after Kit starts
  (before this, at config load). Standalone train and play apply Isaac Lab's public
  `validate_launch` to the finalized env config before `gym.make`, so launcher viewer
  selections and automatic physics/renderer choices reach the constructed simulation.
  Other hosts own their runtime preparation. Everything Isaac Lab-specific lives in
  `utils/env.py`; `config.py` and `utils/launch.py` know nothing about engines or renderers. Joint
  and body ordering is the task cfg's (`ArticulationCfg.joint_ordering` / `body_ordering`, resolved
  by Isaac Lab) and travels like any env attribute: `env.robot.joint_ordering=physx` (direct envs)
  or `env.scene.robot.joint_ordering=physx` (manager-based).
  binds: `src/dex_rl/utils/env.py`, `src/dex_rl/config.py`, `src/dex_rl/utils/dex_rl_cfg.py`, `src/dex_rl/utils/play.py`, `src/dex_rl/utils/launch.py`

- **Periodic evaluation uses the shared play runtime.** Evaluation runs the live policy deterministically through `PolicyRuntime` and bypasses the collector and learner, because evaluation must not write buffers, request labels or update statistics.
  **Periodic evaluation uses the shared play runtime.** Evaluation is opt-in.
  When enabled with the defaults, it trains for two environment episode lengths
  and evaluates for one. Configuration uses episode-length multiples; the runtime
  resolves those values against `env.max_episode_length`, independent of the PPO
  or DAgger rollout horizon. `early_episodes` and regular boundaries form one
  deduplicated schedule.
  `PolicyPlayer` and periodic evaluation both execute policies through `PolicyRuntime`, while
  `EvaluationRunner` owns environment stepping and metrics. Evaluation runs the
  live student deterministically in eval mode and bypasses the collector and
  learner, so it does not write training buffers, request teacher labels, or
  update weights, schedulers, or normalization statistics. The collector resets
  its rollout-local state before training resumes. This first implementation
  reuses the training environment distribution; held-out environment settings
  belong in later work. Reusing the environment means evaluation consumes its RNG
  stream and can advance environment-owned curriculum state.

  The checkpoint's reward selector reads the training rollouts' `Env/ep_rew_mean`;
  evaluation writes `Eval/Env/ep_rew_mean` beside it and never replaces it.
  binds: `src/dex_rl/utils/evaluation.py`, `src/dex_rl/utils/policy_runtime.py`, `src/dex_rl/utils/policy_player.py`, `src/dex_rl/core/policy.py`, `src/dex_rl/models/policies/composed.py`

- **Evaluation-based early stop.** `evaluation.early_stop` stops after `patience_evals` within `min_gain` of the best, by a reduced vote, with its history in every checkpoint, because a window gain keeps a slow climb training and a crash retry keeps its evidence.
  **Evaluation-based early stop: `evaluation.early_stop`.** Absent by default;
  requires `evaluation.enabled`. After each evaluation past `min_updates`, and past
  the optional `gate` (a training-log metric that must reach `min`, e.g.
  `Info/adr_num_increments` at the curriculum's top — evaluations before it are
  not recorded, since success against a moving curriculum is not a plateau), the
  deterministic `Eval/<metric>` value joins a history; the run stops once
  `patience_evals` evaluations have passed since the history first came within
  `min_gain` of its best. Window gain, not per-evaluation gain, so a slow steady
  climb keeps training. The stop takes the normal-completion exit (terminal
  checkpoint + `mark_complete`) like the budget and `score_to_win`, and logs
  `Train/early_stopped` on the last row (not when the budget ends the run on the
  same update). Distributed: the gate metric is rank-local, so the monitor reads
  its cross-rank mean, and the stop is a reduced vote — no rank leaves alone. The
  monitor's history and gate state ride in every checkpoint under the
  `train_loop` key (`CheckpointManager.step/save_final(train_loop_state=...)`,
  `load_train_loop_state` on resume), so a crash retry keeps its plateau
  evidence; a checkpoint without it starts a fresh monitor. Missing or non-finite
  metric values raise. `Algorithm.prepare_early_stop_metrics` is identity by default;
  SAPG xrank broadcasts rank 0's exploit-only metric inputs before monitoring, so ranks
  without exploit environments neither miss gate keys nor dilute the gate with zeros.
  Rank-local logging stays unchanged. dex-rl only: rl_games has no deterministic evaluation.
  (`src/dex_rl/utils/early_stop.py`)
  binds: `src/dex_rl/utils/early_stop.py`, `src/dex_rl/core/algorithm.py`, `src/dex_rl/algos/sapg/`

- **Evaluation owns observation-video cadence.** `evaluation.video` records scheduled evaluation segments through an `EvaluationObserver`, never training rollouts, because host projects own recording and rendering.
  **Evaluation owns dex-rl observation-video cadence.** An enabled
  `evaluation.video` records scheduled eval segments through an
  `EvaluationObserver`; it never observes `LocalCollector` training rollouts.
  `num_timesteps_to_record=-1` records the full segment, while a positive value
  caps the clip in environment timesteps. `video.type` selects observation or
  viewport recording; nested typed config holds each host recorder's settings.
  Host projects own construction and rendering, so dex-rl has no dependency on
  simulator- or project-specific video implementations.
  binds: `src/dex_rl/utils/evaluation.py`, `src/dex_rl/collectors/local.py`

- **A free log-sigma is tanh-bounded.** A free log-sigma under finite bounds uses the smooth tanh rescale, never a clamp, because a clamp's zero gradient pins sigma at its cap for the rest of the run.
  **A free log-σ under finite `log_std_bounds` is tanh-bounded, never clamped**: a clamp's
  zero gradient outside the box is one-way on a state-independent parameter, pinning σ at
  `exp(max)` for the rest of the run (rules under "Gaussian action-head σ modes").
  binds: `src/dex_rl/nn/blocks/action_heads/gaussian.py`

- **Reward normalizers restore across a collector-size change.** Only `PER_ENV_BUFFERS` may mismatch on load, in the collector axis alone, and they restart fresh, because per-env accumulators are bound to the collector size while statistics are not.
  **The reward normalizers restore across a collector-size change.** `PER_ENV_BUFFERS`
  maps each collector-sized buffer to its fresh fill value (`RewardNormalizer`: `G`, the
  per-env discounted return, `(num_envs,)`, 0) and
  these are the only keys allowed to mismatch on `load_state_dict`, in the collector axis
  (the last) alone: a buffer the checkpoint holds at another collector count stays this
  run's fresh one with one printed line naming the shapes; one held in another layout
  (another rank or other leading axes, `per_env_resize_allowed`) is refused naming the key
  and both shapes; a missing key, these included, and every other key are strict. The
  live-restore validation (`validate_state`) applies the same rule before anything is
  applied. The rule lives on the normalizer, so PPO, DAgger, OffPolicy and RND restore the
  same way.
  binds: `src/dex_rl/utils/reward_norm.py`, `src/dex_rl/core/modification.py`

- **Live learner modification.** A host validates a bounded `algo_cfg` change at an update boundary without mutation, then applies it on the training thread; both hooks are opt-in per algorithm and `Algorithm` refuses by default, because a change applied mid-update or to an algorithm that cannot absorb it trains on a mixed configuration.
  **Live learner modification (`prepare_modification` / `apply_modification`).**
  A host validates a bounded `algo_cfg` change at an update boundary without mutation,
  then applies it on the training thread; both hooks are opt-in per algorithm (PPO,
  OffPolicy), and `Algorithm` refuses by default. The allowlists are in
  `docs/live_modification.md`. Applying retires CUDA-graph recordings
  (`StepRunner.invalidate_recordings`) and refuses `compile_mode`. PPO rebuilds its
  `LossRegistry` from the new coefficients (zero removes the bounds term; entropy
  and value terms retain diagnostic metrics with zero training weight); `num_updates` re-horizons every linear/cosine
  ramp built from it (`set_update_horizon`), so the AGENTS rule that the ramp and the
  loop cannot drift apart survives a live budget change; `clip_eps` reaches the
  asymmetric critic. A live checkpoint load defaults to the `--init_policy_ckpt` scope
  of *Two checkpoint verbs* (weights + obs-normalizer statistics; the value statistics and everything else
  retained); `restore_training_state=True` is the explicit full restore.
  binds: `src/dex_rl/core/algorithm.py`, `src/dex_rl/algos/ppo/algo.py`, `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/core/step_runner.py`, `src/dex_rl/utils/lr_scheduler.py`, `docs/live_modification.md`, `tests/test_live_modification.py`

- **Own-run recovery.** `--resume_own_wandb_run` restores the run's last complete, digest-verified bundle from its W&B manifest or raises naming what is torn, because a restart must resume exactly what was saved or stop for a person.
  **Own-run recovery: `--resume_own_wandb_run` (`utils/recovery.py`).** The writer is always on:
  after every periodic and final checkpoint `WandbLogger.save_checkpoint` (given the save's `update`
  by `CheckpointManager`) queues one more run file, `nn/recovery.json`, a schema-1 manifest of the
  `update`, `run_id`, the `seed` the run config was built with (kept from `save_metadata`'s input,
  which strips it from `dex_rl_exp.yaml`), the checkpoint's run-file name, the sha256 of the
  checkpoint and of every attachment uploaded beside it (dextrah's ADR `_meta.pkl`), and the
  `configs/dex_rl_exp.yaml` text. A best checkpoint never writes one, and an upload failure only
  logs, like every checkpoint upload. The run files keep their stable `nn/latest_*` names and W&B
  keeps no older version of them, so the manifest is what binds one save's files: uploads are
  parallel and `wandb.save` is no barrier, so the manifest is the last file queued, not the last
  committed, and a reader trusts only digests. W&B reads a queued file when its upload runs, so each
  file is staged beside its stable name and replaced atomically: an in-place copy truncated the
  previous save's checkpoint under its upload, and a save cadence faster than the upload sent W&B
  empty files. A cadence faster than the upload still pairs one save's checkpoint with another's
  manifest until saves slow down. The reader: `own_run_checkpoint(identity, *, seed)`
  returns a `RecoveredBundle(path, update, digest)` (`digest` is the manifest's sha256) or `None`, and
  any host can call it; `recover_own_run(args, exp)` is the flag wrapper for hosts on dex-rl's argparse
  namespace (call it after building the run config, before anything reads `args.resume` or resolves
  the seed) and returns an `OwnRunRecovery(identity, bundle)` for `run_sync_training(own_run=...)`,
  which refuses the flag without it, an identity the logger does not share (the recovery identity is
  read from the command line alone, as `validate_train_args` reads it, so a YAML `logging:` block that
  changes it is refused). The flag lives in `add_recovery_args`, not `add_run_args`, so a host composing
  only the shared groups never accepts it; `validate_train_args` refuses it before the simulator boots
  without a stable online identity (`effective_run_identity`: W&B on and online, project, entity, run
  id), for an algorithm with rank-shard checkpoints (`writes_rank_shards`: its shards stay node-local, a
  bundle carries rank 0's file only), and, like `--resume`, for a multi-rank launch of an algorithm
  without `supports_distributed_resume`.
  An explicit `--resume` wins (no lookup); PBT is refused. Otherwise the viewer must be authenticated
  and the project readable (W&B answers a null project for absent and unreadable alike, so neither
  starts fresh — create the project first). A fresh start, with its reason printed, needs proof: the
  run does not exist, or it holds neither `nn/recovery.json` nor any `nn/*.pth`. Checkpoints without
  a manifest raise, naming them (a run begun before manifests, or one interrupted before its first).
  The manifest is read fresh on every start, then its files are downloaded into
  `<DEX_RL_RECOVERY_CACHE or tmp>/dex_rl_recovery-<uid>/<entity>_<project>_<run_id>/m-<update>-<digest>/`
  under a file lock, with the config written from the manifest to `configs/dex_rl_exp.yaml` beside
  `nn/`; every digest is checked before the directory is marked verified and again whenever a marked
  directory is reused (the marker only says the download finished), and `args.resume` points at the
  checkpoint — the ordinary `--resume` path then restores everything it holds. The cache is the
  user's own: its directories are created 0o700, a symlinked or another user's directory in it
  raises, and the lock is opened without following a symlink or truncating. A torn bundle — a listed
  file missing from the run or failing its digest, as when a process dies between one save's uploads —
  raises naming the file; nothing older is offered, a person resumes by hand with `--resume`. One
  exception follows from keying the cache by the manifest: when a save's manifest upload is lost, W&B
  keeps serving the previous manifest beside newer payloads, and a machine whose cache already holds
  that previous bundle verified restores it (it is exactly what the served manifest names); a cold
  cache finds the same run torn. A manifest of another run raises too, as do a malformed one
  (including one without a `seed` field) or one recording another seed than an explicit request (a
  `-1` request is unchecked; a manifest recording a null seed matches no explicit one), and any other
  W&B error. Every rank looks up on its own, so a save landing between two lookups can hand ranks
  different bundles: `run_sync_training` gathers each rank's `OwnRunRecovery.restored`
  (`"<update>:<digest>"`) before the resume branch and refuses on every rank when they differ (one
  rank resuming and another not would wait in different collectives), and passes it to
  `agree_startup` as well. A host with its own loop agrees it before its own resume the same way. Limits: work after the
  last complete save is lost, and a restart that meets a torn bundle stops for a person.
  binds: `src/dex_rl/utils/recovery.py`, `src/dex_rl/utils/logger.py`, `src/dex_rl/utils/checkpoint.py`, `src/dex_rl/utils/launch.py`, `src/dex_rl/utils/training.py`, `src/dex_rl/utils/checkpoint_coordinator.py`

- **PPO critic warm-up.** `algo_cfg.policy_update_after` trains only the critic for the first N updates and requires a critic without exploration, because a warm-started policy should wait for usable advantages.
  **PPO critic warm-up: `algo_cfg.policy_update_after`.** For the first N
  updates, `update()` runs rollouts + GAE + the critic update and
  skips the policy epoch loop — the policy, its optimizer, and its
  obs-normalizer stats stay untouched so a warm-started (`--init_policy_ckpt`) behaviour
  survives until the critic supplies usable advantages (the rl_games
  bootstrap's `freeze_actor_epochs` equivalent). Both phases share one
  update tail, so per-update LR schedules still step (the policy's schedule
  stays aligned with the update count), `nan_guard` covers the warm-up, and
  `Train/policy_frozen` is logged on every update (1.0 frozen, 0.0 training —
  a stable dashboard key). Requires a critic and is mutually
  exclusive with `algo_cfg.exploration` (its predictor trains only inside the
  skipped epoch loop, so the critic would fit a stale-novelty bonus) — both
  validated at construction; resume past the phase skips it (`_update_count`
  restores).
  binds: `src/dex_rl/algos/ppo/algo.py`

- **DAgger teacher presence is a run-level fact.** `DAgger.setup` derives `has_teacher` from the run and declares teacher fields and `BCLoss` only then, because the collector must never wait on a field nothing produces.
  **DAgger teacher presence is a run-level fact.** `DAgger.setup` derives `has_teacher` from
  `exp.teacher_ckpt` or a learner-local teacher; only then does the algorithm declare the
  `teacher_<param>` buffer fields and register `BCLoss`. A run without a teacher is an
  actor/aux-only fine-tune and must set `actor_coef > 0` (pure BC without a teacher is refused
  at construction). The collector's producer check therefore never waits on a teacher field
  nothing produces.
  binds: `src/dex_rl/algos/dagger/algo.py`

- **teacher_roles binds the teacher group onto saved obs specs.** `algo_cfg.teacher_roles` maps env teacher roles to the teacher's saved spec names and is resolved once, refusing unmapped or colliding roles, because nothing is guessed when the env's names differ from the checkpoint's.
  **`algo_cfg.teacher_roles` binds the env's teacher group onto the teacher's saved obs specs.** The
  teacher is rebuilt from the `dex_rl_exp.yaml` saved next to `teacher_ckpt`, so its graph reads its
  inputs by the obs spec names it trained on (`policy` + `goal` for a two-input teacher), while the
  env publishes the teacher's input under its own role names, `obs_groups.teacher` (dextrah packs it
  as `teacher`). `teacher_roles` is the map env role -> saved spec name for the roles whose names
  differ; a role it does not list keeps its own name (`goal` -> `goal`), and a single-role
  group maps its one role (`{teacher: obs}` for a teacher whose one saved spec is `obs`).
  `resolve_teacher_roles` (`src/dex_rl/algos/dagger/rollout_policy.py`) resolves
  the whole group once and refuses, by name: a map entry for a role the group does not list; a role
  that lands on no saved spec (nothing is guessed — map it); two roles landing on one spec. It runs on
  the same inputs twice: in `build_teacher_cfg` at assembly, against the saved `obs_specs`, which are
  then rewritten under the saved names with the env roles' shapes (a role whose trailing shape differs
  from the saved spec's raises — the env's teacher pack does not match the checkpoint — and so does a
  listed role the env does not expose), and in `DAggerRolloutPolicy.__init__`, against the built
  teacher's `obs_keys`, under which it feeds the teacher at every `act()`. A saved spec no role covers
  is caught when the teacher is built (its graph reads a bus key no spec supplies), not by the map.
  Without `obs_groups.teacher` the teacher sees the student's obs and a non-empty map is refused.
  For a teacher with two inputs, a binding can rename one and retain the other:

  ```yaml
  algo_cfg:
    teacher_roles: {teacher: policy}   # env teacher role -> the teacher's saved obs spec; goal keeps its name
  obs_groups:
    teacher:
    - teacher
    - goal
  ```
  binds: `src/dex_rl/algos/dagger/rollout_policy.py`, `src/dex_rl/algos/dagger/assembly.py`, `src/dex_rl/algos/dagger/__init__.py`

- **A pure-BC DAgger config omits critic.** A pure-BC DAgger config has no `critic:` block unless something reads it, because a configured critic trains on GAE returns whatever `actor_coef` is.
  **A pure-BC DAgger config omits `critic:` unless something reads the critic.** `train_on` trains
  a configured critic on GAE returns whatever `actor_coef` is — by design, so a BC checkpoint can
  seed an `actor_coef > 0` fine-tune with a warm critic. `warm_start_from_checkpoint`
  loads only `policy` by default; selecting `critic` through `init_components` explicitly
  restores the checkpoint's `priv_critic` state and raises if that state is absent.
  Without a `critic:` block, `train_on` skips GAE and the critic update.
  binds: `src/dex_rl/algos/dagger/algo.py`, `src/dex_rl/core/algorithm.py`, `src/dex_rl/utils/checkpoint.py`

- **DAgger rollout action source.** `algo_cfg.rollout_action_mode` selects the executed action, mean modes being pure-BC only and requiring a teacher on the run, because the record's log-prob still describes the student's sample.
  **DAgger rollout action source: `algo_cfg.rollout_action_mode`.**
  `student_sample` (default, prior behaviour) | `student_mean` | `teacher_mean`
  | `mixed_mean` (per-env per-step teacher/student mean at p=0.5 — rl_games
  bootstrap's `rollout_policy: mixed`). Only the executed action changes; the
  record's `log_prob` and dist params still describe the student's sampled
  step, so mean modes are pure-BC only (`actor_coef == 0`, validated) and need
  a teacher on the RUN (`exp.teacher_ckpt`, validated in `DAgger.setup` — the
  learner-local teacher object is legitimately `None` on distributed learners
  built with `build_teacher=False`). Modes and the default live in
  `src/dex_rl/algos/dagger/rollout_policy.py` (`ROLLOUT_ACTION_MODES`,
  `DEFAULT_ROLLOUT_ACTION_MODE`); every config read goes through
  `rollout_action_mode_from_cfg`, which validates the value on learners and
  rollout workers alike. Mean modes clone the executed mean so the record's action never aliases the
  stored dist params the BC loss reads back.
  binds: `src/dex_rl/algos/dagger/rollout_policy.py`, `src/dex_rl/algos/dagger/algo.py`

- **embedding.augmentation is required for vision DAgger.** With vision keys and a teacher, `embedding.augmentation` declares `color`, `motion_blur` and `background`, each with `enabled` and then every parameter, because silently defaulted augmentation parameters drifted between two constructors.
  **`embedding.augmentation` is a required nested block for vision DAgger.** When
  `algo_cfg.vision_obs_keys` is set and the run has a `teacher_ckpt` (a teacher-less actor-only
  fine-tune builds no transform and does not read the block), `embedding.augmentation` must declare all three parts —
  `color`, `motion_blur`, `background` — each a mapping with an explicit bool `enabled`. Parsed by
  `src/dex_rl/utils/image_augmentation.parse_image_augmentation_cfg`: the same
  enabled-switch-then-everything-required contract as `normalization`, except that the block and
  its sub-blocks may not be omitted. Silently defaulted augmentation parameters once drifted
  between `from_config` and the constructor (`hue_range` `[-0.99, 0.99]` vs `[-0.1, 0.1]`), so the
  constructor reads each key directly and holds no defaults.
  - Once enabled, every parameter is required and unknown keys raise — `color`: `aug_prob`,
    `saturation_range`, `contrast_range`, `brightness_range`, `hue_range`; `motion_blur`:
    `aug_prob`, `kernel_sizes`; `background`: `dir`, `aug_prob`, `max_pool`. Values are checked at
    parse time against what the augmenter consumes (`aug_prob` in [0, 1], ranges `[lo, hi]` pairs of
    finite numbers, `kernel_sizes` a non-empty list of odd integers >= 3, `max_pool` an integer >= 1),
    so `max_pool: 0` or `kernel_sizes: []` fails before the run rather than on the first frame.
  - `background.dir` is `pkg:<package>/<relpath>` or an absolute path; a relative path is rejected
    (it would resolve against the CWD). The `pkg:` scheme (`src/dex_rl/__init__.py`) resolves inside the
    installed package's directory — a `<relpath>` with a leading `/` or a `..` segment is rejected —
    so dextrah's distillation assets are addressed without dex-rl importing dextrah and the same
    path works in a dex-scale rollout worker. Images are read at any depth, sorted by path, so a
    large set can sit in sub-folder shards; contiguous shards of the sorted names keep the pool and a
    seed's `max_pool` sample unchanged. A dir without `*.jpg` files raises at parse time
    (`parse_image_augmentation_cfg`, so on the dex-scale learner too) and again at construction,
    instead of warning and training without backgrounds.
  - With `background.enabled: true` the env must expose a `mask_<x>` for every `img_<x>` vision key
    in `info["aux_info"]` (dextrah: `env.enable_mask_augmentation=True`) from the *reset* info
    onward. The collector contract is `RolloutPolicy.observe_step`: called before every `act` with
    the info that produced the obs about to be acted on — the `reset()` info for the first step, the
    `step()` info afterwards — so frame 0 is augmented too and a collector that drops the reset info
    fails on the first frame by design. `VisionObsTransform` raises on the first frame without a
    mask; with background disabled masks are ignored. The horizon end is the other half of the same
    sequence, the one the rollout host codes against: it observes the final step's info
    (`observe_step`), transforms the boundary frame once (`transform_obs`), stores that frame as the
    terminal frame (`terminal_<key>`) and hands the same frame to `estimate_value` for the bootstrap.
    `estimate_value` never transforms, so the stored boundary frame and the bootstrap agree.
  - A letterboxed vision key (the env centres a shorter render on a taller black canvas, e.g.
    dextrah's Rizon-Sharpa wrist camera) is augmented on its frame rows only. The env reports
    `image_letterbox_rows()` (image key → `(start, stop)`); `EnvInfo.from_env` validates it once
    on the process that owns the env (a dex-scale rollout worker calls `from_env` on its own
    env; the env-info wire carries the extras to the learner, which builds no transform) and
    records it under `extras["image_letterbox_rows"]`; `assembly` hands `VisionObsTransform`
    the frame rows of its vision keys (`frame_rows_from_letterbox`): blur clamps at the frame
    edge (the Warp kernel clamps; the CPU fallback zero-pads, which at a black band is the same
    picture), the colour statistics see the frame alone, the bands stay black, and the key's
    `mask_<x>` stays at the render height and must match the frame rows — a mismatch raises
    naming the key. Keys without an entry are whole images and take the unchanged path.
  - `assembly` validates the block before any network is built and on every path — the dex_scale
    learner (`build_teacher=False`) rejects a bad block exactly like its rollout workers do — and
    builds the transform only when at least one part is enabled. There is no flat `algo_cfg.image_aug`
    switch on any algorithm: `TrainingRunConfig` rejects the key at construction like any unknown key,
    overrides included; off is each part's `enabled: false`.
  binds: `src/dex_rl/utils/image_augmentation.py`, `src/dex_rl/__init__.py`, `src/dex_rl/core/rollout_policy.py`, `src/dex_rl/utils/env.py`

- **Foveated PPO trains the motor action by PPO and the gaze by cloning.** `foveated_ppo` is PPO on a `[motor | gaze]` action whose head scores the motor dims alone, with the gaze's mean regressed onto the env's teacher label and its scale onto a stated one, because a gaze cloned toward a narrow teacher distribution would dominate the likelihood ratio and the policy gradient would train the look instead of the reach.
  `src/dex_rl/algos/foveated_ppo/`: `FoveatedPPO(PPO)`, registered in the `ppo` config family,
  adds one config key, `algo_cfg.gaze_bc: {weight, scale}` (both required, no other key), and
  one loss, `GazeBCLoss`: the Euclidean distance of the executed gaze's mean to the label
  plus the smooth-L1 gap of its scale to `gaze_bc.scale`, averaged over the gaze dims, over
  the samples whose label is valid, pooled across ranks; a micro-batch divides by its whole
  minibatch's count of them (`Loss.whole_minibatch`). The action head must be a
  `MotorGazeGaussianActionHeadBlock`
  (`gaze_action_dim` trailing dims; diagonal sigma, no squash, and a trained sigma:
  `sigma_mode: fixed` is refused, since the gaze's scale could not follow `gaze_bc.scale`),
  whose `log_prob`, `entropy` and KL sum the motor dims alone, so PPO's surrogate, entropy
  bonus and KL threshold are the motor's. The shared KL asks the head only under a
  valid-controls mask, which a decision of one control does not carry, so
  `FoveatedPPO._compute_kl` asks the head for that decision itself. The gaze rows of its mean layer start at zero, so the untrained gaze holds still;
  a network-level `weight_init` re-initialises them with the rest of the layer. A decision of several controls moves the gaze once, with its first control: the
  head zeroes the later controls' gaze in `action` and `mode` and must wire `mode` to the
  bus key `mode` in `predict_outputs`, which a deterministic rollout executes, and the loss reads the first control's parameters
  (`executed_gaze_params`).
  The label is the env's, per step, in `info["aux_info"]`: `gaze_teacher_action`
  (num_envs, gaze_action_dim) and `gaze_teacher_valid` (num_envs, 1); a label that is not
  valid gives neither loss nor gradient, whatever it holds. An info describes the
  state the next decision is taken in, so `GazeTeacherRolloutPolicy` keeps it at
  `observe_step` and writes it with that decision's record; a collector that passes no info
  is refused. The rollout policy is the stock PPO one rebuilt with its discount and decision
  geometry, so a host that collects in another process assembles it through
  `assemble_foveated_rollout_policy`. The rebuild carries no observation transform, so a
  non-empty `algo_cfg.vision_obs_keys` is refused.
  binds: `src/dex_rl/algos/foveated_ppo/`, `src/dex_rl/nn/blocks/action_heads/motor_gaze_gaussian.py`, `configs/blocks/action_heads/motor_gaze_gaussian.yaml`, `tests/test_foveated_ppo.py`

- **A run's instructions are a table of frozen token features.** A policy reads its instruction as the row of a table that a frozen text encoder filled once and a cache keeps, addressed by a binary code in the observation, because a finite vocabulary needs no language model in the training loop and a row index stored per step does not grow with the instruction's length.
  `src/dex_rl/nn/text/instruction_table.py` encodes a vocabulary once
  (`load_instruction_tokens`), keeps the token positions some instruction fills, in bfloat16,
  and caches the table under a key of the instructions, the encoder checkpoint, its pinned
  revision, `max_tokens` and the table recipe; a file lock makes the ranks of a distributed
  run encode it once. `InstructionTokensBlock` holds the table as buffers, projects it to
  `width` (the projection is its only trained part) and gives each sample its row. The
  observation carries the row as `INSTRUCTION_CODE_BITS` binary digits, each 0.0 or 1.0,
  since a policy's observations are clipped to a few units, which a row written as one number
  would not survive. The digits must reach the block exactly as the env wrote them:
  `decode_instruction_code` reads each by its side of a half, and a digit set in most rows
  whitens to below it and reads as another row. So the code is never normalized: the block
  declares its `code` input in `unnormalized_inputs`, and `ComposedPolicy.set_obs_normalizer`,
  through which an algorithm's construction, a rollout policy's assembly and a checkpoint's
  load all attach the policy's observation normalizer, refuses one that tracks the
  observation key wired to such an input, naming the block, the key and
  `normalization.obs.ignore_keys`. Such an input must be wired to an observation key
  itself: behind a block that copies the observation to another bus key, the refusal would
  not see the key the normalizer tracks.
  The encoder is the Cosmos 3 Edge text backbone (`src/dex_rl/nn/text/cosmos_edge.py`,
  loaded without the checkpoint's vision and generation weights); `transformers`,
  `accelerate` and `filelock` are the `language` extra: `transformers` is imported only when
  a table is encoded, with `accelerate`, which its load onto the encoding device needs, and
  `filelock` whenever one is loaded, so a cached table needs `filelock` alone and every other
  dex-rl path none of them.
  The vocabulary reaches dex-rl as a file: `instructions_path` names a JSON list of strings
  by `pkg:<package>/<relpath>` or an absolute path, so the consumer that owns the task's
  instructions checks the list in and dex-rl imports nothing of it. The block saves the
  vocabulary's digest (`vocabulary_id`) with its features and refuses a checkpoint of
  another vocabulary, and one that holds `features` or `padding` without the digest, which
  a block's non-strict `checkpoint:` load would otherwise serve as this vocabulary's rows;
  an env states the digest of the vocabulary its indices count under
  `instruction_vocabulary_digest`, int64 (num_envs, 1), in its first step info, and
  `RolloutPolicy.observe_step` refuses a mismatch in any env's row whatever algorithm
  collects; a DAgger rollout policy hands the info to its teacher's rollout policy too, and
  `EvaluationRunner.run` checks its reset's info the same way (`check_env_stated`), so
  evaluation and play are refused as collection is. `dex_rl.core`
  names no block, so the block declares the pairing (`env_stated_buffers`, the aux key and
  the buffer that must equal it, opt-in as `record_outputs` is), `ComposedPolicy` resolves it
  at construction (`env_stated_values`, refusing two blocks that declare one key) and the
  rollout policy checks whatever keys its policy gives it. The digest is a 63-bit integer,
  which a float does not carry, so another dtype or shape is refused by name before the
  value is compared, and so is an info without the key or no info at all: an env that does
  not say which vocabulary it counts cannot be checked.
  binds: `src/dex_rl/nn/text/`, `src/dex_rl/nn/blocks/encoders/instruction_tokens.py`, `configs/blocks/encoders/instruction_tokens.yaml`, `tests/test_instruction_table.py`, `src/dex_rl/models/policies/composed.py`, `src/dex_rl/core/rollout_policy.py`, `src/dex_rl/utils/evaluation.py`

- **Image and instruction tokens attend across modalities only.** `VisionLanguageFusionBlock` lets an image token attend to the instruction's tokens and a summary token, never to another image token, and likewise for the instruction, because the image encoder has already related the image tokens to each other and the fusion's work is what the instruction says about each.
  `src/dex_rl/nn/blocks/fusion/vision_language.py`: image tokens (B, [T,] N, vision_dim)
  are projected to `width` and given a learned position each; with the instruction's tokens
  (already at `width`) and one summary token they pass `blocks` pre-norm attention layers
  under the mask of `cross_modal_attention`, in which the summary reads and is read by
  everything and padding is read by nothing. The embedding is the summary followed by
  `spatial_channels` channels of every fused image token, so where a thing is in the image
  survives to the policy: `width + num_tokens * spatial_channels` wide.
  binds: `src/dex_rl/nn/blocks/fusion/vision_language.py`, `configs/blocks/fusion/vision_language_fusion.yaml`, `tests/test_vision_language_fusion.py`

## Off-policy family (SAC / TD3)

- **Pre-tanh regularization uses one actor forward.** `algo_cfg.pre_tanh_penalty` regularizes TD3's raw mean from its scored actor rows, because a saturated tanh blocks the ordinary policy gradient.
  The block uses `{enabled, type: bound|l2, coef, soft_bound}`; absent/null or `enabled: false` leaves
  the actor objective unchanged. Enabled penalties require TD3 and a Gaussian
  `squash: truncated`, `tanh_loc: true` head, because its action gradient can vanish at
  exact tanh saturation while its raw mean still has a usable derivative. `bound` requires
  a finite positive `soft_bound`, in raw mean units; `l2` refuses it. Both require a finite
  positive `coef`. Unknown keys raise; the superseded `raw_mean_bounds` spelling raises
  naming the replacement rather than silently disabling the penalty.
  Choose `soft_bound` below tanh saturation in the actor step's dtype: measured zero-gradient
  onsets are roughly 9.1 (fp32), 4.6 (fp16) and 3.5 (bf16). A bound above saturation leaves
  a band where both gradients are zero; these kernel-dependent measurements are guidance,
  not portable validation cutoffs. The parser owns schema validation; the algorithm checks
  objective/head compatibility and refuses an enabled penalty omitted by a subclass's
  `register_losses` override during construction, before any update.
  `PreTanhPenalty` consumes `pre_tanh_loc` from the same actor forward as the Q objective,
  sums across action dimensions and averages over scored rows. Recurrent burn-in and
  bootstrap-tail rows are excluded by the existing actor context. The registry applies
  `coef` once. The loss and diagnostics compute in fp32 to avoid low-precision square
  overflow and accumulation error. Its unweighted scalar is `Loss/pre_tanh_penalty`, and
  its detached device diagnostics map to `Train/pre_tanh_abs_mean` and `Train/pre_tanh_absmax`.
  Both diagnostics are averaged over the update's actor steps on the reporting rank:
  `pre_tanh_absmax` is the mean of batch maxima, not the update-wide maximum. Disabled runs
  register no term and compute no extra diagnostics. Task owners choose the coefficient
  and bound in their recipes; the library enables no shipped task by default.
  binds: `src/dex_rl/algos/off_policy/config.py`, `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/algos/losses/policy.py`, `src/dex_rl/utils/logger.py`, `tests/test_td3_pre_tanh_penalty.py`

- **One algorithm, two registered names.** `OffPolicy` is registered as `sac` and `td3`, `algo_cfg.policy_loss` selects the actor objective and `--algorithm` never falls back to the PPO YAML, because an off-policy run must never silently load an on-policy config.
  **One algorithm, two registered names.** `OffPolicy` is registered under both
  `sac` and `td3`; `algo_cfg.policy_loss` selects the actor objective and the
  assembler raises when `--algorithm` disagrees with it. `--algorithm <name>`
  resolves `dex_rl_<name>_entry_point_cfg` with **no fallback to the PPO YAML** —
  an off-policy run must never silently load an on-policy config that parses.
  binds: `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/algos/registry.py`

- **SAC and TD3 differ only in config.** Actor objective, target-action source and temperature presence are config, the other knobs orthogonal, because target smoothing and ensemble reduction are not tied to either algorithm.
  **SAC and TD3 differ only in config.** Actor objective (`SACActorLoss` vs
  `TD3ActorLoss`), target-action source (`target.policy_source: live|lagged`), and
  whether a temperature exists (`entropy.enabled`). The remaining knobs stay
  orthogonal so target smoothing can be tried under SAC and the ensemble reduction
  is not tied to either algorithm.
  binds: `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/algos/off_policy/config.py`, `src/dex_rl/algos/losses/policy.py`

- **Exploration works off-policy too.** `algo_cfg.exploration` takes the same block off-policy, scored per gradient step into the TD target's reward, because one module slot serves both families.
  **`algo_cfg.exploration` works here too** — the same type-dispatched block PPO
  takes, scored per gradient step into the TD target's reward; see *Exploration*
  below for the off-policy contract and the shipped configs: `configs/ant/dex_rl_sac_rnd_cfg.yaml`
  (its header carries the 2026-09-05 screen, SAC +751 ± 143 on ant at weight 10). The null
  screens of the ant campaign (TD3 on ant at weights 1 and 10; both algorithms on the FF
  shadow hand at 0.1 and 1) are recorded in `docs/TODO.md`, not shipped as configs.
  binds: `src/dex_rl/algos/off_policy/algo.py`, `configs/ant/dex_rl_sac_rnd_cfg.yaml`

- **One SlotBuffer serves every algorithm.** `SlotBuffer` stores every algorithm's data and `buffer.window_mode` selects its window layout, because a second buffer hierarchy per host or mode would fork the slot semantics.
  **One `SlotBuffer` serves every algorithm; `buffer.window_mode` selects its window layout.**
  `default` draws inside a slot, `logical` links contiguous fragments, and `trailing`
  adds only the algorithm's `TensorSpec.trailing_steps` fields. Omission remains
  `default`; every shipped SAC/TD3 config selects `logical`, which keeps the horizon,
  warmup and capacity its operating point was measured with on the per-step ring
  (`tests/test_window_mode.py` pins all twelve). The feed-forward Ant and Shadow Hand FF
  directories keep `_trailing_cfg.yaml` variants that inherit their base settings, so
  mode comparisons preserve horizon, capacity and UTD.
  Dex-scale reads the same YAML mode after its existing `task_args`/CLI overrides;
  use `task_args["buffer.window_mode"]` to change it. Its `PerNode` block owns
  distributed capacity/read settings and rejects a second `window_mode` setting.
  Shared `buffer_<algorithm>.yaml` includes keep capacity/read settings in one place
  because the YAML include loader replaces nested mappings instead of deep-merging.
  Runnable-config corpus tests discover `configs/*/dex_rl_*.yaml`; buffer includes
  are validated through those resolved configs, not loaded as standalone runs.
  Historical reward measurements do not validate the new sample population.
  `ReplayRules` names retention/flow control; `policy` is the learned control policy.
  The implementation moved from `buffers/slots.py` to `buffers/slot_buffer.py`.
  Shared TensorSpec, slot-table and logical-index semantics belong here; dex-scale
  owns IPC, locking and CUDA completion. See [replay window modes](replay_windows.md)
  for coverage, memory costs and limits. `SlotTable` owns claim selection, sampling,
  accounting, priority updates and reset. Its mutation methods update the logical
  index after the physical columns; hosts must not pair mutations with separate
  index notifications. `index_logical` binds that index to the table. Dex-scale's
  `SharedGPUStorage` owns IPC and writes; `SharedSlotBuffer` owns learner reads,
  including the `acquire_horizons()` context used by downstream projects. Local
  `SlotBuffer` combines collection and reads on one thread. The shared host keeps
  leases until CUDA completion because another process may overwrite the source;
  local default/trailing draws need no cross-process leases. Logical storage keeps
  one descriptor per allocation block and rings of references for each incarnation
  and environment group.
  Writers may claim multiples of the base block; changing their batch geometry
  starts fresh streams. Logical retention owns recycling via
  `claimable_fragment(replay, blocks)`; the physical table enforces leases and
  state transitions. `UniformWindows` updates affected block candidates from a
  shared journal and filters leases at draw time. CPU Torch metadata stays under
  the allocator lock; payload gathers stay on the configured device.
  Initialization/reset/journal overflow are O(block count), not O(env slots).
  Fresh-row queries use those same block descriptors. A logical draw uploads starts,
  anchors and one address row per anchor (`LogicalDraw.device_tables`); a gather over
  the drawn anchors indexes that table by row, and a host that resolves arbitrary
  anchor selections by `torch.searchsorted` takes the sorted unique table lazily
  (`unique_tables` / `device_addresses`). Full `rows`/`columns` coordinates are lazy
  diagnostics, not part of training preparation. A draw validates its candidates
  against the shared block descriptors (state and claim per touched block), which
  every table mutation stamps in the same lock; it does not reread per-slot columns.
  Lease increments/decrements use CPU Torch `index_add_` over the existing slot
  columns, preserving duplicate counts and shared memory visibility; a release
  validates by undoing its own negative add rather than sorting the slots first.
  Hosts still serialize these writes and release after CUDA completion; a Torch
  view does not supply synchronization.
  Window modes compose the index and TensorSpec declarations; they do not create
  a second hierarchy of physical buffer subclasses per host.
  Sequential writer detach/reattach supports 1/2/4-block claims without recreating
  storage or the learner. Complete GPU writes and abandon unfinished claims before
  closing the old client. A fresh client starts a new incarnation; this does not
  fence writes from an overlapping old client or provide scheduler migration.
  Custom sampling plugins still require full eligible metadata; heavy lease
  contention uses a bounded-memory streaming pass without holding partial leases.
  binds: `src/dex_rl/buffers/slot_buffer.py`, `src/dex_rl/buffers/logical_windows.py`, `docs/replay_windows.md`, `src/dex_rl/buffers/slot_table.py`, `src/dex_rl/buffers/sampling.py`

- **Local retained buffers index block summaries.** `SlotBlockIndex` derives block summaries from the slot-table columns so queries do not scan every env slot, because retained replay at Isaac scale must not pay a per-slot scan.
  **Local retained default/trailing buffers index block summaries.**
  `buffers/slot_index.py::SlotBlockIndex` derives status counts, drawable counts and
  read flags from the authoritative slot-table columns. SlotTable mutations refresh
  affected blocks, including partial frees and repeated leases; queries do not scan
  every environment slot. Uniform slot selection maps NumPy RNG tickets through
  block counts in physical order, preserving its distribution and per-slot accounting.
  Custom samplers, including subclasses overriding `UniformWindows.select`, retain
  the full metadata interface. Summaries use CPU Torch to avoid CUDA synchronization;
  payloads stay on the configured device. This is a local mechanism, with no config
  knob or shared-memory schema change. `SlotTable.over` refuses a private index because
  other processes can mutate its columns. Logical buffers keep their existing index;
  non-retaining on-policy buffers do not allocate this summary.
  Default/trailing slot columns use a pinned asynchronous upload on CUDA. Row starts
  come from `ReplaySampler.window_starts` on the payload device. The local buffer
  creates a private Torch generator on its first window draw, separate from the
  policy's RNG and the NumPy slot-selection stream; whole-horizon reads do not
  initialize it. The new row generator changes exact same-seed replay batches
  relative to the previous NumPy row draws. CPU accounting retains the selected
  slot IDs and needs no GPU index readback.
  binds: `src/dex_rl/buffers/slot_index.py`, `src/dex_rl/buffers/slot_table.py`, `src/dex_rl/buffers/sampling.py`

- **Standalone flow must not gate either side.** The local buffer rejects learner gates and writer backpressure, because collection and learning share one thread, so waiting cannot progress.
  **Standalone flow must not gate either side.** `SlotBuffer.check_composition`
  rejects learner gates and writer backpressure, including gated sampling plugins:
  collection and learning share one thread, so waiting cannot make progress.
  Use `NoFlowControl` locally. Concurrent hosts also validate ReplayRatio's seed
  against intake and delayed publication before allowing collection.
  binds: `src/dex_rl/buffers/slot_buffer.py`

- **Default windows stay within slots.** In default mode a draw picks slots and a row start inside each slot, and the critic step reduces the drawn rows, because the reduction then records and compiles with the update.
  **Default windows stay within slots.**
  A slot is one env's horizon of `T` steps; storage is `[T, S, *]` with `S = capacity_slots`,
  and a round (one horizon from every env) is claimed, filled and completed as an aligned block
  by the same `begin_rollout` / `add_timestep` / `end_rollout` path `LocalCollector` drives for
  PPO. `algos/off_policy/replay.py::draw_nstep` calls the generic
  `Buffer.draw_anchors(strategy, count, span=span)` and `gather` operations. In default mode
  the sampler picks slots over the CPU `SlotView`, then its `window_starts` hook
  chooses `t0` on the payload device within `t0 + span <= T`. The default is uniform
  on the stride grid. The draw returns rows, not targets: the reward (and a stored log-probability
  when asked for) over the `n_step` window as `(B, n_step)`, every other field at the anchor row,
  the bootstrap observation, and the window's boundary as the draw found it (`window_steps` = `K`,
  `window_terminated`) — searched once, by `nstep_window_boundary`, because picking the bootstrap
  row (`bootstrap_offset`) needs it, and handed on so the reduction does not search it again (a
  second search cost 14 kernels and ~0.07 ms of device time on the recorded shadow-hand step,
  which is GPU-bound). The algorithm's critic step reduces them (`OffPolicy.reduce_windows`, its
  first act, compiled like an optimizer step's forward under `compile_mode`: the reward transform,
  then the discounting, the bootstrap mask, the stored entropy correction; a sequence draw is the
  whole span, so its sub-windows' boundaries and `bootstrap_index` are found there), so under
  `cuda_graph` the reduction is recorded and replays with the update — as PPO computes its
  advantages in the update, not in the buffer.
  With no declared per-slot boundary observation, `span = n_step + 1`; the final
  `n_step` rows cannot be anchors, although they can provide context. A declared
  `terminal_<key>` for every bootstrap key recovers one additional anchor. This is an
  eligibility limit, not a guarantee that every eligible row gets sampled.
  `draw_sequences` supplies the snapshot stride and requests
  `burn_in + seq_length + n_step` rows. Logical mode may cross linked slots; neither
  algorithm helper resolves physical addresses. Both finish the draw with `end_draw()`
  in `finally`, leaving CUDA lease timing to the host. Intake is measured in slots;
  `min_complete_slots × T >= span` is a structural check, not sufficient proof that
  context exists or that a concurrent host can finish intake.
  binds: `src/dex_rl/algos/off_policy/replay.py`, `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/utils/returns.py`, `src/dex_rl/core/buffer.py`

- **Timeouts bootstrap off the pre-timeout observation.** `truncation_bootstrap: pre_timeout` bootstraps a truncation from `obs[t]`, and `terminal_obs` reads the env's `final_obs`; `terminated` and `truncated` stay separate, because Isaac Lab resets before computing the observation, so the true successor does not exist.
  **Timeouts bootstrap off the pre-timeout observation.** Isaac Lab resets before
  computing obs (`manager_based_rl_env.py`: `_reset_idx` then
  `observation_manager.compute`), so the true `s_{t+1}` at a truncation does not
  exist. `bootstrap_offset` (the draw's row choice) resolves `next_obs := obs[t]` there and
  `compute_n_step_rewards` keeps the bootstrap mask at 1 — the off-policy analogue of PPO's
  `reward + γ·V(s_t)·truncated` GAE correction. That is
  `algo_cfg.truncation_bootstrap: pre_timeout`, the default. An env that does report
  the observation a finished episode ended on, in `info["final_obs"]`, can opt into
  `terminal_obs`: the algorithm declares the per-step field `final_<key>` for every policy
  obs key (named after its `info["final_obs"]` source; `terminal_<key>` is the per-slot
  boundary row of the `terminal_value` / `terminal_done` family, see below), the env wrapper
  produces it under `info["fields"]` and the collector forwards it by declared name from that
  namespace alone -- the framework's pattern for a per-step field, as `aux_<k>` from
  `info["aux_info"]`; a top-level info tensor named like a ring column (`obs`, `reward`) is
  telemetry, never a write. `TrainingEnv(final_keys=...)` takes the key list at construction
  (`final_keys_from_declarations(algo.buffer.timestep_keys)` in `scripts/train.py`, derived from
  the declarations the way `passthrough_keys` derives from the exploration block), or once before
  the first step through `set_final_keys` for a host that learns the declarations after building
  the wrapper; empty list, zero work. Non-empty, `step()` emits `info["fields"]["final_<key>"]`: the observation each
  transition led to -- the env's `info["final_obs"]` report (which the env gives in its raw
  observation layout and the wrapper puts through the same policy split and `clip_obs` as the
  step's observation) on every finished env's row, `terminated | truncated`, as the env defines `final_obs`, so the field has one meaning; the step's own successor elsewhere. Only
  truncated rows' targets read it. Isaac Lab 3 (`DirectRLEnv` / `ManagerBasedRLEnv`, and
  dex on them) reports `final_obs` only under `cfg.compute_final_obs=True` -- default
  False in both env cfgs, and nothing in dex, dex-scale or dex-rl sets it, so an IL3 task
  under `terminal_obs` needs that flag -- computes it on the steps where some env finished and
  never clears `extras`, so the key is absent until the first reset and then present, stale
  between resets. Absence means no env has finished yet and the successor is emitted; a stale
  value is harmless because only finished rows take it. A report that lacks a policy key or lost
  its env dim fails at that step; a truncation on a step whose info lacked `final_obs` -- an env
  that never reports it, or one that reports it on termination steps only -- is recorded on the
  device and fails at the end of that rollout (`TrainingEnv.check_final_obs_reported`, which
  `LocalCollector` calls once per rollout: one host read, naming whether the key was ever seen).
  Under `window_mode: trailing` `final_<key>` carries `n_step - 1` trailing rows like the other
  per-step transition fields, since a truncated window may read it past the slot end. The mode is
  refused at both external-collection seams (`OffPolicy.validate_external_collection`,
  `assemble_off_policy_rollout_policy`): dex-scale's rollout worker gets its `TrainingEnv` from
  `create_isaac_env` but never hands it the declared `final_keys`, and its fill path forwards record
  extras, `aux_<k>` and dummy-step-discovered `info_<k>` scalars -- none by declared name -- so
  `final_<key>` would neither be emitted nor forwarded and every truncated target would bootstrap
  from an all-zero column. `bootstrap_offset` keeps the offset at `K` for a
  truncated window and reports the window as `ended_truncated`, and the flat
  draw reads that window's `next_<key>` from `final_<key>` — the discount stays 1
  through the time limit and the target comes from the true last observation, nothing
  re-counted: the semantics of a replay that never marks time limits. The extra field is a
  full-size per-step tensor per policy obs key, so the ring's policy-observation storage roughly
  doubles (2.0x measured on an image buffer) — size `replay_capacity` accordingly. Flat
  (non-recurrent) sampler only, and policy obs keys only — a critic-only key has no
  terminal counterpart and raises at construction. `terminated` and `truncated` are
  stored as **separate** buffer fields: one ends the value, the other only ends the
  trajectory.
  binds: `src/dex_rl/algos/off_policy/replay.py`, `src/dex_rl/utils/env.py`, `src/dex_rl/collectors/local.py`, `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/algos/off_policy/assembly.py`, `src/dex_rl/utils/returns.py`

- **A Q network needs no new block type.** A Q network is `ConcatBlock(obs, action)` into an encoder and a value head, wrapped by `QCritic`, because existing blocks already express it.
  **A Q network needs no new block type.** `ConcatBlock(obs…, action)` →
  encoder → `LinearValueHeadBlock` writing `value`. `QCritic` is the wrapper (like
  `Critic`): N independently-initialized graphs from one config, their
  Polyak targets, one optimizer, one obs normalizer. `q_critic.obs_specs` names the
  buffer fields it reads — the policy's own obs keys for a symmetric critic (no
  extra storage) or `critic_obs` for an asymmetric one.

  `QCritic` is a stop-gap beside `BlockGraph`, admitted only because a graph cannot
  express an ensemble yet. It stays isolated, and once `neural_blocks`
  expresses ensembles as a general extension point it retires; that it still exists does
  not mean the condition was met.
  binds: `src/dex_rl/models/critics/q_critic.py`

- **Each loss owns its own arithmetic.** `QValueLoss` builds the TD target from the window's parts and reports `q_target_mean`, because the critic objective is defined where the actor objectives are.
  **Each loss owns its own arithmetic.** `QValueLoss` builds the TD target from the
  window's parts (`next_q_values`, `nstep_reward`, `discount`, `bootstrap_mask`) rather
  than being handed a finished one, so the critic objective is defined in the same place
  as `SACActorLoss`'s and `TD3ActorLoss`'s. SAC and TD3 then differ by whether `alpha`
  and `next_log_prob` reach the context at all — the registry skips `consumes` keys that
  are absent, so no flag is needed. `compute_q_target` stays a module function beside the
  loss so that it and `project_categorical_target` read as the same operation at two levels
  of detail, not because anything else evaluates it: the loss **reports** `q_target_mean`
  through the metrics channel (see *Loss metrics*), and `compute_training_diagnostics` is
  down to `q_mean` alone. Rebuilding the C51 projection there to read its mean cost 9.7% of
  an ant C51 step at 8192 and put a second call site outside the autocast region — which is
  what `test_the_projection_runs_once_per_gradient_step` now pins.
  binds: `src/dex_rl/algos/losses/critic.py`

- **The two halves of the target sit with their consumers.** `compute_n_step_rewards` reduces the reward window in the critic step and the Q loss applies the bootstrap, because the bootstrap row is the draw's question and the bootstrap itself the loss's.
  **The two halves of the target sit with their consumers, not together.**
  `compute_n_step_rewards` reduces a reward window and is called by the algorithm's
  critic step (`OffPolicy.reduce_windows`); the bootstrap is applied by the Q loss. That is
  why it returns parts (`nstep_reward`, `discount`, `bootstrap_mask`, `step_weights`)
  and is named for rewards rather than returns — an n-step *return* includes the
  bootstrap, and this deliberately stops short of it. Which row the bootstrap observation is
  read from is the replay draw's question, answered before the rows are gathered
  (`nstep_window_boundary`, then `bootstrap_offset`), and the boundary travels with the batch
  so the reduction reads `K` and the termination flag instead of searching the flags again;
  the reduction itself is the same under both `truncation_bootstrap` modes. PPO's `compute_gae`
  fuses the two because the algorithm already has the collected values when it calls the function.
  binds: `src/dex_rl/utils/returns.py`, `src/dex_rl/algos/off_policy/algo.py`

- **policy_q_values goes through the bare graphs.** `QCritic.policy_q_values` runs the bare member graphs and trunk with detached parameter aliases, because routing the actor's Q through DDP-wrapped critics arms their reducers twice.
  **`QCritic.policy_q_values` goes through the bare graphs, not `self.nets`, with their parameters
  detached.** The actor's gradient reaches `∂Q/∂a` through the critic weights; routing it through the
  DDP-wrapped nets would arm the critics' reducers a second time inside one iteration. The call runs
  every member graph and the ensemble trunk (`q_critic.trunk`) through `_DetachedForward` --
  `torch.func.functional_call` over the parameters' detached aliases: the same storage, so the live
  weights are read, and no autograd identity, so the backward computes the input gradients alone. The
  actor step therefore writes no critic or trunk weight gradient and saves no activation for one
  (before, it computed the full set only for the next critic step's `zero_grad` to discard it --
  several percent of a wide ensemble's gradient step), while the Q values and `∂Q/∂a` stay bitwise
  what the undetached forward gives (pinned for feed-forward, recurrent and trunk critics in
  `tests/test_q_critic.py` and `tests/test_q_critic_trunk.py`). It is a call, not a context manager,
  because Dynamo inlines `functional_call` and breaks a compiled forward at a `contextlib`
  `__enter__`. The actor-side shared trunk (`q_critic.shared_trunk`, `detach: false`) is unaffected:
  its embedding reaches the critic as a bus input, and an input gradient is exactly what the detached
  forward still computes.
  binds: `src/dex_rl/models/critics/q_critic.py`

- **Off-policy obs statistics advance over fresh rows.** `_advance_normalizer_stats` advances over newly published transitions through `read_since`, because replayed batches would count rows repeatedly.
  **Obs statistics advance over fresh rows, not replayed batches.**
  `_advance_normalizer_stats` calls the core `Buffer.read_since(cursor, keys)`
  contract and advances its cursor after processing newly published, surviving
  nominal transitions. Claims, replay draws and trailing context do not count as
  fresh observations. `SlotTable.complete()` records publication ordinals in
  `PublicationIndex`; both hosts share selection semantics, while dex-scale
  leases sources under its lock until GPU copies finish. Publication clocks
  survive clear; cursors belong to one storage lifetime and are not restored onto
  new storage. Window consumers allocate `16 * capacity_slots + 8` CPU bytes for
  per-slot ordinals and a capacity-sized journal. Ordinary reads visit new entries;
  overflow recovers surviving rows with a slot-range scan. Private gathers can
  still allocate all unseen retained payloads. See
  [publication progress](replay_windows.md#observation-normalizer-progress).
  All normalizers stay in `eval()` everywhere else.
  binds: `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/buffers/publication_index.py`, `src/dex_rl/core/buffer.py`, `src/dex_rl/buffers/slot_table.py`

- **log_alpha belongs to no module.** The temperature is its own optimizer step whose gradient is all-reduced by hand and never clipped, because DDP cannot sync a parameter no module owns.
  **`log_alpha` belongs to no module, so DDP cannot sync it.** The temperature is its own update
  (`build_temperature_context`, `@optimizer_step("temperature", allreduce_grads=True, clip=False)`):
  its gradient is averaged across ranks by hand between the backward and the step — without it every
  rank tunes its own α under one shared policy — it is never clipped, and `alpha_max` caps the
  parameter after the step.
  binds: `src/dex_rl/algos/off_policy/algo.py`

- **Off-policy actors must be squashed and match the env clip.** Off-policy actors use `squash: tanh` or `squash: truncated` and `action_bounds` resolve from `clip_actions`, because a wider box would store actions the env never executed.
  **Off-policy actors must be squashed and match the env clip.** `squash: tanh`
  (SAC) or `squash: truncated` + `tanh_loc` (TD3) — construction raises on
  `squash: none`. `action_bounds: ???` is filled from `±clip_actions` in
  `resolve_env_info`, and an explicit box wider than `clip_actions` raises:
  `TrainingEnv` clamps on the way into the sim, so a wider actor box would store
  actions the environment never executed.

  A squashed head keeps `loc` / `scale` the base Gaussian's, so the KL and DAgger
  round-trip unchanged, and wires its bounded deterministic action as `mode`
  (`_require_mode_output`): deterministic deployment reads `mode`, never the pre-squash
  mean. The tanh head's entropy is a one-sample reparameterized estimate on the
  distribution's own `entropy()` with the sample kept attached -- a detached sample gives
  a zero-mean bonus gradient -- and the head calls `dist.entropy()` uniformly, so a scored
  stored action never reaches it. The truncated distribution has its own entropy; the
  tanh estimate is not a rule for every squash.
  binds: `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/config.py`, `src/dex_rl/nn/blocks/action_heads/gaussian.py`, `src/dex_rl/utils/distributions.py`

- **squash truncated has two samplers.** `sampling_mode: icdf | clamp` is required and preset-sourced, and `clamp` is refused wherever the density feeds a loss, because clamp's point masses make its density wrong.
  **`squash: truncated` has two samplers, `sampling_mode: icdf | clamp`.** The field is
  required and preset-sourced like `sigma_mode` (`configs/blocks/action_heads/gaussian.yaml`
  is the single source of the canonical `icdf`; `_migrate_snapshot_blocks` fills it into
  pre-preset snapshots). `icdf` is the renormalized truncated normal: the mass that would
  fall outside the box is spread back over the interior and no draw lands on a bound. Its
  renormalization statistics (the erf chain) are computed on first use, so a `clamp`
  forward — whose sampler, density, entropy and mode never read them — does not pay for
  them. `clamp` is mean +
  noise hard-clamped onto the box with a straight-through gradient, so the outside mass
  piles up on the bounds and the law has point masses; its `log_prob` / `entropy` are
  the pre-clamp Gaussian's and the truncated KL raises on it. `clamp` is therefore
  rejected at construction wherever the density feeds a loss — SAC (`OffPolicy`), PPO,
  DAgger — and needs a box wider than `2·CLAMP_MARGIN` on every dim, which the head
  checks once (the distribution is rebuilt every forward, so it does not). TD3's
  `actor_action: sample` evaluates the actor loss at a fresh draw around the head's `loc` (the
  mode under `tanh_loc`, the raw mean otherwise) with the **critic target's** smoothing noise (`target.action_noise` std and clip), taken
  through the head's own sampler (`TruncatedGaussian.with_noise`, so it follows
  `sampling_mode`) — never the head's exploration draw, whose σ and `noise_clip`
  govern acting only. It requires `target.action_noise` with `std > 0` and `squash: truncated`.
  binds: `src/dex_rl/utils/distributions.py`, `src/dex_rl/nn/blocks/action_heads/gaussian.py`, `src/dex_rl/utils/checkpoint.py`, `src/dex_rl/algos/off_policy/algo.py`

- **warmup_actions picks who acts while the ring fills.** `algo_cfg.warmup_actions: uniform` executes uniform draws until the first gradient step, single-process only, because the first gradient steps should see the whole action box.
  **`algo_cfg.warmup_actions: policy | uniform` picks who acts while the ring fills.**
  `policy` (the default) executes the untrained actor's own draws from the first step.
  `uniform` executes uniform draws over the action bounds until the first gradient step
  (`OffPolicy.warming_up` is `_grad_steps == 0`, read by the rollout policy every step), so the
  first gradient steps see the whole action box rather than the narrow tube around the
  untrained actor's mode. The predicate is deliberately not the rank-local
  `Buffer.ready_to_draw()`: `update()` gates the gradient step on the MIN consensus of
  readiness across ranks, so `_grad_steps` advances on every rank together and the phase
  ends on every rank together — a rank whose shard fills first keeps drawing uniformly
  instead of feeding its ring the untrained actor's draws until consensus; single-process
  this costs at most one collection round of uniform draws after the ring is ready. The
  phase ends for good at that step: the ring is not checkpointed, so a resumed run refills
  it from empty, and the trained actor does the refilling (`_grad_steps` restores — the same
  "resume past the phase skips it" as `policy_update_after`). `uniform` is rejected at
  `OffPolicy.setup` together with `init_policy_ckpt`: a warm-started actor replaced by uniform
  draws for the whole fill is the opposite of a warm start. The actor still
  runs every step — its recurrent rollout state advances as usual — and only the
  action in the record is replaced, so the ring stores the action that was executed. Two
  stored fields would describe the actor's draw instead: the record's `log_prob`, stored only
  under SAC's `entropy.n_step_correction: stored`, and the Q critics' rollout state, which
  `RolloutPolicy.act` advances with the actor's action before the replacement and which
  `recurrent.critic_state_init: stored` snapshots into the ring. Both pairings are rejected
  at construction. `uniform` is single-process only: the distributed rollout worker has
  no view of the learner's ring, so the learner refuses the mode in
  `OffPolicy.validate_external_collection` (before any worker boots a simulator) and the
  worker's seam (`assemble_off_policy_rollout_policy`) refuses it too, with the one message
  (`reject_uniform_warmup_for_external_collection`), rather than silently executing the
  actor's own draws.
  binds: `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/algos/off_policy/assembly.py`

- **Collector writes are filtered by declared keys.** The collector writes action, log-prob, value, termination fields and extras only when declared, because an actor with no value head never has `estimate_value` called.
  **Collector writes are filtered by declared keys.** `action` / `log_prob` /
  `value` / `terminated` / `truncated` and every rollout extra are written only when
  `algo_tensor_specs` declared them — the same contract observations and `aux_*`
  targets already followed. `terminal_value` is skipped entirely when undeclared,
  so an actor with no value head never has `estimate_value` called on it.
  binds: `src/dex_rl/collectors/local.py`

- **Recurrent off-policy status.** `configs/shadow_hand_lstm/` ships one wall-clock-tuned config per algorithm, because a truncated long config is not the fast config.
  > **Status: the recurrent path is tuned and wins on reward at PPO's own wall
  > clock.** `configs/shadow_hand_lstm/` ships exactly one config per algorithm,
  > both CARBS wall-clock winners confirmed at n=5: SAC **11200 ± 161 in 1.90h**
  > (168M env steps) and TD3 **10964 ± 54 in 2.19h** (206M), against PPO-LSTM's
  > 8494 ± 72 in 1.98h at 326M — +29–32% at ~PPO's hours on ~55% of its data.
  > Higher-reward retired siblings live in git history (SAC 12883 ± 116 at
  > 7.98h; TD3 11905 ± 84 at 3.05h, whose parameters the TD3 YAML carries as
  > inline `t3:` comments); a truncated long config is NOT the fast config —
  > at matched 2.19h the mid-run TD3 sibling reads 10241 ± 570 against the
  > budget-matched 10964 ± 54, because every schedule-dependent constant is
  > searched at its own budget. What got the path here, in order of measured
  > effect: window overlap (`stride` < `seq_length`), zero-init for both state
  > owners, short windows at a short collection horizon, and constants
  > re-derived at that geometry — plus the critic-size asymmetry (the
  > post-fusion trunk carries the reward; the critic LSTM width is nearly free
  > to cut). The recurrent cartpole bench numbers still predate the
  > affine-wiring fix and measure the bug; re-run them before citing them.
  binds: `configs/shadow_hand_lstm/`

- **bf16 collapses recurrent off-policy learning.** Recurrent off-policy configs run without `amp_dtype: bf16`, because bf16 destroyed the tuned recurrent critics' reward.
  **`amp_dtype: bf16` speeds the recurrent gradient step up and collapses its learning — do not enable
  it on a recurrent run.** The step-time win is real: `shared_trunk` raises on a recurrent run
  (`compile_mode` and `cuda_graph` did too until the per-step graphs landed; see the execution
  section), and bf16 measured **1.73x** on the shadow_hand_lstm C51 SAC config, 501.9 ms to 290.0 ms
  per gradient step, from raw tensor-core compute rather than any compiled region. But on the tuned
  recurrent-critic configs the reward is destroyed: paired at 163M, n=3, SAC **74 against 11510** fp32
  (total collapse to the dead-critic level) and TD3 **1015 against 4264**. The feed-forward task's
  bf16 reward-neutrality does not cross this structural boundary — same class as tau and seq_length,
  and the mechanism is not established, so do not assert one. The shipped configs run `amp: false`.

  `optimizer.fused` runs on a recurrent update but buys no time; it removes 16
  of the update's host synchronizations and nothing else.

  There is still no construction guard rejecting bf16 or `fused` on a recurrent
  run: both execute, the numbers above are measurements on these configs rather
  than an invariant of the path, and a guard would block re-testing them where
  the trade-off may differ.
  binds: `configs/shadow_hand_lstm/`, `src/dex_rl/algos/off_policy/algo.py`

- **Recurrent updates follow R2D2.** A sampled window runs a `no_grad` burn-in prefix, then `seq_length` rows with gradient, unrolled once per network family, because burn-in bounds BPTT depth and keeps poor start states from driving updates.
  **Recurrent updates follow R2D2 §3: stored state and burn-in, together.** A
  sampled window is `burn_in + seq_length + n_step` contiguous rows of one env
  column, aligned to `seq_length`. Each network family unrolls it **once**: the
  prefix runs under `no_grad` purely to produce a start state, the next
  `seq_length` rows carry the gradient, and every row's bootstrap value is read out
  of that same pass at the offset the n-step reduction chose. Keeping the prefix
  out of the graph bounds BPTT depth *and* — per R2D2 — stops inaccurate outputs
  right after a zero start from driving destructive updates. Do not substitute a
  longer window for burn-in: they tested that, and "the zero state strategy without
  burn-in, on sequences of length l + m, performed worse overall".
  binds: `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/algos/off_policy/replay.py`

- **The actor seeds from stored state.** The actor seeds windows from stored state and the critics from zeros, because no critic state is ever collected during rollout.
  **The actor seeds from stored state; the critics cannot.** The collector already
  snapshots actor state at window boundaries. The critics never run during rollout
  — nothing needs a Q value to act — so no critic state is ever collected, and they
  start every window from zeros. That is exactly R2D2's "poor start state (zero, or
  stored but stale)", and burn-in is the shared remedy. `state_init: zero` makes the
  actor behave like the critics, so the stored-vs-zero question can be measured
  rather than assumed.
  binds: `src/dex_rl/algos/off_policy/algo.py`

- **A recurrent critic takes the action after the recurrence.** A recurrent critic wires `obs -> encoder -> concat(emb, action) -> mlp -> head`, which `QCritic` enforces, because one unroll then serves both the stored and the fresh action.
  **A recurrent critic must take the action *after* the recurrence** —
  `obs → encoder → concat(emb, action) → mlp → head`, which `QCritic` enforces. Both
  recurrent off-policy references wire it this way, and it earns something: the
  state stops depending on which action is evaluated, so one unroll serves both the
  stored action of the TD loss and the policy's fresh action in the actor loss.
  binds: `src/dex_rl/models/critics/q_critic.py`

- **The action passes a hidden layer before the value.** `_validate_critic_action_path` refuses a critic whose Q is affine in the action, because a constant dQ/da collapses the policy while every metric looks healthy.
  **…and the action must still pass through a hidden layer before the value.**
  `concat(emb, action) → linear_head` makes `Q` affine in the action, so `∂Q/∂a` is
  one constant vector for *every* state, the actor loss pushes every state's action
  in the same direction, and the policy collapses to a constant. Nothing downstream
  notices — the TD loss converges, the targets are right, the gradients are live and
  no metric goes non-finite — so `OffPolicy._validate_critic_action_path` probes
  `∂Q/∂a` across random states at construction and raises when it comes back
  bitwise identical. Exact equality is the discriminator: an affine path returns the
  head's action weights bit for bit, a nonlinear one never does. The probe uses
  `torch.autograd.grad`, not `backward()`, so it leaves nothing in the critics'
  `.grad`. This is LSTM-TD3 / Ni et al. / RESeL's "current feature extraction" MLP,
  and its absence is what made the first recurrent implementation fail to learn.
  binds: `src/dex_rl/algos/off_policy/algo.py`

- **rollout_horizon is a multiple of seq_length.** The assembler rejects a recurrent config whose `rollout_horizon` is not a multiple of `seq_length`, because a mid-window state would be filed as a window start.
  **`rollout_horizon` must be a multiple of `seq_length`.** The collector marks
  window boundaries relative to the rollout; the replay ring's windows do not
  restart. When they disagree, a state from the middle of a window gets filed as
  that window's start. The ring rejects an off-boundary snapshot and the assembler
  rejects the config that would cause one.
  binds: `src/dex_rl/algos/off_policy/assembly.py`

- **Separate RNNs for the actor and each critic.** The actor and each critic have their own recurrence, because a shared encoder failed to learn in the recurrent off-policy literature.
  **Separate RNNs for the actor and each critic.** Unanimous across the recurrent
  off-policy literature; Ni et al. (2110.05038) found a shared encoder "failed to
  learn either of these tasks", the critic loss gradient dominating the actor's.
  binds: `src/dex_rl/models/critics/q_critic.py`

- **A distributional critic works on the recurrent path.** `project_categorical_target` folds leading dimensions and the recurrent actor context reads expected values, because the projection is elementwise across the batch.
  **A distributional critic works on the recurrent path; the time axis is inert.**
  Every term of `project_categorical_target` is elementwise across the batch, so
  it takes `(K, *B, A)` logits against `(*B,)` window parts, folds the leading
  dimensions into one and restores them on return — the same fold `QValueLoss`
  already applied to its per-sample errors, and `CategoricalQValueLoss` now folds
  the same way so a longer window does not scale the critic learning rate up.
  Two places do need the atom axis named explicitly: the sequence update's
  bootstrap gather (a scalar critic gathers one number per scored position, a
  categorical one the whole distribution), and `_recurrent_actor_context`, which
  takes `expected_value` so the actor objectives keep reading scalars whichever
  critic is configured. Its feed-forward twin always did; the recurrent one had no
  reason to until now.
  binds: `src/dex_rl/algos/losses/critic.py`, `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/algos/losses/common.py`

- **A support is read out of the config.** Tests read categorical supports from `configs/`, never a hardcoded copy, because a retuned support would silently stop being guarded.
  **A support is read out of the config, never restated in a test.**
  `test_every_shipped_support_keeps_the_projection_in_range` globs `configs/` for
  categorical heads, because a tuned support is a search output and a hardcoded
  copy silently stops guarding the moment a config is retuned. Whether a given
  support rounds one ULP out of range is a property of the specific float *and the
  device*, so a CPU test is not evidence about CUDA either — run
  the projection once on CUDA with the config's support before shipping one (a few
  lines of torch; no in-repo script). Construction
  never evaluates the projection, which is how a shadow-hand config once shipped
  that could not take its first gradient step.
  binds: `configs/`

- **Ensemble trunk.** `q_critic.trunk` is an opt-in recurrent prefix built once with one Polyak copy, read by feed-forward member heads, because it halves the recurrent work at two critics.
  The critic ensemble's own shared prefix: one graph built once, with one Polyak copy, whose
  outputs every member graph reads by bus key. It is the recurrent-critic layout of Ni et al.
  (2110.05038, `pomdp-baselines`) and LSTM-TD3 — one recurrence over the embedded observation
  history plus one "shortcut" embedding of the current (obs, action), shared by both Q heads —
  and it halves the recurrent work at `num_critics: 2`: the trunk unrolls once per use (TD
  prediction, bootstrap, actor loss) where separate members unroll once each.

  ```yaml
  q_critic:
    trunk:
      graph:
        memory:   {_include: dexrl:blocks/encoders/lstm.yaml, before_mlp: false, mlp_units: [256],
                   inputs: {x: critic_obs, dones: _dones}, outputs: {embedding: q_mem}, ...}
        sa:       {_include: dexrl:blocks/fusion/concat.yaml, inputs: [critic_obs, action], outputs: [q_sa]}
        shortcut: {_include: dexrl:blocks/encoders/mlp.yaml, inputs: [q_sa], outputs: {embedding: q_cur}, ...}
        joint:    {_include: dexrl:blocks/fusion/concat.yaml, inputs: [q_mem, q_cur], outputs: [q_joint]}
    graph:                                   # per member: a head over the shared embedding
      head:   {_include: dexrl:blocks/encoders/mlp.yaml, inputs: [q_joint], outputs: {embedding: q_head_in}, ...}
      q_head: {_include: dexrl:blocks/value_heads/categorical.yaml, inputs: {emb: q_head_in}, ...}
  ```

  The rules, each a refusal at construction: the trunk is recurrent (a feed-forward trunk
  shares two GEMMs, measured a tie with no compute gain on ant and shadow FF, and is refused);
  the action may reach the trunk's feed-forward blocks (the shortcut) but never its recurrence
  (`_validate_recurrent_wiring`, so one unroll serves all three uses); the members are
  feed-forward heads (the recurrence belongs to the trunk) and their value path must read, from
  outside the member graph, at least one trunk output downstream of its recurrence (a member wired
  only to the trunk's feed-forward outputs, the `concat(obs, action)` or the shortcut, leaves the
  recurrence dead weight and is refused); a member must not write a key the trunk writes (its own
  tensor would shadow the trunk's on the bus; rename the member's keys); every trunk block must
  reach the members' value path, directly or through another trunk block (a branch no Q consumes
  is dead weight and DDP's unused-parameter error); a value head belongs in `q_critic.graph`,
  never in the trunk;
  `critic_state_init: stored` is refused (a trunk's state is never collected during rollout —
  every window burns in from zero); `trunk` and `shared_trunk` cannot combine. The trunk's parameters are stepped by the critic's optimizer (so both TD
  losses train it), its Polyak copy moves with the targets, it is enumerated as
  `q_critic_trunk` / `target_q_critic_trunk` for the recording's warm-up restore, its reducer is
  rebuilt with the members' at a membership boundary (`QCritic.rewrap_distributed`) and its target
  is broadcast with the others afterwards, and it is saved under `trunk` / `target_trunk` in the
  critic's state dict (a checkpoint and an ensemble that disagree on having one are refused). Pinned by `tests/test_q_critic_trunk.py`,
  including recorded == eager under `cuda_graph`. Shipped as the shadow-hand LSTM critic in
  `configs/shadow_hand_lstm/dex_rl_{sac,td3}_cfg.yaml` after a 5-seed confirmation against the
  previous two-copy critic (the headers carry the numbers; the heads are ReLU on purpose, the
  preset's ELU lost on every seed).
  binds: `src/dex_rl/models/critics/q_critic.py`, `tests/test_q_critic_trunk.py`

- **Shared trunk.** `q_critic.shared_trunk` passes the actor encoder's embedding to the critic with its own optimizer and hand all-reduce, out of DDP, because a Q critic in its own graph cannot share an encoder through wiring alone.
  PPO's shared trunk is graph wiring and nothing else: one encoder writes `emb`,
  and the action head and value head both read it. A Q critic cannot be wired that
  way from a config alone — it lives in its own `BlockGraph` with its own Polyak
  targets — so the embedding is passed across explicitly:

  ```yaml
  q_critic:
    shared_trunk: {block: encoder, output: emb, detach: true}
    obs_specs: {}            # the trunk reads the observations; the critic none
    graph:
      fuse:   {_include: dexrl:blocks/fusion/concat.yaml, inputs: [emb, action], outputs: [q_fused]}
      post:   {_include: dexrl:blocks/encoders/mlp.yaml, inputs: [q_fused], ...}
      q_head: {_include: dexrl:blocks/value_heads/linear.yaml, inputs: {emb: q_head_in}, ...}
  ```

  **Absent from the config the feature does not exist** — `shared_trunk is None`
  short-circuits every path, no extra optimizer is built, and the separate-critic
  numbers are unchanged. That is pinned by `test_separate_critic_is_untouched`.

  **The trunk gets its own optimizer.** It cannot live in the actor's or the critic's: each zeroes its
  gradients at the start of its own backward, so whichever ran second would silently discard the other
  loss's contribution. Its step-only update (`trunk_opt_step`) is zeroed once at the top of the critic
  step and stepped in a step of its own after the actor's, reporting `trunk_grad_norm`.

  **Its gradient is all-reduced by hand, and DDP does not own it.** The critic backward does not start
  from the DDP-wrapped policy's forward, so DDP's hooks never see the trunk — the same situation
  `log_alpha` is in, and the same `allreduce_gradient_mean` fix. The trunk's parameters are also left
  out of the policy's DDP wrapper altogether (`DistributedConfig.ignored_parameters`, set in
  `OffPolicy.distributed_config`): the reducer would otherwise reduce them a second time during the
  actor backward and, what a recording cannot have, re-point their gradient into a bucket view during
  the actor step's warm-ups, after the critic step had recorded the gradient's old address. The rule
  behind it: a gradient that more than one recorded step touches is owned by no DDP reducer. Out of
  the wrapper, the trunk is also out of DDP's wrap-time broadcast from rank 0, so
  `_sync_targets_across_ranks` broadcasts it with the targets before the first gradient step (the
  two-GPU trunk cases perturb rank 1's trunk first to prove it); `wrap_ddp` reads the reducer's
  gradient buckets after construction and refuses a wrap whose reducer holds an ignored parameter, or
  an ignore name that resolves to no parameter: the hook behind `ignored_parameters` is a private
  torch workaround that filters by name and skips a miss silently (`tests/test_ddp_ignore_list.py`).

  **`detach: true` (default) is DrQ-v2 / SAC-AE:** the actor loss reaches the trunk
  through *neither* path — the action head reads a detached embedding and so does
  the critic — leaving the critic loss as its only gradient. Under DDP this needs nothing
  more: the parameters the actor backward leaves out are the trunk's, which the policy's
  reducer no longer owns (above), so the unused-parameter search — a per-iteration traversal
  that copied a host-side used-map to the device and kept the arrangement from being recorded —
  is off, and the detached trunk records under DDP bitwise equal to eager with the ranks identical
  (the two-GPU `td3_trunk_detached` case; the ~1e-8 cross-rank actor drift seen while the trunk
  was inside the reducer is gone with it). `false` trains it from both, which is what PPO
  does and what Ni et al. report failing on a recurrent encoder.

  **The affine-in-the-action probe applies here too.** `concat(emb, action) →
  linear_head` has exactly the failure the recurrent path had, so
  `_validate_critic_action_path` now runs for a shared trunk as well as a recurrent
  critic, and a post-fusion hidden layer is mandatory.

  **Rejected at construction:** a recurrent trunk or a recurrent update (the
  critics would need the trunk unrolled over the window with its own burn-in — not
  implemented, and the arrangement Ni et al. found unlearnable); fp16 `amp` (neither
  GradScaler would unscale the trunk's gradients; bf16 builds no scaler and is
  accepted); `obs_specs` or
  `normalize_input` alongside it. Sharing is symmetric by construction, so it is
  incompatible with a privileged `critic_obs` critic.
  binds: `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/models/critics/q_critic.py`, `src/dex_rl/utils/distributed.py`

- **optimizer.fused.** `fused: true` stands alone on any optimizer block and `build_optimizer` raises for a class without a fused implementation, because the fused path removes the non-finite host read and a silent fallback would hide that.
  `build_optimizer` forwards every non-`type` key, so `fused: true` on any
  optimizer block stands alone; capture merely *requires* it. What it buys on its
  own is the non-finite skip: `backward_step` branches on
  `_step_supports_amp_scaling` (torch's own flag, set by the fused
  implementations) and hands the verdict over as a `found_inf` tensor instead of
  reading `bool(torch.isfinite(total_norm))` on the host. That read is one host
  synchronization per backward — two per off-policy gradient step.

  Which read `fused` removes depends on whether a scaler is enabled at all. The
  shipped configs run `amp: false`, so `backward_step` is already on its unscaled
  branch and `fused` alone takes the step from two host synchronizations to zero.
  Under `amp: true` with fp16 the GradScaler's own `found_inf` read is there too,
  and clearing both needs `amp_dtype: bf16` with it. Measured on the shipped
  shadow SAC config at batch 16384: 17.918 ms / 2 syncs as shipped, 17.831 ms /
  0 syncs with `fused`, 5.805 ms / 2 syncs with bf16, 5.503 ms / 0 syncs with
  both — so `fused` is the synchronization lever and bf16 is the speed one, and
  they are worth having for different reasons rather than only as a pair.

  Note bf16's 3.09x was **not** visible before the `TanhGaussian.log_prob` fix: a
  compile/amp sweep taken while `Transform.inv` shattered the region into 66
  graphs measured amp at 0.88-1.02x and concluded it bought nothing.

  `build_optimizer` raises when `fused` is asked of a class that has no fused
  implementation rather than silently falling back — landing on the host read with nothing saying why is exactly the
  failure the flag exists to avoid.

  Measured on the shadow hand over three paired seeds: 1.04-1.10x throughput,
  reward unchanged (+1.6% SAC, +2.5% TD3 AUC, inside the seed spread). Off by
  default in the shipped configs — it is a real numerical change to Adam, not just
  a kernel fusion.
  binds: `src/dex_rl/utils/optim.py`, `src/dex_rl/core/optimizer_step.py`

## Execution: eager, compiled, recorded

- **Execution status.** The tuned SAC and TD3 configs ship the recorded, compiled step; PPO, PPO + RND and DAgger run eager, because each was measured at that mode (`docs/execution_measurements.md`).
  **Status.** The tuned SAC and TD3 configs of `ant`, `shadow_hand_ff` and `shadow_hand_lstm`
  ship the recorded, compiled step
  (`cuda_graph: true`, `compile_mode: default`); the `cartpole` SAC and TD3 configs and `ant`'s SAC + RND
  ship `compile_mode: default` without a recording; every other shipped config (PPO, PPO + RND, DAgger)
  runs eager, `compile_mode` defaulting to `null` in the dataclasses. This
  section carries the rules and the architecture; the measurements behind them -- timings, memory,
  what each torch version did -- are in `docs/execution_measurements.md`.
  binds: `configs/`, `docs/execution_measurements.md`

- **An algorithm writes its math once.** An algorithm declares each optimizer step with `@optimizer_step` and hands steps to the runner from host-side schedules, because two small modules then decide how every step runs.
  **An algorithm writes its math once; two small modules decide how it runs.**
  `src/dex_rl/core/optimizer_step.py` holds the declaration of one optimizer step and the protocol around
  it; `src/dex_rl/core/step_runner.py` runs any step -- an off-policy gradient step's steps, a PPO
  minibatch, a statistics advance -- eager, with compiled forwards, or recorded as CUDA graphs.
  `@optimizer_step(name, optimizer=, ...)` marks a method whose output is one optimizer step's math: a
  context builder the `LossRegistry` sums (`build_critic_context`, `apply_at="critic"`) or, without
  `apply_at`, a method returning `(loss, logs, ctx)` itself (RND's `predictor_loss`). The decorator
  names, as dotted attribute paths resolved once at construction, the optimizer the step belongs to --
  its parameters are the step's, and an optimizer belongs to one step (a second step on it is refused
  at registration; a second loss on the same parameters is another registry term of that step); one
  that resolves to `None` switches the step off: the temperature under `entropy.tune: false` -- the
  boolean deciding the forward's autocast (`amp="amp"`: each owner's own flag, since the asymmetric
  critic's `amp: null | bool` can differ from the algorithm's; the dtype is the runner's
  `algo_cfg.amp_dtype`, which nothing configures per owner), an
  optional scaler, `clip=False` for a step that never clipped, `allreduce_grads=True` for parameters
  no DDP-wrapped module owns (`log_alpha`, a shared trunk), the `generators` the body draws from
  and `extra_state` it mutates (RND's keep-mask generator and reward statistic), so a recording
  registers the one and puts the other back, and with `apply_at` the context keys the step hands
  back as `diagnostics=`. `Algorithm._bind_optimizer_steps` binds every marked
  method on every owner `optimizer_step_owners()` names -- the algorithm, its exploration module, its
  asymmetric critic; an algorithm with another step-owning component appends it there -- as
  `<owner>.<name>_opt_step` (`self.critic_opt_step`, `self.exploration.rnd_opt_step`), an
  `OptimizerStep`: `metrics, diagnostics = self.critic_opt_step(batch)` runs context → losses →
  backward → hand all-reduce → clip → optimizer step and returns the registry's logs plus
  `<name>_grad_norm` and `<name>_grad_skipped` when clipping (a refused step -- a GradScaler's overflow
  probe, a non-finite gradient the protocol drops -- reads 0 and 1.0: a non-finite metric would trip
  the training loop's guard) together with the declared context keys, detached -- `q_values` for
  `compute_training_diagnostics`, the actor's `log_prob_pi` for the temperature's optimizer step (the
  cap on `log_alpha` right after it), PPO's `kl_snap` and `log_prob_new` for the KL. Nothing else of
  the context leaves the step: a caller holding one of its tensors would hold the minibatch's autograd
  graph with it. A step without `apply_at` hands back the `ctx` its method returned. Step names are unique across
  owners: a name is the metric prefix and the slot. The bind is the last act of `__init__` and ends with
  the runner's CUDA-device check, so every refusal made before it is reachable without a GPU -- an
  on-policy algorithm without a `policy` step and a freeze schedule under a recording are refused there
  too. A shared trunk, whose gradient other steps accumulate, is an optimizer step without a method,
  declared on the class -- `trunk_opt_step = accumulated_step("trunk", optimizer="trunk_optimizer",
  allreduce_grads=True)` -- and bound with the others (`None` without a trunk):
  `trunk_opt_step.zero_grad()` at the top of the critic step, `trunk_opt_step.step()` as a step of its
  own. One word per thing: an
  *optimizer step* (`<name>_opt_step`) is one optimizer's update, a *step* is a method of the algorithm
  the runner runs or records, a *gradient step* is the schedule's whole pass. The off-policy gradient
  step is four plain methods, its *steps*, and a schedule. `_critic_step(batch)` (the drawn windows
  reduced into the target's parts, the exploration mix, the trunk zeroed, the critic's optimizer step,
  the diagnostics) runs every gradient step; `_actor_step(batch)` (the actor's optimizer step, the
  temperature's and its cap) every `policy_delay` gradient steps; `_trunk_step({})` when there is a
  trunk; `_target_step({})` (the Polyak moves) every `target.update_freq` gradient steps.
  `_sampled_gradient_step` is the schedule: it draws the batch, preserves the rollout's recurrent state
  around the step, hands each step to the runner inside one gradient-step block -- `with
  self.step_runner.run_gradient_step() as run: run(self._critic_step, batch)` -- with the cadence
  decisions as plain `if`s between the calls, and advances `_grad_steps`. A step takes no host-side
  decision of its own: under a recording the side taken would be frozen into the graph, so a new
  cadence (an exploration module stepped every N gradient steps, say) is a new step behind a new `if`
  in the schedule, never a branch inside a step.
  binds: `src/dex_rl/core/optimizer_step.py`, `src/dex_rl/core/step_runner.py`, `src/dex_rl/core/algorithm.py`, `src/dex_rl/algos/ppo/algo.py`, `src/dex_rl/algos/dagger/algo.py`, `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/algos/exploration/base.py`, `src/dex_rl/algos/exploration/rnd.py`, `src/dex_rl/models/critics/critic.py`, `src/dex_rl/core/losses.py`

- **One body serves every mode.** `StepRunner` holds one `ExecutionMode` chosen from the config, and the optimizer step's protocol is chosen from the optimizer and scaler, because a mode branch in an algorithm would fork its math.
  **The same body serves every mode; the mode is chosen once, from the config.** `StepRunner` is built
  from `algo_cfg` and holds one `ExecutionMode` -- `Eager`, `Compiled` or `Recorded` -- behind one small
  interface (run a step, wrap an optimizer step's forward, the gradient-step boundary, retire, what the
  mode asks of a registered optimizer step and of the device). The runner keeps what every mode shares:
  the process group and device, the autocast dtype, the registry of optimizer steps and declared state, the
  one-optimizer-per-step rule, the gradient-step block. `Eager` calls the body as written. `Compiled`
  (`compile_mode`) `torch.compile`s each `OptimizerStep`'s forward (context and losses) and the critic
  step's n-step reduction, and leaves the step protocol eager (compiling through the backward and the
  optimizer measured neutral and reaches DDP and the GradScaler); it refuses the cudagraph-tree modes
  (`reduce-overhead`, `max-autotune`) on a distributed run, where they train wrong. `Recorded`
  (`cuda_graph`) records each step once and replays it -- one `CudaGraphRecorder` per step, every graph
  of a runner in one memory pool, the step's inputs staged in static buffers shared by the gradient
  step's steps and copied once per gradient step by whichever step reads them first, the recorded
  outputs cloned out (the next replay writes over them); it owns the pool, the side stream, the static
  buffers and the recorders, and nothing else does. Compile and recording combine -- the compiled
  forward is what the graph records -- and it is the fastest arm; `Recorded` refuses the cudagraph-tree
  modes (inductor's graphs cannot nest in ours) and an fp16 GradScaler (its `found_inf` read is a host
  synchronization) -- the algorithm's when the runner is built, a step's own when it registers, since an
  owner's `amp` can differ from the algorithm's. Which protocol an optimizer step runs is a `StepProtocol` chosen at its
  construction from the optimizer and the scaler, never from the mode: `DeviceSideStep` for a fused
  optimizer (no host read: what a recording needs), `HostReadStep` for a clipped, scaled or
  accumulated step on any other optimizer (the norm read on the host), `DeviceDropStep` for an
  unclipped, unscaled step on such an optimizer (a non-finite gradient dropped on the device, no
  host read); the class docstrings in `optimizer_step.py` say how each does it. A
  skipped step stays visible whichever protocol took it: the device-side protocol adds the verdict
  tensor to a device counter (`DistributedContext.count_nonfinite_skip`; a recording snapshots the
  counter so its warm-up leaves no count), the host-read protocol counts on the host and warns
  (`note_nonfinite_skip`), the drop protocol counts on the device counter -- `nonfinite_grad_skips`
  reports both counters, and every clipping step reports its refusal per step as `<name>_grad_skipped`
  with a zero `<name>_grad_norm`. What a skip leaves behind differs by protocol: the fused kernels skip
  the whole update, the drop protocol lets the moments decay and Adam's step counter advance while the
  parameters stay -- so the optimizer state after a skip differs by `fused` on the same YAML (the config
  docstrings say so). Nothing non-finite reaches `log_alpha`.

  `amp_dtype` resolves through `src/dex_rl/utils/amp.py` for every owner (PPO, DAgger,
  the off-policy family, the asymmetric critic): `fp16`, `float16`, `bf16` or `bfloat16`,
  anything else raises. bf16 hardware support is checked only where that owner's autocast
  is on, so a config naming bf16 loads where AMP is off, and only fp16 builds a
  GradScaler (`needs_grad_scaler`). Configs and snapshots carry the dtype's name; the
  instance holds the resolved torch dtype.
  binds: `src/dex_rl/core/step_runner.py`, `src/dex_rl/core/optimizer_step.py`, `src/dex_rl/utils/amp.py`, `src/dex_rl/utils/distributed.py`

- **The step contract.** A step gets a fresh dict, runs inside `run_gradient_step()`, reads no host value and takes one input signature, because a recording freezes whatever a step decides on the host.
  **The step contract, checked where it can be.** A step gets a fresh dict in every mode
  (`StepRunner.run` copies the caller's, the recorder hands its body a copy of the static buffers), so
  a name it rebinds -- the exploration mix rebinds the reward -- reaches neither the caller nor the
  next step. The schedule runs a gradient step's steps inside one `step_runner.run_gradient_step()`
  block, and `run` is refused outside one: cudagraph trees free the previous gradient step's replay
  outputs at the block's start and nowhere else -- the steps of one gradient step share those buffers
  (the actor backward accumulates into the critic's gradients, which the critic's compiled backward
  wrote), so a boundary between steps makes torch raise on the next access. The gradients are such
  outputs too: an optimizer step keeps its gradient tensors and zeroes them in place only under a
  recording (`ExecutionMode.keeps_gradients`: the graphs accumulate into the addresses they recorded);
  every other mode releases them at `zero_grad`, whatever the protocol. No host reads (`.item()`,
  `bool(tensor)`, `nonzero`, data-dependent shapes): the recorder runs its last warm-up under
  `torch.cuda.set_sync_debug_mode("error")` and names the op that synchronizes -- by then the first
  call has compiled (inductor's autotuning synchronizes) and DDP's reducer has rebuilt its buckets (a
  synchronizing step of its own, on the second iteration). Config data materialized at construction
  (`torch.as_tensor` of a scalar is a host-to-device copy, refused on a capturing stream and silently
  hoisted out by Dynamo, so it surfaces only on the uncompiled arm -- `_init_target_bounds` exists for
  this). Module state changed in place, never rebound. One input shape: a recorded step replays one
  signature, a second raises naming the step, and the bind refuses an on-policy batch that does not cut
  into whole minibatches (below). Recorded outputs must be tensors (a host value would be frozen at
  record time). Distributions built with `validate_args=False`. Every optimizer a recording steps --
  critic, actor, temperature, trunk, exploration -- `capturable: true` (Adam's step counter on device)
  and `fused: true` (the `found_inf` protocol); refused at registration naming the optimizer
  (`OffPolicy.alpha_optimizer`, `RND.optimizer`, `OffPolicy.trunk_optimizer`), before the CUDA-device
  check that ends the bind. Inputs are read, never written: under a recording the gradient step's steps
  read the shared static buffers, so a write in one step is what the next step reads.
  binds: `src/dex_rl/core/step_runner.py`, `src/dex_rl/core/optimizer_step.py`, `src/dex_rl/algos/off_policy/algo.py`

- **Recording is a real warm-up, undone.** The recorder's warm-ups train for real and are rewound before the capture, which replays once, because the first recorded call must be a real update like every later one.
  **Recording is a real warm-up, undone.** The warm-up steps (3 single-process, 12 under DDP -- torch's
  recipe asks for at least 11) train for real, so before the recording every tensor of every network
  `networks()` names (targets and the trunk's lagged copy included, so Polyak's moves are undone),
  every update's parameters and their gradients (a step's warm-up accumulates into gradients a later
  step consumes: the actor backward into the shared trunk's; restored through the parameter, since DDP
  re-points `.grad` during the first backwards it sees), the declared `extra_state` and every
  registered optimizer's state go back to what they held (`snapshot_state` / `rewind_state`: a
  restored checkpoint's moments and step, or Adam's zero start, in place -- a cleared state would
  record Adam's lazy construction). `torch.cuda.graph` records without executing, so the recorder
  replays once right after recording: the first call of a step is a real update like every later one.
  Generators stay advanced, harmlessly, and are registered with the graph so they advance per replay.
  Under `cuda_graph` every stepped optimizer takes its lr as a device tensor (`tensorize_lr`): a
  Python-float lr is baked into the recorded launch and a scheduler's writes would never be read;
  torch's schedulers update the tensor in place, `current_lr` reports the host shadow (no device read
  per metric), `restore_optimizer_state` writes a saved lr into the live tensor, and a restore after
  the first recorded update is refused (`restore_training_state` reads `step_runner.captured`): the graphs
  replay with the optimizer tensors they recorded, so restore precedes the recording, as dex-scale's
  learner does. Every other run keeps a float lr. dex-rl's own LR schedulers run under a recording too
  (`set_lr` writes a tensor lr in place). A freeze schedule that advances after update 0 (DAgger's
  `algo_cfg.warmup`) is refused at the bind under `cuda_graph`, and again at the transition as the
  backstop: a replay re-runs the kernels it recorded, so the newly trainable parameters would never be
  trained, and under DDP the recording holds the old wrapper's reducer besides. An exploration module
  that declares no `@optimizer_step` is refused under a recording by name: its `score_batch` runs inside
  the recorded body and the recording would know nothing of what it draws from or mutates. The warm-ups
  run on one side stream per mode (the allocator caches a freed block for the stream that freed it, so a
  stream per recording strands each warm-up's blocks), the snapshot's clones are dropped before the
  capture and the cache is emptied after it, as `torch.cuda.graph` empties it before. Every recorded call
  runs with the runner's device current (`Recorded.device`, an unindexed `cuda` resolved once at
  construction); the side stream and the pool handle are created on that device, and the capture runs on
  the mode's own stream, passed to `torch.cuda.graph` explicitly -- torch keeps one default capture stream
  per process, made on the device current at the first capture, so a second device's recording would
  otherwise capture on the first device's stream and hold none of its kernels. Keep `stream=side`: the
  failure it prevents is silent. The recorder also collects garbage right before each capture (torch
  2.11 no longer does): a dropped graph alive in a reference cycle, destroyed mid-capture, invalidates it.
  `Algorithm.close()` retires the graphs (each exec reset on the spot) before the process group goes,
  synchronizes the device (torn down with a replayed collective in flight, the communicator hangs every
  rank in `destroy_process_group`; dex-rl's loop synchronizes again in `DistributedContext.close()`,
  dex-scale's learner destroys the group itself, so the runner does not rely on either host) and drops
  the bound steps -- each holds the parameters, the optimizer and a bound method of its owner, so a
  closed algorithm the caller still holds would otherwise keep all of it alive; a subclass drops its own
  references and calls it.
  binds: `src/dex_rl/core/step_runner.py`, `src/dex_rl/utils/optim.py`, `src/dex_rl/core/algorithm.py`, `src/dex_rl/models/critics/critic.py`, `src/dex_rl/algos/exploration/base.py`, `src/dex_rl/utils/distributed.py`

- **What a recording costs in memory.** A runner keeps one static input set, one side stream, one pool and one recording per step, because graph memory is exclusive and everything beyond the step's transient is avoidable.
  **What a recording costs in memory, and the rules that keep it small.** The caching allocator never
  shrinks: eager's one transient peak per update (the critic's BPTT) is cached scratch that the
  rollout, the gathers and the statistics reuse between updates. A graph must find every intermediate
  at the address it recorded, so a recording moves that peak into the graphs' private pool, where
  nothing else can use it -- graph memory is exclusive, and the eager phases reserve their own scratch
  again. That part is the price of a recording and scales with the step's transient (bf16 or a smaller
  minibatch shrink it). Everything else is avoidable and the runner avoids it: one set of static input
  buffers per runner, shared by the gradient step's steps; one side stream per mode; one memory pool;
  and one recording per step -- an on-policy batch that does not cut into whole minibatches would hand
  the steps a shorter last minibatch, a second signature whose warm-up runs the step's whole transient
  while the first graph already holds its pool, so the bind refuses it naming the sizes that divide
  the batch (dropping the shorter minibatch instead would leave the KL's pre-step parameters one epoch
  stale for its windows: the writeback requires every window each epoch). The numbers, and which arm
  is the lean one per config, are in `docs/execution_measurements.md`.
  binds: `src/dex_rl/core/step_runner.py`

- **DDP collectives are recorded inside the graph.** DDP builds on a side stream, no reducer owns a gradient more than one recorded step touches, and distributed recordings compile networks rather than steps, because Dynamo cannot trace the DDP wrapper.
  **DDP: the reducer's collectives and the hand all-reduces are recorded inside the graph.**
  `DistributedContext.wrap_ddp` builds DDP on a side stream (the reducer derives its streams from the
  construction stream; built on the default stream the recording dies with a legacy-stream error), the
  recorder warms up 12 iterations, and NCCL's collectives are graph-capturable. A gradient that more
  than one recorded step touches is owned by no DDP reducer: the shared trunk's parameters are left
  out of the policy's wrapper (`DistributedConfig.ignored_parameters`, all-reduced by hand by
  `trunk_opt_step`), which is also what turns DDP's unused-parameter search off -- a per-iteration
  traversal copying a host-side used-map that no recording can hold -- so the detached trunk records;
  `wrap_ddp` verifies the ignore list against the reducer's gradient buckets
  (`check_ignored_out_of_reducer`: the hook behind the list is a private torch workaround that filters
  by name and skips a miss silently). DAgger's policy under a recording declares its trainable set --
  every block from update 0, the value head left out under pure BC -- and takes DDP's static graph in
  place of the per-iteration search; eager DAgger keeps `find_unused_parameters` (a usage set that
  changes between minibatches raises DDP's own 'training graph has changed' during the warm-up: such
  an update cannot be recorded). `compile_mode` under a distributed recording compiles the networks,
  not the steps (`Recorded.compiles_networks`, `compile_networks` at the bind: every network
  `networks()` names is compiled in place with `nn.Module.compile`, the target copies included -- a
  target's forward replays inside the recording like a trained one's, and one unconditional rule is
  the simpler one -- while the steps' forwards stay eager; the critic step's n-step reduction, a
  function with no module inside, is compiled as a function there too, `StepRunner.compile_function`):
  dynamo cannot trace `DistributedDataParallel.forward` -- its `record_function` context and the
  reducer's C++ calls break the graph at the wrapper -- so a step compiled through the wrapper splits
  into the pieces the wrapper leaves, while compiled inside the wrapper each network is one graph and
  DDP's hooks run eagerly, which the recording captures like everything else. Single-process the whole
  step stays one graph, the cheaper one; eager-compiled distributed runs keep torch's DDP optimizer
  and its all-reduce overlap.
  Compiling the networks in place also sizes Dynamo's recompile limits to them
  (`Recorded._size_recompile_limits`, whose docstring is the one account): every network's forward is
  the one code object `BlockGraph.forward`, so the default per-frame limit of 8 is reached within a
  ~10-network agent's first update and that frame runs eager from then on; the per-frame limit becomes
  `VARIANTS_PER_NETWORK` (8) per compiled network and the accumulated limit `ACCUMULATED_LIMIT_FACTOR`
  (8) times that, process-wide `torch._dynamo.config` state raised and never lowered.
  The cudagraph-tree compile modes stay refused under DDP (they train
  wrong) and alongside a recording. `compile_mode: default` under DDP trains right on the torch the
  runtime pins. `TORCH_NCCL_ASYNC_ERROR_HANDLING=0` is
  torch's recommendation for recorded collectives; the measurements did not need it, and the variable
  belongs to the launcher, not to dex-rl. Pinned on two GPUs by `tests/test_step_runner_multi_gpu.py`:
  every recorded case matches eager on every rank with the ranks in lockstep (bitwise for the TD3 and
  PPO cases on the host's torch; one float ULP on the tested runtime's NCCL, whose captured all-reduce
  orders a feed-forward reduction differently), `ppo_cc` asserts dynamo's graph-break counter empty,
  and the two shutdown orders -- dex-rl's and dex-scale's -- leave `destroy_process_group`.
  binds: `src/dex_rl/core/step_runner.py`, `src/dex_rl/utils/distributed.py`

- **Seeds and what a recording is comparable to.** Recorded and eager runs are compared at the mode with a per-update seed, never over a sequence, because a recording advances the generator on its own schedule.
  **Seeds, and what a recording is comparable to.** A recorded run is not seed-comparable to an
  eager one over a sequence: the graph registers the generator and a replay advances the philox
  offset on its own schedule, so from the second update the two draw different batches from the
  ring. Equivalence is therefore tested on TD3 at the mode -- the update a deterministic function of
  the batch -- with the seed pinned per update and an eager-vs-eager control first, and the eager
  twin's optimizers given a tensor lr too (`tensorize_lr`): the fused Adam kernel reads a float32
  tensor lr where it reads a Python float as a double, one ULP of step size. `compile_mode` carries
  the same caveat (Dynamo functionalizes the RNG). C51's `scatter_add_` projection is run-to-run
  nondeterministic, so a distributional critic is compared at that floor, a scalar one bitwise.
  binds: `src/dex_rl/core/step_runner.py`

- **Recurrent runs record and compile too.** A recurrent window's shape is fixed by the config and its state is seeded inside the step, because a replay must re-seed from refreshed static inputs.
  **Recurrent runs record and compile too.** The window's shape is fixed by the config
  (`recurrent.seq_length` / `burn_in`, `batch_size`), the critic's Python loop over ensemble members
  and its per-time slicing are fixed-shape device work, the state is seeded inside the step
  (`_seed_actor`: a stored snapshot cloned from the batch, or a zero state allocated on the spot, so a
  replay re-seeds from the refreshed static inputs), the rollout's live state is saved and put back
  around the steps as before, and the LSTM block's fused layer (eager + grad on CUDA) and stepped loop
  (what Dynamo traces) are pure device ops. Pinned: LSTM-actor + LSTM-critic TD3 at the mode recorded ==
  eager bit for bit for stored and zero actor seeding, zero and stored critic seeding, burn-in 4 and 0
  (`tests/test_off_policy_cuda_graph.py`), compiled at compile's noise floor
  (`tests/test_off_policy_compile.py`), and the two-GPU `td3_lstm` case. Dynamo compiles the stepped
  loop unrolled over the window, so compile time grows with `seq_length + burn_in`.
  binds: `src/dex_rl/algos/off_policy/algo.py`

- **PPO and DAgger run on the same runner.** A minibatch is the on-policy gradient step, with the policy, critic and statistics steps recorded one graph each and the schedule on the host, because per-update decisions belong between recorded steps.
  **PPO and DAgger run on the same runner; a minibatch is their gradient step.** The update's math is
  three optimizer steps -- `@optimizer_step("policy", apply_at="policy", optimizer="optimizer",
  scaler="_scaler", amp="amp", diagnostics=("kl_snap", "log_prob_new"))` on
  `build_policy_context` (the minibatch prepared, `build_loss_context` -- still the override point,
  available to subclasses -- and the pre-step distribution snapshotted under `kl_snap`; the step
  hands those back detached for the KL),
  `@optimizer_step("critic", apply_at="critic", amp="amp", diagnostics=("value_new", "returns"),
  total_metric="critic_loss", ...)` on
  `Critic.critic_context` (bound on the critic itself as `critic_opt_step`, under the critic's own
  precision; the runner sums the registered critic losses and hands the two context tensors back detached),
  RND's `rnd` -- and the steps the runner records one graph each: `_policy_step` (the optimizer step,
  then the KL of the stored distribution from the snapshot as a 0-dim tensor, the snapshot's parameters
  riding in the output under the reserved prefix `PRE_STEP_PREFIX` for the writeback -- a metric under
  that prefix is refused, so the channel is explicit), `_obs_stats_step` and `_critic_stats_step` (the
  observation statistics advancing from a minibatch, epoch 0 only), `_critic_step` (`Critic.prepare`
  then its optimizer step; `Algorithm._critic_epochs` walks the critic's epochs for PPO, SAPG and DAgger alike), `_target_log_prob_step` (the target actor's fp32 log-prob -- the lagged
  deepcopy at epoch 0, or the live policy for the hard-snap pre-pass) and `_exploration_step`. The
  schedules stay on the host, between the steps: `Algorithm._policy_epochs` walks the planner's
  minibatches inside one `run_gradient_step()` block each -- the epoch-0 statistics step, the
  subclass's steps before and after the policy step (`_before_policy_step` / `_extra_policy_steps`:
  PPO fills and gathers the target log-prob into the minibatch as `log_prob_target`, and runs the
  exploration step behind the `predictor_update` gate; DAgger adds nothing), the policy step -- then
  writes the pre-step params back to the view and steps the KL-adaptive LR (`legacy` per minibatch,
  reading the KL on the host once per minibatch because the decision is per minibatch; `standard` per
  epoch, one read, the epoch's KLs averaged in fp64); the epoch boundary is detected in that one loop.
  `Algorithm._critic_epochs` walks `Critic.minibatch_plan` (the critic's own epochs and minibatch size)
  the same way. The loop's bookkeeping (`_batch_idx`, `_epoch`) never enters a step (`_step_inputs`):
  the recorder refuses non-tensor inputs, and a decision on the epoch is the schedule's. The bind
  refuses under `cuda_graph` an on-policy batch that does not cut into whole minibatches (for the
  policy's schedule and the critic's, naming the sizes that divide it), a retaining replay rule (the
  fresh-row mask is a data-dependent gather) and a freeze schedule that advances; a restore after the
  first recorded update is refused as for OffPolicy. What changed for eager runs when this landed: the
  KL is a device metric (`kl` reported whenever the policy trained, the accumulator reads it once per
  update), `critic_loss` comes through the accumulator instead of a `.item()` per critic minibatch,
  every step reports its pre-clip gradient norm (`policy_grad_norm`, `critic_grad_norm`) and its
  refusals (`<name>_grad_skipped`), the `log_prob_target` finiteness check runs once after epoch 0
  rather than per minibatch, and a non-finite gradient no longer surfaces as a non-finite metric (the
  fp16 GradScaler's overflow probes once tripped the training loop's guard at update 0): a refused
  step reports a zero norm and `<name>_grad_skipped` 1.0. Pinned in `tests/test_ppo_cuda_graph.py`:
  recorded == eager bit for bit -- PPO's update is a deterministic function of the batch, nothing is
  sampled inside it -- for the feed-forward pair (the parameters and every update's reported metrics: the critic's
  explained variance comes out of the last minibatch's replayed step context, carried in the step's
  output under `CRITIC_CONTEXT_PREFIX` as the policy step carries its pre-step parameters) and the
  LSTM pair, both target surrogates, RND (its keep-mask
  generator registered with the graph), the `legacy` schedule's LR trajectory, and BC + PPO DAgger;
  compile at its noise floor and composed with the recording; and on two GPUs (`ppo`, `ppo_lstm`,
  `ppo_cc`, `dagger_bc` in `tests/test_step_runner_multi_gpu.py`) with the ranks in lockstep. Both
  knobs stay off in the shipped PPO configs until training cohorts have measured them.
  binds: `src/dex_rl/algos/ppo/algo.py`, `src/dex_rl/algos/dagger/algo.py`, `src/dex_rl/core/algorithm.py`, `src/dex_rl/models/critics/critic.py`

## Loss metrics

- **A loss reports its own intermediates.** `Loss.compute` returns `(scalar, metrics)` with keys declared in `produces`, because callers recomputed loss quantities outside the autocast region.
  **A loss reports its own intermediates; nothing recomputes them.** `Loss.compute` returns
  `(scalar, metrics)` and a `produces` tuple declares the metric keys, the way `consumes` declares
  the context keys it reads (same placeholder convention for the dynamic case — `AuxLoss` resolves
  one key per configured prediction in `__init__`). Before the channel existed, every caller that
  wanted a quantity a loss had already built recomputed it from the same inputs, outside the loss
  and outside its autocast region: PPO and DAgger each rebuilt `logratio`/`ratio` and the value
  error, `AuxLoss` threw its per-prediction losses away, and `DecoupledPPOLoss` stashed
  `last_kept_frac` on the instance where only tests could see it.
  binds: `src/dex_rl/core/losses.py`, `src/dex_rl/algos/losses/`, `src/dex_rl/models/critics/critic.py`

- **Metric keys are flat and owned by the loss.** Reported metric keys are flat (`clip_frac`) and env info is placed by name, because namespacing would rename every dashboard key.
  **Metric keys are flat and owned by the loss** — `clip_frac`, not `policy_loss/clip_frac`.
  `build_metrics` maps flat keys through `_LOG_KEY_MAP` and falls unknown ones through to
  `Loss/<key>`, so namespacing would rename every dashboard key and break comparison against runs
  already logged.
  Env info (`info_extras`) is placed by name: a key carrying a `/` keeps its section, a bare key
  lands under `Info/<key>`, a key already present as `Info/<key>` is dex-scale's round trip and the
  entry that arrived through `logs` stays, and a key that resolves to a metric this call built from
  `logs` or one the logger owns (`Env/ep_*`, `Perf/*`) raises `ValueError` -- reserved per call, so an
  off-policy run may log an env `kl` that PPO's rename table would claim.
  binds: `src/dex_rl/utils/metrics.py`, `src/dex_rl/utils/logger.py`

- **Collisions are caught at registration.** `LossRegistry.add` raises on a claimed key and `compute_all` on an undeclared one, because two losses must not overwrite one log entry.
  **Collisions are caught at registration.** Loss names and metric keys share one flat log dict,
  so `LossRegistry.add` raises when a loss claims a key another registered loss already claims —
  at construction, before a run spends GPU time logging a value that silently overwrote another.
  `compute_all` raises when a loss reports a key it did not declare, which is what makes that
  guarantee sound: an undeclared key is one `add` never checked.
  binds: `src/dex_rl/core/losses.py`

- **The accumulator copies its first store.** `MetricAccumulator.add` clones the first value for a name, because a metric tensor may be a buffer the next replay overwrites.
  **A metric tensor may be a reused buffer, so the accumulator copies its first store.**
  `MetricAccumulator.add` clones on the first value it sees for a name and adds into a fresh
  tensor thereafter. Under `compile_mode: reduce-overhead` — cudagraph trees — the tensor a
  loss returns *is* an inductor output buffer that the next replay overwrites in place, so
  keeping it means summing whatever that memory holds later. torch raises
  ("accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run"),
  and where it does not the running mean is silently wrong. The same rule is why
  `CudaGraphRecorder` clones a recorded step's outputs. Do not remove either clone to
  save a kernel: a 0-dim copy costs nothing and the failure it prevents is silent.
  binds: `src/dex_rl/utils/metrics.py`, `src/dex_rl/core/step_runner.py`

- **Reported metrics are 0-dim device tensors.** Metrics are 0-dim device tensors computed under `no_grad` and read once per update, because a host read per metric per minibatch is the cost the channel removes.
  **Reported metrics are 0-dim device tensors, computed under `no_grad`.** `MetricAccumulator`
  requires a scalar whose kind (device tensor vs host float) is fixed for the update, and transfers
  the whole update's worth in one read — a `.item()` per metric per minibatch is the cost this
  channel exists to remove. Compute them in fp32 where they are variance-scale or ratio
  quantities: they run inside the autocast region on inputs that can be bf16.
  binds: `src/dex_rl/utils/metrics.py`

- **Which loss owns which metric.** The registered PG surrogate reports the clip diagnostics and `ValueLoss` the value ones, anchored on the uncapped behaviour log-prob, because a metric appears exactly when its loss is registered.
  **Which loss owns which metric.** The registered PG surrogate (`policy_loss` — exactly one of
  `PPOClipLoss` / `PPOClipLossWithTarget` / `DecoupledPPOLoss`) reports `CLIP_DIAGNOSTICS`
  (`clip_frac`, `old_approx_kl`, `approx_kl`, `kl_vs_behavior`); `ValueLoss` reports `value_mse` /
  `explained_variance`. A metric therefore appears exactly when its loss is registered, which is
  the condition PPO and DAgger used to spell as `if self._use_ppo`. `clip_frac` is measured on the
  ratio *that* surrogate clips and the band it clips it to — π_θ/μ for behaviour-anchored PPO,
  `r_prox` for the decoupled variant, whose `clip_eps_high` the old symmetric `|r−1| > clip_eps`
  ignored. The KL estimates stay anchored on the **uncapped** behaviour log-prob in every
  surrogate: they measure drift from the policy that collected the data, so `DecoupledPPOLoss`'s
  soft IS cap — a variance device on the weight — must not move them.
  `kl_vs_behavior` maps explicitly to `Train/kl_vs_behavior`, alongside the
  equivalent `Train/approx_kl`; older logs filed the alias as `Loss/kl_vs_behavior`.
  binds: `src/dex_rl/algos/losses/policy.py`, `src/dex_rl/algos/losses/common.py`, `src/dex_rl/algos/losses/critic.py`, `src/dex_rl/utils/logger.py`

- **PPO target initialization is synchronized across learners.** The lagged target broadcasts its initial parameters and buffers from rank zero, because its EMA would otherwise keep another rank's initialization.
  **PPO target initialization is synchronized across learners.** The lagged target is
  copied before the live policy is DDP-wrapped, so it broadcasts its initial parameters
  and buffers from rank zero too. Otherwise its EMA retains another rank's random
  initialization. `target_tau` weights the new policy: 0.95 means 95% current policy
  and 5% previous target. A hard-snap target equals the current policy, which can still
  differ from the behavior policy that collected an asynchronous batch.

  `PPOClipLossWithTarget` reduces to `PPOClipLoss` exactly when the target log-prob
  equals the behaviour log-prob and `target_ratio_clip >= 1`; `target_tau: 1` alone does
  not give that on an asynchronous batch.
  binds: `src/dex_rl/algos/ppo/algo.py`, `src/dex_rl/algos/losses/policy.py`

## Exploration (intrinsic reward)

- **One optional exploration module slot.** `algo_cfg.exploration` declares a type-checked `IntrinsicRewardModule`, its `weight` and `obs_specs`; absent, the feature does not exist, because the block nests in `algo_cfg` so subclasses inherit it unchanged.
  **One optional module slot, type-dispatched.** `algo_cfg.exploration` declares `type:` (a
  dotted path to an `IntrinsicRewardModule` subclass, checked against the base before
  instantiation — same safety as `optimizer`/`lr_scheduler`), `weight`, `obs_specs`, and the
  module's own required fields. Absent block ⇒ `algo.exploration is None` and the feature does
  not exist (pinned by `test_weight_zero_reproduces_plain_ppo_bitwise` and
  `test_no_exploration_config_leaves_ppo_untouched`). The block nests in **algo_cfg**, not at
  top level, so subclasses forwarding `algo_cfg` to the base constructor inherit it unchanged. `resolve_env_info` resolves the block with the rest of `algo_cfg`: `???`
  obs_specs fill from the env-exposed keys, the policy's obs keys and `critic_obs`, and
  `${exploration_obs_dim}` is the specs' flat width (the concat dim a multi-key curiosity graph
  needs). The builder repeats that pass scoped to the block (in code, rooted at the runtime dims
  `algo_cfg` carries, `env_obs_shapes` included) for a host with a custom resolve, and an
  uncollectable key fails loud.
  binds: `src/dex_rl/algos/exploration/base.py`, `src/dex_rl/core/algorithm.py`

- **The bonus is computed in the learner at update time.** The intrinsic bonus is scored at update time by the current module, never at collection, because a stored bonus freezes stale novelty.
  **The bonus is computed in the learner, at update time — never at collection.** It is
  non-stationary by design (decays as the module learns), so a stored bonus freezes stale
  novelty; off-policy replay must score sampled batches with the *current* predictor, and
  dex-scale rollout workers must stay bonus-free (they store raw rewards; the learner already
  receives the full rollout + boundary obs). For PPO the two sites are numerically identical —
  the predictor only changes inside `update()`. `PPO.update()` composes
  `rollout_rewards(data) + weight * score_rollout(...)` right before GAE; `rollout_rewards`
  stays the *extrinsic* hook so a subclass override composes with, not replaces, the bonus.
  binds: `src/dex_rl/algos/exploration/base.py`, `src/dex_rl/algos/ppo/algo.py`, `src/dex_rl/algos/off_policy/algo.py`

- **Chunked PPO RND.** Chunked PPO RND scores one decision endpoint and excludes reset and padded endpoints, because invalid endpoints must not enter novelty or statistics.
  **Chunked PPO RND** scores one decision endpoint. PPO passes generic row validity:
  reset/padded endpoints never enter novelty, observation/reward moments or predictor
  losses. Freshness remains independent. Intrinsic return filters receive the decision
  discount from the algorithm; invalid endpoints decay the prior return with zero reward
  but record no statistic. RewardNormalizer's `advance_invalid` defaults false so padded
  extrinsic controls retain their existing hold behavior. The single-action and off-policy
  paths pass no validity and retain their reference behavior.
  binds: `src/dex_rl/algos/exploration/rnd.py`, `src/dex_rl/algos/ppo/algo.py`

- **Exploration module contract.** Modules advance statistics from fresh ordered rows, score stat-free and train through their own optimizer step, because replayed minibatches would bias the whitening.
  **Module contract** (`src/dex_rl/algos/exploration/base.py`): `advance_stats(fresh ordered
  rows)` → `score(obs)` (stat-free, shape-polymorphic) → `train_rows(idx)` / `train_step(rows)` (the
  minibatch's rows of the cached stream, then one step of the module's own `@optimizer_step` on
  them), plus two fused entries — `score_rollout` for the on-policy path and `score_batch` for the
  off-policy one. Obs whitening statistics advance from fresh, time-ordered rows only — never
  replayed minibatches (the same fresh-rows discipline as the off-policy obs normalizers, and
  the same wall that makes dex-scale reject collector-side `return_std`); so does the
  `return_std` accumulator, which needs per-env ordered rows to exist at all. The base carries one
  mixing knob the *algorithm* reads: `weight`. A reward-free run (the dataset-collection
  setting) is not a flag: `normalization.reward: {enabled: true, mode: scalar, scale: 0.0}`
  zeroes the extrinsic stream where the normalizer already applies — at sample time — while the
  ring keeps and the collector logs the raw reward.
  binds: `src/dex_rl/algos/exploration/base.py`, `src/dex_rl/algos/exploration/rnd.py`

- **Off-policy path.** Off-policy RND advances statistics from published rows, scores each sampled batch after stepping the predictor and mixes one bonus term at the critic step's top, because the bonus must be the current predictor's on the rows trained on.
  **Off-policy path (SAC / TD3), per gradient step — URL Benchmark's RND recipe.**
  `OffPolicy._advance_normalizer_stats` feeds the ring rows published since the last update
  (`read_since(..., rounds=True)`, the same read the obs normalizers use, folded by the buffer
  to `(num_rounds·T, N, ·)` whole rounds in time-major per-env order; a round a retention rule
  left partial is refused at the read; asked for only with a module configured, so a host without
  the keyword keeps serving plain runs) to `advance_stats`, before the readiness check — the ring-filling phase doubles as the
  random-agent warmup. `advance_stats` advances locally and runs only on the ranks whose shard published rows; the update then calls
  `IntrinsicRewardModule.merge_across_ranks` once on every rank, whatever its shard published, so the module's collectives never sit
  behind the per-shard `fresh` test (a shard with nothing new would otherwise leave its peers waiting in the all-reduce). Every gradient step then calls `score_batch` on the sampled
  transitions' own observations, which steps the predictor on those rows first and returns
  their error under the stepped predictor (one target forward per call: the step's embedding
  is the scoring one), and `_mix_intrinsic_reward` writes `nstep_reward + weight · bonus` back
  into the batch — one term at the sampled row on the n-step extrinsic sum; the reward term
  carries no action information. A reward-free run is exactly URL Benchmark's update (their
  `reward = intr_reward` replaces the n-step return); the mixed run is dex-rl's own composition —
  their agent trains on the extrinsic return alone when not reward-free — and because the bonus is
  one term against an n-step sum, `weight` is tied to `n_step`: a per-step-summed bonus would weigh
  ≈ (1 + γ + … + γ^{n−1})× more, and that arm (`intrinsic_nstep: window`) screened null or negative
  on every domain, so it is not offered. No `terminal_<key>` boundary
  slots on the ring (the ring holds `s_t`); a dedicated curiosity key becomes its own ring field.
  On dex-scale the fold is per writer claim (`N` = `envs_per_rollout`, the per-draw learner's read
  size) in publication order; the whole-round check is `SlotTable.read_publications(whole_rounds=N)`,
  one definition for both hosts, and a shard boundary inside a round is refused there — the dex-scale
  learner checks `slots_per_shard % envs_per_rollout == 0` at boot for a run with a module, since
  `claim_locality` does not keep claims inside a shard under `copy_out` (the ring cursor places them).
  Consecutive rounds may come from different writers: `return_std`'s per-env accumulator is exact
  within a round and approximate across rounds there, `reward_std` (the certified recipe) has no
  per-env state, and obs statistics reduce over every row. Mixing happens at the top of
  the critic step (`_critic_step`), before the critic update (it takes an optimizer step of its own, so it is not
  part of the critic update's compiled forward). The module's step is its own update —
  `@optimizer_step("rnd", ...)` on `predictor_loss`, `score_batch` calling it and computing the
  bonus under the stepped predictor from the step's context — so eager, compiled and
  recorded runs score one body; under `cuda_graph` it is recorded inside the gradient step, the
  keep-mask's generator registered so it advances per replay and the reward statistic put back
  after the warm-up with the rest (pinned bitwise against an eager twin in
  `tests/test_off_policy_cuda_graph.py`). `critic_obs` curiosity scores the slot the collector
  assembles when a critic declares it; with no producer the collector refuses the first rollout
  (`_check_producers`), the same check every declared field gets. The predictor's replay ratio is
  the algorithm's — one step per sampled batch — with no epoch gate: `predictor_update` is the
  on-policy loop's key, PPO requires it in the block and the off-policy family refuses it, so a
  block moves between the two minus that one key and no run config records a value its run
  does not honour.
  binds: `src/dex_rl/algos/off_policy/algo.py`, `src/dex_rl/algos/exploration/rnd.py`, `src/dex_rl/algos/exploration/base.py`, `src/dex_rl/buffers/slot_table.py`, `src/dex_rl/collectors/local.py`

- **RND specifics.** RND scores the next observation, trains the predictor inside the algorithm's minibatch loop on the stream the bonus used, and refuses a constant curiosity key, because an inert RND must fail loud.
  **RND specifics** (`src/dex_rl/algos/exploration/rnd.py`): bonus on the **next** obs (buffer
  rows `obs[1:T]` + the `terminal_<key>` boundary slot; single-action post-reset obs at dones
  are scored unmasked, like the reference auto-reset behavior; multi-action PPO excludes
  reset/padded endpoints as described above); error = mean of squared embedding
  differences, the same reduction as the predictor loss (official-code choice; CleanRL's
  sum/2-vs-mean mismatch is deliberately not copied); the predictor trains on the exact
  normalized stream the bonus used (avoids CleanRL/rsl-rl-main's one-step offset) with a
  Bernoulli keep-mask `sum(mask·loss)/max(Σmask,1)` — `update_proportion` throttles how fast
  novelty decays; the paper scales it ~32/num_envs.
  At `update_proportion: 1.0` (every shipped RND recipe but cartpole's 0.25 and dextrah's 0.008) no
  mask is drawn and the module-owned generator does not advance: the mask is the constant one and the
  arithmetic stays the masked path's (not `per_sample.mean()`, which is an ulp off on CUDA and NaN on an
  empty batch), and the draw -- a `torch.rand` on a `torch.Generator`, which Dynamo cannot trace -- was
  a graph break inside every compiled or recorded predictor step; below 1.0 the masked path and its
  checkpointed generator are unchanged. A checkpoint from before this change carries a generator that
  advanced once per minibatch at 1.0; resumed here it stands still, which shows only if
  `update_proportion` is lowered on that run later -- the mask stream from then on is not the one the
  old build would have drawn.
  **The predictor trains inside the
  algorithm's own minibatch loop** (rsl_rl's arrangement): PPO gathers each minibatch's flat rows of
  the cached raw next-obs stream (`train_rows`, on the host side of the schedule -- the cache is a
  fresh tensor per update, which a recorded step could not read) and runs `train_step` on them as a
  step of its own (`_exploration_step` → `rnd_opt_step`, the body the off-policy path steps too,
  whitening the rows again with the statistics the bonus used) — same partition, shuffling, and
  epoch structure as the policy — gated by `predictor_update: first_epoch | every_epoch`
  (ownership: the off-policy paragraph above; which epochs step the predictor). It keeps its **own optimizer** because dex-rl policy LRs ride schedules
  (KL-adaptive/linear) the predictor must not follow — that separation, not a separate loop, is
  the point. There is no `num_epochs`/`minibatch_size` in the exploration block. On the
  recurrent path (`seq_length > 1` — the dextrah teacher is an LSTM) minibatch indices address
  sequence windows; `PPO._seq_window_rows` expands them to the module's flat `(T·N)` rows using
  `Batch.windows`' env-major layout, so each row still trains exactly once per gated epoch. Target and predictor are two independently
  initialized `BlockGraph`s (`target_graph`/`predictor_graph`; make the predictor deeper — the
  references find it gives more consistent reward curves); the target is frozen at construction
  (config cannot express an unfrozen one) and `broadcast_weights` from rank 0 — rsl_rl never
  syncs its target, leaving each rank a different reward function; we don't copy that either.
  A construction probe resolves the embedding key — inferred when both graphs write exactly
  one shared new bus key, named via `exploration.output_key` when intermediates (a concat)
  make it ambiguous — checks equal shapes, and requires a non-zero error on random inputs: an
  RND whose target equals its predictor is silently inert. Multi-key graphs get
  `${exploration_obs_dim}` (the flat sum of the resolved obs_specs, computed in the scoped
  resolve) for their concat `input_dim`, so configs never restate per-key env dims.
  `advance_stats` rejects a curiosity key that is constant across all fresh rows — an
  unfilled pre-allocated slot (a data plane that never ships the key arrives as zeros) would
  otherwise whiten to zero error and read as "novelty exhausted", the one wiring failure that
  cannot fail loud downstream. The module runs fp32 regardless of `amp`, and the predictor is
  deliberately unclipped (`max_grad_norm=inf`), both matching the references.
  binds: `src/dex_rl/algos/exploration/rnd.py`, `src/dex_rl/algos/ppo/algo.py`, `src/dex_rl/core/algorithm.py`

- **Exploration normalization.** Curiosity observations are always whitened; reward normalization is an explicit `reward_normalization` choice without `scale`, because unwhitened inputs give degenerate embeddings and `weight` is the stream's one scalar.
  **Normalization: obs whitening always, reward normalization by explicit choice.**
  Curiosity obs go through a per-key `RunningNorm` (clip from `obs_clip`) — not optional
  because a random net on unwhitened inputs gives degenerate embeddings whose error never
  decays; there is no warmup phase because stats advance from the first rollout *before* the
  first bonus (≫ the paper's 6400 random-agent steps at Isaac scale).
  `exploration.reward_normalization` reuses the `normalization.reward` schema and
  `RewardNormalizer.from_config` verbatim: `{enabled: false}` = raw error (Schwarke et al. —
  their ablation found Burda's normalization *hurts* on robot tasks by fighting the bonus's
  decay to zero), `{enabled: true, mode: return_std, g_max: .inf}` = the paper's ÷running-std
  of the discounted intrinsic return (`.inf` disables the denominator floor; the accumulator
  is fed `done=zeros` — the reference filter never resets — and its γ is the algorithm's
  decision discount, `gamma ** K` for chunks),
  `{enabled: true, mode: reward_std}` = ÷running-std of the raw prediction errors themselves,
  advanced from the batch that is *scored* — on the on-policy path the rollout, one `update_stats`
  per rollout row alongside the `return_std` accumulator (the zero dones it is fed change nothing);
  on the off-policy path the sampled minibatch, inside `score_batch` (their `compute_intr_reward`
  order) and merged across ranks there, per gradient step, so every rank divides by one statistic;
  `advance_stats` leaves it alone on that path and skips the error forward nothing would consume.
  The statistic is Welford with a zero count seed and population batch variance; the divisor is
  `sqrt(var + 1e-8)`. It logs as `rnd_reward_std` (reward_std) or the `rnd_return_std` /
  `rnd_return_mean` pair (return_std) — different statistics, different names.
  `mode: scalar` (and any `scale`) is **rejected**: this stream's scalar is `exploration.weight`,
  applied by the algo at the mix (`r = norm_e(r_e) + weight · norm_i(r_i)`) — `return_std`
  deliberately drops `scale`, so a scalar inside the block could only be a second constant
  multiplying into the same effective number.
  binds: `src/dex_rl/algos/exploration/rnd.py`, `src/dex_rl/utils/reward_norm.py`

- **Single critic on the combined reward.** One critic learns the combined reward, because GAE is linear when discount and done mask are shared.
  **Single critic on the combined reward** (Schwarke/rsl_rl; Burda §3.2 found dual heads no
  better when both streams are episodic). GAE is linear in (rewards, values) when γ and the
  done-mask are shared, so "sum the values, one advantage pass" is identical to "two passes,
  combine advantages" exactly in the case that removes the dual head's reason to exist; the
  paper's dual head exists to break that linearity (γ_I ≠ γ_E, non-episodic intrinsic), which
  requires two GAE passes — scoped as a follow-up in `docs/TODO.md`.
  binds: `src/dex_rl/algos/ppo/algo.py`

- **Curiosity obs differ from policy obs.** `exploration.obs_specs` may name policy keys, `critic_obs` or a dedicated env key, because selected privileged curiosity costs nothing at deployment.
  **Curiosity obs ≠ policy obs.** `exploration.obs_specs` may name a subset of policy keys,
  `critic_obs` (the env's states group; without a consumer that makes the collector assemble
  it, the collector's producer check refuses the first rollout), or a dedicated env-exposed key (Schwarke's `rnd_state`
  pattern — their ablation: RND on the full obs space failed every run, a selected privileged
  subset succeeded; RND is training-only so privileged curiosity costs nothing at deployment).
  Anything below key granularity (dim slices, clipped distances, any φ(s)) is an env-side
  observation term. Boundary obs slots are named `terminal_<key>` — the existing
  `terminal_value`/`terminal_done` family and the exact name dex-scale's data plane already
  ships as a per-slot batch tensor; `LocalCollector` fills them (and `terminal_critic_obs`)
  only when declared. The per-step successor observation of `truncation_bootstrap:
  terminal_obs` is `final_<key>` — a different shape (`(T, N, *obs)` vs `(N, *obs)`) and a
  different write path, so it never takes the boundary name.
  binds: `src/dex_rl/algos/exploration/base.py`, `src/dex_rl/collectors/local.py`

- **Dedicated curiosity keys pass through the obs filter.** `TrainingEnv` decides which requested passthrough keys to forward against its own resolved `ObsConfig`, because the caller's view of the groups can be None while the filter still applies.
  **Dedicated curiosity keys must pass through the obs filter.** `TrainingEnv`'s
  `ObsConfig.extract` keeps only the policy group's keys — a states-group term survives solely
  as the `critic_obs` concat — so an exploration key the env emits per-key never reaches the
  collector on a real dict-obs env (the unit fixtures bypass `ObsConfig`, which is how this
  shipped untested once). Train scripts pass the *candidates* —
  `exploration_passthrough_keys(algo_cfg)`, every exploration obs key except `critic_obs` — as
  `TrainingEnv(passthrough_keys=...)`; **the forwarding decision belongs to `TrainingEnv`**,
  made against its own resolved `ObsConfig` (never the caller's `obs_groups` view, which is
  None on auto-detected tasks while the filter still applies). Keys the resolved policy group
  already carries are dropped. A requested `obs` is judged against what the env declares, not
  against the alias predicate alone: where a role of the declared space (or the resolved critic /
  teacher keys) carries a channel named `obs` the request is kept and that channel is forwarded
  under the name — a critic-role `obs` an exploration block reads must reach it, never the policy
  tensor where the widths happen to agree — and where nothing declares one the request is dropped
  and the legacy alias (`ObsConfig.emits_obs_alias`) satisfies `obs` itself. Under
  `pack_policy_obs` the packed policy observation owns `obs` and requested policy keys are kept:
  an `obs` request still kept after that judgement raises at construction, since forwarding it
  would replace the policy's input. A passthrough key the
  env doesn't emit per-key raises at the first extraction, in every `extract` branch — a declared
  `obs` channel missing at `reset()` or in `final_obs` included.
  binds: `src/dex_rl/utils/env.py`, `src/dex_rl/utils/obs_config.py`, `src/dex_rl/algos/exploration/base.py`

- **Forwarded keys pass the raw clip_obs clamp.** Forwarded curiosity keys still pass the raw clamp until a paired A/B justifies an exemption, because every result on the passthrough route was measured under the clamp.
  **Known wart: forwarded keys still pass through `TrainingEnv`'s raw `±clip_obs` clamp.**
  RND applies its own post-whitening clip, so a raw pre-whitening clamp flattens novelty in
  the out-of-distribution tails, and the `critic_obs` curiosity route is unclamped — the two
  routes feed RND different tensors for the same state. Exempting them is deliberately **not**
  shipped here: the passthrough route is load-bearing (dextrah routes `object_state` through
  it), every result on it was measured under the clamp, and the exemption is a semantic
  change to the RND input distribution — it lands in a follow-up only with a paired
  clamped-vs-exempt A/B on the dsall winners behind it.
  binds: `src/dex_rl/utils/env.py`

- **env_obs_shapes stays out of the saved run config.** `save_metadata` strips `env_obs_shapes` with the other runtime shape fields, because a reusable config must not retain an environment's runtime dimensions.
  **`env_obs_shapes` is runtime-resolved and must stay out of the saved run config.** It sits
  on `save_metadata`'s strip list with the other shape fields so a reusable config
  does not retain a previous environment's runtime dimensions.
  binds: `src/dex_rl/utils/checkpoint.py`

- **Checkpoint metadata is plain YAML.** `save_metadata` writes with `yaml.safe_dump`, and readers raise on malformed YAML, because an unsupported object must fail at save, not at load.
  **Checkpoint metadata is plain YAML.** `save_metadata` uses `yaml.safe_dump`:
  tuples become ordinary sequences, while unsupported Python objects fail at save
  time instead of creating an unloadable `dex_rl_exp.yaml`. The local and W&B
  snapshot readers raise on malformed YAML, including old `!!python/tuple` tags;
  missing files may still use the legacy config location. Existing artifacts
  are not rewritten automatically.
  binds: `src/dex_rl/utils/checkpoint.py`

- **rnd_return_mean and rnd_return_std are a pair.** The live intrinsic return mean is reported beside the divisor std, because only the pair shows drift from the dividing statistic.
  **`rnd_return_mean` / `rnd_return_std` are a pair.** The mean is the live discounted
  intrinsic return (the `G` accumulator); the std is its history-weighted Welford spread — the
  divisor. Reading them together shows how far the current stream has drifted from the
  statistics dividing it, which one alone cannot.
  binds: `src/dex_rl/algos/exploration/rnd.py`, `src/dex_rl/core/algorithm.py`, `src/dex_rl/algos/exploration/base.py`

## Host-owned learner membership

- **Host-owned learner membership.** `DistributedContext.backend` is the seam for host-owned membership, and membership changes run through `validate_`, `prepare_` and `finish_membership_change`, because every collective must use the same membership.
  `DistributedContext.backend` is the explicit seam for a host-owned collective
  membership. Rank and world size are read from that backend; DDP buckets, manual
  gradient reductions, advantages, reward/observation/value/RND normalizers and
  control payloads must use the same context. A singleton context must never infer
  membership from an unrelated default process group. Standalone normalization
  utilities retain default-group behavior when no context is supplied.

  Hosts use `Algorithm.validate_membership_change`, `prepare_membership_change`
  and `finish_membership_change` at a coordinated training boundary. Old members
  agree on `Algorithm.completed_updates` and merge statistics before exporting a
  checkpoint; only joiners restore it. Restore must not read active membership:
  RND keeps its constructor-seeded RNG stream under a host backend and restores
  its startup-check counter so joiners issue the same collectives as survivors.
  Survivors preserve their optimizer objects and storage-local publication cursors.
  Finish reapplies the restored freeze schedule and rebuilds every owned reducer,
  including critic and RND owners, without replacing Parameters. Post-rewrap IPC
  checks run after all reducer/target collectives; a failed check raises on every
  rank, including interrupts/exits; the originating rank retains its exception.
  Keeping trained reducers alongside fresh joiner reducers can silently
  mismatch bucket order.

  Enabled AMP scalers ride in PPO/off-policy actor and critic checkpoints; the
  privileged critic owns optimizer, scheduler and scaler export/restore through
  `checkpoint_state()` / `restore_checkpoint()`. New fields are optional when
  reading old checkpoints. A newly admitted rank must restore them before training.
  Off-policy actor losses use the distribution parameters emitted by the wrapped
  forward. Recomputing the head on a detached embedding outside that forward can
  bypass DDP reduction. `ComposedPolicy.forward(detach_block=...)` cuts the shared
  encoder's outputs inside that forward; it does not change Parameters, optimizer
  ownership or rollout inference. The recurrent actor uses forward-emitted
  distribution parameters as well.

  `RunningNorm.rebase_merge_snapshot()` is called only after old-member deltas have
  merged and the new cohort has the same history; otherwise resizing duplicates or
  loses observations. Eager DDP hooks are implemented for PPO and the off-policy
  family. `DistributedConfig.validate_membership_change` rejects per-module compilation
  and FSDP. Algorithm rejects `algo_cfg.compile_mode` and `algo_cfg.cuda_graph` at
  runner construction when a host backend is already present. A backend installed
  after construction is checked at membership validation, before any resize;
  installation alone does not validate the algorithm runner. Elastic runs must leave `algo_cfg.compile_mode` unset and
  `algo_cfg.cuda_graph` false. DDP's process group must
  have the same rank and size as the host backend: bucket-order broadcasts and
  used-parameter reductions bypass communication hooks. A singleton construction
  group is insufficient even without unused parameters. The native host uses a
  generation-scoped full-cohort Gloo group for these control operations and native
  NCCL for gradient buckets. `CollectiveBackend.reduce_gradients` returns an averaged
  bucket through a CUDA-aware future so hosts can overlap communication with backward.
  The hook requests overlap only for multiple buckets; a lone bucket has no remaining
  parameter gradients to overlap and can avoid a separate stream handoff.
  Hosts must record that future on the producing stream and protect the bucket's
  allocator lifetime; dex-rl never waits on the CPU inside the gradient hook.
  External collector reward statistics cannot yet change membership: the algorithm
  refuses binding or reading them with a host backend and refuses resize once a source is bound.
  `DistributedContext.close()` synchronizes its CUDA device before closing a host backend.
  DAgger and SAPG have not opted into resize. SAPG retains fixed-cohort ladder
  partitions and default-group collectives. `return_std` reward normalization refuses a membership
  change until per-stream accumulator migration lands -- the extrinsic normalizer's
  (`Algorithm.validate_membership_change`: "Elastic return_std needs explicit per-stream accumulator
  migration") and RND's (`RND.validate_membership_change`: "Elastic RND return_std needs per-stream
  accumulator migration"). Batch
  partitioning, replay routes, process admission and resource drain remain the host's
  responsibility.
  `LogicalWindowIndex.end_writer_stream(worker)` ends a writer's continuation
  when the host routes collection elsewhere. It preserves retained blocks and
  sampleable windows within each uninterrupted segment; later claims cannot link
  across the omitted observations. Pending trailing rows remain the host's original
  storage owner's responsibility.
  Checked-in CPU/Gloo tests cover fixed two-rank rewrapping for PPO and SAC/TD3
  with separate, detached and jointly trained encoders, plus a 1-to-2 RND join.
  Growth/shrink/regrowth on GPU/NCCL and multi-host operation are not qualified
  by these tests.
  binds: `src/dex_rl/utils/distributed.py`, `src/dex_rl/core/algorithm.py`, `src/dex_rl/utils/collectives.py`, `src/dex_rl/utils/running_norm.py`, `src/dex_rl/algos/exploration/rnd.py`, `src/dex_rl/models/policies/composed.py`, `src/dex_rl/models/critics/critic.py`, `src/dex_rl/buffers/logical_windows.py`

## Buffer reads

- **Training reads go through acquire.** Training reads use `with buffer.acquire() as batch:`, and boundary fields are stored env-major, because `peek` exists for tests and diagnostics only.
  Training reads go through `with buffer.acquire() as batch:`; `buffer.peek()` exists for tests and diagnostics only — production code never calls it, and the multi-process backing raises.

  Boundary fields (`per_timestep=False` specs: `terminal_value`, `terminal_done`, `terminal_<key>`, ...)
  are stored env-major, `(N, *shape)` at any N, under the same write contract as per-step rows
  (`SlotBuffer._check_value`: device, dtype with the bool -> float promotion, leading env axis when
  N > 1, declared size; a 0-dim scalar at one env is the one non-env-major shape accepted). The
  whole-horizon read (`peek` / `acquire`) drops the size-1 slot axis for a single-env single round,
  as it does for every per-step field; the per-draw `gather_boundary` indexes the slot axis and
  returns `(k, *shape)`.
  binds: `src/dex_rl/core/buffer.py`, `src/dex_rl/buffers/slot_buffer.py`

- **SAPG capture and composition boundaries.** SAPG capture validation uses the donor-augmented window count and synchronized statistics fill row counts on the device, because a host-scalar copy inside a recorded step is refused.
  Capture validation uses the donor-augmented window count, including per-rank donor
  sharding, for both actor and critic. The tail-absorbing planner may produce a
  single whole-batch signature; otherwise each minibatch must have the same size.
  Exploration modules must implement adapted-batch preparation before SAPG accepts
  the composition. Packing and raw clipping belong at the environment boundary.
  Synchronized running statistics create their row count with a device-side fill,
  not a host-scalar tensor copy inside a recorded step.
  binds: `src/dex_rl/algos/sapg/`

- **Startup policy perturbation.** Startup perturbation runs once through `Algorithm.apply_startup_modifications` after the initial restore and refuses inapplicable selections before mutation, because live loads and elastic admission must stay pure state restoration.
  Free Gaussian checkpoints record source log-sigma bounds alongside their space marker.
  Loading different bounds converts effective sigma at the checkpoint boundary; older marker-only
  files require their original bounds. Startup perturbation runs through
  `Algorithm.apply_startup_modifications`, after the initial restore only; live loads and elastic
  admission remain pure state restoration. Predicted sigma layers are excluded from perturbation.

  GaussianActionHeadBlock.unpin_log_std is a deliberate cold-start-only exception to the
  concrete-block public-method rule: the head owns its raw/effective sigma conversion.
  Checkpoint initialization calls it; no training or inference path does. Sigma transfer
  uses standard state_dict/load_state_dict hooks, not an additional export API.

  PPO resume perturbation saves the last applied spec in its checkpoint. A subsequent
  startup with that same spec skips the intervention; changing the explicit spec requests
  a new intervention. Old checkpoints without this marker apply it once. Neutral specs
  and inapplicable module/unpin selections are refused before modifying policy weights.

  Startup policy perturbation refuses external-diagonal Gaussian heads before mutation: their upstream sigma producers may share parameters with the mean path. Ordinary checkpoint loading remains supported.
  binds: `src/dex_rl/core/algorithm.py`, `src/dex_rl/nn/blocks/action_heads/gaussian.py`, `src/dex_rl/utils/checkpoint.py`

- **W&B downloads go through the verified direct-URL path.** W&B run checkpoint and config downloads share the verified direct-URL path; only an absent config file returns an empty config, and lookup, transport and parse failures propagate, because a swallowed download failure would resume or warm-start from state nobody chose.
  W&B run checkpoint and config downloads share the verified direct-URL path. Only absent
  config files return an empty config; lookup, transport and parse failures propagate.
  Storage settings use W&B's non-service singleton, never `wandb.setup()`. Interrupted
  response bodies retry from byte zero at most three times. A first integrity mismatch or
  storage HTTP 401/403 refreshes file metadata once; repeated failures remain loud.
  Run/file metadata still uses the W&B public API and may require its service process.
  Three-segment references ending in `:alias` are artifacts, not run-config references.
  There is no service fallback for a failed direct URL; older file objects without a direct
  URL retain their legacy download path.
  binds: `src/dex_rl/utils/checkpoint.py`, `tests/test_download_verified.py`, `tests/test_run_config_loading.py`

- **Normalizer feature-shape validation reads tensor metadata.** Normalizer feature-shape validation uses tensor metadata before arithmetic or reshaping; dictionary errors name the observation key, because a mismatch caught only by a reshape surfaces as an unrelated error far from its cause.
  Normalizer feature-shape validation uses tensor
  metadata before arithmetic or reshaping; dictionary errors name the observation key,
  while unrelated runtime/device errors retain their original type.
  binds: `src/dex_rl/utils/running_norm.py`, `tests/test_running_norm_mismatch.py`, `tests/test_review_normalizer_shapes.py`
