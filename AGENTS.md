# AGENTS.md — dex-rl

Repo-specific guidance for dex-rl. This file defines its conventions;
`docs/design_record.md` is its design record.

**`neural_blocks` has its own guide: read `src/neural_blocks/AGENTS.md` before changing the
framework or `tests/neural_blocks_tests`.** `src/neural_blocks` (`Block`, `BlockGraph`, the
registry, the factory, `load_yaml`) is the block-graph framework, and it never imports `dex_rl`.

## Design rules

The design record is `docs/design_record.md`; these are its repo-wide rules, word for word.

- **No silent fallbacks.** A missing or wrong value raises where it is read, naming the key, instead of continuing on a substituted default or as a no-op.
- **Config defaults have one source.** An optional algorithm or host config field's default lives on its config dataclass and is filled into the caller's dict once; a required field has no default and is validated, never fabricated.
- **Configs load through load_yaml and OmegaConf.** Config files load through `load_yaml`; `${...}` resolves through OmegaConf and arithmetic through `${eval:'...'}`, never a custom string substitution.
- **An override that cannot take effect raises.** `apply_dex_rl_overrides` refuses every token it cannot apply, naming it, and an algorithm refuses a key outside its config surface; a host sharing the token stream filters with `unknown_overrides`.
- **A container finds a block by its declared bus key.** Code that needs the block of a role resolves it by the bus key the block declares (`one_block`), never by scanning the graph for a class.
- **Bookkeep at initialization.** The blocks a policy or critic needs are resolved and cached at construction; inference and training paths never loop over `blocks` to find one.
- **Every block has an architecture-only preset.** Every registered block has a YAML preset under `configs/blocks/` with concrete defaults or `???`; wiring fields are `???` there and set at the usage site.
- **Two checkpoint verbs.** `--resume` continues this run from its own checkpoint with the full training state; `--init_policy_ckpt` starts a new run warm-started through `warm_start_from_checkpoint` at assembly.
- **Generic libraries stay generic.** `neural_blocks` never imports `dex_rl` and carries no consumer or training-methodology fact; a consumer need goes in the consumer or a general extension point.
- **dex-rl does not depend on its consumers.** dex-rl imports, names and consumes no internals of dex or any other consumer; a consumer-specific mention already in dex-rl is removed when touched, never extended.
- **Behaviour changes are declared.** A change that reaches a pre-existing task's behaviour or a shipped config's operating point says so in its MR description; a refactor changes neither.
- **One path per mechanism.** A seam, flag or hook with no consumer in the same MR is removed; a second mechanism beside an established one is stated in the MR description and agreed in review.

Before editing a file, read the record entries whose `binds:` name it; declare any departure under *Departures from the design record* in the MR description.

## Config YAML formatting

- **Short scalar lists (≤4 items)** → inline: `hidden_dims: [512, 512]`, `outputs: [obs_concat]`
- **Long lists (>4 items)** → block style, one item per line (e.g. obs key lists, `obs_groups` entries)
- **Small dicts used as values** (≤6 keys, all simple values) → inline:
  `obs: {shape: ['${obs_dim}'], dtype: float32}`
  `inputs: {x: obs_concat, dones: _dones}`
- **Graph block entries** (values inside the graph dict) → block style, one key per line
- **Large dicts** (`algo_cfg`, `policy`, `critic`, `obs_groups`) → block style
- **`obs_specs`** → always block style; `???` values are never inlined (they're declarations, not data)
- **Dicts containing `???`** → always block style regardless of key count

Example well-formatted config excerpt:
```yaml
obs_dim: ???
action_dim: ???
policy:
  obs_specs:
    obs: {shape: ['${obs_dim}'], dtype: float32}
  graph:
    encoder:
      _include: ../blocks/encoders/mlp.yaml
      input_dim: ${obs_dim}
      hidden_dims: [256, 128, 64]
      inputs: [obs]
      outputs: {embedding: emb}
    action_head:
      _include: ../blocks/action_heads/gaussian.yaml
      input_dim: 64
      action_dim: ${action_dim}
      inputs: {emb: emb, action: action}
      outputs: {loc: loc, scale: scale, log_prob: log_prob, entropy: entropy}
    value_head:
      _include: ../blocks/value_heads/linear.yaml
      input_dim: 64
      inputs: {emb: emb}
      outputs: {value: value}
algo_cfg:
  optimizer: {type: torch.optim.Adam, lr: 0.0003}
  lr_scheduler:
    type: dex_rl.utils.lr_scheduler.AdaptiveLRScheduler
    kl_threshold: 0.008
    lr_min: 1.0e-6
    lr_max: 1.0e-2
  minibatch_size: 32768
  ...
```

---

## Testing

Source-overlay checks must expose the complete package set from one pinned Isaac Lab
checkout, including its backend extensions; mixing those with another installed SDK
can produce import failures unrelated to the change. Avoid adding sibling repo roots
that export another `tests` package to the core test interpreter's `PYTHONPATH`.

```bash
# Unit tests from this checkout (no Isaac Sim)
CUDA_VISIBLE_DEVICES= python -m pytest tests/ -q

# Fast set for the replay-buffer work (SlotBuffer + slot table, plugin families
# and their declarations, the composition check, sampling strategies, the
# minibatch planner, the legacy-oracle byte-identity pins). ~130 tests, a few
# seconds, CPU-only; the marker is registered in tests/conftest.py and dex_scale
# uses the same name so the two commands read identically.
python -m pytest -m replay_buffer -q -p no:cacheprovider
```

**Run the CPU-only line before pushing changes that touch device placement.**
CUDA-only tests must skip when no GPU is available.

---

## Development workflow

**Record decisions in `docs/design_record.md`.** When a new dex-rl design decision is made, add or change
its entry there in the merge request that changes the code, so future sessions inherit the
context; a `scope: repo` entry's title and rule are copied into *Design rules* above.

**Audit before pruning — cross-repo callers.** dex-rl symbols are used across the
workspace and out-of-tree consumers. Before removing a field, method, or feature,
search the available consumer checkouts, including dex-scale and dex, with `rg`.
Search available external checkouts separately; for consumers whose source is
unavailable, ask their maintainers to audit the affected API and record that
coverage limitation in the MR.


---

## What NOT to do

- Do not re-introduce string-walking config resolution (`substitute_placeholders`)
- Do not use `yaml.safe_load` to load dex-rl config files (use `load_yaml`)
- Do not use list-style graph configs (`graph: [...]`) — use dict-style (`graph: {name: cfg}`)
- Do not iterate `graph.blocks` or `policy.blocks` without `.values()` — `nn.ModuleDict` yields keys
- Do not call `build_block` — use `build_block_from_dict` (raw dict) or `build_block_from_config` (typed config)
- Do not add `backbone:` / `head:` format support — it was intentionally removed
- Do not add `obs_keys` as an alternative to `obs_specs` in ComposedPolicy
- Do not silence OmegaConf `MissingMandatoryValue` exceptions
- Do not use fragile `../../../..` relative paths for cross-repo `_include`
- Do not introduce new public methods on concrete block classes
- Do not loop over `self.blocks` in inference/training hot paths — bookkeep at init
- Do not put `num_updates` at the config top level — it raises. `algo_cfg.num_updates` is the
  training length and the default LR horizon; override the ramp alone with
  `algo_cfg.lr_scheduler.num_updates` (Linear) or `algo_cfg.lr_scheduler.T_max` (Cosine)
- Do not let an override no-op silently — `apply_dex_rl_overrides` raises on a token it cannot apply; a host sharing the token stream filters with `unknown_overrides`, it does not ask dex-rl to ignore
- Do not put composition logic (which samples, what order) back inside
  `_iter_minibatch_plan`, and do not make a planner read `seq_length` — the algorithm
  computes `(total, chunk)`; the planner yields `(epoch, idx)` from them
- Do not silence the `covers_all_once` check for a non-covering planner — make the
  features in `requires_full_coverage` coverage-tolerant and remove them from the set
- Do not add flat `lr` / `lr_schedule` / `kl_threshold` / `schedule_type` / `lr_min` / `lr_max` / `learning_rate` fields to `algo_cfg` or `critic` — use nested `optimizer` / `lr_scheduler` blocks
- Do not ship a config that relies on a host-side default — every YAML writes the full host `buffer:` block (`capacity_slots`, `batch_slots` on-policy, `learner_read`, `window_mode` — written directly or resolved through the directory's `buffer_<algorithm>.yaml` include); in `algo_cfg.replay` state only what differs from the algorithm's `REPLAY_DEFAULTS` (`min_complete_slots` for SAC/TD3 always, since it has no default) and do not restate a default or `planner: EpochPermutation`; do not put `retention` / `flow_control` in the host block, do not write `warmup_transitions` (intake is `algo_cfg.replay.min_complete_slots`, in slots), do not write a dotted path for a dex-rl built-in plugin (bare name), and do not give `optimizer` / `lr_scheduler` a bare name (they stay dotted)
- Do not duplicate `BlockGraph` methods in `Critic` or `ComposedPolicy`
- Do not add flat `normalize_obs` / `normalize_value` / `obs_clip` / `value_clip` / `reward_scale` / `ignore_keys_normalize_input` to `algo_cfg` — use the nested `normalization` block
- Do not give an off-policy config `normalization.value` / `.advantage` — there is no value head to normalize and no advantage to standardize; both raise
- Do not fold `terminated` and `truncated` into one `done` field on the replay ring — a bootstrapped target treats them oppositely
- Do not update obs-normalizer statistics from replayed minibatches — advance them from freshly collected rows once per update
- Do not evaluate the actor loss's Q through the DDP-wrapped critics (use `QCritic.policy_q_values`)
- Do not recompute in an algorithm what a loss already built — give the loss a `produces` entry and report it. `compute_training_diagnostics` existed because there was no channel; it is gone from PPO and DAgger
- Do not namespace reported metric keys by loss name, and do not return them as host floats or non-scalar tensors — flat 0-dim device tensors, computed under `no_grad`
- Do not rely on a module-level default in the `normalization` block — each sub-block opts in with `enabled: true` (default `False`, advantage included), and once enabled **all** its parameters must be explicit in the YAML or they raise: `obs.clip`; `reward.mode` (+`scale`/`g_max`, mode not defaulted); `value.mode`/`clip`/`update_from`; `advantage.scope`. Express "off" with `enabled: false`, never `mode: none`. `eps` is a fixed constant and `reward.gamma` / `*.eps` are rejected
- Do not add new silently-defaulted `cfg.get(key, default)` fields to off-policy
  `_parse_cfg` (or any algo's config parsing) — the direction is required-or-raise,
  the convention the `normalization` block already follows (migration of
  the existing defaults is tracked in `docs/TODO.md`). The one admitted form of a
  default is the `weight_init` one: the dataclass field is the single source, the read
  is `cfg.setdefault(key, <that field>)` followed by `require_choice` (or a typed check)
  so an unknown value raises and the effective value lands in the saved
  `dex_rl_exp.yaml`, and the field's docstring states the default
- Do not materialize config data inside a step (`_critic_step`, `_actor_step`, ...) or anything it calls — convert `action_bounds` and anything else read off a config to device tensors once at construction. `torch.as_tensor` on a Python scalar or list is a host-to-device copy, which CUDA rejects on a capturing stream and which a compiled recording silently hides (Dynamo hoists it out), so it surfaces only on the uncompiled arm; and do not read the device (`.item()`, `bool(tensor)`, `nonzero`) in the step body — the recorder's sync-debug warm-up refuses it, and eager it costs a host synchronization per step
- Do not write into a step's inputs (`batch["obs"].mul_(...)`, `batch["reward"].copy_(...)`) — under a recording the gradient step's steps read the runner's shared static buffers, staged once per gradient step, so a write in one step is what the next step reads; rebind the name in the dict the step was handed instead (the exploration mix rebinds the reward)
- Do not write a mode branch (`if self.cuda_graph` / `if self.compile_mode`) in an algorithm — declare the step's math with `@optimizer_step`, order it in the steps, and hand each step to the runner from the schedule (`_sampled_gradient_step`, `_policy_epochs`, `_critic_epochs`), inside its `run_gradient_step()` block; a new refusal belongs in the runner (mode-specific) or at the algorithm's construction before `_bind_optimizer_steps` (algorithm-specific), so it is reachable without a GPU
- Do not decide on a counter or any other host value inside a step the runner records (an `if self._grad_steps % n == 0` inside `_critic_step`, an `if epoch == 0` inside `_policy_step`) — the recording freezes the side taken and replays it forever, silently; the decision belongs in the schedule, between `StepRunner.run` calls, and a new cadence is a new step behind a new `if`
- Do not hand a step a per-update tensor it did not receive as an input (the flat view, RND's cached stream, the target log-prob snapshot) — a recording reads the address it recorded, and the next update's tensor is another; gather on the host side of the schedule and pass the rows in (`train_rows`, `log_prob_target`), write results back from the schedule (`_writeback_dist_params`)
- Do not compute or store intrinsic rewards at collection time — the bonus is non-stationary, so a stored value freezes stale novelty (fatal under replay) and rollout-side computation would need RND nets + IPC sync on every dex-scale worker. Score at update time with the current module
- Do not put a `scale` (or `mode: scalar`) inside `exploration.reward_normalization` — `exploration.weight` is the stream's single scalar, applied by the algorithm at the mix
- Do not advance an exploration module's obs-whitening or `return_std` statistics from replayed minibatches — fresh, time-ordered rows once per update, then merge across ranks. `reward_std` is the one statistic defined on scored batches and advances inside `score_batch` by construction
- Do not score the off-policy bonus at collection time or store it on the ring — `_mix_intrinsic_reward` scores each sampled batch with the current predictor at the top of the critic step; and do not fold the mix into the critic update's forward, it takes an optimizer step of its own
- Do not default an `embedding.augmentation` parameter or read one with `cfg.get(key, default)` — each part opts in with `enabled: true` and then requires every key; express "off" with `enabled: false`, never by omitting the sub-block. `algo_cfg.image_aug` raises
- Do not give `embedding.augmentation.background.dir` a relative path or resolve an asset path against the CWD — use `pkg:<package>/<relpath>` (or an absolute path), and never make dex-rl import dextrah to find its assets
- Do not let a vision run continue when an enabled augmentation cannot do its job — a background dir without `*.jpg` files or a frame without its depth mask raises; do not reintroduce the warning-and-disable path

## Release packaging

The Python distribution declares its version, Python floor and base dependencies in
`setup.py`. The floor is 3.11 (`utils/recovery.py` uses `add_note`), and `ruff.toml`
targets `py311` to match. The supported installation is editable from a source
checkout, because `dex_rl.config_data.config_root()` requires the checkout configs
tree. Gymnasium, logging/checkpoint clients, vision augmentation, `language` (the
instruction text encoder and its table's cache) and `bench` (kernel benchmarks and the
`warp`/`triton` `algo_cfg.gae_impl` options) are optional extras;
Isaac Lab and Isaac Sim are installed separately, before dex-rl. Python dependency
declarations do not select or qualify the simulator/CUDA environment.
