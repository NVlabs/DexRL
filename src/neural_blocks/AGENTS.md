# AGENTS.md — neural_blocks

Guidance for the `neural_blocks` package (`src/neural_blocks`, tests in
`tests/neural_blocks_tests`). The repo's root `AGENTS.md`, its design record
`docs/design_record.md` apply here too; this file
adds the framework's contracts and how to change it, and must not contradict them. The user guide
is `docs/neural_blocks.md`; the runnable example is `examples/neural_blocks/`.

## Boundaries

- **It never imports `dex_rl`,** so another project can depend on the package alone.
  `tests/neural_blocks_tests/test_import_boundary.py` fails on any `dex_rl` import, one spelled as a
  string to `import_module` included. A helper both packages need is copied, not imported
  (`neural_blocks.utils.imports` beside `dex_rl.utils.imports`).
- **The contracts below are a public API.** Code outside this package registers blocks and losses
  here and builds with this factory, so changing a contract is an API change: audit callers across
  the workspace first, as the root `AGENTS.md` asks for any dex-rl symbol.
- **Tests, guide and example move with the code.** Tests live in `tests/neural_blocks_tests`,
  mirroring the package (`core/`, `blocks/`, `utils/`). An API change updates
  `docs/neural_blocks.md` (each snippet imports what it uses and runs on its own, outlines aside)
  and the example, which `test_examples.py` runs.

## Blocks

- **`Block` is stateless; `StatefulBlock` owns state.** `forward(bus)` reads the block's `inputs`,
  calls `_forward_impl`, and returns the write-set `{bus_key: tensor}` its `outputs` declare; it
  never mutates the bus. `BlockGraph.forward` merges each block's write-set, in order, into a copy
  of the bus it was given.
- **Wiring is a `KeySpec`: a dict or a list.** Dict `inputs` (`{param: bus_key}`) become keyword
  arguments, and a key missing from the bus passes `None`, so an input can be optional; list
  `inputs` are positional, and a missing key raises. Dict `outputs` (`{result_name: bus_key}`) need
  a dict return holding every declared name; list `outputs` take a tensor, tuple or list matched by
  position.
- **`predict(bus)`** runs `_predict_impl` (by default `_forward_impl`) on `predict_inputs` /
  `predict_outputs`, which default to `inputs` / `outputs`.
- **`aux` holds a block's diagnostics.** `self.aux` is cleared at the start of every forward and
  predict; `BlockGraph.get_aux()` snapshots every block's, a nested one keyed `{name}.{path}`. A
  block's own loss term goes there, under `"loss"` by convention.
- **Checkpoint and freeze apply after construction, by the metaclass** (`_init_weights`), whether
  the factory or a caller builds the block, so a subclass only builds its layers in `__init__`.
  `checkpoint` loads with `weights_only=True`, unwraps a `model_state_dict` / `state_dict` entry,
  keeps only keys under `checkpoint_prefix` (stripped; none matching raises) and loads non-strictly,
  printing missing and unexpected keys.

## Bus shape

- **The framework checks one thing: every bus tensor has a batch dimension** (`check_bus_shape`).
  `(B,)` per-sample values are valid (`log_prob`, `value`); a 0-D scalar is refused, and belongs on
  `aux`. Rank beyond dim 0 is each block's contract: dim 1 is the time/sequence axis where a block
  has one, and a block with stricter requirements checks them in `_forward_impl`. A package may
  adopt a stricter convention for its own blocks; the framework does not impose one.
- **Blocks compose by shape, not by key name.** Bus keys are wiring labels, renamed freely in the
  config; swapping one block for another needs compatible shapes on the keys it reads and writes.

## State

- **State lives on the block, never on the bus.** `self._state` is a torch pytree of tensors,
  created on the first forward or predict by `init_state(batch_size, device, dtype)` from the first
  input tensor, or eagerly by `BlockGraph.init_state`. `_forward_impl` reads and rebinds
  `self._state`. `.to()` / `.cuda()` move it with the module.
- **`reset_state(dones)` masks dimension `_state_batch_dim` of every state tensor**: 1 by default,
  the `(layers, batch, hidden)` layout of torch's recurrent modules. A block whose state is
  batch-first sets 0; the wrong value is a shape error, or, when the sizes happen to agree, the
  wrong envs reset.
- **The graph drives the lifecycle**: `init_state`, `get_state` / `set_state` (keyed by graph name,
  `{name}.{path}` for a nested block; `set_state` skips keys it is not given), `reset_state(dones)`,
  `detach_state`, `clear_state` (state to `None`; the next forward initializes it again, for
  IID-batch training) and `set_parallel` (compute mode for sequence blocks, numerically equivalent).

## Configs, registry and factory

- **Every registered block has its own `BlockConfig` subclass, every loss its own `LossConfig`
  subclass**, even an empty one: `register_block` maps the config class back to the block
  (`BLOCKS_BY_CONFIG`), so two blocks sharing one config class leave it pointing at the last
  registered. A block registers under its class name; a second registration of a name raises.
- **A field with no sensible default has none.** `BlockConfig`'s own optional fields are
  keyword-only, which lets a subclass declare required fields; a width left out of a config then
  fails at construction instead of building a zero-width layer. `from_dict` is the override point
  for aliases, coercion and migrations.
- **`parse_block_config` turns a dict into a typed config**: a registered `type`; a dotted `type`
  (`WrapModuleConfig`: keys that are not `BlockConfig` fields become the module's constructor
  arguments, and the class must be an `nn.Module` subclass, checked before construction); or no
  `type` and a `shared_with` (`SharedBlockConfig`). An `inner` entry is parsed recursively, and
  `build_block_from_config` builds it first and passes it to the wrapper as `inner_block=`. Build
  single blocks with `build_block_from_dict` or `build_block_from_config`.
- **A graph is a named dict.** `BlockGraphConfig` holds `{name: BlockConfig}` and `verbose` (prints
  `summary()` on build); `BlockGraph` keeps an `nn.ModuleDict`. The name is the block's identity
  (state, aux, `shared_with`), insertion order is execution order, and a config has no name field.
  The five ways to build one are in the guide; iterate `graph.blocks.values()`, since a `ModuleDict`
  yields its keys.
- **`shared_with` names an earlier entry.** The shared entry runs the source's `_forward_impl` /
  `_predict_impl` on its own wiring and reports the source's parameters; `freeze` or `checkpoint` on
  it raises, since they belong on the source.
- **`BlockGraph.validate(initial_keys)`** checks every block's `inputs` and `predict_inputs` against
  the keys available before it: the initial ones plus earlier blocks' `outputs` and
  `predict_outputs`.
- **Activations resolve by name** through `resolve_activation`; `activation_names()` is the one
  list.

## Losses

- **`Loss.forward(bus)`** reads `inputs`, runs `_compute_impl` and returns `{name: 0-D scalar}` per
  `outputs`; it never writes to the bus. `CompositeLoss` returns `(total, components)`: the sum over
  losses of `weight` times the sum of that loss's components, and the unweighted components by name.
  Build one with `CompositeLoss.from_config(CompositeLossConfig.from_dict(entries))`.
- **A dotted loss `type` is wrapped by `WrapModuleLoss`**: an `nn.Module` subclass is constructed
  with the remaining keys; a function is used as is and takes none (keys left over raise).
- **Two channels, by purpose:** a block's own loss term on `aux["loss"]`, the training objective
  through `CompositeLoss`.

## `_include` and loading

- **`load_yaml(path)` resolves `_include` before returning**; `yaml.safe_load` does not. An included
  file must be a mapping; the including mapping's other keys override its top-level keys (a nested
  mapping is replaced whole); paths resolve against the including file.
  `register_include_scheme(name, resolver)` adds `name:<path>` globally; a package registers its
  own schemes when it is imported.
- **Configs are trusted input.** A dotted `type` imports its module, running its top-level code,
  and constructs the class with the config's arguments (the `nn.Module` check is no sandbox);
  `_include` reads any path it names; `checkpoint` loads a file the config chooses.
