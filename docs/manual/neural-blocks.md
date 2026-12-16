<div id="neural-blocks"></div>

# neural_blocks: compose reusable model graphs

`neural_blocks` is the model-building framework that ships with DexRL. A model is
a graph of **blocks** that read and write named tensors. The graph, its wiring
and every block's size live in configuration, so swapping or resizing a block,
rewiring the graph or loading pretrained weights is a configuration edit. A new
kind of block has a class, its own configuration class and a registration decorator.

It is a domain-agnostic PyTorch library, installed with DexRL as its own
top-level package. It never imports `dex_rl`, so another project can build on it
alone. DexRL builds its policies and critics with it.

## What it gives you

| Feature | What it does |
| --- | --- |
| Named tensor bus | Blocks read and write named tensors; the config declares the wiring, not the Python code |
| `Block` and `StatefulBlock` | A block returns only its declared outputs and never mutates the bus; a stateful block (RNN, SSM, KV cache) keeps its state on the block, never on the bus |
| Graph-driven state lifecycle | `init_state`, `get_state` / `set_state`, `reset_state(dones)`, `detach_state` and `clear_state` for per-sample resets, truncated backpropagation through time, snapshots and IID batches |
| Separate prediction path | `predict_inputs` / `predict_outputs` wire `predict()` differently from `forward()`, for example to read fewer inputs or write other output keys |
| Wiring validation | `graph.validate(initial_keys)` checks input keys against the union of earlier forward and prediction outputs |
| Wrap stateless modules | A dotted class path such as `torch.nn.Linear` wraps a module with batched tensor inputs and outputs as a block; use `StatefulBlock` for recurrent state. A dotted loss type wraps an `nn.Module` or callable as a `Loss` through `WrapModuleLoss`, without a subclass |
| Losses | A `Loss` reads bus tensors and returns named scalars; `CompositeLoss` returns their weighted total and the components |
| Weight sharing | A graph entry with `shared_with` reuses an earlier block's weights with its own wiring |
| Pretrained, frozen blocks | `checkpoint` and `checkpoint_prefix` load a block's weights, and `freeze` fixes them, when the block is built |
| Diagnostics | Each block's `aux` dictionary is collected across the graph by `graph.get_aux()` |
| Config composition | `_include` pulls in a preset file; include schemes such as `myscheme:path` resolve presets from anywhere |
| Five ways to build the same graph | From block objects, one block at a time, or from typed configs, a dictionary or a YAML file; the configuration routes all build through the same factory |

## Build and run a graph

This complete example runs on CPU with only PyTorch and `neural_blocks`. Two
`torch.nn.Linear` modules become blocks without any subclass; the configuration
names them, wires them and gives the head a separate prediction output:

```python
import torch
from neural_blocks import BlockGraph, BlockGraphConfig

graph_cfg = {
    "encoder": {
        "type": "torch.nn.Linear", "in_features": 16, "out_features": 32,
        "inputs": ["obs"], "outputs": ["emb"],
    },
    "head": {
        "type": "torch.nn.Linear", "in_features": 32, "out_features": 4,
        "inputs": ["emb"], "outputs": ["out"], "predict_outputs": ["action"],
    },
}
graph = BlockGraph.from_config(BlockGraphConfig.from_dict(graph_cfg, verbose=False))
graph.validate({"obs"})

obs = torch.randn(8, 16)
bus = graph.forward({"obs": obs})
assert sorted(bus) == ["emb", "obs", "out"] and bus["out"].shape == (8, 4)
assert graph.predict({"obs": obs})["action"].shape == (8, 4)
```

`encoder` and `head` are the blocks' names, and the graph runs them in that
order. The encoder writes the bus key `emb`, which the head reads. `forward`
returns a new bus holding the inputs and every block's outputs; `predict` runs
the same blocks on their prediction wiring, so the head writes `action` instead
of `out`. Validation checks input keys against the initial keys and the union of
earlier forward and prediction outputs; it does not check tensor shapes or validate
each execution path separately. Run both paths when their wiring differs. Every
bus tensor has the batch dimension first.

The same graph as a configuration file:

```yaml
graph:
  encoder:
    type: torch.nn.Linear
    in_features: 16
    out_features: 32
    inputs: [obs]
    outputs: [emb]
  head:
    type: torch.nn.Linear
    in_features: 32
    out_features: 4
    inputs: [emb]
    outputs: [out]
    predict_outputs: [action]
```

Load it with `neural_blocks.utils.yaml_load.load_yaml`, which resolves
`_include`, and pass its `graph` section to `BlockGraphConfig.from_dict`. To
write your own block class, give it its own `BlockConfig` subclass through
`config_cls` and register it with `@register_block` as shown in
[adding a block](../neural_blocks.md#adding-a-block); a registered block is
named by its class name in `type`.

For a longer tour, run the bundled CPU example from the DexRL checkout. It
builds one model five ways, trains it with a `CompositeLoss`, and walks through
prediction, validation, weight sharing and a stateful block:

```bash
CUDA_VISIBLE_DEVICES= python examples/neural_blocks/basic_usage.py
```

## How DexRL uses it

DexRL builds the networks of its actor, value critics, Q-critic ensembles and
exploration module from `BlockGraph`s declared in the learning recipe; DexRL's
own classes wrap those graphs, for example to hold an ensemble's members and
targets. A recipe's `policy.graph` is a `neural_blocks` graph:

- **A block library.** DexRL registers state and vision encoders (MLP, LSTM,
  image, CNN and tactile encoders), fusion blocks, MLP heads, a Gaussian action
  head and linear or categorical value heads. Each has an architecture-only
  preset under `configs/blocks/`, such as the
  [MLP encoder preset](../../configs/blocks/encoders/mlp.yaml), that a recipe
  includes and wires.
- **The `dexrl:` include scheme.** Importing `dex_rl` registers it, so a recipe
  in another repository can write `_include: dexrl:blocks/encoders/mlp.yaml`.
- **Roles by declared output.** A critic finds its value head by the bus key
  the block declares as its output, `value`, rather than by the block's class.
- **RL behavior around the graph.** The policy adds observation normalization
  and recurrent-state handling; the algorithms define their own losses and
  optimizer steps.

To change a DexRL model, start from
[wire a graph of named blocks](configuration.md#wire-a-graph-of-named-blocks)
and the [policy-graph tutorial](tutorial-policy-model.md). To add a block to
the library, see [extend DexRL](extending.md).

## Go deeper

- The [`neural_blocks` guide](../neural_blocks.md) covers every feature above
  with examples: stateful blocks, losses, auto-wrapping, weight sharing,
  pretrained blocks and `_include`.
- The [runnable example](../../examples/neural_blocks/basic_usage.py) and the
  [public API](../../src/neural_blocks/__init__.py) are in the repository.

:::{warning}
Graph configurations are trusted input. A dotted `type` imports its module,
running its top-level code, and constructs the named module class. This can execute
arbitrary code. `_include` reads the path it names and `checkpoint` loads the file
it names. Build graphs only from configurations you trust.
:::
