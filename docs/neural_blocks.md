# neural_blocks — the block-graph framework

`src/neural_blocks` is the framework dex-rl's networks are built from. Everything is a block: a
network is a YAML graph of blocks wired by named tensors, swapping a component is a config change,
and adding one is a class plus `@register_block`. It never imports `dex_rl`, so another project can
build on it alone. Blocks and losses defined in any package register into the same registry when
that package is imported, so one graph can mix blocks from several packages.

To try it, run `python examples/neural_blocks/basic_usage.py` from the checkout, on the CPU: it
builds one model five ways (below), trains it with a `CompositeLoss`, runs `predict` and `validate`,
wraps `nn.Module`s, shares weights and walks a stateful block through its lifecycle. The snippets
below are excerpts: each imports what it uses, and names such as `cfg` (a loaded config) or `bus` (a
graph's tensors) stand for your own.

## Concepts

- **Named tensor bus** -- blocks read and write named tensors. The wiring is in the config, not in
  Python.
- **Bus shape** -- every bus tensor has a batch dimension first: `(B,)` per-sample values are
  fine, a 0-D scalar is not (it goes on `aux`). Beyond that a block decides: dim 1 is the
  time/sequence axis where a block has one. Composability depends on compatible shapes, never on
  key names.
- **`Block` and `StatefulBlock`** -- the two block ABCs, with one signature: `forward(bus)` returns
  the block's declared outputs `{bus_key: tensor}` and never mutates the bus. A stateful block (RNN,
  SSM, KV cache) owns its state, initialized lazily on the first forward; state never goes on the
  bus.
- **State lifecycle on the graph** -- `init_state` / `get_state` / `set_state` /
  `reset_state(dones)` / `detach_state` / `clear_state`: per-env reset, BPTT truncation,
  snapshot/restore and IID batches.
- **Per-block diagnostics via `aux`** -- each block's `self.aux: Dict[str, Tensor]` is cleared at
  the start of every forward; `graph.get_aux()` snapshots it from every block, nested ones
  included.
- **Losses** -- a `Loss` reads named bus tensors and returns named scalars; `CompositeLoss` sums a
  list of them by `weight` and returns `(total, components)`.
- **Flexible I/O** -- `inputs` / `outputs` are dicts (named) or lists (positional); `_forward_impl`
  may return a dict, tuple, list or single tensor.
- **Separate predict path** -- `predict_inputs` / `predict_outputs` wire `predict()`; they default
  to `inputs` / `outputs`.
- **Auto-wrap any `nn.Module`** -- a dotted class path as the block or loss `type`, no subclass.
- **Graph validation** -- `graph.validate(initial_keys)` names a missing bus key at startup.
- **Checkpoint, freeze, sharing** -- `checkpoint` / `checkpoint_prefix` and `freeze` are block
  config fields, applied when the block is built; a graph entry with `shared_with` shares another
  block's weights.
- **`_include` composition** -- a config pulls in another YAML file via `_include`.

## Building and running a graph

A graph is an ordered `{name: block}` mapping; the name is the block's identity (state snapshots,
aux keys, `shared_with`), and blocks run in insertion order. It can be built five ways, all giving
the same model (the example script builds one model each way and checks that):

| From | Call |
|---|---|
| Block objects | `BlockGraph({"enc": MyBlock(MyConfig(...)), ...})` |
| One block at a time | `BlockGraph().add("enc", MyBlock(MyConfig(...)))`, chainable |
| Typed configs | `BlockGraph.from_config(BlockGraphConfig(blocks={"enc": MyConfig(...), ...}))` |
| A dict | `BlockGraph.from_config(BlockGraphConfig.from_dict({"enc": {"type": "MyBlock", ...}}))` |
| A YAML file | `load_yaml(path)` (resolves `_include`), then the dict route on its graph section |

The config routes resolve each block through the registry: a typed config by its class, a dict
entry by its `type` (a registered name, or a dotted `nn.Module` path that is wrapped). The YAML
route is how dex-rl builds its policies and critics. Here is the dict route:

```python
import torch
from neural_blocks import BlockGraph, BlockGraphConfig

cfg = {
    "enc": {"type": "torch.nn.Linear", "in_features": 16, "out_features": 32,
            "inputs": ["obs"], "outputs": ["emb"]},
    "head": {"type": "torch.nn.Linear", "in_features": 32, "out_features": 4,
             "inputs": ["emb"], "outputs": ["out"]},
}
graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg))
graph.validate({"obs"})

bus = graph.forward({"obs": torch.randn(8, 1, 16)})   # training: obs, emb and out
bus = graph.predict({"obs": torch.randn(8, 1, 16)})   # inference
```

A stateful graph keeps its state between calls until told otherwise. In outline:

```python
# Recurrent inference: state carries across calls
for chunk in stream:
    out = graph.forward({"obs": chunk})
    state = graph.get_state()      # snapshot for a buffer / replay
    graph.reset_state(dones)       # zero the state of finished envs
    graph.detach_state()           # truncate BPTT history

# IID-batch training: fresh state per batch
for batch in loader:
    graph.clear_state()
    out = graph.forward({"obs": batch})
```

## Adding a block

`@register_block` registers the class under its own name. Every registered block has its own
config subclass, even an empty one: the config-class → block-class registry needs it. A field with
no sensible default has none, so a config that leaves it out fails when it is built (the base
class's own optional fields are keyword-only, which allows it).

```python
from dataclasses import dataclass
from typing import Dict

import torch.nn as nn
from neural_blocks import Block, BlockConfig, register_block
from torch import Tensor


@dataclass
class MyConfig(BlockConfig):
    hidden_dim: int


@register_block
class MyBlock(Block[MyConfig]):
    config_cls = MyConfig

    def __init__(self, cfg: MyConfig) -> None:
        super().__init__(cfg)
        self.net = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)

    def _forward_impl(self, x: Tensor) -> Dict[str, Tensor]:
        return {"embedding": self.net(x)}
```

```yaml
graph:
  my_block:
    type: MyBlock
    hidden_dim: 64
    inputs: {x: obs}
    outputs: {embedding: emb}
```

## Adding a stateful block

`StatefulBlock` adds `init_state`, called lazily on the first forward (or eagerly through
`graph.init_state`), and a `_forward_impl` that reads and writes `self._state`. State is a torch
pytree of tensors. `reset_state(dones)` masks the dimension `_state_batch_dim` names: 1 by default,
the `(layers, batch, hidden)` layout of torch's recurrent modules; a block whose state is
batch-first sets it to 0.

```python
from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
from neural_blocks import BlockConfig, StatefulBlock, register_block
from torch import Tensor


@dataclass
class MyRNNConfig(BlockConfig):
    hidden_dim: int


@register_block
class MyRNN(StatefulBlock[MyRNNConfig]):
    config_cls = MyRNNConfig
    _state_batch_dim = 0  # state is (B, hidden)

    def __init__(self, cfg: MyRNNConfig) -> None:
        super().__init__(cfg)
        self.cell = nn.GRUCell(cfg.hidden_dim, cfg.hidden_dim)

    def init_state(self, batch_size: int, device: torch.device | str, dtype: torch.dtype) -> Tensor:
        return torch.zeros(batch_size, self.cfg.hidden_dim, device=device, dtype=dtype)

    def _forward_impl(self, x: Tensor) -> Dict[str, Tensor]:
        # x: (B, T, D); the state never goes on the bus
        outs = []
        for t in range(x.size(1)):
            self._state = self.cell(x[:, t], self._state)
            outs.append(self._state)
        self.aux["mean_act"] = torch.stack(outs).mean()  # optional diagnostic
        return {"embedding": torch.stack(outs, dim=1)}
```

## Losses

Two channels, neither of which writes scalars to the bus. A block's own loss term (a KL, a
regularizer) goes on `self.aux` and the trainer collects it from `graph.get_aux()`. The training
objective goes through `CompositeLoss`:

```python
from dataclasses import dataclass

import torch.nn.functional as F
from neural_blocks import Loss, LossConfig, register_loss
from torch import Tensor


@dataclass
class CrossEntropyLossConfig(LossConfig):
    pass


@register_loss
class CrossEntropyLoss(Loss):
    config_cls = CrossEntropyLossConfig

    def _compute_impl(self, logits: Tensor, target: Tensor) -> Tensor:
        # logits: (B, T, C), target: (B, T) Long
        B, T, C = logits.shape
        return F.cross_entropy(logits.reshape(B * T, C), target.reshape(-1))
```

```yaml
loss:
  - type: CrossEntropyLoss              # a registered Loss
    inputs: {logits: output, target: targets}
    outputs: [ce]
    weight: 1.0
  - type: torch.nn.MSELoss              # auto-wrapped by WrapModuleLoss
    inputs: {input: prediction, target: returns}
    outputs: [mse]
    weight: 0.5
```

```python
from neural_blocks import CompositeLoss, CompositeLossConfig

composite = CompositeLoss.from_config(CompositeLossConfig.from_dict(cfg["loss"]))
total, components = composite(bus)   # total: weighted sum; components: {ce: ..., mse: ...}
total.backward()
```

## Auto-wrapping nn.Modules

A stateless `nn.Module` is a block without a subclass; the keys that are not block config are its
constructor arguments. The class must be an `nn.Module` subclass, checked before it is constructed.

```yaml
graph:
  linear:
    type: torch.nn.Linear
    in_features: 64
    out_features: 128
    inputs: [obs]
    outputs: [emb]
```

A module with internal state (LSTM, GRU, a KV cache) needs a `StatefulBlock` subclass: the wrapper
does not model state.

## Weight sharing

`shared_with: <key>` shares the weights of a block declared earlier in the graph, with its own
wiring. The entry has no `type`, and `freeze` / `checkpoint` go on the source block: a shared entry
that sets either raises.

```yaml
graph:
  left_enc:
    type: MyEncoder
    inputs: {x: left_camera}
    outputs: {embedding: left_emb}
  right_enc:
    shared_with: left_enc
    inputs: {x: right_camera}
    outputs: {embedding: right_emb}
```

## Pretrained, frozen blocks

```yaml
graph:
  encoder:
    type: MyEncoder
    inputs: {x: obs}
    outputs: {embedding: emb}
    checkpoint: /path/to/pretrained.pt
    checkpoint_prefix: backbone.
    freeze: true
```

## `_include`

A mapping holding `_include: <path>` is replaced by the loaded file, and the mapping's other keys
override the file's top-level keys (a nested mapping is replaced whole, not merged). Paths resolve
relative to the file they appear in, and included files may include others. A registered scheme
resolves a path from anywhere: after

```python
from pathlib import Path

from neural_blocks.utils.yaml_load import register_include_scheme

BASE_DIR = Path("/path/to/my/configs")
register_include_scheme("myscheme", lambda p: BASE_DIR / p)
```

`_include: myscheme:blocks/x.yaml` reads `BASE_DIR/blocks/x.yaml`. dex-rl registers `dexrl:` for
its `configs/`. Load config files with `neural_blocks.utils.yaml_load.load_yaml`, which resolves
`_include`; `yaml.safe_load` does not.

## Configs are trusted input

A graph config decides what runs and what is read:

- A dotted `type` imports its module, running that module's top-level code, and then constructs the
  class with the arguments the config gives. The `nn.Module` check only refuses a class that is not
  a module; it is not a sandbox.
- An `_include` reads whatever path it names. YAML is parsed with `yaml.safe_load`, so nothing in
  an included file executes.
- A block's `checkpoint` is a path the config chooses. It loads with
  `torch.load(..., weights_only=True)`: a restricted unpickler that admits tensors, primitive and
  container types and torch's allowlist of globals, not arbitrary pickled code. That narrows what a
  checkpoint can do; it does not make an untrusted one safe.

Build graphs only from configs you trust, never from user-supplied or downloaded ones.
