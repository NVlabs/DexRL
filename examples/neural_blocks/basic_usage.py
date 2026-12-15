"""Try the neural_blocks framework, start to finish.

Run from a dex-rl checkout (or with dex-rl installed from one):

    python examples/neural_blocks/basic_usage.py

1. One model, built five ways: from block objects, with BlockGraph.add, from typed configs, from a
   dict, and from a YAML file that _includes a block preset (graph.yaml and blocks/mlp.yaml, beside
   this script). That last route is how dex-rl builds its own policies and critics.
2. Training it: forward, a CompositeLoss, backward and an optimizer step; then predict on its own
   wiring, validate catching a miswired key, and the blocks' aux diagnostics.
3. Auto-wrapped nn.Modules, weight sharing, and a stateful block's lifecycle.

It uses only neural_blocks and torch, on the CPU. docs/neural_blocks.md explains each piece.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
from torch import Tensor

from neural_blocks import (
    Block,
    BlockConfig,
    BlockGraph,
    BlockGraphConfig,
    CompositeLoss,
    CompositeLossConfig,
    Loss,
    LossConfig,
    StatefulBlock,
    register_block,
    register_loss,
)
from neural_blocks.utils.yaml_load import load_yaml

HERE = Path(__file__).resolve().parent

# --- A custom block and a custom loss ---


@dataclass
class MLPConfig(BlockConfig):
    # No defaults: a config that leaves a width out fails when it is built, instead of building a
    # zero-width layer
    input_dim: int
    hidden_dim: int
    output_dim: int


@register_block
class MLP(Block[MLPConfig]):
    """Linear -> ELU -> Linear over the feature dim of a (B, T, F) input."""

    config_cls = MLPConfig

    def __init__(self, cfg: MLPConfig) -> None:
        super().__init__(cfg)
        self.net = nn.Sequential(
            nn.Linear(cfg.input_dim, cfg.hidden_dim),
            nn.ELU(),
            nn.Linear(cfg.hidden_dim, cfg.output_dim),
        )

    def _forward_impl(self, x: Tensor) -> Dict[str, Tensor]:
        out = self.net(x)
        self.aux["mean_abs"] = out.detach().abs().mean()  # a diagnostic, cleared every forward
        return {"embedding": out}


@dataclass
class EmbeddingL2LossConfig(LossConfig):
    pass


@register_loss
class EmbeddingL2Loss(Loss):
    """Mean squared magnitude of an embedding: a small regularizer."""

    config_cls = EmbeddingL2LossConfig

    def _compute_impl(self, emb: Tensor) -> Tensor:
        return emb.pow(2).mean()


# --- 1. One model, built five ways ---

# The two blocks' fields, shared by the Python routes below; graph.yaml spells the same model.
ENC: Dict[str, Any] = dict(
    input_dim=16, hidden_dim=32, output_dim=32, inputs={"x": "obs"}, outputs={"embedding": "emb"}
)
HEAD: Dict[str, Any] = dict(
    input_dim=32,
    hidden_dim=32,
    output_dim=4,
    inputs={"x": "emb"},
    outputs={"embedding": "pred"},
    predict_outputs={"embedding": "action"},
)


def from_block_objects() -> BlockGraph:
    """Construct the blocks yourself and hand the graph a {name: block} dict."""
    return BlockGraph({"enc": MLP(MLPConfig(**ENC)), "head": MLP(MLPConfig(**HEAD))})


def with_add() -> BlockGraph:
    """Start empty and add blocks one at a time; they run in the order added."""
    return BlockGraph().add("enc", MLP(MLPConfig(**ENC))).add("head", MLP(MLPConfig(**HEAD)))


def from_typed_configs() -> BlockGraph:
    """Typed configs, no type strings: each config class names its block through the registry."""
    cfg = BlockGraphConfig(
        blocks={"enc": MLPConfig(**ENC), "head": MLPConfig(**HEAD)}, verbose=False
    )
    return BlockGraph.from_config(cfg)


def from_dict() -> BlockGraph:
    """A plain dict, each entry naming its block by `type`: the shape a config file holds."""
    raw = {"enc": {"type": "MLP", **ENC}, "head": {"type": "MLP", **HEAD}}
    return BlockGraph.from_config(BlockGraphConfig.from_dict(raw, verbose=False))


def from_yaml_file() -> BlockGraph:
    """A YAML file, its _include directives resolved by load_yaml."""
    cfg = load_yaml(HERE / "graph.yaml")
    return BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"], verbose=False))


def example_five_ways() -> None:
    print("=== 1. One model, five ways ===")

    builders = [from_block_objects, with_add, from_typed_configs, from_dict, from_yaml_file]
    # The config routes pass verbose=False, so building prints nothing; one summary is shown here
    graphs = [build() for build in builders]
    print(graphs[0].summary())

    # Same model: the same blocks under the same names, and, loaded with the first graph's weights,
    # the same forward and predict outputs (predict writes `action`, through the head's own wiring)
    obs = torch.randn(4, 1, 16)
    reference = graphs[0]
    want_forward = reference.forward({"obs": obs})
    want_predict = reference.predict({"obs": obs})
    same = True
    for build, graph in zip(builders[1:], graphs[1:]):
        graph.load_state_dict(reference.state_dict())
        forward, predict = graph.forward({"obs": obs}), graph.predict({"obs": obs})
        match = (
            list(graph.blocks) == list(reference.blocks)
            and [type(b) for b in graph.blocks.values()]
            == [type(b) for b in reference.blocks.values()]
            and forward.keys() == want_forward.keys()
            and predict.keys() == want_predict.keys()
            and all(torch.equal(forward[k], want_forward[k]) for k in forward)
            and all(torch.equal(predict[k], want_predict[k]) for k in predict)
        )
        same = same and match
        print(f"  {build.__name__:<20} same as {builders[0].__name__}: {match}")
    print(f"All five build the same model: {same}\n")


# --- 2. Training it ---


def example_training() -> None:
    print("=== 2. Training ===")

    cfg = load_yaml(HERE / "graph.yaml")
    graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"], verbose=False))
    losses = CompositeLoss.from_config(CompositeLossConfig.from_dict(cfg["loss"], verbose=False))
    graph.validate({"obs", "target"})
    optimizer = torch.optim.Adam(graph.parameters(), lr=1e-2)

    # Learn to copy the first four features of the observation
    obs = torch.randn(256, 1, 16)
    target = obs[..., :4]
    history = []
    for _ in range(50):
        bus = graph.forward({"obs": obs, "target": target})  # the bus now also holds emb and pred
        total, components = losses(bus)  # weighted sum, and each loss's unweighted value
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        history.append(total.item())
    print(f"Loss {history[0]:.3f} -> {history[-1]:.3f}, components {sorted(components)}")
    print(f"Training reduced the loss: {history[-1] < history[0]}")

    # predict() follows the predict wiring: the head writes `action` instead of `pred`
    with torch.no_grad():
        out = graph.predict({"obs": obs})
    print(f"predict() wrote: {sorted(set(out) - {'obs'})}")

    # Per-block diagnostics from the last forward
    aux = {
        name: {k: round(v.item(), 3) for k, v in d.items()} for name, d in graph.get_aux().items()
    }
    print(f"get_aux(): {aux}")

    # validate() names a miswired key before anything runs
    typo = BlockGraph(
        {"enc": MLP(MLPConfig(**ENC)), "head": MLP(MLPConfig(**{**HEAD, "inputs": {"x": "embb"}}))}
    )
    try:
        typo.validate({"obs"})
    except ValueError as err:
        print(f"validate() caught a miswired key: {err}\n")


# --- 3. Auto-wrapped modules, weight sharing, state ---


def example_wrap_module() -> None:
    """Any nn.Module is a block when named by its dotted class path."""
    print("=== 3a. Auto-wrapped nn.Module ===")

    cfg = {
        "linear": {
            "type": "torch.nn.Linear",
            "in_features": 16,
            "out_features": 32,
            "inputs": ["obs"],
            "outputs": ["emb"],
        },
        "norm": {
            "type": "torch.nn.LayerNorm",
            "normalized_shape": 32,
            "inputs": ["emb"],
            "outputs": ["emb"],
        },
        "head": {"type": "MLP", **HEAD},
    }
    # verbose defaults to True: building prints the graph's summary, wrapped modules included
    graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg))
    graph.validate({"obs"})

    out = graph.forward({"obs": torch.randn(4, 1, 16)})
    print(f"Output: {tuple(out['pred'].shape)}\n")


def example_weight_sharing() -> None:
    """Two entries share one block's weights and read different inputs."""
    print("=== 3b. Weight sharing ===")

    cfg = {
        "left_enc": {
            **ENC,
            "type": "MLP",
            "inputs": {"x": "left"},
            "outputs": {"embedding": "left_emb"},
        },
        "right_enc": {
            "shared_with": "left_enc",
            "inputs": {"x": "right"},
            "outputs": {"embedding": "right_emb"},
        },
    }
    graph = BlockGraph.from_config(
        BlockGraphConfig.from_dict(cfg)
    )  # prints the summary: a SharedBlock

    out = graph.forward({"left": torch.randn(4, 1, 16), "right": torch.randn(4, 1, 16)})
    print(f"Left emb:  {tuple(out['left_emb'].shape)}")
    print(f"Right emb: {tuple(out['right_emb'].shape)}")

    left = next(graph.blocks["left_enc"].parameters())
    right = next(graph.blocks["right_enc"].parameters())
    print(f"Weights shared: {left is right}\n")


@dataclass
class RecurrentSumConfig(BlockConfig):
    dim: int


@register_block
class RecurrentSum(StatefulBlock[RecurrentSumConfig]):
    """Toy recurrent block: keeps a running sum of its projected inputs across calls.

    The state is one (dim,) vector per env, batch-first, so `_state_batch_dim` is 0 (the default,
    1, is the (layers, batch, hidden) layout of torch's recurrent modules).
    """

    config_cls = RecurrentSumConfig
    _state_batch_dim = 0

    def __init__(self, cfg: RecurrentSumConfig) -> None:
        super().__init__(cfg)
        self.proj = nn.Linear(cfg.dim, cfg.dim)

    def init_state(self, batch_size: int, device: torch.device | str, dtype: torch.dtype) -> Tensor:
        return torch.zeros(batch_size, self.cfg.dim, device=device, dtype=dtype)

    def _forward_impl(self, x: Tensor) -> Dict[str, Tensor]:
        # x: (B, T, D). Fold the input, summed over T, into the running state.
        self._state = self._state + self.proj(x).sum(dim=1)
        return {"embedding": x + self._state.unsqueeze(1)}


def example_stateful_block() -> None:
    """Stateful block lifecycle: lazy init, state carry, snapshot/restore, reset, clear."""
    print("=== 3c. Stateful block ===")

    graph = BlockGraph(
        {
            "rsum": RecurrentSum(
                RecurrentSumConfig(inputs={"x": "obs"}, outputs={"embedding": "out"}, dim=8)
            ),
        }
    )

    # The state is created on the first forward, from the input's batch size, device and dtype
    graph.forward({"obs": torch.randn(4, 3, 8)})
    print(f"State after the first forward: {tuple(graph.get_state()['rsum'].shape)}")

    # It carries across calls
    graph.forward({"obs": torch.randn(4, 3, 8)})

    # Snapshot and restore
    snapshot = graph.get_state()
    graph.forward({"obs": torch.randn(4, 3, 8)})
    graph.set_state(snapshot)
    print("Restored a snapshot with get_state / set_state")

    # Zero the state of finished envs only (the RL dones mask)
    graph.reset_state(torch.tensor([True, False, True, False]))
    state = graph.get_state()["rsum"]
    zeroed = [i for i in range(state.shape[0]) if not state[i].any()]
    print(f"reset_state(dones): zeroed envs {zeroed}")

    # Clear all state: the next forward initializes it again (IID-batch training)
    graph.clear_state()
    print(f"clear_state(): state is {graph.get_state()['rsum']}\n")


if __name__ == "__main__":
    torch.manual_seed(0)
    example_five_ways()
    example_training()
    example_wrap_module()
    example_weight_sharing()
    example_stateful_block()
