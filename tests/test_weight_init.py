"""``weight_init: default | orthogonal`` — declared per network (policy, q_critic, critic,
algo_cfg.exploration), applied where the zero-bias pass already runs.

``default`` must be bitwise what a config without the key builds and PyTorch's init (which is not
orthonormal, so the checks have teeth); ``orthogonal`` must give every ``nn.Linear`` it reaches
orthonormal weights and a zero bias, except a layer a block initialized deliberately
(``preserve_weight``) or loaded from a file, skip attention whole, refuse an unflagged zero-weight
Linear, and each site must refuse an unknown mode naming the config path.
"""
from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import pytest
import torch
from torch import nn

from dex_rl.algos.exploration import build_exploration_module
from dex_rl.algos.exploration.rnd import RND
from dex_rl.models.build import build_critic_from_config
from dex_rl.models.critics.critic import Critic
from dex_rl.models.critics.q_critic import QCritic
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.weight_init import (
    DEFAULT_WEIGHT_INIT,
    WEIGHT_INITS,
    apply_weight_init,
    validate_weight_init,
)
from neural_blocks import Block, BlockConfig, BlockGraph, build_block_from_dict, register_block
from tests.fixtures import (
    assert_orthogonal,
    is_orthonormal,
    linears,
    make_critic_cfg,
    make_lstm_policy_cfg,
    make_policy_cfg,
    make_q_critic_cfg,
    make_rnd_cfg,
)

OBS, ACT, N = 6, 3, 4


def _state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


T = TypeVar("T")


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _seeded(build: Callable[[], T], seed: int = 0) -> T:
    torch.manual_seed(seed)
    return build()


def _assert_pytorch_init(module: nn.Module) -> None:
    """PyTorch's Linear init is never orthonormal, so a default build must fail the check."""
    assert not all(is_orthonormal(m.weight) for m in linears(module))


def _rnd(weight_init: str | None = None) -> RND:
    cfg = make_rnd_cfg(OBS)
    if weight_init is not None:
        cfg["weight_init"] = weight_init
    algo_cfg = {"obs_shape": (OBS,), "action_shape": (ACT,), "critic_obs_shape": None,
                "obs_keys_shapes": {"obs": (OBS,)}, "num_envs": N}
    module = build_exploration_module(cfg, algo_cfg=algo_cfg, num_envs=N, gamma=0.99, device="cpu")
    assert isinstance(module, RND)
    return module


# ---------------------------------------------------------------- the helper

def test_modes_and_validation():
    assert WEIGHT_INITS == ("default", "orthogonal") and DEFAULT_WEIGHT_INIT == "default"
    assert validate_weight_init("orthogonal", where="x") == "orthogonal"
    with pytest.raises(ValueError, match="x must be one of"):
        validate_weight_init("xavier", where="x")
    with pytest.raises(ValueError, match="must be one of"):
        apply_weight_init(nn.Linear(2, 2), True)    # a bool is not a mode


def test_orthogonal_respects_preserve_flags():
    net = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    kept_w, kept_b = net[1].weight.detach().clone(), net[1].bias.detach().clone()
    net[1].preserve_weight = True
    net[1].preserve_bias = True
    apply_weight_init(net, "orthogonal")
    assert is_orthonormal(net[0].weight) and torch.equal(net[0].bias, torch.zeros(4))
    assert torch.equal(net[1].weight, kept_w) and torch.equal(net[1].bias, kept_b)


def test_orthogonal_refuses_an_unflagged_zero_initialized_linear():
    """Zero weights are a deliberate initialization, never PyTorch's default; a Linear that carries
    them without ``preserve_weight`` makes the pass raise instead of silently replacing them. With
    the flag the layer is kept."""
    net = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    nn.init.zeros_(net[1].weight)
    with pytest.raises(ValueError, match="all zero at '1'"):
        apply_weight_init(net, "orthogonal")
    net[1].preserve_weight = True
    apply_weight_init(net, "orthogonal")
    assert torch.equal(net[1].weight, torch.zeros(4, 4)) and is_orthonormal(net[0].weight)


@dataclass
class _ZeroGateConfig(BlockConfig):
    dim: int = 8


@register_block
class _ZeroGateBlock(Block[_ZeroGateConfig]):
    """A block that zero-initializes a gate projection on purpose, as a shared block may."""

    config_cls = _ZeroGateConfig

    def __init__(self, cfg: _ZeroGateConfig) -> None:
        super().__init__(cfg)
        self.gate_proj = nn.Linear(cfg.dim, 1)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, 3.0)

    def _forward_impl(self, x):
        return self.gate_proj(x)


def test_orthogonal_refuses_an_unflagged_zero_gate_of_a_foreign_block():
    """A block outside dex-rl that zero-initializes a layer without the ``preserve_weight`` contract is
    refused (naming the layer and the block) before anything is overwritten; once it declares the
    flags, the pass keeps the zero gate and its bias."""
    block = build_block_from_dict({"type": "_ZeroGateBlock", "dim": 8,
                                   "inputs": ["x"], "outputs": ["gate"]})
    gate = block.gate_proj
    with pytest.raises(ValueError, match="all zero at 'gate_proj' of _ZeroGateBlock"):
        apply_weight_init(block, "orthogonal")
    assert torch.equal(gate.bias, torch.full((1,), 3.0))
    gate.preserve_weight = True
    gate.preserve_bias = True
    apply_weight_init(block, "orthogonal")
    assert torch.equal(gate.weight, torch.zeros_like(gate.weight))
    assert torch.equal(gate.bias, torch.full((1,), 3.0))


def test_orthogonal_skips_attention_whole():
    """``nn.MultiheadAttention`` keeps both projections: ``in_proj_weight`` is a bare Parameter the
    Linear walk never sees, and re-initializing ``out_proj`` (a Linear subclass) alone would
    half-initialize the attention."""
    net = nn.Sequential(nn.Linear(8, 8), nn.MultiheadAttention(8, 2, batch_first=True))
    before = _state(net[1])
    apply_weight_init(net, "orthogonal")
    assert is_orthonormal(net[0].weight)
    assert _same(before, _state(net[1]))


def test_orthogonal_leaves_recurrent_cells_and_reaches_their_mlp():
    """The LSTM encoder: the cell's weights are not Linear and stay as built; the MLP behind it is."""
    cfg = make_lstm_policy_cfg(OBS, ACT, mlp_units=(16,), layer_norm=False)
    plain = _seeded(lambda: ComposedPolicy(copy.deepcopy(cfg), num_envs=N))
    ortho = _seeded(lambda: ComposedPolicy({**copy.deepcopy(cfg), "weight_init": "orthogonal"}, num_envs=N))
    lstm_keys = [k for k in plain.state_dict() if ".lstm." in k]
    assert lstm_keys, "fixture has no LSTM"
    for k in lstm_keys:
        assert torch.equal(plain.state_dict()[k], ortho.state_dict()[k])
    assert_orthogonal(ortho)


# ---------------------------------------------------------------- policy

def test_policy_default_is_what_an_absent_key_builds_and_is_recorded():
    cfg = make_policy_cfg(OBS, ACT)
    absent = _seeded(lambda: ComposedPolicy(cfg, num_envs=1))
    explicit = _seeded(lambda: ComposedPolicy({**make_policy_cfg(OBS, ACT), "weight_init": "default"}, num_envs=1))
    assert _same(_state(absent), _state(explicit))
    assert cfg["weight_init"] == "default"          # written back so the saved run config records it
    _assert_pytorch_init(absent)


def test_policy_orthogonal_covers_every_linear():
    policy = ComposedPolicy({**make_policy_cfg(OBS, ACT), "weight_init": "orthogonal"}, num_envs=1)
    assert_orthogonal(policy)


def test_policy_orthogonal_keeps_the_blocks_deliberate_inits():
    """``mean_init: zero`` and the predicted-σ layer are the head's own choices and survive the pass."""
    cfg = make_policy_cfg(OBS, ACT, sigma_mode="predicted_diagonal", log_std_bounds=[-5.0, 2.0],
                          log_std_init=-1.0)
    cfg["graph"]["action_head"]["mean_init"] = "zero"
    plain = _seeded(lambda: ComposedPolicy(copy.deepcopy(cfg), num_envs=1))
    ortho = _seeded(lambda: ComposedPolicy({**copy.deepcopy(cfg), "weight_init": "orthogonal"}, num_envs=1))
    head = ortho.action_head
    assert torch.equal(head.mean_layer.weight, torch.zeros_like(head.mean_layer.weight))
    assert torch.equal(head.sigma_layer.weight, torch.zeros_like(head.sigma_layer.weight))
    assert torch.equal(head.sigma_layer.bias, plain.action_head.sigma_layer.bias)   # log_std_init survives
    assert_orthogonal(ortho.blocks["encoder"])


def test_policy_orthogonal_keeps_a_checkpoint_loaded_blocks_weights(tmp_path):
    """A block that loads a ``checkpoint:`` keeps its weights (its biases go through the pre-existing
    zero-bias pass regardless); the pass still reaches the other blocks."""
    cfg = make_policy_cfg(OBS, ACT)
    reference = build_block_from_dict(copy.deepcopy(cfg["graph"]["encoder"]))
    path = tmp_path / "encoder.pt"
    torch.save(reference.state_dict(), path)
    cfg["graph"]["encoder"]["checkpoint"] = str(path)
    policy = ComposedPolicy({**cfg, "weight_init": "orthogonal"}, num_envs=1)
    loaded, kept = linears(policy.blocks["encoder"]), linears(reference)
    assert len(loaded) == len(kept) >= 2
    for got, ref in zip(loaded, kept):
        assert torch.equal(got.weight, ref.weight)
    assert_orthogonal(policy.blocks["action_head"])


def test_policy_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="policy.weight_init must be one of"):
        ComposedPolicy({**make_policy_cfg(OBS, ACT), "weight_init": "xavier"}, num_envs=1)


# ---------------------------------------------------------------- q_critic

def test_q_critic_default_is_what_an_absent_key_builds():
    cfg = make_q_critic_cfg(OBS, ACT)
    absent = _seeded(lambda: QCritic(cfg, device="cpu"))
    explicit = _seeded(lambda: QCritic({**make_q_critic_cfg(OBS, ACT), "weight_init": "default"}, device="cpu"))
    for a, b in zip(absent.graphs, explicit.graphs):
        assert _same(_state(a), _state(b))
        _assert_pytorch_init(a)
    # The constructor does not mutate its argument: the algorithm records the key in the run
    # config's own section (tests/test_weight_init_recorded.py).
    assert "weight_init" not in cfg


def test_q_critic_orthogonal_every_member_and_its_target():
    critic = QCritic({**make_q_critic_cfg(OBS, ACT), "weight_init": "orthogonal"}, device="cpu")
    for graph, target in zip(critic.graphs, critic.targets):
        assert_orthogonal(graph)
        assert _same(_state(graph), _state(target))     # the target copies the initialized member
    first, second = (linears(g)[0].weight for g in critic.graphs)
    assert not torch.equal(first, second)                 # members stay independent draws


def test_q_critic_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="q_critic.weight_init must be one of"):
        QCritic({**make_q_critic_cfg(OBS, ACT), "weight_init": "xavier"}, device="cpu")


# ---------------------------------------------------------------- critic (state-value)

def _critic(weight_init: str | None = None) -> tuple[BlockGraph, dict[str, Any]]:
    cfg = make_critic_cfg(OBS)
    if weight_init is not None:
        cfg["weight_init"] = weight_init
    graph = build_critic_from_config(copy.deepcopy(cfg), critic_obs_dim=OBS, num_envs=1, device="cpu")
    Critic(graph, cfg, device="cpu")
    return graph, cfg


def test_critic_default_is_what_an_absent_key_builds():
    absent, cfg = _seeded(lambda: _critic())
    explicit, _ = _seeded(lambda: _critic("default"))
    assert _same(_state(absent), _state(explicit))
    _assert_pytorch_init(absent)
    assert "weight_init" not in cfg     # the constructor leaves its argument alone (see above)


def test_critic_orthogonal():
    graph, _ = _critic("orthogonal")
    assert_orthogonal(graph)


def test_critic_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="critic.weight_init must be one of"):
        _critic("xavier")


# ---------------------------------------------------------------- RND (exploration)

def test_rnd_default_is_what_an_absent_key_builds_and_is_recorded():
    absent = _seeded(lambda: _rnd())
    explicit = _seeded(lambda: _rnd("default"))
    assert _same(_state(absent.target), _state(explicit.target))
    assert _same(_state(absent.predictor), _state(explicit.predictor))
    assert absent.resolved_cfg["weight_init"] == "default"    # the block written back into the run config
    # RND's graphs never had the zero-bias pass: PyTorch's biases stay under default.
    assert any(m.bias.abs().sum() > 0 for m in linears(absent.predictor))
    _assert_pytorch_init(absent.predictor)


def test_rnd_orthogonal_both_nets_independently():
    module = _rnd("orthogonal")
    assert_orthogonal(module.target)
    assert_orthogonal(module.predictor)
    assert not torch.equal(linears(module.target)[0].weight, linears(module.predictor)[0].weight)


def test_rnd_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="algo_cfg.exploration.weight_init must be one of"):
        _rnd("xavier")
