"""Network-level weight initialization: ``weight_init: default | orthogonal``.

dex-rl's networks start from PyTorch's ``nn.Linear`` initialization with every bias
zeroed (rl_games' default — ``Policy._zero_biases``, ``QCritic._build_graph``,
``Critic.__init__``). ``weight_init: orthogonal`` re-initializes every ``nn.Linear`` of a
network with orthogonal weights (gain 1) and a zero bias. It is declared per network —
``policy``, ``q_critic``, ``critic``, ``algo_cfg.exploration`` — because that is the unit an
initialization scheme applies to (``net.apply``), and it sits beside the existing zero-bias
pass rather than re-initializing from the algorithm. An omitted key means ``default``, filled
into the run config's own section in place so the saved run config records the effective
value: ``policy`` by ``ComposedPolicy`` (it receives the section itself), ``critic`` /
``q_critic`` by the algorithm's ``_init_critic`` / ``_init_q_critic`` (the constructors get a
copy and do not mutate it), ``algo_cfg.exploration`` by ``_resolve_exploration_cfg``, written
back by ``_init_exploration``.

What ``orthogonal`` reaches: every ``nn.Linear`` under the network — encoder MLPs (the MLP
inside the LSTM block too), MonoCNN's ``fc``, the value and action heads, MultiviewFusionBlock's
input / output projections and FFN (ImageEncoderBlock holds no Linear: its ``downproject``
is a 1x1 Conv). What it leaves alone: recurrent cells and convolutions (not Linear),
and everything inside an ``nn.MultiheadAttention`` (its ``in_proj`` is a bare Parameter, so
touching only ``out_proj`` would half-initialize the attention; the whole module is skipped).

A Linear that a block initialized deliberately opts out with ``preserve_weight = True`` (the
Gaussian head's ``mean_init: zero`` mean layer and its predicted-σ layer), the weight-side twin
of the existing ``preserve_bias``. The contract is dex-rl's; blocks from the shared
``neural-networks`` block library have not adopted it, so the pass refuses, rather than overwrites, a
Linear whose weights are all zero and carries no flag — zero weights are the standard deliberate
initialization (an input-independent layer, e.g. ``GatedResidualBlock.gate_proj``), never
PyTorch's default. A block that loads its weights from a file (``checkpoint:`` on its config)
keeps them (weights only: the pre-existing zero-bias pass still zeroes its biases, and keys
missing from the file stay at PyTorch's init), while a frozen block without one is initialized
like any other.
"""
from __future__ import annotations

import torch.nn as nn

from neural_blocks.core.block import Block, SharedBlock

#: The two initializations a network can declare.
WEIGHT_INITS = ("default", "orthogonal")
#: The one sanctioned default — PyTorch's initialization, unchanged.
DEFAULT_WEIGHT_INIT = "default"


def validate_weight_init(mode: object, *, where: str) -> str:
    """Return ``mode`` if it names a known initialization; raise naming the config path."""
    if not isinstance(mode, str) or mode not in WEIGHT_INITS:
        raise ValueError(f"{where} must be one of {WEIGHT_INITS}, got {mode!r}")
    return mode


def apply_weight_init(module: nn.Module, mode: str) -> None:
    """Apply ``mode`` to every ``nn.Linear`` of ``module``.

    ``default`` leaves PyTorch's initialization in place. ``orthogonal`` sets orthogonal
    weights (gain 1) and a zero bias, skipping a Linear flagged ``preserve_weight`` for its
    weight and ``preserve_bias`` for its bias, whole blocks that loaded a ``checkpoint``, any
    ``nn.MultiheadAttention``, and a ``SharedBlock`` (it owns no parameters; its source is
    visited where it is registered). A Linear whose weights are all zero without the flag
    raises: that is a deliberate initialization the pass would otherwise silently destroy.
    """
    validate_weight_init(mode, where="weight_init")
    if mode == "default":
        return
    _orthogonal(module, path="", owner=None)


def _orthogonal(module: nn.Module, *, path: str, owner: nn.Module | None) -> None:
    if isinstance(module, (SharedBlock, nn.MultiheadAttention)):
        return
    if isinstance(module, Block):
        if module.cfg.checkpoint is not None:
            return
        owner = module
    if isinstance(module, nn.Linear):
        if not getattr(module, "preserve_weight", False):
            if module.weight.numel() > 0 and not module.weight.any():
                where = f"'{path}'" if path else "the root module"
                block = f" of {type(owner).__name__}" if owner is not None else ""
                raise ValueError(
                    f"weight_init: orthogonal met a Linear whose weights are all zero at {where}{block}. "
                    f"Zero weights are a deliberate initialization (an input-independent layer), "
                    f"and the layer does not declare `preserve_weight = True`, so the pass would "
                    f"silently destroy it. Declare the flag where the block initializes the layer "
                    f"(a neural-networks change for one of its blocks), or use weight_init: default.")
            nn.init.orthogonal_(module.weight)
        if module.bias is not None and not getattr(module, "preserve_bias", False):
            nn.init.zeros_(module.bias)
        return
    for name, child in module.named_children():
        _orthogonal(child, path=f"{path}.{name}" if path else name, owner=owner)
