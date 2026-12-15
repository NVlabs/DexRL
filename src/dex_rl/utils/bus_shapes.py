"""Utilities for inferring bus tensor specs from a BlockGraph via dummy forward/predict passes."""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict

import torch

from dex_rl.core.types import TensorSpec, spec_dtype, spec_dtype_name

if TYPE_CHECKING:
    from neural_blocks import BlockGraph


def infer_predict_bus_specs(graph: "BlockGraph", obs_specs: Dict[str, TensorSpec]) -> Dict[str, TensorSpec]:
    """Run a dummy predict pass to infer output tensor shapes (rollout/inference path).
    Includes action (sampled via rsample). Resets stateful blocks after.

    The probe runs in eval mode and restores every module's original training
    mode exactly, including intentionally mixed-mode graphs.

    The RNG state is saved and restored so that the rsample() call inside
    predict() does not shift the torch RNG and affect subsequent weight
    initialisation (e.g. the critic built after the policy).
    """
    dummy = {k: torch.zeros(1, *spec.shape, dtype=spec_dtype(spec)) for k, spec in obs_specs.items()}
    rng_state = torch.get_rng_state()
    training_modes = [(module, module.training) for module in graph.modules()]
    try:
        graph.eval()
        with torch.no_grad():
            out = graph.predict(dummy)
    finally:
        try:
            graph.clear_state()
        finally:
            # graph.train(mode) would flatten intentionally mixed child modes.
            for module, training in training_modes:
                module.training = training
            torch.set_rng_state(rng_state)
    result = {k: TensorSpec(k, tuple(v.shape[1:]), dtype=spec_dtype_name(k, v.dtype))
              for k, v in out.items() if isinstance(v, torch.Tensor)}
    return result
