"""Regression tests for prediction-bus shape inference state isolation."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from dex_rl.core.types import TensorSpec
from dex_rl.utils.bus_shapes import infer_predict_bus_specs
from neural_blocks import Block, BlockConfig, BlockGraph, StatefulBlock


class _TrainingMutationProbe(Block):
    config_cls = BlockConfig

    def __init__(self) -> None:
        super().__init__(BlockConfig(inputs=["obs"], outputs=["encoded"]))
        self.predict_training_modes: list[bool] = []
        self.training_predicts: Tensor
        self.register_buffer("training_predicts", torch.zeros((), dtype=torch.int64))

    def _forward_impl(self, x: Tensor) -> Tensor:
        return x

    def _predict_impl(self, x: Tensor) -> Tensor:
        self.predict_training_modes.append(self.training)
        torch.rand(())
        if self.training:
            self.training_predicts.add_(1)
        return x


class _RaisingStatefulProbe(StatefulBlock):
    config_cls = BlockConfig
    _state_batch_dim = 0

    def __init__(self) -> None:
        super().__init__(BlockConfig(inputs=["obs"], outputs=["encoded"]))

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> Tensor:
        return torch.zeros(batch_size, 1, device=device, dtype=dtype)

    def _forward_impl(self, x: Tensor) -> Tensor:
        return x

    def _predict_impl(self, x: Tensor) -> Tensor:
        assert self._state is not None
        self._state.add_(1)
        torch.rand(())
        raise RuntimeError("shape probe failed")


def test_bus_shape_inference_isolates_training_state_and_rng() -> None:
    probe = _TrainingMutationProbe()
    graph = BlockGraph({"probe": probe})
    graph.train()
    training_predicts_before = probe.training_predicts.clone()
    rng_state_before = torch.get_rng_state().clone()

    specs = infer_predict_bus_specs(
        graph,
        {"obs": TensorSpec("obs", (3,))},
    )

    assert specs["encoded"].shape == (3,)
    assert probe.predict_training_modes == [False]
    assert torch.equal(probe.training_predicts, training_predicts_before)
    assert torch.equal(torch.get_rng_state(), rng_state_before)
    assert graph.training
    assert probe.training


def test_bus_shape_inference_preserves_an_initial_eval_mode() -> None:
    probe = _TrainingMutationProbe()
    graph = BlockGraph({"probe": probe})
    graph.eval()

    infer_predict_bus_specs(
        graph,
        {"obs": TensorSpec("obs", (3,))},
    )

    assert not graph.training
    assert not graph.blocks.training
    assert not probe.training


def test_bus_shape_inference_restores_state_and_rng_when_predict_raises() -> None:
    probe = _RaisingStatefulProbe()
    graph = BlockGraph({"probe": probe})
    graph.train()
    probe.eval()
    rng_state_before = torch.get_rng_state().clone()

    with pytest.raises(RuntimeError, match="shape probe failed"):
        infer_predict_bus_specs(
            graph,
            {"obs": TensorSpec("obs", (3,))},
        )

    assert graph.training
    assert graph.blocks.training
    assert not probe.training
    assert torch.equal(torch.get_rng_state(), rng_state_before)
    assert probe.get_state() is None


class _CastingProbe(Block):
    """Returns its input in ``output_dtype``: a graph output in a dtype no TensorSpec names."""
    config_cls = BlockConfig

    def __init__(self, output_dtype: torch.dtype) -> None:
        super().__init__(BlockConfig(inputs=["obs"], outputs=["encoded"]))
        self.output_dtype = output_dtype

    def _forward_impl(self, x: Tensor) -> Tensor:
        return x.to(self.output_dtype)

    def _predict_impl(self, x: Tensor) -> Tensor:
        return x.to(self.output_dtype)


@pytest.mark.parametrize("name", ["uint8", "flaot32"])
def test_bus_shape_inference_refuses_an_obs_spec_naming_an_unmapped_dtype(name: str) -> None:
    """An obs spec's dtype string resolves at the probe exactly as at the buffer: a name the table
    lacks is refused naming the spec before the graph runs, never probed as float32 and refused
    only later at allocation."""
    probe = _TrainingMutationProbe()
    graph = BlockGraph({"probe": probe})
    with pytest.raises(ValueError, match=rf"'obs' names dtype '{name}'.*'bool'.*'float32'.*'int64'"):
        infer_predict_bus_specs(graph, {"obs": TensorSpec("obs", (3,), dtype=name)})
    assert probe.predict_training_modes == []


@pytest.mark.parametrize("name", ["float32", "float64", "float16", "int32", "int64", "bool"])
def test_bus_shape_inference_resolves_every_legal_dtype_name_in_and_out(name: str) -> None:
    """Each legal name builds the probe input in that dtype, and an output in that dtype is
    named back the same way (the probe block is the identity)."""
    specs = infer_predict_bus_specs(
        BlockGraph({"probe": _TrainingMutationProbe()}),
        {"obs": TensorSpec("obs", (3,), dtype=name)},
    )
    assert specs["encoded"] == TensorSpec("encoded", (3,), dtype=name)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16])
def test_bus_shape_inference_refuses_an_output_in_a_dtype_no_spec_names(dtype: torch.dtype) -> None:
    """A graph output whose dtype has no TensorSpec name is refused naming the output, instead of
    being recorded as a float32 spec that the buffer then allocates for it."""
    graph = BlockGraph({"probe": _CastingProbe(dtype)})
    with pytest.raises(ValueError, match=rf"'encoded' has dtype {dtype}, which no TensorSpec names"):
        infer_predict_bus_specs(graph, {"obs": TensorSpec("obs", (3,))})
