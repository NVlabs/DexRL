"""Strict critic aborts survive the shared optimizer-step execution path."""

import pytest
import torch
from torch.amp.grad_scaler import GradScaler

from dex_rl.core.optimizer_step import HostReadStep, bind_optimizer_steps, optimizer_step
from dex_rl.core.step_runner import StepRunner
from dex_rl.utils.distributed import DistributedContext


class GuardedOwner:
    def __init__(self, *, fused: bool, scaled: bool = False):
        self.weight = torch.nn.Parameter(torch.ones(2))
        self.optimizer = torch.optim.Adam([self.weight], lr=0.01, fused=fused)
        self.strict = True
        self.amp = False
        self.scaler = GradScaler("cpu", enabled=scaled)

    @optimizer_step(
        "guarded", optimizer="optimizer", amp="amp", scaler="scaler", fail_on_nonfinite="strict"
    )
    def loss(self, inputs: dict[str, torch.Tensor]):
        return self.weight.sum() * inputs["multiplier"], {}, {}


def runner(*, recorded: bool = False) -> StepRunner:
    return StepRunner(
        compile_mode=None,
        cuda_graph=recorded,
        amp=False,
        amp_dtype=torch.bfloat16,
        device="cpu",
        dist=DistributedContext(),
        networks=lambda: {},
    )


@pytest.mark.parametrize("fused", [False, True])
def test_strict_step_aborts_before_parameters_or_optimizer_state_change(fused: bool) -> None:
    owner = GuardedOwner(fused=fused)
    step = bind_optimizer_steps(owner, runner(), max_grad_norm=1.0)["guarded"]
    assert step is not None
    assert isinstance(step.protocol, HostReadStep)
    before = owner.weight.detach().clone()
    with pytest.raises(RuntimeError, match="non-finite"):
        step({"multiplier": torch.tensor(float("nan"))})
    torch.testing.assert_close(owner.weight, before, rtol=0, atol=0)
    assert not owner.optimizer.state


def test_strict_abort_refuses_recording_before_device_setup() -> None:
    owner = GuardedOwner(fused=True)
    with pytest.raises(ValueError, match="fail_on_nonfinite.*host-side abort"):
        bind_optimizer_steps(owner, runner(recorded=True), max_grad_norm=1.0)


def test_enabled_scaler_retains_overflow_skip_instead_of_strict_abort() -> None:
    owner = GuardedOwner(fused=False, scaled=True)
    step = bind_optimizer_steps(owner, runner(), max_grad_norm=1.0)["guarded"]
    assert step is not None
    before = owner.weight.detach().clone()
    scale = owner.scaler.get_scale()
    logs, _ = step({"multiplier": torch.tensor(float("inf"))})
    torch.testing.assert_close(owner.weight, before, rtol=0, atol=0)
    assert owner.scaler.get_scale() < scale
    assert logs["guarded_grad_skipped"] == 1
    assert not owner.optimizer.state
