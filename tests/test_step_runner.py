"""The step runner and the optimizer steps on a toy algorithm: declaration and binding on CPU,
recording on CUDA -- one graph per step in one memory pool, bitwise equality with eager across
the cadences, a warm-up that leaves no trace, the refusals the recorder makes, generators and
extra state, compile and recording composed.
"""

import math

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.core.algorithm import Algorithm
from dex_rl.core.losses import Loss, LossRegistry
from dex_rl.core.optimizer_step import (
    AccumulatedStep,
    OptimizerStep,
    OptimizerStepSpec,
    accumulated_step,
    bind_optimizer_steps,
    optimizer_step,
    optimizer_step_specs,
)
from dex_rl.core.step_runner import StepRunner
from dex_rl.utils.distributed import DistributedContext

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="recording is CUDA-only")

FUSED_ADAM = dict(lr=1e-2, fused=True, capturable=True)


class _MSE(Loss):
    consumes = ("prediction", "target")
    produces = ("prediction_mean",)  # resolved per instance: two losses share one log dict

    def __init__(self, metric: str, **kw):
        super().__init__(**kw)
        self.metric = metric
        self.produces = (metric,)

    def compute(self, prediction, target, **kw):
        with torch.no_grad():
            metrics = {self.metric: prediction.mean()}
        return (prediction - target).square().mean(), metrics


class Toy(Algorithm):
    """Two heads on one trunk: the ``model`` update trains head + trunk, the ``aux`` update the
    aux head (trunk gradient accumulates and steps once, as a shared trunk does). Four steps
    and a schedule, as the off-policy gradient step: the model step every call, the aux step every
    ``aux_every`` calls, the trunk step, the target head's Polyak move."""

    #: A window consumer, as its schedule is the off-policy one: no on-policy `policy` step to bind.
    consumer_granularity = "window"

    def __init__(
        self,
        device: str,
        *,
        fused: bool = True,
        cuda_graph: bool = False,
        compile_mode=None,
        aux_every: int = 1,
        aux: bool = True,
        dist=None,
    ) -> None:
        torch.manual_seed(0)
        self.dist = dist or DistributedContext(device=device)
        self.device = device
        self.trunk = nn.Linear(4, 8).to(device)
        self.head = nn.Linear(8, 1).to(device)
        self.aux_head = nn.Linear(8, 1).to(device)
        self.target_head = nn.Linear(8, 1).to(device)
        # fused + capturable Adam is CUDA-only; a CPU toy steps plain Adam (the host-read protocol)
        opt = dict(FUSED_ADAM) if fused and device.startswith("cuda") else dict(lr=1e-2)
        self.optimizer = torch.optim.Adam(self.head.parameters(), **opt)
        self.aux_optimizer = torch.optim.Adam(self.aux_head.parameters(), **opt) if aux else None
        self.trunk_optimizer = torch.optim.Adam(self.trunk.parameters(), **opt)
        self.losses = LossRegistry()
        self.losses.add(_MSE("prediction_mean", name="loss", apply_at="model"))
        self.losses.add(_MSE("aux_prediction_mean", name="aux_loss", apply_at="aux"))
        self.max_grad_norm = 1.0
        self.amp = False  # what the steps declare; the runner's amp below is a separate flag
        self.aux_every = aux_every
        self.calls = 0
        self.exploration = None
        self._init_step_runner(
            compile_mode=compile_mode,
            cuda_graph=cuda_graph,
            amp=False,
            amp_dtype=torch.float16,
            device=device,
        )
        self._bind_optimizer_steps(max_grad_norm=self.max_grad_norm)

    # --- the math, on plain methods -------------------------------------------------------------
    @optimizer_step(
        "model", apply_at="model", optimizer="optimizer", amp="amp", diagnostics=("target",)
    )
    def build_model_context(self, batch):
        emb = torch.relu(self.trunk(batch["x"]))
        return {"prediction": self.head(emb), "target": batch["y"]}

    @optimizer_step("aux", apply_at="aux", optimizer="aux_optimizer", amp="amp", clip=False)
    def build_aux_context(self, batch):
        emb = torch.relu(self.trunk(batch["x"]))
        return {"prediction": self.aux_head(emb), "target": batch["y"] * 2}

    # --- the accumulated step: declared on the class, bound with the others ----------------------
    trunk_opt_step = accumulated_step("trunk", optimizer="trunk_optimizer")

    def diagnostics(self, ctx):
        return {"target_mean": ctx["target"].mean()}

    # --- the steps: plain methods, no host-side decision inside ------------------------------------
    def model_step(self, batch):
        self.trunk_opt_step.zero_grad()
        metrics, ctx = self.model_opt_step(batch)
        metrics.update(self.diagnostics(ctx))
        return metrics

    def aux_step(self, batch):
        metrics, _ = self.aux_opt_step(batch)
        return metrics

    def trunk_step(self, inputs):
        return self.trunk_opt_step.step()

    def target_step(self, inputs):
        with torch.no_grad():  # Polyak, as an off-policy step ends
            for tp, p in zip(self.target_head.parameters(), self.head.parameters()):
                tp.mul_(0.9).add_(p, alpha=0.1)
        return {}

    # --- the schedule: the cadence decisions sit here, between the steps ----------------------------
    def train(self, batches):
        out = []
        for batch in batches:
            with self.step_runner.run_gradient_step() as run:
                metrics = run(self.model_step, batch)
                if self.calls % self.aux_every == 0 and self.aux_opt_step is not None:
                    metrics.update(run(self.aux_step, batch))
                metrics.update(run(self.trunk_step, {}))
                run(self.target_step, {})
            out.append(metrics)
            self.calls += 1
        return out

    # --- Algorithm contract ---------------------------------------------------------------------------
    def update(self):
        raise NotImplementedError

    def networks(self):
        return {
            "trunk": self.trunk,
            "head": self.head,
            "aux": self.aux_head,
            "target_head": self.target_head,
        }

    def optimizers(self):
        opts = {"model": self.optimizer, "trunk": self.trunk_optimizer}
        if self.aux_optimizer is not None:
            opts["aux"] = self.aux_optimizer
        return opts

    def checksum(self) -> Tensor:
        return (
            torch.cat(
                [p.detach().flatten() for m in self.networks().values() for p in m.parameters()]
            )
            .double()
            .sum()
        )


def _eager_twin(**kw) -> Toy:
    """An eager Toy stepping the same lr *operand kind* as a recorded one: a recording gives its
    optimizers a tensor lr (``tensorize_lr``), and the fused Adam kernel reads a float32 tensor
    where it reads a Python float as a double -- one ULP of step size, which a bitwise comparison
    would otherwise report as a defect of the recording."""
    from dex_rl.utils.optim import tensorize_lr

    twin = Toy("cuda", **kw)
    for optimizer in twin.optimizers().values():
        tensorize_lr(optimizer)
    return twin


def _batches(n: int, device: str, seed: int = 1):
    g = torch.Generator(device=device).manual_seed(seed)
    return [
        {
            "x": torch.randn(16, 4, device=device, generator=g),
            "y": torch.randn(16, 1, device=device, generator=g),
        }
        for _ in range(n)
    ]


# ---------------------------------------------------------------------------
# Declaration and construction (CPU)
# ---------------------------------------------------------------------------


def test_the_decorator_leaves_the_method_callable_and_records_a_spec():
    algo = Toy("cpu")
    ctx = algo.build_model_context(_batches(1, "cpu")[0])
    assert set(ctx) == {"prediction", "target"}
    specs = {s.name: s for s in optimizer_step_specs(algo)}
    assert set(specs) == {"model", "aux", "trunk"}
    assert specs["trunk"].fn_name is None and specs["trunk"].optimizer == "trunk_optimizer"
    assert specs["model"] == OptimizerStepSpec(
        name="model",
        fn_name="build_model_context",
        optimizer="optimizer",
        amp="amp",
        apply_at="model",
        diagnostics=("target",),
        scaler=None,
        clip=True,
        allreduce_grads=False,
        generators=(),
        extra_state=(),
    )


def test_binding_makes_one_step_per_spec():
    algo = Toy("cpu")
    assert isinstance(algo.model_opt_step, OptimizerStep) and isinstance(
        algo.aux_opt_step, OptimizerStep
    )
    assert isinstance(algo.trunk_opt_step, OptimizerStep) and algo.trunk_opt_step.fn is None
    assert algo.optimizer_steps == {
        "model": algo.model_opt_step,
        "aux": algo.aux_opt_step,
        "trunk": algo.trunk_opt_step,
    }
    assert all(step.owner is algo for step in algo.optimizer_steps.values())
    assert algo.model_opt_step.params == list(algo.head.parameters())
    assert algo.model_opt_step.optimizer is algo.optimizer
    assert algo.aux_opt_step.max_grad_norm == math.inf  # clip=False


def test_an_optimizer_that_is_none_switches_the_step_off():
    """A step the config switched off (SAC's temperature under entropy.tune: false) has no
    optimizer; its slot is bound None and the body skips it."""
    algo = Toy("cpu", aux=False)
    assert algo.aux_opt_step is None and "aux" not in algo.optimizer_steps
    metrics = algo.train(_batches(1, "cpu"))[0]
    assert "loss" in metrics and "aux_loss" not in metrics


def test_a_subclass_override_replaces_the_parents_spec():
    class Child(Toy):
        @optimizer_step(
            "model",
            apply_at="model",
            optimizer="optimizer",
            amp="amp",
            diagnostics=("target",),
            clip=False,
        )
        def build_model_context(self, batch):
            return super().build_model_context(batch)

    algo = Child("cpu")
    assert [s.name for s in optimizer_step_specs(algo)] == ["model", "aux", "trunk"]
    assert algo.model_opt_step.max_grad_norm == math.inf


def test_a_wrong_attribute_path_fails_at_construction_naming_it():
    class Broken(Toy):
        @optimizer_step("model", apply_at="model", optimizer="optimizerz", amp="amp")
        def build_model_context(self, batch):
            return super().build_model_context(batch)

    with pytest.raises(AttributeError, match=r"@optimizer_step\('model'\).*optimizerz"):
        Broken("cpu")


def test_an_accumulated_step_is_declared_on_the_class_and_bound_with_the_others():
    """Class access hands back the declaration; an instance refuses to be read before the bind;
    the bind fills the slot with the step, or None when the optimizer resolves to None; a
    declaration assigned to any slot but ``<name>_opt_step`` is refused when the class is
    created."""
    assert isinstance(Toy.trunk_opt_step, AccumulatedStep)

    class Unbound(Toy):
        def __init__(self):
            pass

    with pytest.raises(AttributeError, match=r"Unbound\.trunk_opt_step is declared but not bound"):
        Unbound().trunk_opt_step

    class Owner:
        aux_opt_step = accumulated_step("aux", optimizer="aux_optimizer")

        def __init__(self, optimizer):
            self.aux_optimizer = optimizer

    runner = StepRunner(
        compile_mode=None,
        cuda_graph=False,
        amp=False,
        amp_dtype=torch.float16,
        device="cpu",
        dist=DistributedContext(device="cpu"),
        networks=dict,
    )
    without = Owner(None)
    assert (
        bind_optimizer_steps(without, runner, max_grad_norm=1.0) == {"aux": None}
        and without.aux_opt_step is None
    )
    with_one = Owner(torch.optim.Adam(nn.Linear(2, 1).parameters(), lr=1e-2))
    (step,) = bind_optimizer_steps(with_one, runner, max_grad_norm=1.0).values()
    assert with_one.aux_opt_step is step and step.owner is with_one and step.fn is None
    assert step.where == "accumulated_step('aux') on Owner.aux_opt_step"

    with pytest.raises((ValueError, RuntimeError)) as info:  # 3.11 wraps a __set_name__ error

        class Wrong:
            head_step = accumulated_step("trunk", optimizer="trunk_optimizer")

    cause = info.value if isinstance(info.value, ValueError) else info.value.__cause__
    assert "Wrong.head_step" in str(cause) and "Wrong.trunk_opt_step" in str(cause)


def test_close_retires_the_runner_and_unbinds_every_step():
    """``Algorithm.close`` (the toy inherits it) retires the recordings and unbinds every step --
    decorated and accumulated alike -- so nothing of the closed algorithm stays rooted through a
    step's parameters, optimizer or bound method."""
    algo = Toy("cpu")
    algo.train(_batches(1, "cpu"))
    runner = algo.step_runner
    assert len(runner.optimizer_steps) == 3
    algo.close()
    assert algo.model_opt_step is None and algo.aux_opt_step is None and algo.trunk_opt_step is None
    assert algo.optimizer_steps == {} and runner.optimizer_steps == []


def test_an_algorithm_names_the_owners_of_its_optimizer_steps():
    """``optimizer_step_owners`` is the hook for a component with steps of its own: the bind visits
    it with the algorithm, its exploration module and its critic, binds its steps on it and lists
    them with the others; a step name another owner took is refused naming both."""

    class Extra:
        def __init__(self, device):
            self.net = nn.Linear(4, 1).to(device)
            self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-2)
            self.amp = False

        @optimizer_step("extra", optimizer="optimizer", amp="amp", clip=False)
        def loss(self, inputs):
            return self.net(inputs["x"]).square().mean(), {}, {}

    class WithExtra(Toy):
        def __init__(self, device):
            self.extra = Extra(device)
            super().__init__(device)

        def optimizer_step_owners(self):
            return super().optimizer_step_owners() + [(self.extra, None)]

    algo = WithExtra("cpu")
    assert algo.extra.extra_opt_step is algo.optimizer_steps["extra"]
    before = algo.extra.net.weight.detach().clone()
    metrics, _ = algo.extra.extra_opt_step({"x": torch.randn(3, 4)})
    assert metrics == {} and not torch.equal(before, algo.extra.net.weight)

    class Twin(Extra):
        @optimizer_step("model", optimizer="optimizer", amp="amp", clip=False)
        def loss(self, inputs):
            return self.net(inputs["x"]).square().mean(), {}, {}

    class WithTwin(Toy):
        def __init__(self, device):
            self.extra = Twin(device)
            super().__init__(device)

        def optimizer_step_owners(self):
            return super().optimizer_step_owners() + [(self.extra, None)]

    with pytest.raises(
        ValueError, match=r"@optimizer_step\('model'\) on Twin\.loss is declared twice"
    ):
        WithTwin("cpu")


# ---------------------------------------------------------------------------
# What a step declares of its owner: the autocast decision, the diagnostics it hands back (CPU)
# ---------------------------------------------------------------------------


class _Owner:
    """One registry step on a bare owner, with the attributes its declaration names: the
    optimizer, the autocast flag, the registry its context is summed by."""

    def __init__(self, amp: bool) -> None:
        torch.manual_seed(0)
        self.net = nn.Linear(4, 1)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-2)
        self.amp = amp
        self.losses = LossRegistry()
        self.losses.add(_MSE("prediction_mean", name="loss", apply_at="model"))

    @optimizer_step(
        "model", apply_at="model", optimizer="optimizer", amp="amp", diagnostics=("prediction",)
    )
    def build_context(self, batch):
        return {"prediction": self.net(batch["x"]), "target": batch["y"]}


def _bare_runner(**kw) -> StepRunner:
    args = dict(
        compile_mode=None,
        cuda_graph=False,
        amp=False,
        amp_dtype=torch.float16,
        device="cpu",
        dist=DistributedContext(device="cpu"),
        networks=dict,
    )
    args.update(kw)
    return StepRunner(**args)


def _bind(owner, runner: StepRunner) -> OptimizerStep:
    step = bind_optimizer_steps(owner, runner, registry=owner.losses, max_grad_norm=1.0)["model"]
    assert step is not None
    return step


class _AutocastSpy:
    """Stands in for ``torch.amp.autocast`` and records what each entry asked for: on a host
    without CUDA a real cuda autocast is disabled whatever ``enabled`` says, so the decision the
    runner took is read here."""

    calls: list[tuple[bool, torch.dtype]] = []

    def __init__(self, device_type: str, enabled: bool, dtype: torch.dtype) -> None:
        assert device_type == "cuda"
        self.calls.append((enabled, dtype))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.mark.parametrize(("owner_amp", "runner_amp"), [(True, False), (False, True)])
def test_a_step_autocasts_per_its_owner_not_the_runner(monkeypatch, owner_amp, runner_amp):
    """The flag the step names on its owner decides its autocast, in the runner's dtype: the
    asymmetric critic's ``amp`` can differ from the algorithm's, which is what the runner holds."""
    monkeypatch.setattr(torch.amp, "autocast", _AutocastSpy)
    monkeypatch.setattr(_AutocastSpy, "calls", [])
    owner = _Owner(amp=owner_amp)
    step = _bind(owner, _bare_runner(amp=runner_amp, amp_dtype=torch.bfloat16))
    assert step.amp is owner_amp
    step(_batches(1, "cpu")[0])
    assert _AutocastSpy.calls == [(owner_amp, torch.bfloat16)]


def test_a_steps_amp_must_name_a_boolean_on_its_owner():
    """No default and no coercion: a missing attribute fails at the bind naming the path, a
    non-boolean naming the step."""

    class Missing(_Owner):
        @optimizer_step("model", apply_at="model", optimizer="optimizer", amp="precision")
        def build_context(self, batch):
            return super().build_context(batch)

    with pytest.raises(
        AttributeError, match=r"@optimizer_step\('model'\).*'precision' does not resolve"
    ):
        _bind(Missing(amp=True), _bare_runner())

    owner = _Owner(amp=True)
    owner.amp = "yes"
    with pytest.raises(
        TypeError, match=r"@optimizer_step\('model'\).*amp must resolve to a boolean"
    ):
        _bind(owner, _bare_runner())


def test_a_registry_step_hands_back_its_declared_diagnostics_detached_and_nothing_else():
    """Beside the logs, the step hands back the context keys it declared, detached, and no other:
    a caller keeping a context tensor would keep the minibatch's autograd graph with it."""
    owner = _Owner(amp=False)
    step = _bind(owner, _bare_runner())
    batch = _batches(1, "cpu")[0]
    with torch.no_grad():
        expected = owner.net(batch["x"]).clone()  # the forward on the pre-step parameters
    metrics, out = step(batch)
    assert set(metrics) == {"loss", "prediction_mean", "model_grad_norm", "model_grad_skipped"}
    assert set(out) == {"prediction"}
    assert not out["prediction"].requires_grad and out["prediction"].grad_fn is None
    assert torch.equal(out["prediction"], expected)


def test_a_declared_diagnostic_is_a_tensor_a_dict_of_tensors_or_none():
    """PPO's ``kl_snap`` is a dict of the pre-step distribution's parameters, or None for a head
    without stored ones; a declared key the context does not hold is left out (DAgger snapshots
    only under its PPO terms); anything else is refused naming the step and the key."""

    class Snapshotting(_Owner):
        def __init__(self, extra):
            super().__init__(amp=False)
            self.extra = extra

        @optimizer_step(
            "model",
            apply_at="model",
            optimizer="optimizer",
            amp="amp",
            diagnostics=("prediction", "snapshot", "lead"),
        )
        def build_context(self, batch):
            return {**super().build_context(batch), **self.extra}

    batch = _batches(1, "cpu")[0]
    loc = torch.randn(16, 1, requires_grad=True) * 2.0
    _, out = _bind(Snapshotting({"snapshot": {"loc": loc}}), _bare_runner())(batch)
    assert set(out) == {"prediction", "snapshot"} and set(out["snapshot"]) == {"loc"}
    assert out["snapshot"]["loc"].grad_fn is None and torch.equal(out["snapshot"]["loc"], loc)
    _, out = _bind(Snapshotting({"snapshot": None}), _bare_runner())(batch)
    assert set(out) == {"prediction", "snapshot"} and out["snapshot"] is None
    _, out = _bind(Snapshotting({}), _bare_runner())(batch)
    assert set(out) == {"prediction"}
    with pytest.raises(
        TypeError, match=r"@optimizer_step\('model'\).*diagnostic 'lead' is a tuple"
    ):
        _bind(Snapshotting({"lead": (16,)}), _bare_runner())(batch)


def test_a_step_returning_its_own_loss_hands_back_its_own_ctx_and_declares_no_diagnostics():
    """Without ``apply_at`` the method returns ``(loss, logs, ctx)`` itself and the ctx passes
    through as built (RND's carries a shape tuple); a ``diagnostics`` declaration there names
    nothing the runner routes and is refused at the bind."""

    class OwnLoss:
        def __init__(self):
            self.net = nn.Linear(4, 1)
            self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-2)
            self.amp = False
            self.losses = None

        @optimizer_step("model", optimizer="optimizer", amp="amp", clip=False)
        def loss(self, inputs):
            prediction = self.net(inputs["x"])
            return prediction.square().mean(), {}, {"prediction": prediction, "lead": (16,)}

    _, ctx = _bind(OwnLoss(), _bare_runner())(_batches(1, "cpu")[0])
    assert set(ctx) == {"prediction", "lead"} and ctx["lead"] == (16,)
    assert ctx["prediction"].requires_grad  # the owner's own ctx, as it built it

    class Declaring(OwnLoss):
        @optimizer_step(
            "model", optimizer="optimizer", amp="amp", clip=False, diagnostics=("prediction",)
        )
        def loss(self, inputs):
            return super().loss(inputs)

    with pytest.raises(
        ValueError, match=r"@optimizer_step\('model'\).*diagnostics=.*without apply_at"
    ):
        _bind(Declaring(), _bare_runner())


def test_a_recording_refuses_a_steps_enabled_scaler_at_its_registration():
    """The algorithm's fp16 scaler is refused when the runner is built (``algo_cfg.amp``); an
    owner whose own ``amp`` enables one is refused when its step registers -- before the device
    check, so without a GPU."""

    class Scaled(_Owner):
        def __init__(self):
            super().__init__(amp=True)
            self.optimizer = torch.optim.Adam(
                self.net.parameters(), lr=1e-2, fused=True, capturable=True
            )
            self.scaler = torch.amp.GradScaler("cpu", enabled=True)

        @optimizer_step(
            "model", apply_at="model", optimizer="optimizer", amp="amp", scaler="scaler"
        )
        def build_context(self, batch):
            return super().build_context(batch)

    runner = _bare_runner(cuda_graph=True)  # the runner's own amp is off: nothing refused there
    with pytest.raises(ValueError, match=r"@optimizer_step\('model'\).*GradScaler is enabled"):
        _bind(Scaled(), runner)


def test_two_steps_sharing_an_optimizer_are_refused():
    """An optimizer belongs to one step: the step zeroes, clips and steps every parameter it
    holds, and on the device-side protocol it arms the optimizer's ``found_inf`` tensor, which a
    second step's arming would replace. A second loss on the same parameters is another registry
    term of that step; a second step needs its own optimizer."""

    class Shared(Toy):
        @optimizer_step("aux", apply_at="aux", optimizer="optimizer", amp="amp", clip=False)
        def build_aux_context(self, batch):
            return super().build_aux_context(batch)

    with pytest.raises(
        ValueError,
        match=r"@optimizer_step\('aux'\).*steps the optimizer @optimizer_step\('model'\)",
    ):
        Shared("cpu")


def test_a_duplicate_step_name_is_refused():
    class Dup(Toy):
        @optimizer_step("model", apply_at="aux", optimizer="aux_optimizer", amp="amp")
        def another(self, batch):
            return {}

    with pytest.raises(ValueError, match="declared twice"):
        Dup("cpu")


def test_the_runner_refuses_the_arrangements_a_recording_cannot_hold():
    dist = DistributedContext(device="cpu")

    def runner(**kw):
        args = dict(
            compile_mode=None,
            cuda_graph=False,
            amp=False,
            amp_dtype=torch.float16,
            device="cpu",
            dist=dist,
            networks=dict,
        )
        args.update(kw)
        return StepRunner(**args)

    with pytest.raises(ValueError, match="not a torch.compile mode"):
        runner(compile_mode="fast")
    with pytest.raises(ValueError, match="cudagraph trees"):
        runner(compile_mode="reduce-overhead", cuda_graph=True)
    with pytest.raises(ValueError, match="GradScaler"):
        runner(cuda_graph=True, amp=True, device="cuda")
    two = DistributedContext(device="cpu", world_size=2)
    with pytest.raises(ValueError, match="distributed run: cudagraph trees"):
        runner(compile_mode="reduce-overhead", dist=two)
    with pytest.raises(ValueError, match="requires a CUDA device"):
        runner(cuda_graph=True).validate_device("Toy")
    assert runner(dist=two).warmups == 12


def test_a_module_free_function_compiles_under_a_distributed_recording():
    """``compile()`` leaves an optimizer step's forward eager under a distributed recording (the
    networks compile in place instead: dynamo breaks on the DDP wrapper); ``compile_function()``
    compiles a function with no module inside -- the critic step's n-step reduction -- in every
    mode that compiles, that arrangement included, and hands it back as is when nothing compiles."""

    def reduce(x):
        return x * 2

    args = dict(
        compile_mode="default",
        cuda_graph=True,
        amp=False,
        amp_dtype=torch.float16,
        device="cpu",
        dist=DistributedContext(device="cpu", world_size=2),
        networks=dict,
    )
    runner = StepRunner(**args)
    assert runner.compile(reduce) is reduce
    compiled = runner.compile_function(reduce)
    assert compiled is not reduce and compiled._torchdynamo_orig_callable is reduce
    assert StepRunner(**{**args, "compile_mode": None}).compile_function(reduce) is reduce
    eager = StepRunner(
        **{
            **args,
            "cuda_graph": False,
            "compile_mode": None,
            "dist": DistributedContext(device="cpu"),
        }
    )
    assert eager.compile_function(reduce) is reduce
    single = StepRunner(**{**args, "dist": DistributedContext(device="cpu")})
    assert (
        single.compile(reduce)._torchdynamo_orig_callable is reduce
    )  # single-process: the steps compile too


def test_a_recording_requires_capturable_fused_optimizers():
    """Refused where the step is built, naming the optimizer, before any GPU work."""
    with pytest.raises(ValueError, match=r"requires Toy\.optimizer to set capturable"):
        Toy("cpu", fused=False, cuda_graph=True)


def test_eager_step_returns_metrics_and_trains():
    algo = Toy("cpu")
    before = algo.checksum()
    metrics = algo.train(_batches(3, "cpu"))
    assert set(metrics[0]) == {
        "loss",
        "prediction_mean",
        "model_grad_norm",
        "model_grad_skipped",
        "target_mean",
        "aux_loss",
        "aux_prediction_mean",
        "trunk_grad_norm",
        "trunk_grad_skipped",
    }
    assert "aux_grad_norm" not in metrics[0]  # clip=False reports no norm, no skip flag
    assert (
        metrics[0]["model_grad_skipped"] == 0.0 == metrics[0]["trunk_grad_skipped"]
    )  # finite steps: no refusal
    assert algo.checksum() != before
    assert algo.step_runner.captured is False


def test_the_schedule_gates_the_aux_step_eagerly_too():
    algo = Toy("cpu", aux_every=2)
    first, second = algo.train(_batches(2, "cpu"))
    assert "aux_loss" in first and "aux_loss" not in second


def test_a_step_never_sees_the_callers_dict():
    """A step may rebind a name in the dict it is handed (the off-policy exploration mix rebinds
    the reward); the caller's dict, and so the next step, must not see it -- in every mode. The
    runner hands each step a fresh dict, as the recorder hands its body one."""
    algo = Toy("cpu")
    batch = _batches(1, "cpu")[0]

    def rebinding(inputs):
        inputs["x"] = inputs["x"] * 0.0
        return {"seen": inputs["x"].sum()}

    with algo.step_runner.run_gradient_step() as run:
        assert float(run(rebinding, batch)["seen"]) == 0.0
    assert float(batch["x"].abs().sum()) > 0.0, "the step's rebinding leaked into the caller's dict"


def test_a_step_run_outside_a_gradient_step_block_is_refused():
    """The schedule wraps its steps in one ``run_gradient_step()`` block per gradient step (cudagraph
    trees read the block's start as the gradient step boundary); a step run outside one, or a block
    opened inside another, is refused by name in every mode rather than found out under one compile
    mode."""
    algo = Toy("cpu")
    batch = _batches(1, "cpu")[0]
    with pytest.raises(RuntimeError, match=r"run\(Toy\.model_step\) outside a gradient step"):
        algo.step_runner.run(algo.model_step, batch)
    with algo.step_runner.run_gradient_step() as run:
        with pytest.raises(RuntimeError, match="entered inside a gradient step"):
            with algo.step_runner.run_gradient_step():
                pass
        assert "loss" in run(algo.model_step, batch)  # the outer block is still open
    with pytest.raises(RuntimeError, match="outside a gradient step"):  # and closed after it
        algo.step_runner.run(algo.model_step, batch)


def test_the_steps_are_plain_methods():
    """Nothing is rebound on the class: a step can be called as written, whatever the runner."""
    algo = Toy("cpu")
    assert "aux_loss" in algo.aux_step(_batches(1, "cpu")[0])
    assert algo.target_step({}) == {}


# ---------------------------------------------------------------------------
# Recording (CUDA)
# ---------------------------------------------------------------------------


@requires_cuda
def test_a_recorded_step_computes_what_the_eager_one_does():
    """The property: given the same batches and init, replaying computes the eager step bit for
    bit -- the aux step on its cadence, Polyak included, the trunk's accumulated gradient included."""
    eager, recorded = _eager_twin(aux_every=2), Toy("cuda", aux_every=2, cuda_graph=True)
    batches = _batches(6, "cuda")
    eager_out = eager.train(batches)
    recorded_out = recorded.train(batches)
    torch.testing.assert_close(recorded.checksum(), eager.checksum(), atol=0, rtol=0)
    assert recorded.step_runner.captured
    recorders = recorded.step_runner.mode.recorders  # one graph per step
    assert set(recorders) == {"Toy.model_step", "Toy.aux_step", "Toy.trunk_step", "Toy.target_step"}
    assert all(r.captured for r in recorders.values())
    for e, r in zip(eager_out, recorded_out):
        assert set(e) == set(r)
        for k in e:
            torch.testing.assert_close(r[k], e[k], atol=0, rtol=0)


@requires_cuda
def test_the_recordings_share_one_memory_pool():
    """Every graph of a runner records into the runner's pool, so a later step reuses the scratch
    an earlier one freed instead of reserving its own; the pool goes with the graphs on retire."""
    algo = Toy("cuda", cuda_graph=True)
    algo.train(_batches(1, "cuda"))
    pools = {r.graph.pool() for r in algo.step_runner.mode.recorders.values()}
    assert pools == {algo.step_runner.mode.pool()}
    algo.step_runner.retire()
    assert algo.step_runner.mode.pool_handle is None


@requires_cuda
def test_the_warm_up_leaves_no_trace():
    """The warm-up runs the step for real; parameters, targets, gradients (the trunk's, which the
    aux step's warm-up accumulates into), Adam state and step counters go back before the
    recording, so the first recorded call is the first real step."""
    eager, recorded = _eager_twin(), Toy("cuda", cuda_graph=True)
    batch = _batches(1, "cuda")[0]
    eager.train([batch])
    recorded.train([batch])
    torch.testing.assert_close(recorded.checksum(), eager.checksum(), atol=0, rtol=0)
    for opt in recorded.optimizers().values():
        assert {float(st["step"]) for st in opt.state.values()} == {1.0}


def test_the_step_protocol_is_chosen_once_from_the_optimizer_and_the_scaler():
    """Which protocol a step takes is decided at construction, from its optimizer and scaler:
    plain Adam reads the verdict on the host -- ``HostReadStep`` where the step clips or steps an
    accumulated gradient, ``DeviceDropStep`` where it does neither (``clip=False``: no norm, no
    host read); an enabled GradScaler owns the step (``HostReadStep``) whatever the clip; fused +
    capturable Adam takes the device-side protocol on every step."""
    from dex_rl.core.optimizer_step import (
        DeviceDropStep,
        DeviceSideStep,
        HostReadStep,
        OptimizerStep,
    )

    algo = Toy("cpu")
    assert type(algo.model_opt_step.protocol) is HostReadStep  # clipped
    assert type(algo.trunk_opt_step.protocol) is HostReadStep  # accumulated
    assert type(algo.aux_opt_step.protocol) is DeviceDropStep  # unclipped, unscaled
    scaled = OptimizerStep(
        algo.step_runner,
        owner=algo,
        name="scaled_aux",
        optimizer=torch.optim.Adam(nn.Linear(2, 1).parameters()),
        fn=algo.build_aux_context,
        registry=algo.losses,
        apply_at="aux",
        amp=False,
        scaler=torch.amp.GradScaler("cpu", enabled=True),
        clip=False,
        max_grad_norm=1.0,
        where="test",
        optimizer_name="test",
    )
    assert type(scaled.protocol) is HostReadStep and scaled.scaled
    if torch.cuda.is_available():
        fused = Toy("cuda")
        steps = (fused.model_opt_step, fused.aux_opt_step, fused.trunk_opt_step)
        assert all(type(s.protocol) is DeviceSideStep for s in steps)


def test_whether_a_step_keeps_its_gradients_is_the_modes_call():
    """A recording accumulates into the gradient addresses it recorded, so its steps keep the
    gradient tensors and zero them in place; every other mode releases them at ``zero_grad``
    (``set_to_none``), whatever the protocol -- under the cudagraph-tree compile modes a kept
    gradient is the tree's replay output, dead after the gradient-step boundary."""
    from dex_rl.core.step_runner import Compiled, Eager, Recorded

    eager, compiled = Toy("cpu"), Toy("cpu", compile_mode="default")
    assert type(eager.step_runner.mode) is Eager and not eager.step_runner.keeps_gradients
    assert type(compiled.step_runner.mode) is Compiled and not compiled.step_runner.keeps_gradients
    eager.train(_batches(1, "cpu"))
    eager.model_opt_step.zero_grad()
    assert all(p.grad is None for p in eager.head.parameters())
    if torch.cuda.is_available():
        recorded = Toy("cuda", cuda_graph=True)
        assert type(recorded.step_runner.mode) is Recorded and recorded.step_runner.keeps_gradients
        recorded.train(_batches(1, "cuda"))
        recorded.model_opt_step.zero_grad()
        assert all(p.grad is not None and not p.grad.any() for p in recorded.head.parameters())


def test_an_on_policy_algorithm_without_a_policy_step_is_refused_at_the_bind():
    """The on-policy schedule (``_policy_epochs``) steps ``policy_opt_step``: a slot-granular
    algorithm that binds none fails at construction, naming the decorator, not at its first
    update. Read off ``policy_opt_step`` alone -- the toy above has no ``policy`` at all."""

    class OnPolicyToy(Toy):
        consumer_granularity = "slot"

    with pytest.raises(ValueError, match="steps `policy_opt_step`, and binds none"):
        OnPolicyToy("cpu")


def test_the_host_read_protocol_counts_skips_too():
    """On CPU the toy steps plain Adam, so every step takes the host-read protocol: the clipped
    ``model`` step through ``backward_step`` and the trunk through ``OptimizerStep.step`` skip a
    NaN gradient and count it; the unclipped ``aux`` step reads nothing on the host and drops the
    NaN gradient on the device instead -- counted too, its parameters put back where they were
    (Adam's moments, primed by a finite step first, would otherwise have moved them), its Adam
    step counter advanced by the zero-gradient step."""
    algo = Toy("cpu")
    finite, nan = _batches(2, "cpu")
    nan["y"][0, 0] = float("nan")
    algo.train([finite])  # moments exist before the NaN step
    assert algo.dist.nonfinite_grad_skips == 0
    stepped = [
        algo.trunk,
        algo.head,
        algo.aux_head,
    ]  # the target head still Polyaks toward the head
    before = [p.detach().clone() for m in stepped for p in m.parameters()]
    algo.train([nan])
    assert algo.dist.nonfinite_grad_skips == 3  # model, aux and trunk: each counted once
    after = [p.detach() for m in stepped for p in m.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(before, after)), (
        "a non-finite gradient moved a parameter"
    )
    assert all(p.grad is None for p in algo.trunk.parameters()), (
        "the trunk's NaN gradient was not dropped"
    )
    assert {float(st["step"]) for st in algo.aux_optimizer.state.values()} == {
        2.0
    }  # the zero-gradient step counted


@requires_cuda
def test_the_warm_up_leaves_no_skip_count_either():
    """A non-finite gradient makes the fused step skip and count on device; the recording's warm-up
    takes three real (skipped) steps that must not be counted -- one call, one skip, as eager."""
    eager, recorded = _eager_twin(), Toy("cuda", cuda_graph=True)
    batch = _batches(1, "cuda")[0]
    batch["y"][0, 0] = float("nan")  # the loss and every gradient go NaN
    eager.train([batch])
    recorded.train([batch])
    assert eager.dist.nonfinite_grad_skips == 3  # model, aux and trunk steps skipped once each
    assert recorded.dist.nonfinite_grad_skips == 3, (
        "the warm-up's skipped steps leaked into the count"
    )
    torch.testing.assert_close(recorded.checksum(), eager.checksum(), atol=0, rtol=0)


@requires_cuda
def test_replays_keep_training_rather_than_repeating_one_step():
    algo = Toy("cuda", cuda_graph=True)
    seen = [algo.checksum().item()]
    for batch in _batches(4, "cuda"):
        algo.train([batch])
        seen.append(algo.checksum().item())
    deltas = [b - a for a, b in zip(seen, seen[1:])]
    assert all(d != 0.0 for d in deltas) and len(set(deltas)) == len(deltas)


def test_the_signature_check_is_host_logic_and_runs_on_cpu():
    """The second-signature refusal is the recorder's host-side check, before any staging: a
    ``Recorded`` mode on CPU (the device is the algorithm's last check, not the mode's) stages the
    first signature, refuses the second naming the step, and stages nothing for it."""
    from dex_rl.core.step_runner import CudaGraphRecorder

    runner = StepRunner(
        compile_mode=None,
        cuda_graph=True,
        amp=False,
        amp_dtype=torch.float16,
        device="cpu",
        dist=DistributedContext(device="cpu"),
        networks=dict,
    )
    recorder = CudaGraphRecorder(runner.mode, lambda inputs: inputs, "Toy.model_step")
    recorder._copy_in({"x": torch.zeros(4, 2), "y": torch.zeros(4, 1)})
    assert len(runner.mode.static_buffers) == 2
    with pytest.raises(ValueError, match=r"Toy\.model_step: a second input signature"):
        recorder._copy_in({"x": torch.zeros(3, 2), "y": torch.zeros(3, 1)})
    assert len(runner.mode.static_buffers) == 2  # refused before anything was staged


@requires_cuda
def test_a_second_input_signature_is_refused_by_name():
    """A recorded step replays one input shape (the bind refuses a batch that does not cut into
    whole minibatches); a second signature means data-dependent shapes and is refused naming the
    step, before anything is staged."""
    algo = Toy("cuda", cuda_graph=True)
    full = _batches(1, "cuda")[0]
    algo.train([full, full])
    assert algo.step_runner.mode.recorders["Toy.model_step"].captured

    def run(inputs):
        with algo.step_runner.run_gradient_step() as step_run:
            return step_run(algo.model_step, inputs)

    statics = len(algo.step_runner.mode.static_buffers)
    with pytest.raises(ValueError, match=r"Toy\.model_step: a second input signature"):
        run({k: v[:5] for k, v in full.items()})
    assert (
        len(algo.step_runner.mode.static_buffers) == statics
    )  # refused before anything was staged


@requires_cuda
def test_a_body_that_reads_the_host_is_refused_naming_the_op():
    class Syncs(Toy):
        @optimizer_step(
            "model", apply_at="model", optimizer="optimizer", amp="amp", diagnostics=("target",)
        )
        def build_model_context(self, batch):
            ctx = super().build_model_context(batch)
            if bool(ctx["target"].mean() > 0):  # a host read inside the step
                ctx["target"] = ctx["target"] * 1.0
            return ctx

    algo = Syncs("cuda", cuda_graph=True)
    with pytest.raises(RuntimeError, match="synchronizes with the host inside the step"):
        algo.train(_batches(1, "cuda"))


@requires_cuda
def test_a_recorded_step_must_return_tensors():
    class Floats(Toy):
        def model_step(self, batch):
            out, _ = self.model_opt_step(batch)
            out["host"] = 1.0
            return out

    algo = Floats("cuda", cuda_graph=True)
    with pytest.raises(TypeError, match="must return device tensors"):
        algo.train(_batches(1, "cuda"))


@requires_cuda
def test_outputs_are_cloned_out_of_the_replay_buffers():
    algo = Toy("cuda", cuda_graph=True)
    first, second = algo.train(_batches(2, "cuda"))
    assert first["loss"].data_ptr() != second["loss"].data_ptr()
    assert first["loss"] != second["loss"]


@requires_cuda
def test_generators_declared_by_a_step_advance_per_replay():
    class Masked(Toy):
        def __init__(self, *a, **kw):
            self.rng = torch.Generator(device="cuda").manual_seed(3)
            super().__init__(*a, **kw)

        @optimizer_step(
            "model",
            apply_at="model",
            optimizer="optimizer",
            amp="amp",
            diagnostics=("target",),
            generators=("rng",),
        )
        def build_model_context(self, batch):
            ctx = super().build_model_context(batch)
            mask = (
                torch.rand(ctx["prediction"].shape, generator=self.rng, device="cuda") < 0.5
            ).float()
            ctx["prediction"] = ctx["prediction"] * mask
            return ctx

    algo = Masked("cuda", cuda_graph=True)
    batch = _batches(1, "cuda")[0]
    losses = []
    for _ in range(3):
        with algo.step_runner.run_gradient_step() as run:
            losses.append(float(run(algo.model_step, batch)["loss"]))
    assert len(set(losses)) == 3, f"replays drew the same mask every time: {losses}"


@requires_cuda
def test_extra_state_is_rewound_after_the_warm_up():
    class Counting(Toy):
        def __init__(self, *a, **kw):
            self.counter = torch.zeros((), device="cuda")
            super().__init__(*a, **kw)

        @optimizer_step(
            "model",
            apply_at="model",
            optimizer="optimizer",
            amp="amp",
            diagnostics=("target",),
            extra_state=("counter",),
        )
        def build_model_context(self, batch):
            self.counter.add_(1.0)
            return super().build_model_context(batch)

    algo = Counting("cuda", cuda_graph=True)
    algo.train(_batches(2, "cuda"))
    assert float(algo.counter) == 2.0, "the warm-up's increments were not undone"


@requires_cuda
def test_retire_drops_the_graphs():
    algo = Toy("cuda", cuda_graph=True)
    algo.train(_batches(1, "cuda"))
    assert algo.step_runner.captured
    algo.step_runner.retire()
    assert not algo.step_runner.captured


@requires_cuda
@pytest.mark.parametrize("compile_mode", [None, "default"])
def test_compile_and_recording_compose(compile_mode):
    """Compiled forwards inside the recording: trains, replays, and stays at compile's noise floor
    against eager (bitwise without compile)."""
    eager, recorded = _eager_twin(), Toy("cuda", cuda_graph=True, compile_mode=compile_mode)
    batches = _batches(4, "cuda")
    eager.train(batches)
    recorded.train(batches)
    if compile_mode is None:
        torch.testing.assert_close(recorded.checksum(), eager.checksum(), atol=0, rtol=0)
    else:
        torch.testing.assert_close(recorded.checksum(), eager.checksum(), atol=1e-3, rtol=1e-4)


@requires_cuda
def test_the_steps_of_a_gradient_step_share_their_static_inputs():
    """Every recording of one signature reads the runner's static buffers, not a copy of its own:
    the model step's and the aux step's graphs read the same ``x`` and ``y`` tensors, and the
    buffers go with the graphs on retire."""
    algo = Toy("cuda", cuda_graph=True)
    algo.train(_batches(2, "cuda"))
    recorders = algo.step_runner.mode.recorders
    model, aux = recorders["Toy.model_step"].static_inputs, recorders["Toy.aux_step"].static_inputs
    assert model["x"] is aux["x"] and model["y"] is aux["y"]
    assert len(algo.step_runner.mode.static_buffers) == 2
    algo.step_runner.retire()
    assert algo.step_runner.mode.static_buffers == {}


@requires_cuda
def test_stage_copies_each_tensor_once_per_gradient_step():
    """Within a gradient step a tensor already staged is not copied again (the steps read the same
    minibatch); the same tensor modified in place, another tensor under the same name, or a new
    gradient step are copied."""
    runner = Toy("cuda", cuda_graph=True).step_runner
    x = torch.ones(2, device="cuda")
    with runner.run_gradient_step():
        buffer = runner.mode.stage({"x": x})["x"]
        buffer.zero_()  # stand in for a stale buffer
        assert runner.mode.stage({"x": x})["x"] is buffer and buffer.tolist() == [
            0.0,
            0.0,
        ]  # skipped: staged already
        x.fill_(5.0)
        assert runner.mode.stage({"x": x})["x"] is buffer and buffer.tolist() == [
            5.0,
            5.0,
        ]  # modified in place: copied
        other = torch.full((2,), 7.0, device="cuda")
        assert runner.mode.stage({"x": other})["x"] is buffer and buffer.tolist() == [
            7.0,
            7.0,
        ]  # rebound: copied
        assert (
            runner.mode.stage({"x": other.view(1, 2)})["x"] is not buffer
        )  # another signature: its own
    buffer.zero_()
    with runner.run_gradient_step():
        assert runner.mode.stage({"x": other})["x"].tolist() == [
            7.0,
            7.0,
        ]  # a new gradient step copies


@requires_cuda
def test_an_input_changed_between_two_steps_reaches_the_second_step():
    """The sharing must not hand a later step the earlier step's data: a minibatch tensor written
    in place or rebound between two steps of one gradient step is what the second step trains on,
    bitwise as eager."""

    def train(algo):
        for batch in _batches(3, "cuda"):
            with algo.step_runner.run_gradient_step() as run:
                run(algo.model_step, batch)
                batch["x"].mul_(0.5)
                run(algo.aux_step, batch)
                run(algo.aux_step, {"x": batch["x"] + 1.0, "y": batch["y"]})
                run(algo.trunk_step, {})
                run(algo.target_step, {})

    eager, recorded = _eager_twin(), Toy("cuda", cuda_graph=True)
    train(eager)
    train(recorded)
    torch.testing.assert_close(recorded.checksum(), eager.checksum(), atol=0, rtol=0)


@pytest.fixture
def dynamo_recompile_limits():
    """Dynamo's two recompile limits, put back after a test that compiles networks in place
    (``Recorded.compile_networks`` raises them process-wide and never lowers them)."""
    import torch._dynamo.config as dynamo_config

    saved = (dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit)
    try:
        yield dynamo_config
    finally:
        dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit = saved


def test_a_distributed_recording_compiles_the_networks_not_the_steps(dynamo_recompile_limits):
    """Under a distributed recording the runner leaves a step's forward eager and compiles, in
    place, every network ``networks()`` names, the target copies included: dynamo cannot trace
    ``DistributedDataParallel.forward`` (its ``record_function`` context and the reducer's C++ calls
    break the graph at the wrapper), so a compiled step would split there, and a target's forward
    replays inside the recording like a trained one's. A single-process recording and an
    eager-compiled distributed run compile the step and leave the networks alone."""
    from types import SimpleNamespace

    def runner(**kw):
        args = dict(
            compile_mode="default",
            cuda_graph=True,
            amp=False,
            amp_dtype=torch.float16,
            device="cpu",
            dist=DistributedContext(device="cpu", world_size=2),
            networks=dict,
        )
        args.update(kw)
        return StepRunner(**args)

    def fn(inputs):
        return inputs

    distributed = runner()
    assert distributed.compiles_networks and distributed.compile(fn) is fn
    trained, target = nn.Linear(2, 2), nn.Linear(2, 2)
    distributed.optimizer_steps.append(SimpleNamespace(params=list(trained.parameters())))
    assert distributed.compile_networks([trained, target]) == [trained, target]
    assert trained._compiled_call_impl is not None and target._compiled_call_impl is not None
    for other in (runner(dist=DistributedContext(device="cpu")), runner(cuda_graph=False)):
        assert not other.compiles_networks and other.compile(fn) is not fn
        untouched = nn.Linear(2, 2)
        other.optimizer_steps.append(SimpleNamespace(params=list(untouched.parameters())))
        assert other.compile_networks([untouched]) == [] and untouched._compiled_call_impl is None


@requires_cuda
def test_the_fused_step_under_cudagraph_trees_survives_the_gradient_step_boundary():
    """``compile_mode: reduce-overhead`` with a fused optimizer and no recording: the gradients
    the compiled backward hands over are cudagraph-tree replay outputs, which the next
    gradient-step boundary invalidates. The device-side protocol used to zero them in place, as
    a recording must, so the second gradient step's ``zero_grad`` touched an overwritten output
    and torch raised when gradients outlived the compiled step; the zeroing follows the mode now, and three
    gradient steps run and report finite norms."""
    from dex_rl.core.optimizer_step import DeviceSideStep

    torch._dynamo.reset()
    algo = Toy("cuda", compile_mode="reduce-overhead")
    assert (
        type(algo.model_opt_step.protocol) is DeviceSideStep
        and not algo.step_runner.keeps_gradients
    )
    out = algo.train(_batches(3, "cuda"))
    assert len(out) == 3
    assert all(torch.isfinite(m["model_grad_norm"]) and m["model_grad_skipped"] == 0 for m in out)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs a second CUDA device")
def test_a_recording_lives_on_the_runners_device_not_the_current_one():
    """An algorithm built on cuda:1 while cuda:0 is current: the side stream, the pool and the
    capture used to follow the current device, so the graph held none of the kernels, which ran
    on device 1, and every replay trained nothing -- parameters and Adam's step counters frozen
    when the capture used the wrong device. The mode makes its device current around every recorded call: the
    recorded toy matches its eager twin bit for bit and leaves the caller's device alone."""
    from dex_rl.utils.optim import tensorize_lr

    before = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        # A recording on device 0 first: torch caches one default capture stream per process, on
        # the device current at the first capture, so a capture on device 1 that leaned on it would
        # record on a device-0 stream when device 1 is required.
        Toy("cuda:0", cuda_graph=True).train(_batches(1, "cuda:0"))
        eager, recorded = Toy("cuda:1"), Toy("cuda:1", cuda_graph=True)
        for optimizer in eager.optimizers().values():
            tensorize_lr(optimizer)  # the twin's lr operand kind (see _eager_twin)
        batches = _batches(3, "cuda:1")
        eager.train(batches)
        recorded.train(batches)
        assert torch.cuda.current_device() == 0
        assert recorded.step_runner.captured
        assert recorded.step_runner.mode.device == torch.device("cuda:1")
        torch.testing.assert_close(recorded.checksum(), eager.checksum(), atol=0, rtol=0)
        for optimizer in recorded.optimizers().values():
            assert {float(st["step"]) for st in optimizer.state.values()} == {3.0}
        # An unindexed "cuda" is pinned at construction to the device current then -- where the
        # parameters went -- and not re-resolved at each recorded call.
        torch.cuda.set_device(1)
        unindexed = Toy("cuda", cuda_graph=True)
        torch.cuda.set_device(0)
        assert unindexed.step_runner.mode.device == torch.device("cuda:1")
        unindexed.train(_batches(1, "cuda:1"))
        assert unindexed.step_runner.captured and torch.cuda.current_device() == 0
    finally:
        torch.cuda.set_device(before)


def test_a_distributed_recording_sizes_dynamo_recompile_limits_to_the_networks(
    dynamo_recompile_limits,
):
    """Compiling in place raises Dynamo's per-frame limit to ``VARIANTS_PER_NETWORK`` per network
    and the accumulated limit to ``ACCUMULATED_LIMIT_FACTOR`` times that, and never lowers either
    (``Recorded._size_recompile_limits`` says why the networks share one frame)."""
    from dex_rl.core.step_runner import Recorded

    assert (Recorded.VARIANTS_PER_NETWORK, Recorded.ACCUMULATED_LIMIT_FACTOR) == (8, 8)
    dynamo_config = dynamo_recompile_limits
    dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit = 8, 256
    per_frame, accumulated = Recorded._size_recompile_limits(12)
    assert (per_frame, accumulated) == (96, 768)  # 12 x 8, and 8 x that
    assert (dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit) == (96, 768)
    # a larger limit already in force stays
    dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit = 500, 9000
    assert Recorded._size_recompile_limits(3) == (500, 9000)
    # the in-place compilation of a distributed recording applies it to the networks it compiles
    dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit = 8, 256
    runner = StepRunner(
        compile_mode="default", cuda_graph=True, amp=False, amp_dtype=torch.float16,
        device="cpu", dist=DistributedContext(device="cpu", world_size=2), networks=dict,
    )
    nets = [nn.Linear(2, 2) for _ in range(3)]
    assert runner.compile_networks(nets) == nets
    assert dynamo_config.recompile_limit == 24 and dynamo_config.accumulated_recompile_limit == 256
