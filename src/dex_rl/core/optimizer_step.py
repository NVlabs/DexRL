"""One optimizer step: declared on the method that supplies its math, run by the StepRunner.

    @optimizer_step("critic", apply_at="critic", optimizer="q_critic.optimizer",
                    amp="q_critic.amp", diagnostics=("q_values",))
    def build_critic_context(self, batch): ...

    trunk_opt_step = accumulated_step("trunk", optimizer="trunk_optimizer", allreduce_grads=True)

    metrics, diagnostics = self.critic_opt_step(batch)   # forward -> losses -> backward -> clip -> step

The method stays as written; the decorator names what the step owns: its optimizer, its owner's
autocast decision, what it hands back. The step's parameters are the optimizer's own -- what it
steps is what the step clips, all-reduces and snapshots -- and an optimizer belongs to one step. An
optimizer step with no method -- parameters whose gradient other steps accumulate, dex-rl's shared
trunk -- is declared on the class with :func:`accumulated_step`:
``zero_grad()`` at the top of the gradient step, ``step()`` at its end. :func:`bind_optimizer_steps`
(called by ``Algorithm._bind_optimizer_steps``) resolves the names once, at construction, and binds
an :class:`OptimizerStep` as ``owner.<name>_opt_step`` -- ``None`` when the optimizer resolves to
``None``. Vocabulary: an *optimizer step* (``<name>_opt_step``) is one optimizer's update; a *step*
is a method of the algorithm the runner runs or records (``_critic_step``); a *gradient step* is the
schedule's whole pass over them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, overload

import torch
from torch import Tensor

from dex_rl.utils.optim import arm_found_inf, graph_safe_step, skips_nonfinite_on_device

if TYPE_CHECKING:
    from dex_rl.core.losses import LossRegistry
    from dex_rl.core.step_runner import StepRunner

_SPEC_ATTR = "__optimizer_step__"


@dataclass(frozen=True)
class OptimizerStepSpec:
    """What ``@optimizer_step`` records on a method. The dotted paths resolve on the owner when the
    steps are bound, so a wrong one fails at construction naming the spec."""

    name: str
    fn_name: str | None  # None: an accumulated step, with no method of its own
    optimizer: str
    amp: str | None  # None: an accumulated step, with no forward to autocast
    apply_at: str | None
    diagnostics: tuple[str, ...]
    scaler: str | None
    clip: bool
    allreduce_grads: bool
    generators: tuple[str, ...]
    extra_state: tuple[str, ...]
    fail_on_nonfinite: str | None = None
    total_metric: str | None = None


def optimizer_step(
    name: str,
    *,
    optimizer: str,
    amp: str,
    apply_at: str | None = None,
    diagnostics: Iterable[str] = (),
    total_metric: str | None = None,
    scaler: str | None = None,
    clip: bool = True,
    allreduce_grads: bool = False,
    generators: Iterable[str] = (),
    extra_state: Iterable[str] = (),
    fail_on_nonfinite: str | None = None,
) -> Callable[[Callable], Callable]:
    """Mark a method as the math of one optimizer step; the method itself is left as it is.

    With ``apply_at`` the method returns the context the owner's ``LossRegistry`` sums for that
    group; without it, ``(loss, logs, ctx)`` itself. ``optimizer`` is a dotted path on the owner;
    the step's parameters are the optimizer's own (every param group), and one optimizer belongs to
    one step. An optimizer that resolves to ``None`` switches the step off, and
    ``owner.<name>_opt_step`` is bound ``None``. ``amp`` names the boolean on the owner that
    decides the forward's autocast -- the algorithm's own flag for its steps, the asymmetric
    critic's for its (``critic.amp: null`` inherits the actor's, a boolean overrides it; the critic
    materializes the result at construction) -- in the runner's dtype (``algo_cfg.amp_dtype``,
    which nothing configures per owner). With ``apply_at``, ``diagnostics`` names the context keys
    the step hands back beside the registry's logs, detached: a tensor, a dict of tensors or
    ``None`` (PPO's ``kl_snap``). Nothing else of the context leaves the step, so no caller holds
    a minibatch's autograd graph through it; a declared key the context does not hold is left out
    (DAgger snapshots ``kl_snap`` only under its PPO terms, and the caller tests for the key, as
    the registry's ``consumes`` routing does). ``total_metric`` names the metric the step's
    weighted total is logged under (the registry logs each term's unweighted scalar under the
    term's name, never their sum); only with ``apply_at``. Without ``apply_at`` the method hands
    back the ``ctx`` it returned and declares none. ``scaler`` names a GradScaler (fp16 AMP). ``clip``
    clips to the owner's ``max_grad_norm`` and reports ``<name>_grad_norm`` with
    ``<name>_grad_skipped`` (1.0 on a step the protocol refused -- a GradScaler's overflow probe, a
    non-finite gradient -- whose norm then reads 0: a non-finite metric would trip the training
    loop's guard); ``False`` for a step that never clipped (the temperature, RND's predictor). On
    the host-read protocol such a step reads nothing on the host (a finiteness check read there is
    one synchronization per step); a non-finite gradient is dropped on the device instead -- the
    parameters stay where they were, while the optimizer's moments take their zero-gradient update
    and Adam's step counter advances -- and counted with the skips. ``allreduce_grads`` averages the
    gradients across ranks by hand, for parameters no DDP-wrapped module owns. ``generators`` and
    ``extra_state`` name what the body draws from and mutates besides parameters and optimizer
    state, so a recording registers the one and puts the other back after its warm-up.
    ``fail_on_nonfinite`` names a boolean on the owner: an unscaled step raises before
    the optimizer mutates state instead of skipping. This host-side abort refuses CUDA
    recording; an enabled GradScaler retains its normal overflow-skip behavior.
    """

    def decorate(fn: Callable) -> Callable:
        setattr(
            fn,
            _SPEC_ATTR,
            OptimizerStepSpec(
                name=name,
                fn_name=fn.__name__,
                optimizer=optimizer,
                amp=amp,
                apply_at=apply_at,
                diagnostics=tuple(diagnostics),
                total_metric=total_metric,
                scaler=scaler,
                clip=clip,
                allreduce_grads=allreduce_grads,
                generators=tuple(generators),
                extra_state=tuple(extra_state),
                fail_on_nonfinite=fail_on_nonfinite,
            ),
        )
        return fn

    return decorate


class AccumulatedStep:
    """The class-level declaration of an optimizer step without a method
    (``trunk_opt_step = accumulated_step(...)``): holds the spec until :func:`bind_optimizer_steps`
    binds the built step, or ``None``, on the instance. Read off an instance before that, it raises
    rather than hand back the declaration."""

    def __init__(self, spec: OptimizerStepSpec) -> None:
        self.spec = spec
        self.attr = f"{spec.name}_opt_step"

    def __set_name__(self, owner: type, attr: str) -> None:
        if attr != self.attr:
            raise ValueError(
                f"accumulated_step({self.spec.name!r}) is assigned to {owner.__name__}.{attr}; an optimizer step "
                f"binds to the slot <name>_opt_step, so assign it to {owner.__name__}.{self.attr}."
            )

    @overload
    def __get__(self, instance: None, owner: type) -> AccumulatedStep: ...
    @overload
    def __get__(self, instance: object, owner: type | None = None) -> OptimizerStep | None: ...

    def __get__(
        self, instance: object | None, owner: type | None = None
    ) -> AccumulatedStep | OptimizerStep | None:
        if instance is None:
            return self
        raise AttributeError(
            f"{type(instance).__name__}.{self.attr} is declared but not bound yet: "
            f"Algorithm._bind_optimizer_steps binds it at the end of construction."
        )


def accumulated_step(
    name: str, *, optimizer: str, clip: bool = True, allreduce_grads: bool = False
) -> AccumulatedStep:
    """Declare, on the class, an optimizer step without a method: parameters whose gradient other
    steps' backwards accumulate (dex-rl's shared trunk). ``zero_grad()`` at the top of the first
    step that accumulates into it, ``step()`` -- clip and optimizer step on what was left -- in a
    step of its own. Assigned to ``<name>_opt_step``; :func:`bind_optimizer_steps` binds the built
    step there, or ``None`` when ``optimizer`` resolves to ``None`` (no trunk configured).
    """
    return AccumulatedStep(
        OptimizerStepSpec(
            name=name,
            fn_name=None,
            optimizer=optimizer,
            amp=None,
            apply_at=None,
            diagnostics=(),
            scaler=None,
            clip=clip,
            allreduce_grads=allreduce_grads,
            generators=(),
            extra_state=(),
        )
    )


def optimizer_step_specs(owner: Any) -> list[OptimizerStepSpec]:
    """The specs on ``owner``'s class in definition order -- decorated methods and accumulated-step
    declarations alike; a subclass's attribute replaces its parent's."""
    specs: dict[str, OptimizerStepSpec] = {}
    for klass in reversed(type(owner).__mro__):
        for attr, value in vars(klass).items():
            if isinstance(value, AccumulatedStep):
                specs[attr] = value.spec
            elif (spec := getattr(value, _SPEC_ATTR, None)) is not None:
                specs[attr] = spec
    return list(specs.values())


def bind_optimizer_steps(
    owner: Any,
    runner: StepRunner,
    *,
    registry: LossRegistry | None = None,
    max_grad_norm: float,
    taken: dict[str, str] | None = None,
) -> dict[str, OptimizerStep | None]:
    """Build every spec on ``owner`` under ``runner`` and bind each as ``owner.<name>_opt_step``.

    Names are unique across owners (``taken`` carries them from an algorithm to its exploration
    module); an existing attribute other than a slot declared ``None`` (or the accumulated-step
    declaration itself) is a collision.
    """
    taken = {} if taken is None else taken
    bound: dict[str, OptimizerStep | None] = {}
    for spec in optimizer_step_specs(owner):
        if spec.fn_name is None:
            where = (
                f"accumulated_step({spec.name!r}) on {type(owner).__name__}.{spec.name}_opt_step"
            )
        else:
            where = f"@optimizer_step({spec.name!r}) on {type(owner).__name__}.{spec.fn_name}"
        if spec.name in taken:
            raise ValueError(
                f"{where} is declared twice (also {taken[spec.name]}); step names are unique per algorithm."
            )
        taken[spec.name] = where
        attr = f"{spec.name}_opt_step"
        if getattr(owner, attr, None) is not None:
            raise ValueError(
                f"{where} would bind {type(owner).__name__}.{attr}, which already exists."
            )
        bound[spec.name] = OptimizerStep.from_spec(
            owner, spec, runner, registry=registry, max_grad_norm=max_grad_norm, where=where
        )
        setattr(owner, attr, bound[spec.name])
    return bound


def _resolve(owner: Any, path: str, where: str) -> Any:
    target = owner
    for part in path.split("."):
        if not hasattr(target, part):
            raise AttributeError(
                f"{where}: {path!r} does not resolve on {type(owner).__name__} "
                f"({type(target).__name__} has no attribute {part!r})."
            )
        target = getattr(target, part)
    return target


def _detached(
    value: Tensor | dict[str, Tensor] | None, what: str
) -> Tensor | dict[str, Tensor] | None:
    """``value`` with no autograd graph: a tensor detached, a dict of tensors detached entry by
    entry (PPO's pre-step distribution snapshot), ``None`` as it is (the snapshot of a head
    without stored parameters). ``what`` names the diagnostic in the refusal of anything else."""
    if isinstance(value, Tensor):
        return value.detach()
    if value is None:
        return None
    if isinstance(value, dict):
        return {k: _detached(v, f"{what}[{k!r}]") for k, v in value.items()}
    raise TypeError(
        f"{what} is a {type(value).__name__}; a step hands back tensors, dicts of tensors or None."
    )


class OptimizerStep:
    """The protocol around one optimizer step's math, the same in every execution mode.

    ``run(inputs)`` (also ``__call__``): the forward -- the method's context summed by the registry,
    or its own loss -- under the owner's autocast, then backward, hand all-reduce, clip, optimizer
    step; returns ``(metrics, diagnostics)``: the registry's logs plus ``<name>_grad_norm`` and
    ``<name>_grad_skipped`` when clipping (a refused step reads 0 and 1.0), and the context keys
    the step declared, detached (values a later step takes, the inputs of a diagnostic computed
    after the step); a step without ``apply_at`` hands back the ``ctx`` its method returned.
    Without a method the step is the one for accumulated gradients: ``zero_grad()``, then
    ``step()`` on whatever the other steps' backwards left.

    How the backward, clip and step run is a :class:`StepProtocol`, chosen once at construction
    from the optimizer and the scaler, never from the mode: :class:`DeviceSideStep` for a fused
    optimizer (the non-finite verdict stays a tensor -- what a recording needs),
    :class:`HostReadStep` for a clipped, scaled or accumulated step on any other optimizer (the
    norm is read on the host; an enabled GradScaler owns the step), :class:`DeviceDropStep` for an
    unclipped, unscaled step on such an optimizer (no norm, no host read: a non-finite gradient is
    dropped on the device).
    """

    def __init__(
        self,
        runner: StepRunner,
        *,
        owner: Any,
        name: str,
        optimizer: torch.optim.Optimizer,
        fn: Callable | None = None,
        registry: LossRegistry | None = None,
        apply_at: str | None = None,
        diagnostics: Iterable[str] = (),
        total_metric: str | None = None,
        amp: bool,
        scaler: torch.amp.GradScaler | None = None,
        clip: bool = True,
        allreduce_grads: bool = False,
        fail_on_nonfinite: bool = False,
        max_grad_norm: float,
        where: str,
        optimizer_name: str,
    ) -> None:
        self.runner = runner
        self.owner = owner  # what the step is bound on; close() unbinds through it
        self.name = name
        self.where = where  # how refusals name the step
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError(
                f"{self.where}: optimizer is a {type(optimizer).__name__}, not an Optimizer."
            )
        # The optimizer's parameters are the step's: what it steps is what the step clips,
        # all-reduces and a recording snapshots.
        self.params = [p for group in optimizer.param_groups for p in group["params"]]
        if not self.params:
            raise ValueError(f"{self.where}: the optimizer holds no parameters.")
        if apply_at is not None and registry is None:
            raise ValueError(
                f"{self.where}: apply_at={apply_at!r} needs a LossRegistry, and the owner has none."
            )
        self.diagnostics = tuple(diagnostics)
        if self.diagnostics and apply_at is None:
            raise ValueError(
                f"{self.where}: diagnostics={self.diagnostics} without apply_at; a step that returns "
                f"its own (loss, logs, ctx) hands back the ctx it built."
            )
        if total_metric is not None and apply_at is None:
            raise ValueError(
                f"{self.where}: total_metric={total_metric!r} without apply_at; a step that returns "
                f"its own (loss, logs, ctx) logs its own total."
            )
        self.total_metric = total_metric  # the registry's weighted sum, logged under this name
        if not isinstance(amp, bool):
            raise TypeError(
                f"{self.where}: amp must resolve to a boolean, got a {type(amp).__name__}."
            )
        self.amp = amp  # the owner's autocast decision, taken in the runner's dtype
        self.optimizer = optimizer
        self.optimizer_name = optimizer_name  # how refusals name it
        self.fn = fn
        self.registry = registry
        self.apply_at = apply_at
        self.scaler = scaler
        self.clip = clip
        self.allreduce_grads = allreduce_grads
        self.max_grad_norm = float(max_grad_norm) if clip else math.inf
        self.scaled = (
            scaler is not None and scaler.is_enabled()
        )  # fp16 AMP: the GradScaler owns the step
        if not isinstance(fail_on_nonfinite, bool):
            raise TypeError(f"{self.where}: fail_on_nonfinite must resolve to a boolean")
        self.fail_on_nonfinite = fail_on_nonfinite and not self.scaled
        if self.fail_on_nonfinite and runner.records:
            raise ValueError(
                f"{self.where}: fail_on_nonfinite requires a host-side abort; "
                "disable algo_cfg.cuda_graph or explicitly disable the guard"
            )
        self.skips_on_device = (
            skips_nonfinite_on_device(optimizer) and not self.scaled and not self.fail_on_nonfinite
        )
        self.protocol: StepProtocol = (
            DeviceSideStep(self)
            if self.skips_on_device
            else HostReadStep(self)
            if clip or self.scaled or fn is None or self.fail_on_nonfinite
            else DeviceDropStep(self)
        )
        self.forward = runner.compile(self._forward) if fn is not None else None
        runner.register(self)

    @classmethod
    def from_spec(
        cls,
        owner: Any,
        spec: OptimizerStepSpec,
        runner: StepRunner,
        *,
        registry: LossRegistry | None,
        max_grad_norm: float,
        where: str,
    ) -> OptimizerStep | None:
        optimizer = _resolve(owner, spec.optimizer, where)
        if optimizer is None:
            return None
        runner.declare_state(
            extra_state=[_resolve(owner, p, where) for p in spec.extra_state],
            generators=[_resolve(owner, p, where) for p in spec.generators],
        )
        return cls(
            runner,
            owner=owner,
            name=spec.name,
            optimizer=optimizer,
            fn=getattr(owner, spec.fn_name) if spec.fn_name is not None else None,
            registry=registry,
            apply_at=spec.apply_at,
            diagnostics=spec.diagnostics,
            total_metric=spec.total_metric,
            # an accumulated step has no forward to autocast
            amp=_resolve(owner, spec.amp, where) if spec.amp is not None else False,
            scaler=_resolve(owner, spec.scaler, where) if spec.scaler else None,
            clip=spec.clip,
            allreduce_grads=spec.allreduce_grads,
            fail_on_nonfinite=_resolve(owner, spec.fail_on_nonfinite, where) if spec.fail_on_nonfinite else False,
            max_grad_norm=max_grad_norm,
            where=where,
            optimizer_name=f"{type(owner).__name__}.{spec.optimizer}",
        )

    # ---- the math ----------------------------------------------------------------------------

    def _forward(self, inputs: dict[str, Any]) -> tuple[Tensor, dict[str, Tensor], dict[str, Any]]:
        assert self.fn is not None
        if self.apply_at is None:
            return self.fn(inputs)
        ctx = self.fn(inputs)
        assert self.registry is not None
        loss, logs = self.registry.compute_all(apply_at=self.apply_at, **ctx)
        return loss, logs, self._declared_diagnostics(ctx)

    def _declared_diagnostics(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """The declared context keys, detached: what leaves the step beside the registry's logs.
        The context itself does not -- a caller keeping one of its tensors would keep the
        minibatch's autograd graph until it let go. Detaching is a view, so a recorded body stays
        capture-safe."""
        diagnostics: dict[str, Any] = {}
        for key in self.diagnostics:
            if key in ctx:
                diagnostics[key] = _detached(ctx[key], f"{self.where}: diagnostic {key!r}")
        return diagnostics

    def run(self, inputs: dict[str, Any]) -> tuple[dict[str, Tensor], dict[str, Any]]:
        if self.forward is None:
            raise RuntimeError(
                f"{self.where} has no forward; it steps accumulated gradients (zero_grad / step)."
            )
        part, parts = self.runner.part
        if parts > 1:
            return self._run_part(inputs, part, parts)
        with self.runner.autocast(self.amp):
            loss, logs, diagnostics = self.forward(inputs)
        norm = self.protocol.step(loss)
        metrics = dict(logs)
        if self.total_metric is not None:
            metrics[self.total_metric] = loss.detach()
        if self.clip:
            metrics.update(self._grad_metrics(norm))
        return metrics, diagnostics

    __call__ = run

    def _run_part(
        self, inputs: dict[str, Any], part: int, parts: int
    ) -> tuple[dict[str, Tensor], dict[str, Any]]:
        """The step on one of a minibatch's ``parts`` equal micro-batches: the forward and the
        backward of this one, its loss weighted ``1 / parts`` so that the parts' gradients sum to
        the gradient of the minibatch's mean loss, and after the last part the clip and the one
        optimizer step. The sum holds for a term that is a mean over rows; a term that divides
        by a count or normalizes by moments of the whole minibatch reads them from ``inputs``,
        where the schedule put what it computed before the first part
        (``Algorithm._whole_minibatch_inputs``). The metrics are this part's; the gradient norm
        and the skip verdict come with the last part. Every part but the last leaves its gradient
        on this rank: the ranks average once, on what the parts accumulated.
        """
        # The bind refuses this by config key for the two update blocks, before their steps
        # exist (Algorithm._check_micro_batches). Here it is the step's own: whatever step a
        # schedule runs inside minibatch_part, a subclass's among them, is read as it is.
        if self.scaled:
            raise ValueError(
                f"{self.where}: micro-batches under an enabled GradScaler (fp16 amp). The scaler "
                f"owns the step and unscales one backward's gradient; use amp_dtype bf16 or fp32."
            )
        last = part == parts - 1
        if part == 0:
            self.zero_grad()
        with self.runner.dist.gradient_sync(last):
            with self.runner.autocast(self.amp):
                loss, logs, diagnostics = self.forward(inputs)
            (loss / parts).backward()
        metrics = dict(logs)
        if self.total_metric is not None:
            metrics[self.total_metric] = loss.detach()
        if last:
            norm = self.protocol.step(None)
            if self.clip:
                metrics.update(self._grad_metrics(norm))
        return metrics, diagnostics

    def zero_grad(self) -> None:
        # In place under a recording (the graphs accumulate into the addresses they recorded);
        # released everywhere else -- under the cudagraph-tree compile modes a kept gradient is
        # the tree's replay output, dead after the gradient-step boundary (ExecutionMode.keeps_gradients).
        self.optimizer.zero_grad(set_to_none=not self.runner.keeps_gradients)

    def step(self) -> dict[str, Tensor]:
        """Step the accumulated gradient, clipping when ``clip``; reports ``<name>_grad_norm`` and
        ``<name>_grad_skipped`` when clipping, as :meth:`run` does (a refused step reads 0 and 1.0)."""
        norm = self.protocol.step(None)
        return self._grad_metrics(norm) if self.clip else {}

    def _grad_metrics(self, norm: Tensor) -> dict[str, Tensor]:
        """A refused step -- a GradScaler's overflow probe, or a non-finite gradient every protocol drops --
        leaves the norm non-finite by design, which the training loop's guard would read as a corrupted
        update. Report the refusal, and a zero norm for it, on the device: no host read, the same tensors
        in every protocol and under a recording."""
        finite = torch.isfinite(norm)
        return {
            f"{self.name}_grad_skipped": (~finite).float(),
            f"{self.name}_grad_norm": torch.where(finite, norm, norm.new_zeros(())),
        }

    def allreduce(self) -> None:
        """Average the gradients across ranks by hand, when the step declared ``allreduce_grads``."""
        if self.allreduce_grads:
            self.runner.dist.allreduce_gradient_mean(self.params)


class StepProtocol:
    """How one optimizer step's backward, clip and step run: chosen once, at the step's
    construction, from its optimizer and scaler (:class:`OptimizerStep`), so no call re-decides it.
    ``step(loss)``: the backward when ``loss`` is given (``None``: the gradient is already
    accumulated, the shared trunk's), the hand all-reduce, the clip, the optimizer step; returns the
    pre-clip norm as a 0-dim device tensor (a zero where the protocol takes no norm). The step's
    parameters, optimizer, scaler, clip bound and all-reduce flag are read off the step. Whether
    a protocol keeps the gradient tensors between gradient steps is not its call but the mode's
    (:attr:`ExecutionMode.keeps_gradients`, read through :meth:`OptimizerStep.zero_grad`)."""

    def __init__(self, step: OptimizerStep) -> None:
        self.owner = step

    def step(self, loss: Tensor | None) -> Tensor:
        raise NotImplementedError


class DeviceSideStep(StepProtocol):
    """A fused optimizer: the non-finite verdict written into the optimizer's ``found_inf``
    tensor and consumed by its kernels (``graph_safe_step``), the skip counted on the device
    counter -- no host read anywhere, which is what a recording needs. The gradients are zeroed
    in place under a recording and released otherwise, as every protocol's are
    (:meth:`OptimizerStep.zero_grad`)."""

    def __init__(self, step: OptimizerStep) -> None:
        super().__init__(step)
        self._found_inf: Tensor | None = None

    def step(self, loss: Tensor | None) -> Tensor:
        s = self.owner
        if self._found_inf is None:
            self._found_inf = arm_found_inf(s.optimizer, s.params[0].device)
        norm = graph_safe_step(
            loss,
            s.params,
            s.optimizer,
            self._found_inf,
            s.max_grad_norm,
            allreduce=s.allreduce if s.allreduce_grads else None,
            set_to_none=not s.runner.keeps_gradients,
        )
        s.runner.dist.count_nonfinite_skip(self._found_inf)
        return norm


class HostReadStep(StepProtocol):
    """Any other optimizer, on a step that clips, is scaled, or steps an accumulated gradient: the
    norm is read on the host to decide the step. With a loss, ``DistributedContext.backward_step``
    (an enabled GradScaler owns the step outright: it scales, unscales and skips); without one,
    the clip and the step on the gradient the other steps left, a non-finite norm dropped and
    counted on the host (``note_nonfinite_skip``)."""

    def step(self, loss: Tensor | None) -> Tensor:
        s = self.owner
        dist = s.runner.dist
        if loss is not None:
            return dist.backward_step(
                loss,
                s.optimizer,
                s.params,
                scaler=s.scaler,
                max_grad_norm=s.max_grad_norm,
                allreduce_params=s.params if s.allreduce_grads else None,
                fail_on_nonfinite=s.fail_on_nonfinite,
            )
        s.allreduce()
        norm = torch.nn.utils.clip_grad_norm_(
            s.params, s.max_grad_norm, error_if_nonfinite=s.fail_on_nonfinite
        )
        if bool(torch.isfinite(norm)):
            s.optimizer.step()
        else:
            s.optimizer.zero_grad(set_to_none=True)  # NaN throughout after the clip: dropped
            dist.note_nonfinite_skip(s.where)
        return norm


class DeviceDropStep(StepProtocol):
    """An unclipped, unscaled step on an optimizer that would read the verdict on the host
    (``clip=False`` on a plain Adam: the temperature, RND's predictor): no norm and no host read --
    a finiteness check read there is one synchronization per gradient step, 0.25-0.35 ms on ant
    SAC. A non-finite gradient is dropped on the device instead: zeroed (a ``where``; NaN times zero
    is NaN), so the optimizer's step is a zero-gradient one, and the parameters put back where they
    were from the copy taken before the step -- the optimizer's moments and Adam's step counter take
    that update, nothing else does. The copy is the price of not reading the verdict (Adam moves a
    parameter on a zero gradient through its moments, so the pre-step values are the only way back);
    it goes into buffers allocated once, the size of the step's parameters."""

    def __init__(self, step: OptimizerStep) -> None:
        super().__init__(step)
        self._saved: list[Tensor] | None = None

    def step(self, loss: Tensor | None) -> Tensor:
        s = self.owner
        if loss is not None:
            s.optimizer.zero_grad(set_to_none=True)
            loss.backward()
        s.allreduce()
        grads = [p.grad for p in s.params if p.grad is not None]
        finite = torch.stack([torch.isfinite(g).all() for g in grads]).all()
        for g in grads:
            g.copy_(torch.where(finite, g, g.new_zeros(())))
        if self._saved is None:
            self._saved = [torch.empty_like(p) for p in s.params]
        with torch.no_grad():
            for p, saved in zip(s.params, self._saved):
                saved.copy_(p)
        s.optimizer.step()
        with torch.no_grad():
            for p, saved in zip(s.params, self._saved):
                p.copy_(torch.where(finite, p, saved))
        s.runner.dist.count_nonfinite_skip((~finite).to(grads[0].dtype))
        return grads[0].new_zeros(())
