r"""How a step runs: as written, with compiled forwards, or replayed from a CUDA graph.

A *step* is a bound method ``fn(inputs) -> dict[str, Tensor]`` over a dict of tensors: one of the
off-policy gradient step's steps (the critic step, the actor step, the trunk step, the target
step), a PPO minibatch, a statistics advance. :class:`StepRunner` is built once from ``algo_cfg``
and hands every step to one :class:`ExecutionMode`, chosen there: :class:`Eager` calls the step
as written; :class:`Compiled` (``compile_mode``) calls it with each
:class:`~dex_rl.core.optimizer_step.OptimizerStep`'s forward compiled with ``torch.compile``; :class:`Recorded`
(``cuda_graph``) records each step once and replays it (one :class:`CudaGraphRecorder` per step,
every recording of a runner in one memory pool; with ``compile_mode`` the forwards are compiled
too). A mode holds only what it needs -- the recording's pool, side stream, static buffers and
recorders live in :class:`Recorded` and nowhere else -- and each refusal sits with the mode that
has it. The algorithm decides nothing about the mode; it decides, on the host and between steps,
which steps a gradient step takes (``policy_delay``, ``target.update_freq``), and runs them inside
one :meth:`StepRunner.run_gradient_step` block per gradient step. Each step's optimizer updates
are :class:`~dex_rl.core.optimizer_step.OptimizerStep` objects (``critic_opt_step``): the
*optimizer step* is the framework's protocol, the *step* is the algorithm's method.

What a recorded step must keep to (the recorder checks what it can): no host reads
(``.item()``, ``bool(tensor)``, ``nonzero``, data-dependent shapes -- the last warm-up runs
under ``torch.cuda.set_sync_debug_mode("error")`` and names the op), no decision on a counter or
any other host value (a recording freezes the side taken; decide between steps instead), config
data materialized at construction, state changed in place, one input shape (a batch that does not
cut into whole minibatches is refused at bind), tensor outputs, inputs read but not written (the
steps of a gradient step read the same static buffers, copied once per gradient step).
docs/design_record.md's execution section carries the rules; ``docs/execution_measurements.md``
the numbers behind them.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.utils.amp import needs_grad_scaler
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.optim import (
    OptimizerState,
    require_capturable_fused,
    rewind_state,
    snapshot_state,
    tensorize_lr,
)

if TYPE_CHECKING:
    from dex_rl.core.optimizer_step import OptimizerStep

#: torch.compile modes, as torch documents them.
COMPILE_MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
#: The subset inductor backs with cudagraph trees: they need a step boundary declared, cannot be
#: recorded inside a graph of ours, and train wrong under DDP (measured on torch 2.7 and 2.11).
CUDAGRAPH_COMPILE_MODES = ("reduce-overhead", "max-autotune")
#: Warm-ups before a recording. torch's DDP recipe asks for at least 11 (the reducer rebuilds its
#: buckets and NCCL initializes during the first iterations); single-process the allocator,
#: cuDNN's algorithm choice and Adam's lazily built state settle in 3.
WARMUPS_SINGLE_PROCESS = 3
WARMUPS_DISTRIBUTED = 12
#: What a recording puts back after its warm-ups: every live tensor with its clone; every parameter
#: holding a gradient with the gradient's clone, restored through the parameter (DDP re-points
#: ``.grad`` into a bucket view during the first backwards it sees, so the tensor may not be the
#: one the step reads afterwards); every stepped optimizer with its state
#: (:func:`dex_rl.utils.optim.snapshot_state`).
Snapshot = tuple[
    list[tuple[Tensor, Tensor]],
    list[tuple[Tensor, Tensor]],
    list[tuple[torch.optim.Optimizer, OptimizerState]],
]

Step = Callable[[dict[str, Tensor]], dict[str, Tensor]]


class StepRunner:
    """Runs steps in one :class:`ExecutionMode`, chosen from the config; built once.

    Owns what every mode shares: the process group and device, the autocast dtype, the registry of
    optimizer steps and declared state (what a recording snapshots and puts back, and where the
    one-optimizer-per-step rule is kept), the gradient-step boundary. ``networks`` returns every
    module the steps mutate (the algorithm's ``networks()``). Everything a mode alone needs lives
    on the mode (:attr:`mode`).
    """

    def __init__(
        self,
        *,
        compile_mode: str | None,
        cuda_graph: bool,
        amp: bool,
        amp_dtype: torch.dtype,
        device: str,
        dist: DistributedContext,
        networks: Callable[[], dict[str, nn.Module]],
    ) -> None:
        if compile_mode is not None and compile_mode not in COMPILE_MODES:
            raise ValueError(
                f"algo_cfg.compile_mode={compile_mode!r} is not a torch.compile mode; expected one "
                f"of {sorted(COMPILE_MODES)}, or null for eager."
            )
        self.compile_mode = compile_mode
        self.amp = bool(amp)
        self.amp_dtype = amp_dtype
        self.device = device
        self.dist = dist
        self.networks = networks
        self.warmups = WARMUPS_DISTRIBUTED if dist.is_distributed else WARMUPS_SINGLE_PROCESS
        self.optimizer_steps: list[OptimizerStep] = []
        self.extra_state: list[Tensor | nn.Module] = []
        self.generators: list[torch.Generator] = []
        self._in_gradient_step = (
            False  # inside a run_gradient_step() block; run() is refused outside one
        )
        #: Which of a minibatch's micro-batches the steps are on, and of how many (:meth:`minibatch_part`).
        self.part: tuple[int, int] = (0, 1)
        self.mode: ExecutionMode = (
            Recorded(self, compile_mode)
            if cuda_graph
            else Compiled(self, compile_mode)
            if compile_mode is not None
            else Eager(self)
        )

    # ---- what the mode decides ------------------------------------------------------------------

    @property
    def records(self) -> bool:
        return isinstance(self.mode, Recorded)

    @property
    def eager(self) -> bool:
        """Whether steps run as written, neither compiled nor recorded: what a gradient
        accumulated over several forwards needs (:meth:`minibatch_part`)."""
        return isinstance(self.mode, Eager)

    @property
    def compiles_networks(self) -> bool:
        """Whether the networks are compiled in place and the steps' forwards left eager
        (:class:`Recorded` on several ranks)."""
        return self.mode.compiles_networks

    @property
    def keeps_gradients(self) -> bool:
        """Whether an optimizer step keeps its gradient tensors from one gradient step to the next
        and zeroes them in place (:class:`Recorded`), or releases them (every other mode; see
        :attr:`ExecutionMode.keeps_gradients`)."""
        return self.mode.keeps_gradients

    @property
    def captured(self) -> bool:
        """Whether any step has recorded a graph -- after which the optimizer tensors the graphs
        read must not be replaced (a checkpoint restore is refused)."""
        return self.mode.captured

    def validate_device(self, where: str) -> None:
        """A recording needs a CUDA device; the algorithm checks this last, so every other
        refusal is reachable without a GPU."""
        self.mode.validate_device(where)

    def compile(self, fn: Callable) -> Callable:
        """``fn`` as the mode runs a step's forward: compiled under ``compile_mode``, or ``fn``
        itself -- eager, and under a distributed recording, where the networks are compiled
        instead (:attr:`compiles_networks`)."""
        return self.mode.wrap_forward(fn)

    def compile_function(self, fn: Callable) -> Callable:
        """``fn``, a function with no module inside (the critic step's n-step reduction), as the
        mode runs it: compiled under ``compile_mode`` in every mode that compiles -- a distributed
        recording included, where an optimizer step's forward stays eager because dynamo breaks
        on the DDP wrapper, which such a function never reaches -- or ``fn`` itself."""
        return self.mode.wrap_function(fn)

    def compile_networks(self, networks: Iterable[nn.Module]) -> list[nn.Module]:
        """Compile in place (``nn.Module.compile``) every network ``networks`` names -- the trained
        ones and their target copies alike -- when the mode compiles networks rather than steps
        (:attr:`compiles_networks`). Returns the compiled ones. Call once the steps are bound, as
        the last act of the bind."""
        return self.mode.compile_networks(networks)

    def retire(self) -> None:
        """Drop the recordings and everything registered with the runner -- steps, extra state,
        generators -- so a closed algorithm's parameters and optimizer state are reclaimable while
        the object still lives. The graphs go before the process group does, and the device is
        synchronized after them (:meth:`Recorded.retire`): whoever destroys the group after this
        finds the device idle."""
        self.mode.retire()
        self.optimizer_steps.clear()
        self.extra_state.clear()
        self.generators.clear()

    def invalidate_recordings(self) -> None:
        """Discard recorded steps at a host boundary, retaining optimizer registrations.

        Compiled callables need their own invalidation contract; live modification
        currently refuses compiled execution instead of replaying stale constants.
        """
        if self._in_gradient_step:
            raise RuntimeError("cannot modify a learner inside a gradient step")
        if self.compile_mode is not None:
            raise ValueError("live modification with compile_mode requires a learner restart")
        self.mode.retire()

    # ---- what every mode shares -----------------------------------------------------------------

    def autocast(self, enabled: bool) -> torch.amp.autocast:
        """The autocast an optimizer step's forward runs under: the step's own decision
        (:attr:`OptimizerStep.amp`, read off its owner -- the asymmetric critic's can differ from
        the algorithm's), in the runner's dtype (``algo_cfg.amp_dtype``: one per algorithm, nothing
        configures it per owner)."""
        return torch.amp.autocast("cuda", enabled=enabled, dtype=self.amp_dtype)

    @contextmanager
    def run_gradient_step(self) -> Iterator[Callable[[Step, dict[str, Tensor]], dict[str, Tensor]]]:
        """One gradient step: the schedule runs its steps inside this block, through the ``run`` it
        yields. ``run`` is refused outside a block, so a schedule that forgot it fails on its first
        step in every mode; the mode does what it needs at the boundary
        (:meth:`ExecutionMode.gradient_step`)."""
        if self._in_gradient_step:
            raise RuntimeError(
                "StepRunner.run_gradient_step() entered inside a gradient step: one block per gradient "
                "step, the steps inside it."
            )
        self._in_gradient_step = True
        try:
            with self.mode.gradient_step():
                yield self.run
        finally:
            self._in_gradient_step = False

    @contextmanager
    def minibatch_part(self, part: int, parts: int) -> Iterator[None]:
        """The steps run inside are on micro-batch ``part`` of the ``parts`` equal ones a minibatch
        was cut into to bound its memory: every optimizer step accumulates its gradient over the
        parts and steps once, after the last (:meth:`OptimizerStep.run`). One gradient step spans
        the parts. Eager execution only: a compiled or recorded step's gradient is one replay's
        output and does not outlive the next."""
        # The on-policy bind refuses this by config key (Algorithm._check_micro_batches); the
        # runner holds it for any schedule that cuts a minibatch without that bind.
        if parts > 1 and not self.eager:
            raise ValueError(
                "micro-batches accumulate a gradient over several forwards, which a compiled or "
                "recorded step cannot hold: leave algo_cfg.compile_mode null and cuda_graph false, "
                "or drop micro_batch_size."
            )
        if not 0 <= part < parts:
            raise ValueError(f"micro-batch {part} of {parts}")
        self.part = (part, parts)
        try:
            yield
        finally:
            self.part = (0, 1)

    def register(self, step: OptimizerStep) -> None:
        """Every optimizer step announces itself: its optimizer must be its own (a second step on
        the same optimizer is refused), and the mode adds its contract (:meth:`ExecutionMode.register`:
        a recording needs a capturable + fused optimizer with a tensor lr); its parameters and
        optimizer state are what a recording snapshots."""
        for other in self.optimizer_steps:
            if other.optimizer is step.optimizer:
                raise ValueError(
                    f"{step.where} steps the optimizer {other.where} already steps. An optimizer belongs to "
                    f"one step: the step zeroes, clips and steps every parameter the optimizer holds, and on "
                    f"the device-side protocol it arms the optimizer's found_inf tensor, which a second step's "
                    f"arming would replace (torch's fused kernels read it off the optimizer). A second loss "
                    f"on the same parameters is another term of that step's loss (the LossRegistry); a second "
                    f"step needs an optimizer of its own."
                )
        self.mode.register(step)
        self.optimizer_steps.append(step)

    def declare_state(
        self,
        *,
        extra_state: Iterable[Tensor | nn.Module] = (),
        generators: Iterable[torch.Generator] = (),
    ) -> None:
        """State a step mutates besides parameters and optimizer state (put back after a
        recording's warm-up), and generators it draws from (registered with each graph)."""
        self.extra_state.extend(extra_state)
        self.generators.extend(generators)

    def run(self, fn: Step, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        """Run ``fn`` on a copy of ``inputs`` the way the mode does: as written, or replayed from
        the graph recorded for ``fn``. Inside a :meth:`run_gradient_step` block only. The copy is
        the contract in every mode: a step may rebind a name in the dict it is handed (the
        off-policy exploration mix rebinds the reward) without the caller or the next step seeing
        it. The tensors themselves are shared -- under a recording the mode's static buffers, which
        a step reads and never writes."""
        if not self._in_gradient_step:
            name = getattr(fn, "__qualname__", repr(fn))
            raise RuntimeError(
                f"StepRunner.run({name}) outside a gradient step: run the schedule's steps inside "
                f"`with self.step_runner.run_gradient_step() as run:`, one block per gradient step."
            )
        return self.mode.run(fn, inputs)


class ExecutionMode:
    """How a step runs. Three implementations behind one small interface: :meth:`run` a step,
    :meth:`wrap_forward` an optimizer step's forward, the :meth:`gradient_step` boundary,
    :meth:`retire`; plus what a mode asks of a registered optimizer step (:meth:`register`) and of
    the device (:meth:`validate_device`). The base is the eager behaviour: a mode adds only what it
    does differently, and holds only what it needs."""

    #: Whether the networks are compiled in place with the steps' forwards left eager
    #: (:class:`Recorded` on several ranks); nothing else does.
    compiles_networks = False
    #: Whether an optimizer step keeps its gradient tensors across gradient steps and zeroes them
    #: in place: a recording accumulates into the addresses it recorded, so :class:`Recorded`
    #: must. Every other mode releases them at ``zero_grad`` (``set_to_none``), as develop's eager
    #: path did: under the cudagraph-tree compile modes the gradients a compiled backward hands
    #: over are the tree's own replay outputs, which the next gradient-step boundary invalidates
    #: -- a gradient kept in place across it is an overwritten output at the next zero, and torch
    #: raises.
    keeps_gradients = False

    def __init__(self, runner: StepRunner) -> None:
        self.runner = runner

    @property
    def captured(self) -> bool:
        return False

    def run(self, fn: Step, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        return fn(dict(inputs))  # a fresh dict: the body may rebind a name

    def wrap_forward(self, fn: Callable) -> Callable:
        return fn

    def wrap_function(self, fn: Callable) -> Callable:
        return fn

    def compile_networks(self, networks: Iterable[nn.Module]) -> list[nn.Module]:
        return []

    def register(self, step: OptimizerStep) -> None:
        pass

    def validate_device(self, where: str) -> None:
        pass

    @contextmanager
    def gradient_step(self) -> Iterator[None]:
        yield

    def retire(self) -> None:
        pass


class Eager(ExecutionMode):
    """Every step as written."""


class Compiled(ExecutionMode):
    """Every optimizer step's forward -- its context and losses -- compiled with ``torch.compile`` under
    ``compile_mode``; the step protocol stays eager (compiling through the backward and the
    optimizer measured neutral, and reaches DDP and the GradScaler). The cudagraph-tree modes
    (``reduce-overhead``, ``max-autotune``) free the previous gradient step's replay outputs at
    the gradient-step boundary and at no other point: the steps of one gradient step share those
    buffers (the actor's backward accumulates into the critic's gradients, which the critic's
    compiled backward wrote), so a boundary between steps would hand the tree buffers still in
    use, and torch raises on the next access. The gradients themselves are such outputs, so the
    steps release them at their next ``zero_grad`` rather than keep them in place as a recording
    does (:attr:`ExecutionMode.keeps_gradients`): kept, the second gradient step's zero would
    touch an overwritten output and torch raises. Refused here: those modes on a distributed run
    (they disagree with DDP's reducer about streams and train wrong)."""

    def __init__(self, runner: StepRunner, compile_mode: str) -> None:
        super().__init__(runner)
        if runner.dist.is_distributed and compile_mode in CUDAGRAPH_COMPILE_MODES:
            raise ValueError(
                f"algo_cfg.compile_mode={compile_mode!r} on a distributed run: cudagraph trees "
                f"disagree with DDP's reducer about streams and train wrong (measured on torch 2.7 "
                f"and 2.11). Use compile_mode='default', with cuda_graph for the replayed step."
            )
        self.compile_mode = compile_mode

    def wrap_forward(self, fn: Callable) -> Callable:
        return torch.compile(fn, mode=self.compile_mode)

    wrap_function = wrap_forward

    @contextmanager
    def gradient_step(self) -> Iterator[None]:
        if self.compile_mode in CUDAGRAPH_COMPILE_MODES:
            torch.compiler.cudagraph_mark_step_begin()
        yield


class Recorded(ExecutionMode):
    """Every step recorded once as a CUDA graph and replayed (one :class:`CudaGraphRecorder` per
    step, every graph in one memory pool), its inputs staged in static buffers the steps of a
    gradient step share. With ``compile_mode`` the optimizer steps' forwards are compiled too --
    single-process; on several ranks the networks are compiled in place instead
    (:attr:`compiles_networks`): dynamo cannot trace ``DistributedDataParallel.forward`` -- its
    ``record_function`` context and the reducer's C++ calls break the graph at the wrapper -- so a
    compiled step splits into the pieces the wrapper leaves (measured: three break sites per
    step, PPO and off-policy alike). Compiled inside the wrapper each network is one graph and
    DDP's hooks run eagerly, which the recording captures like everything else (zero breaks, the
    same pool, the update 4 % faster on the dextrah teacher). Single-process the whole step is
    one graph, and the cheaper one: the module alone as a graph saves what the step graph
    recomputes (2780 against 2338 MiB of pool on the dextrah critic step).

    Refused here: the cudagraph-tree compile modes (inductor's graphs cannot be recorded inside
    one of ours) and an enabled GradScaler (fp16 AMP: it reads ``found_inf`` on the host to
    decide its step) -- the algorithm's at construction, a step's own at its registration (an
    owner's ``amp`` can differ from the algorithm's); a non-CUDA device, checked last by the
    algorithm (:meth:`validate_device`); an optimizer that is not capturable + fused
    (:meth:`register`).
    """

    keeps_gradients = True  # the graphs accumulate into the addresses they recorded

    def __init__(self, runner: StepRunner, compile_mode: str | None) -> None:
        super().__init__(runner)
        if compile_mode in CUDAGRAPH_COMPILE_MODES:
            raise ValueError(
                f"algo_cfg.cuda_graph is set with compile_mode={compile_mode!r}, which is itself "
                f"backed by cudagraph trees; inductor's graphs cannot be recorded inside one of ours. "
                f"Use compile_mode='default' with cuda_graph, or leave cuda_graph false."
            )
        if runner.amp and needs_grad_scaler(runner.amp_dtype):
            raise ValueError(
                "algo_cfg.cuda_graph is set with an enabled GradScaler (amp_dtype='fp16'): the "
                "scaler reads found_inf on the host to decide its step, and a host synchronization "
                "cannot happen inside a recording. Use amp_dtype='bf16', which needs no scaler."
            )
        self.compile_mode = compile_mode
        self.compiles_networks = compile_mode is not None and runner.dist.is_distributed
        # The device every recording lives on. The side stream, the pool and the capture follow
        # torch's *current* device, and a host may build an algorithm on cuda:1 while cuda:0 is
        # current: captured there, a graph holds none of the kernels, which ran on device 1, and
        # every replay trains nothing -- so the mode makes its device current around every
        # recorded call. An unindexed "cuda" is resolved here, once: the algorithm's parameters
        # went to the device current at construction, and a later change of the current device
        # must not move the recording away from them.
        device = torch.device(runner.device)
        if device.type == "cuda" and device.index is None and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self._recorders: dict[str, CudaGraphRecorder] = {}
        # The graphs' shared memory pool, a torch.cuda.graph_pool_handle() (a (device, id) pair),
        # created at the first recording.
        self._pool: tuple[int, int] | None = None
        # The static input buffers the recordings read, one per input name and signature (shape, dtype,
        # device), shared by every step -- the steps of a gradient step read the same minibatch -- and
        # what the current gradient step has copied into them: (id, version, the tensor kept alive).
        self._statics: dict[tuple, Tensor] = {}
        self._staged: dict[tuple, tuple[int, int, Tensor]] = {}
        # The stream every recording warms up on (one for the mode; ``side_stream`` says why).
        self._side_stream: torch.cuda.Stream | None = None

    @property
    def captured(self) -> bool:
        return any(r.captured for r in self._recorders.values())

    # ---- read-only views, for diagnostics and tests ----------------------------------------------

    @property
    def recorders(self) -> Mapping[str, CudaGraphRecorder]:
        """The recorders by step name, opened on each step's first call."""
        return MappingProxyType(self._recorders)

    @property
    def static_buffers(self) -> Mapping[tuple, Tensor]:
        """The static input buffers by (name, shape, dtype, device), shared by every recorded step."""
        return MappingProxyType(self._statics)

    @property
    def pool_handle(self) -> tuple[int, int] | None:
        """The graphs' shared memory pool, ``None`` before the first recording and after :meth:`retire`."""
        return self._pool

    def validate_device(self, where: str) -> None:
        if not str(self.runner.device).startswith("cuda"):
            raise ValueError(
                f"{where}: algo_cfg.cuda_graph requires a CUDA device -- recording opens a "
                f"torch.cuda side stream, which would die post-boot on device={self.runner.device!r}."
            )

    def register(self, step: OptimizerStep) -> None:
        """Under a recording the optimizer must be capturable + fused and takes a tensor lr (a
        float is baked into the recorded launch), and the step's GradScaler must be disabled: the
        runner refused the algorithm's at construction, and an owner whose own ``amp`` enables one
        (the asymmetric critic) is refused here, before the device check."""
        require_capturable_fused(step.optimizer, step.optimizer_name)
        if step.scaled:
            raise ValueError(
                f"{step.where}: algo_cfg.cuda_graph is set and the step's GradScaler is enabled (fp16 "
                f"AMP on its owner): the scaler reads found_inf on the host to decide its step, and a "
                f"host synchronization cannot happen inside a recording. Use amp_dtype='bf16', which "
                f"needs no scaler, or switch the owner's amp off."
            )
        tensorize_lr(step.optimizer)

    def wrap_forward(self, fn: Callable) -> Callable:
        if self.compile_mode is None or self.compiles_networks:
            return fn
        return torch.compile(fn, mode=self.compile_mode)

    def wrap_function(self, fn: Callable) -> Callable:
        # No module inside, so no DDP wrapper for dynamo to break on: compiled whenever the mode
        # compiles anything, on one rank or several.
        if self.compile_mode is None:
            return fn
        return torch.compile(fn, mode=self.compile_mode)

    def compile_networks(self, networks: Iterable[nn.Module]) -> list[nn.Module]:
        if not self.compiles_networks:
            return []
        # Every network `networks()` names, the target copies included: inside a recording a
        # target's forward replays like a trained one's, and one unconditional rule is the simpler
        # one. The bench in docs/execution_measurements.md resolved no difference in update time or
        # pool from compiling the targets, at slightly more reserved memory and a slower first
        # compile. Polyak writes a target in place, so a compiled target never recompiles.
        networks = list(networks)
        # Every network's forward is cache entries of the one code object ``BlockGraph.forward``,
        # so Dynamo's default per-frame limit of 8 overflows within a ~10-network agent's first
        # update and the networks run eager from then on; sized to the networks before the first
        # compile (``_size_recompile_limits`` is the one account of why and how).
        self._size_recompile_limits(len(networks))
        compiled = []
        for module in networks:
            module.compile(mode=self.compile_mode)
            compiled.append(module)
        return compiled

    #: Dynamo cache entries one network's forward may hold (grad on / off x its batch shapes).
    VARIANTS_PER_NETWORK = 8
    #: The accumulated limit over the per-frame one -- a looser second ceiling on the same code
    #: object's entries is all it is (torch's own defaults stand at 256 over 8).
    ACCUMULATED_LIMIT_FACTOR = 8

    @classmethod
    def _size_recompile_limits(cls, n_networks: int) -> tuple[int, int]:
        """Raise (never lower) Dynamo's recompile limits for ``n_networks`` networks sharing one
        forward code object; returns the two limits in force.

        Dynamo caches compiled variants per code object, and every network is a BlockGraph whose
        forward is the one code object ``BlockGraph.forward`` (neural_blocks/core/graph.py) --
        a module instance is not an id-matched guard (``inline_inbuilt_nn_modules``), so every
        network's variants (grad on / off x the rollout, training and evaluation batch shapes)
        count toward one ``recompile_limit``, 8 by default, reached within an off-policy agent's
        first update; Dynamo then stops compiling that frame and the networks run eager behind a
        one-line warning. ``accumulated_recompile_limit`` bounds the same code object's entries
        altogether -- a looser second ceiling on the same frame, not a budget across frames. Both
        are process-wide ``torch._dynamo.config`` state under their torch >= 2.7 names (the older
        ``cache_size_limit`` spellings alias them), and process-wide on purpose: they are consulted
        at every later recompile while training runs, so a patch scoped to this call would not
        reach them, and every frame a training process compiles is this runner's."""
        import torch._dynamo.config as dynamo_config

        per_frame = max(int(dynamo_config.recompile_limit), cls.VARIANTS_PER_NETWORK * n_networks)
        accumulated = max(
            int(dynamo_config.accumulated_recompile_limit), cls.ACCUMULATED_LIMIT_FACTOR * per_frame
        )
        dynamo_config.recompile_limit = per_frame
        dynamo_config.accumulated_recompile_limit = accumulated
        return per_frame, accumulated

    @contextmanager
    def gradient_step(self) -> Iterator[None]:
        self._staged.clear()  # a new minibatch: every static buffer is copied into again
        try:
            yield
        finally:
            self._staged.clear()

    def run(self, fn: Step, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        name = getattr(fn, "__qualname__", repr(fn))
        recorder = self._recorders.get(name)
        if recorder is None:
            recorder = self._recorders[name] = CudaGraphRecorder(self, fn, name)
        return recorder.run(inputs)

    def retire(self) -> None:
        """Reset every graph (the exec goes now, not when its last reference does), drop the pool,
        the static buffers and the side stream, and synchronize the device: torn down with the
        last replay's NCCL collective or the graphs' own destruction still in flight, the
        communicator hangs every rank in ``destroy_process_group``. ``DistributedContext.close()``
        synchronizes too, for the host that calls it (dex-rl's loop); a host that destroys the
        group itself after ``Algorithm.close()`` -- dex-scale's learner -- never calls it, so the
        mode does not rely on it."""
        for r in self._recorders.values():
            r.retire()
        self._recorders.clear()
        self._pool = None  # its memory goes with the last graph that recorded into it
        self._statics.clear()  # the graphs that read them are gone
        self._staged.clear()
        self._side_stream = None
        if self.device.type == "cuda" and torch.cuda.is_initialized():
            torch.cuda.synchronize(self.device)  # the pinned device, not the raw config string

    def pool(self) -> tuple[int, int]:
        """The memory pool every graph of this mode records into, created at the first recording.

        One pool rather than one per graph: a later recording reuses the scratch an earlier one
        freed instead of reserving its own (measured on a SAC-shaped step: 430 MiB for the three
        step graphs with private pools, 284 shared, 246 for one graph of the whole gradient step). Safe
        because the graphs never run concurrently and a graph's outputs are cloned out before the
        next graph replays: the only memory two graphs can both use is scratch neither holds
        live, and a later graph's outputs may sit in an earlier graph's scratch.
        """
        if self._pool is None:
            with torch.cuda.device(self.device):  # a pool handle names its device
                self._pool = torch.cuda.graph_pool_handle()
        return self._pool

    def side_stream(self) -> torch.cuda.Stream:
        """The stream every recording warms up on -- one for the mode: the allocator caches a
        freed block for the stream that freed it, so a stream per recording would strand each
        warm-up's blocks where no later work could reuse them."""
        if self._side_stream is None:
            self._side_stream = torch.cuda.Stream(device=self.device)
        return self._side_stream

    def stage(self, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        """The static buffers a recorded step reads for ``inputs`` -- one buffer per input name and
        signature (shape, dtype, device), shared by every step of the mode -- each input copied
        in unless this gradient step already staged that very tensor. The steps of a gradient step
        read the same minibatch, so it is copied once, by whichever step comes first, not once per
        step (the dextrah teacher's update held 544 MiB of copies, four steps at two signatures; one
        set now). A tensor rebound or modified in place between two steps is copied again -- identity
        and version are what "the same tensor" means, and the staged tensors are held until the
        gradient step ends, so a freed one cannot lend its identity to a new one."""
        static: dict[str, Tensor] = {}
        for name, src in inputs.items():
            key = (name, tuple(src.shape), src.dtype, src.device)
            tag = (
                id(src),
                0 if src.is_inference() else src._version,
            )  # an inference tensor cannot change
            buffer, staged = self._statics.get(key), self._staged.get(key)
            if buffer is None:
                buffer = self._statics[key] = src.clone()
            elif staged is None or staged[:2] != tag:
                buffer.copy_(src)
            self._staged[key] = (*tag, src)
            static[name] = buffer
        return static


class _Recording:
    """One graph of a step at one input signature: the mode's static input buffers for that
    signature (:meth:`Recorded.stage`), the graph, the outputs the graph writes (cloned out on
    every replay)."""

    def __init__(self, static: dict[str, Tensor]) -> None:
        self.static = static
        self.graph: torch.cuda.CUDAGraph | None = None
        self.outputs: dict[str, Tensor] = {}


class CudaGraphRecorder:
    """One step under a recording: one graph, for the one input signature (names, shapes, dtypes,
    devices) the step is called with, reading the mode's static input buffers, and replays.

    Recording: snapshot every tensor the step may move (the networks, every optimizer step's
    parameters, their gradients and optimizer state, the declared extra state, the non-finite
    skip count); warm up for real on the mode's side stream, the last time under sync-debug so
    a host read fails naming the op; put the snapshot back in place (the graph reads the tensors
    it recorded); register the declared generators so they advance per replay; record into the
    mode's pool; return the warm-up's cached blocks to the driver; replay once, since a capture
    executes nothing. Every call after that stages the inputs (the mode copies each tensor once
    per gradient step, for whichever step reads it first), replays, and clones the outputs (the
    next replay overwrites them).
    """

    def __init__(self, mode: Recorded, fn: Step, name: str) -> None:
        self.mode = mode
        self.runner = mode.runner
        self.fn = fn
        self.name = name
        self._recording: _Recording | None = None
        self._signature: tuple | None = None  # the input signature: names, shapes, dtypes, devices

    @property
    def captured(self) -> bool:
        return self._recording is not None and self._recording.graph is not None

    @property
    def graph(self) -> torch.cuda.CUDAGraph | None:
        return None if self._recording is None else self._recording.graph

    @property
    def static_inputs(self) -> Mapping[str, Tensor]:
        """The static input buffers the recording reads -- the mode's, shared by the gradient
        step's steps (:meth:`Recorded.stage`); empty before the first call and after retire."""
        return MappingProxyType({} if self._recording is None else self._recording.static)

    def retire(self) -> None:
        if self.captured:
            self._recording.graph.reset()  # the exec goes now, not when its last reference does
        self._recording = self._signature = None

    def run(self, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        # The mode's device is current for the staging, the recording and the replay: the
        # capture stream, the pool and the graph are created on the current device, and a host
        # may have another one current (``Recorded.device``).
        with torch.cuda.device(self.mode.device):
            recording = self._copy_in(inputs)
            if recording.graph is None:
                self._record(recording)
            recording.graph.replay()
            return {k: v.clone() for k, v in recording.outputs.items()}

    def _copy_in(self, inputs: dict[str, Tensor]) -> _Recording:
        """Stage ``inputs`` in the mode's static buffers and hand back the step's recording,
        opened on the first call; a second input signature raises (a recorded step replays one
        input shape: the bind refuses a batch that does not cut into whole minibatches, so another
        signature means data-dependent shapes)."""
        for k, v in inputs.items():
            if not isinstance(v, Tensor):
                raise TypeError(
                    f"{self.name}: recorded inputs must be tensors; {k!r} is a {type(v).__name__}."
                )
        key = tuple(sorted((k, tuple(v.shape), v.dtype, v.device) for k, v in inputs.items()))
        if self._recording is not None and key != self._signature:
            shapes = [{k: shape for k, shape, _, _ in sig} for sig in (self._signature, key)]
            raise ValueError(
                f"{self.name}: a second input signature {shapes[1]} after {shapes[0]}. A recorded step "
                f"replays one input shape, so a second one means data-dependent shapes. Keep the batch "
                f"shape fixed, or leave cuda_graph false."
            )
        static = self.mode.stage(inputs)  # after the refusal: a refused signature stages nothing
        if self._recording is None:
            self._recording, self._signature = _Recording(static), key
        return self._recording

    def _call(self, static: dict[str, Tensor]) -> dict[str, Tensor]:
        return self.fn(dict(static))  # a fresh dict: the body may rebind a name

    def _record(self, recording: _Recording) -> None:
        self._warm_up_and_capture(recording, recording.static)
        # What the warm-ups cached on the side stream and what the snapshot pinned go back to the
        # driver; the eager phases reserve their own blocks from here. (torch.cuda.graph empties the
        # cache before a capture too; this is the same hygiene after it.)
        torch.cuda.empty_cache()

    def _warm_up_and_capture(self, recording: _Recording, static: dict[str, Tensor]) -> None:
        snapshot = self._snapshot()
        side = self.mode.side_stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for i in range(self.runner.warmups):
                if i < self.runner.warmups - 1:
                    self._call(static)
                    continue
                # Last warm-up: the first call has compiled (inductor autotuning synchronizes)
                # and DDP's reducer has rebuilt its buckets (a sync of its own), so any sync
                # left is the body's.
                torch.cuda.set_sync_debug_mode("error")
                try:
                    self._call(static)
                except RuntimeError as exc:
                    raise RuntimeError(
                        f"{self.name} synchronizes with the host inside the step, so it cannot be "
                        f"recorded: {exc}. Keep every read of a device tensor (.item(), bool(tensor), "
                        f"nonzero, an as_tensor of config data) out of the step, or leave "
                        f"algo_cfg.cuda_graph false."
                    ) from exc
                finally:
                    torch.cuda.set_sync_debug_mode("default")
        torch.cuda.current_stream().wait_stream(side)
        self._rewind(snapshot)
        del snapshot  # its clones join the cache torch.cuda.graph empties before capturing
        # Collect before the capture, as torch 2.7's torch.cuda.graph did on every entry and torch
        # 2.11's does only under torch.compiler.config.force_cudagraph_gc: a graph an algorithm
        # dropped without retiring lives on in a reference cycle, and a cyclic collection that
        # destroys it during the capture invalidates the capture (cudaErrorStreamCaptureInvalidated
        # on the next kernel; seen on the CI image when a test file records many toys in one process).
        gc.collect()
        graph = torch.cuda.CUDAGraph()
        for generator in self.runner.generators:
            graph.register_generator_state(generator)
        # The capture runs on the mode's own stream, on its device: left to torch.cuda.graph, the
        # capture takes one default capture stream per process, created on whatever device was
        # current at the first capture, so a second device's recording would capture on the first
        # device's stream and hold none of its kernels.
        with torch.cuda.graph(graph, pool=self.mode.pool(), stream=side):
            outputs = self._call(static)
        for k, v in outputs.items():
            if not isinstance(v, Tensor):
                raise TypeError(
                    f"{self.name}: a recorded step must return device tensors; {k!r} is a "
                    f"{type(v).__name__} (read on the host at record time, frozen on every replay)."
                )
        recording.graph = graph
        recording.outputs = outputs

    def _snapshot(self) -> Snapshot:
        runner = self.runner
        # Keyed by storage rather than by object: one parameter reaches here through several
        # handles (the trunk's via networks() and via trunk_opt_step.params, a DDP wrapper's via the
        # module it wraps), and the rewind needs one clone per storage, not one per handle.
        live: dict[int, Tensor] = {}
        params: list[Tensor] = []
        for module in runner.networks().values():
            live.update({t.data_ptr(): t for t in (*module.parameters(), *module.buffers())})
            params.extend(module.parameters())
        for step in runner.optimizer_steps:
            live.update({t.data_ptr(): t for t in step.params})
            params.extend(step.params)
        for extra in runner.extra_state:
            tensors = (
                (extra,) if isinstance(extra, Tensor) else (*extra.parameters(), *extra.buffers())
            )
            live.update({t.data_ptr(): t for t in tensors})
        counter = runner.dist.nonfinite_skip_counter(torch.device(runner.device))
        live[counter.data_ptr()] = counter  # a diagnostic the warm-up's real steps would inflate
        tensors = [(t, t.detach().clone()) for t in live.values()]
        # Gradients too: a step's warm-up accumulates into gradients a later step consumes (the
        # actor step's backward into the shared trunk's gradient, stepped by the trunk step),
        # and would otherwise leave its warm-up backwards on them.
        grads = [
            (p, p.grad.detach().clone())
            for p in {id(p): p for p in params}.values()
            if p.grad is not None
        ]
        optimizers = [(s.optimizer, snapshot_state(s.optimizer)) for s in runner.optimizer_steps]
        return tensors, grads, optimizers

    @torch.no_grad()
    def _rewind(self, snapshot: Snapshot) -> None:
        tensors, grads, optimizers = snapshot
        for t, saved in tensors:
            t.copy_(saved)
        for p, saved in grads:
            if p.grad is None:
                # A recorded step zeroes gradients in place (OptimizerStep.zero_grad never sets
                # them to None under a recording), so a gradient that vanished during the warm-up
                # means a step on this runner rebinds it -- and a graph that recorded the old
                # address would keep writing there. Copying into the address the step reads is
                # the only safe restore.
                raise RuntimeError(
                    f"{self.name}: the warm-up set a gradient to None that the snapshot holds (a "
                    f"{tuple(saved.shape)} tensor on {saved.device}); a step under a recording must zero "
                    f"gradients in place (OptimizerStep.zero_grad does under a recording), never rebind "
                    f"them."
                )
            p.grad.copy_(saved)
        for optimizer, state in optimizers:
            rewind_state(optimizer, state)
