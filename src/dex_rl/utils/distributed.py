"""Distributed training utilities.

``DistributedContext`` encapsulates all distributed state (rank, world size,
device).  Components receive the context instead of individual flags.

Usage::

    # Single GPU (default)
    ctx = DistributedContext()

    # Multi-GPU via torchrun
    ctx = DistributedContext.from_env()

    # Pass to algorithm
    algo = PPO(policy, buffer, cfg, dist_ctx=ctx)
"""
import json
import logging
import os
import pickle
import weakref
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from enum import IntEnum
from typing import Any, Iterable, List, Optional, Tuple, TypeVar, cast

import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.utils.collectives import CollectiveBackend, gradient_hook
from dex_rl.utils.optim import skips_nonfinite_on_device

_log = logging.getLogger(__name__)
_Gathered = TypeVar("_Gathered")


class PhaseStatus(IntEnum):
    """Explicit per-rank status for the end of an ordered phase (never a coerced boolean)."""
    OK = 0            # the rank's local work completed and (where it owns output) is durable
    SKIPPED = 1       # the rank had nothing to do in this phase by protocol (still a vote)
    REFUSED = 2       # a validation refusal before any mutation
    ERROR = 3         # an exception escaped the local work
    TIMEOUT = 4       # the rank's own supervisor deadline fired (children killed)


@dataclass(frozen=True)
class PhaseOutcome:
    """Rank-ordered statuses and details from :meth:`DistributedContext.agree_phase_status`."""
    statuses: list[PhaseStatus]
    details: list[str]

    @property
    def worst(self) -> PhaseStatus:
        return max(self.statuses, key=int)

    @property
    def ok(self) -> bool:
        """Every rank voted OK or SKIPPED (a protocol-declared no-op is not a failure)."""
        return all(int(s) <= int(PhaseStatus.SKIPPED) for s in self.statuses)

    def failing_ranks(self) -> list[int]:
        return [r for r, s in enumerate(self.statuses) if int(s) > int(PhaseStatus.SKIPPED)]

    def raise_if_failed(self, phase: str) -> None:
        if self.ok:
            return
        parts = [f"rank {r}: {PhaseStatus(self.statuses[r]).name} {self.details[r]}".rstrip() for r in self.failing_ranks()]
        raise RuntimeError(f"distributed phase {phase!r} failed on {'; '.join(parts)}")


@dataclass
class TrainableModule:
    """Module + optional iter at which it joins training. Later entries override earlier."""

    module: nn.Module
    finetune_after: int = 0


@dataclass
class DistributedConfig:
    """Per-algorithm declaration of DDP/FSDP wrapping (read via Algorithm.distributed_config)."""

    shard_strategy: str = "ddp"   # "ddp" | "fsdp" | "fsdp_hsdp"
    trainable_modules: Optional[List[TrainableModule]] = None
    frozen_modules: List[nn.Module] = field(default_factory=list)
    find_unused_parameters: bool = False
    static_graph: bool = False
    # Per-module compilation; Algorithm separately checks its StepRunner mode.
    compile_mode: Optional[str] = None
    compile_dynamic: bool = False
    bucket_cap_mb: int = 100
    # Bucket views alias ``param.grad`` into the reducer's buckets (one copy per backward saved);
    # ``param.data`` is untouched and nothing in dex-rl rebinds or reads ``.grad`` behind the
    # optimizer's back. The hazard that once switched this off -- ``nn.LSTM.flatten_parameters``
    # over cuDNN's flat weights -- cannot occur: dex-rl's recurrent block steps plain parameters
    # (``LSTMEncoderBlock``), and no dex-rl module is an ``nn.RNNBase``.
    gradient_as_bucket_view: bool = True
    # Parameters (named as ``module.named_parameters()`` names them) DDP must not own: no hook,
    # no bucket, no all-reduce, no unused-parameter complaint. For a parameter another owner
    # steps and all-reduces by hand (the off-policy shared trunk), whose gradient several
    # recorded steps read and write at one address: a reducer would re-point that gradient
    # into a bucket view during the first backwards it sees.
    ignored_parameters: Tuple[str, ...] = ()

    def validate_membership_change(self) -> None:
        """A changed membership rebuilds eager DDP reducers around live parameters."""
        if self.shard_strategy != "ddp" or self.compile_mode is not None:
            raise ValueError("Membership changes require eager DDP training modules")


class _PolicyDDP(nn.parallel.DistributedDataParallel):
    """DDP wrapper that proxies attribute access to the wrapped module.

    Only ``policy(...)`` fires DDP autograd hooks; ``policy.X`` falls
    through to ``self.module`` and bypasses them — never call training
    paths through proxied attrs.
    """

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)


def unwrap_ddp(module):
    """Return the underlying ``nn.Module`` if ``module`` is DDP-wrapped,
    else ``module`` unchanged.

    Use at IPC / checkpoint / introspection boundaries so the
    ``module.`` parameter-name prefix doesn't leak into consumers that
    were built to see the bare module's state_dict / named_parameters.
    """
    return module.module if isinstance(
        module, nn.parallel.DistributedDataParallel
    ) else module


def check_ignored_out_of_reducer(
    module: nn.Module, wrapped: nn.Module, ignored: tuple[str, ...]
) -> None:
    """Verify that the parameters ``ignored`` names stayed out of ``wrapped``'s reducer.

    The ignore list rides on a private torch hook (a workaround torch itself marks temporary,
    pytorch/issues/43690) with no public equivalent, and DDP applies it by name: a name that
    resolves to no parameter is skipped without a word, and a parameter reachable under two
    names stays in the reducer under the other one. A parameter the reducer took would be
    reduced twice and re-pointed into a bucket view, so the check reads what the reducer
    holds -- the parameters of its gradient buckets -- and asks that no ignored one is among
    them. (``parameters_to_ignore`` and ``_module_parameters`` are DDP's own copy of the list
    and its by-name complement, so neither can disagree with it.)
    """
    by_name = dict(module.named_parameters(remove_duplicate=False))
    unresolved = sorted(name for name in ignored if name not in by_name)
    if unresolved:
        raise RuntimeError(
            f"DistributedConfig.ignored_parameters names parameters the module does not have: "
            f"{unresolved}. DDP skips such a name silently and reduces whatever it was meant for."
        )
    grad_buckets = getattr(getattr(wrapped, "reducer", None), "_get_zeros_like_grad_buckets", None)
    if grad_buckets is None:
        raise RuntimeError(
            "DistributedDataParallel's reducer has no _get_zeros_like_grad_buckets on this torch "
            "build; the check that DistributedConfig.ignored_parameters stayed out of the reducer "
            "needs re-establishing."
        )
    held = [p for bucket in grad_buckets() for p in bucket.parameters()]
    taken = sorted(name for name in ignored if any(by_name[name] is p for p in held))
    if taken:
        raise RuntimeError(
            f"DDP's reducer holds parameters it was asked to ignore: {taken} -- reachable under "
            f"another name, or torch's _set_params_and_buffers_to_ignore_for_model no longer keeps "
            f"them out of the reducer; the contract behind DistributedConfig.ignored_parameters "
            f"needs re-establishing on this torch build."
        )


class DistributedContext:
    """Encapsulates distributed training state.

    Single-GPU by default (world_size=1). Call ``from_env()`` to init
    from torchrun environment variables for multi-GPU / multi-node.

    Args:
        device:      Torch device string.
        local_rank:  GPU index on this node.
        global_rank: Global rank across all nodes.
        world_size:  Total number of processes.
        backend: Host-owned membership and collectives; overrides rank/world geometry.
    """

    def __init__(
        self,
        device: str = "cuda",
        local_rank: int = 0,
        global_rank: int = 0,
        world_size: int = 1,
        *,
        backend: CollectiveBackend | None = None,
    ) -> None:
        """Bind rank/world geometry and ``device``; single-process by default.

        Nothing touches CUDA here: the device-side skip counter is allocated on first
        use so CPU-only contexts (tests, config tooling) stay GPU-free.
        """
        self.device = device
        self.local_rank = local_rank
        self._global_rank = global_rank
        self._world_size = world_size
        self.backend = backend
        self._nonfinite_grad_skips = 0
        #: Skips recorded by the device-side path, which never reads the
        #: verdict on the host. Allocated on the first such skip, not here:
        #: ``device`` defaults to ``"cuda"``, so materializing it in the
        #: constructor initializes CUDA for every ``DistributedContext()`` —
        #: including the CPU-only ones every test and every CPU code path
        #: builds, which then raise on a machine with no GPU.
        self._nonfinite_skips_device: Optional[Tensor] = None
        #: One stream per device for building DDP wrappers on (:meth:`wrap_ddp`), for the life of
        #: the context: the allocator caches a freed block for the stream that freed it, so a
        #: throwaway stream per wrap would strand each re-wrapped module's gradient buckets where
        #: no later wrap could reuse them.
        self._wrap_streams: dict[int, torch.cuda.Stream] = {}
        #: The DDP wrappers this context built and that are still alive: whose backward
        #: :meth:`gradient_sync` can keep on this rank.
        self._ddp_wrappers: weakref.WeakSet[nn.parallel.DistributedDataParallel] = weakref.WeakSet()

    @contextmanager
    def gradient_sync(self, sync: bool) -> Iterator[None]:
        """Inside, with ``sync`` false, a backward through a DDP-wrapped module leaves its gradient
        on this rank instead of averaging it over the ranks: for every backward but the last of a
        gradient accumulated over several (micro-batches), whose last one, under ``sync`` true,
        averages what all of them left. The forward belongs inside too: DDP decides at the forward
        whether the backward that follows synchronizes. Parameters no wrapper owns are averaged by
        hand where the step is taken (:meth:`allreduce_gradient_mean`), once, whatever ``sync``."""
        with ExitStack() as stack:
            if not sync:
                for wrapper in tuple(self._ddp_wrappers):
                    stack.enter_context(wrapper.no_sync())
            yield

    @property
    def global_rank(self) -> int:
        """Dense rank in the current membership, never a worker identity."""
        return self._global_rank if self.backend is None else self.backend.rank

    @global_rank.setter
    def global_rank(self, value: int) -> None:
        if self.backend is not None:
            raise ValueError("A host backend owns its rank; use a coordinated membership change")
        self._global_rank = value

    @property
    def world_size(self) -> int:
        """Number of admitted learners in the current membership."""
        return self._world_size if self.backend is None else self.backend.size

    @world_size.setter
    def world_size(self, value: int) -> None:
        if self.backend is not None:
            raise ValueError("A host backend owns its size; use a coordinated membership change")
        self._world_size = value

    def all_reduce(self, tensor: Tensor, op: torch.distributed.ReduceOp.RedOpType | None = None) -> None:
        """Reduce in place using the same membership as DDP and normalizers."""
        import torch.distributed as dist

        if self.is_distributed:
            op = dist.ReduceOp.SUM if op is None else op
            if self.backend is None:
                dist.all_reduce(tensor, op=op)
            else:
                self.backend.all_reduce(tensor, op)

    def broadcast(self, tensor: Tensor, source: int = 0) -> None:
        """Broadcast a tensor in the current membership."""
        if not 0 <= source < self.world_size:
            raise ValueError(f"Invalid broadcast source {source} for {self.world_size} learners")
        if self.is_distributed:
            if self.backend is None:
                import torch.distributed as dist
                dist.broadcast(tensor, src=source)
            else:
                self.backend.broadcast(tensor, source)

    def barrier(self) -> None:
        """Wait for this membership; elastic hosts use its CPU control group."""
        if self.is_distributed:
            if self.backend is None:
                import torch.distributed as dist
                dist.barrier()
            else:
                self.backend.barrier()

    def broadcast_bytes(self, value: bytes, source: int = 0) -> bytes:
        """Broadcast a small control payload; non-source values are ignored."""
        if not 0 <= source < self.world_size:
            raise ValueError(f"Invalid source {source}")
        if not self.is_distributed:
            return value
        if self.backend is not None:
            return self.backend.all_gather_bytes(value if self.global_rank == source else b"")[source]
        import torch.distributed as dist

        values = [value]
        dist.broadcast_object_list(values, src=source)
        return values[0]

    @classmethod
    def from_initialized(cls, device: str = "cpu") -> "DistributedContext":
        """Describe the existing default group, without creating one.

        Standalone utility functions retain their default-group behavior.
        Algorithms always pass their own context, including for a singleton.
        """
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return cls(device=device, global_rank=dist.get_rank(), world_size=dist.get_world_size())
        return cls(device=device)

    @property
    def nonfinite_grad_skips(self) -> int:
        """Steps skipped for a non-finite gradient norm, both paths.

        Reading this synchronizes — the device-side path keeps its count on the
        GPU precisely so the step does not. Call it per update at most, never
        per gradient step.
        """
        device_skips = (0 if self._nonfinite_skips_device is None
                        else int(self._nonfinite_skips_device))
        return self._nonfinite_grad_skips + device_skips

    def nonfinite_skip_counter(self, device) -> Tensor:
        """The device-side skip count as its tensor, created at zero on first use: what
        :meth:`count_nonfinite_skip` adds into, and what a recording snapshots with the networks
        and optimizer state so its warm-up steps leave no count behind."""
        if self._nonfinite_skips_device is None:
            self._nonfinite_skips_device = torch.zeros((), device=device)
        return self._nonfinite_skips_device

    def count_nonfinite_skip(self, nonfinite: Tensor) -> None:
        """Add a step's non-finite verdict, a 0/1 tensor, to the count :attr:`nonfinite_grad_skips`
        reads: the ``found_inf`` a fused optimizer consumed (:meth:`backward_step`'s fused branch,
        an ``OptimizerStep`` on the device-side protocol), or the verdict an unclipped host-read
        ``OptimizerStep`` computed itself when it dropped a non-finite gradient. A device add on
        the verdict's own device, so the step never synchronizes and a recorded step holds it
        (the counter's address is static).
        """
        self.nonfinite_skip_counter(nonfinite.device).add_(nonfinite)

    @classmethod
    def from_env(cls, device: str = None) -> "DistributedContext":
        """Init from torchrun environment variables and start NCCL process group.

        Args:
            device: Explicit device override (e.g. from ``--gpu``). When None,
                    uses ``LOCAL_RANK`` to select the GPU.

        Works for both multi-GPU (single node) and multi-node training.
        """
        import torch.distributed as dist

        local_rank  = int(os.environ.get("LOCAL_RANK", 0))
        global_rank = int(os.environ.get("RANK", 0))
        world_size  = int(os.environ.get("WORLD_SIZE", 1))
        if device is None:
            device = f"cuda:{local_rank}"
        gpu_id = int(device.split(":")[-1])

        torch.cuda.set_device(gpu_id)
        if "OMP_NUM_THREADS" not in os.environ:
            # The replay index is hundreds of small CPU ops per draw; at a full
            # thread pool on a shared host they spin 30x slower (torchrun sets 1).
            torch.set_num_threads(min(4, torch.get_num_threads()))

        # DEX_RL_LOCAL=1 → gloo (sidesteps NCCL/rollout GPU contention on
        # co-located workstation layouts). NCCL is the default.
        backend = "gloo" if os.environ.get("DEX_RL_LOCAL") == "1" else "nccl"

        if not dist.is_initialized():
            # Ranks reach this point at very different times when the learner
            # nodes build environments of different cost (the object-family
            # nodes derive union USDs at first boot: ~11 min vs ~1 min for a
            # peg node). PyTorch's default 10 min store timeout then kills
            # the fast ranks. Unset keeps PyTorch's own default (10 min NCCL,
            # 30 min gloo); dex-scale sets it from ExperimentConfig.pg_timeout.
            pg_timeout_s = os.environ.get("DEXRL_PG_TIMEOUT_S")
            timeout = {"timeout": timedelta(seconds=float(pg_timeout_s))} if pg_timeout_s else {}
            if backend == "gloo":
                dist.init_process_group("gloo", rank=global_rank, world_size=world_size,
                                        **timeout)
            else:
                # device_id is REQUIRED for NCCL to know each rank's GPU. Without
                # it, NCCL falls back to heuristics that can mis-bind a rank to
                # the wrong device — producing the warning:
                #   "using GPU N to perform barrier as devices used by this
                #    process are currently unknown. This can potentially cause
                #    a hang if this rank to GPU mapping is incorrect."
                dist.init_process_group("nccl", rank=global_rank, world_size=world_size,
                                        device_id=torch.device(f"cuda:{gpu_id}"),
                                        **timeout)

        if global_rank == 0:
            print(f"[distributed] world_size={world_size}  backend={backend}")

        return cls(device=device, local_rank=gpu_id,
                   global_rank=global_rank, world_size=world_size)

    @property
    def is_distributed(self) -> bool:
        """Whether more than one rank participates (collectives and DDP wrapping apply)."""
        return self.world_size > 1

    @property
    def is_rank0(self) -> bool:
        """Whether this is global rank zero, which owns printing, checkpoints and uploads."""
        return self.global_rank == 0

    def close(self) -> None:
        """Destroy the process group if distributed, once the device has finished what is queued.

        Torn down under in-flight device work -- the last replay of a recorded step and the graphs'
        own destruction -- the communicator hangs every rank in ``destroy_process_group``, so the
        device is synchronized first.
        """
        if self.backend is not None:
            if torch.device(self.device).type == "cuda":
                torch.cuda.synchronize(self.device)
            self.backend.close()
            return
        if self.is_distributed:
            import torch.distributed as dist
            if dist.is_initialized():
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dist.destroy_process_group()

    def broadcast_bool(self, value: bool, src: int = 0) -> bool:
        """Broadcast one boolean decision from ``src`` to every rank."""
        if not self.is_distributed:
            return bool(value)
        result = torch.tensor(bool(value), dtype=torch.uint8, device=self.device)
        self.broadcast(result, source=src)
        return bool(result.item())

    def _object_group(self, group: Any) -> Any:
        """The process group an object collective runs on: ``group`` (``None`` = the default group).

        A host backend owns its transport, so it cannot be combined with an explicit group.
        """
        if group is not None and self.backend is not None:
            raise ValueError("a host collective backend owns its transport; an explicit group is not supported with it")
        return group

    def broadcast_object(self, value: Any, src: int = 0, *, group: Any = None) -> Any:
        """Broadcast one picklable object from ``src`` to every rank (on ``group`` when given)."""
        group = self._object_group(group)
        if not self.is_distributed:
            return value
        import torch.distributed as dist

        if self.backend is not None:
            return pickle.loads(self.broadcast_bytes(pickle.dumps(value), source=src))
        payload = [value if self.global_rank == src else None]
        dist.broadcast_object_list(payload, src=src, **({} if group is None else {"group": group}))
        return payload[0]

    def any_bool(self, value: bool) -> bool:
        """Return whether any rank supplied ``True``."""
        if not self.is_distributed:
            return bool(value)
        import torch.distributed as dist

        result = torch.tensor(bool(value), dtype=torch.uint8, device=self.device)
        self.all_reduce(result, op=dist.ReduceOp.MAX)
        return bool(result.item())

    def gather_object(self, value: _Gathered, dst: int = 0) -> list[_Gathered] | None:
        """Gather arbitrary picklable values on ``dst``.

        Returns the rank-ordered list on the destination rank and ``None`` on
        every other rank. In a single-rank run the result is ``[value]``.
        """
        if not self.is_distributed:
            return [value]
        import torch.distributed as dist

        if self.backend is not None:
            values = self.all_gather_object(value)
            return values if self.global_rank == dst else None
        gathered = [None] * self.world_size if self.global_rank == dst else None
        dist.gather_object(value, gathered, dst=dst)
        return cast(list[_Gathered] | None, gathered)

    def max_int(self, value: int) -> int:
        """Return the maximum integer supplied by any rank."""
        if not self.is_distributed:
            return value
        import torch.distributed as dist

        result = torch.tensor(value, dtype=torch.int64, device=self.device)
        self.all_reduce(result, op=dist.ReduceOp.MAX)
        return int(result.item())

    def all_gather_object(self, value: _Gathered, *, group: Any = None) -> list[_Gathered]:
        """Return each rank's picklable value in rank order on every rank (on ``group`` when given)."""
        group = self._object_group(group)
        if not self.is_distributed:
            return [value]
        import torch.distributed as dist

        if self.backend is not None:
            return [pickle.loads(payload) for payload in self.backend.all_gather_bytes(pickle.dumps(value))]
        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, value, **({} if group is None else {"group": group}))
        return cast(list[_Gathered], gathered)

    def broadcast_weights(self, *modules: nn.Module) -> None:
        """Broadcast full model state (parameters + buffers) from rank 0.

        Iterates both :meth:`nn.Module.parameters` AND
        :meth:`nn.Module.buffers` — registered buffers (running mean /
        var / count of :class:`RunningNorm`, BatchNorm stats, etc.) are
        broadcast alongside ``nn.Parameter`` tensors. This matches what
        rl_games / rsl-rl / skrl do via ``state_dict()`` broadcast: the
        full model state on the receiving ranks ends up byte-identical
        to rank 0.

        For fresh training, RunningNorm buffers initialise to
        deterministic constants (zeros / ones / initial_count) so all
        ranks already match at iter 0 — the buffer broadcast is a
        no-op in that case. The reason to broadcast them anyway is the
        resume-from-checkpoint path: rank 0 loads non-default running
        stats from disk, and without buffer broadcast those stats
        would be lost on other ranks.

        Per-update sync of running stats is intentionally NOT done —
        consensus across rl_games / rsl-rl / skrl is to let per-rank
        stats drift during training. rsl_rl even leaves an explicit
        ``# TODO: Do we need to synchronize empirical normalizers?``
        in its ``on_policy_runner.py``.

        Accepts both ``nn.Module`` instances and wrapper objects with
        a ``.net`` attribute (e.g. :class:`Critic` — its
        ``.parameters()`` delegates to ``self.net`` but it doesn't
        expose ``.buffers()``; unwrapping to ``net`` lets us iterate
        both).
        """
        if not self.is_distributed:
            return
        self.barrier()
        for m in modules:
            if m is None:
                continue
            # Unwrap Critic-style wrappers to the inner nn.Module so
            # buffers() is reachable. nn.Module instances are kept as-is.
            net = m if isinstance(m, nn.Module) else getattr(m, "net", m)
            for p in net.parameters():
                self.broadcast(p.data)
            for b in net.buffers():
                self.broadcast(b.data)
        self.barrier()

    def wrap_ddp(
        self,
        module: nn.Module,
        *,
        find_unused_parameters: bool = False,
        static_graph: bool = False,
        bucket_cap_mb: int = 100,
        gradient_as_bucket_view: bool = True,
        ignored_parameters: Iterable[str] = (),
    ) -> nn.Module:
        """Wrap a module with :class:`_PolicyDDP` when distributed.

        Returns ``module`` unchanged on single-rank. On multi-rank,
        wraps with our attribute-proxying DDP subclass; gradients sync
        via DDP's autograd hooks during backward.

        Why these kwargs:
            find_unused_parameters=False
                Required to enable DDP's bucket-overlap of allreduce
                with backward — the whole reason we wrap. If PPO's
                conditional control flow (KL early-stop, AMP skipped
                steps) ever causes a hang, flip to True; the perf
                cost is a per-param traversal each backward, not the
                whole win.
            static_graph=False
                PPO's inner loop has variable shape (last minibatch
                may differ in size; KL-stop can skip a step). Setting
                True would let DDP eagerly assume a fixed iteration
                graph and is mildly faster, but the failure mode on
                violation is a silent hang. Leave off until measured.
            broadcast_buffers=False
                NOT a kwarg — hardcoded inside :class:`_PolicyDDP`
                construction. RunningNorm buffers (mean/var/count)
                are intentionally per-rank-drifting; DDP's default
                of broadcasting buffers from rank-0 every forward
                would silently rebroadcast them every iter and break
                the algorithm. Existing test
                ``test_running_norm_buffers_diverge_under_per_rank_data``
                pins this.

        Args:
            module: nn.Module to wrap (policy, aux_heads, critic
                    net). May be ``None`` — returns ``None``
                    unchanged (convenient for optional aux_heads).
            find_unused_parameters: forwarded to DDP.
            static_graph: forwarded to DDP.
            ignored_parameters: parameter names DDP leaves alone
                    (``DistributedConfig.ignored_parameters``); each
                    must name a parameter of ``module``, and a wrap
                    whose reducer holds one anyway is refused.

        Returns:
            Wrapped module (or original, if not distributed).
        """
        if module is None:
            return None
        if not self.is_distributed:
            return module
        device_ids = None
        # DDP requires device_ids only for single-device modules on
        # CUDA. For CPU (test harness) or multi-device modules pass
        # None so DDP autodetects.
        if isinstance(self.device, str) and self.device.startswith("cuda"):
            # Use the model's ACTUAL CUDA device index, not LOCAL_RANK.
            # Orchestrators that map ranks to GPUs in non-identity order
            # (e.g. learner_gpus=cuda:1,cuda:0) would otherwise put DDP's
            # device topology on the wrong GPU per rank, breaking allreduce
            # silently — ranks become independent learners and eventually
            # hang on a NCCL collective once state diverges.
            # An unindexed "cuda" is the current device, which is what DDP resolves None to;
            # named here so the stream cache below is keyed by a device index, never by None.
            index = torch.device(self.device).index
            device_ids = [torch.cuda.current_device() if index is None else index]

        kwargs = {}
        if self.backend is not None:
            group = self.backend.ddp_group
            if group.size() != self.world_size or group.rank() != self.global_rank:
                raise ValueError("DDP's process group must match the host's collective membership")
            layout = [("parameter", name, list(p.shape), list(p.stride()), str(p.dtype), p.requires_grad)
                      for name, p in module.named_parameters()]
            layout.extend(("buffer", name, list(b.shape), list(b.stride()), str(b.dtype), False)
                          for name, b in module.named_buffers())
            signature = json.dumps(layout).encode()
            if any(peer != signature for peer in self.backend.all_gather_bytes(signature)):
                raise ValueError("Learners disagree about DDP parameter/buffer layout or trainable parameters")
            kwargs["process_group"] = group
        # Read by DDP at construction; set every wrap, so a re-wrap cannot inherit a stale list.
        ignored = tuple(ignored_parameters)
        nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(
            module, list(ignored)
        )

        def build() -> nn.Module:
            return _PolicyDDP(
                module,
                device_ids=device_ids,
                find_unused_parameters=find_unused_parameters,
                static_graph=static_graph,
                # Critical correctness flag — see docstring.
                broadcast_buffers=False,
                gradient_as_bucket_view=gradient_as_bucket_view,
                bucket_cap_mb=bucket_cap_mb,
                **kwargs,
            )

        if device_ids is None:
            wrapped = build()
        else:
            # On a side stream: torch's recipe for a DDP whose backward is later recorded in a
            # CUDA graph (algo_cfg.cuda_graph) -- the reducer derives its streams from the one
            # it was built on. Harmless otherwise, so every CUDA wrap does it, on the one stream
            # this context keeps per device (a stream per wrap would strand a re-wrapped
            # module's freed buckets in a pool no later wrap draws from).
            side = self._wrap_streams.get(device_ids[0])
            if side is None:
                side = self._wrap_streams[device_ids[0]] = torch.cuda.Stream(device=device_ids[0])
            # The waits order the wrap against the module's own device: a host may build on
            # cuda:1 while cuda:0 is current, and current_stream() alone would pick cuda:0's
            # (masked while the host's work sits on the legacy default stream, not otherwise).
            current = torch.cuda.current_stream(device_ids[0])
            side.wait_stream(current)
            with torch.cuda.stream(side):
                wrapped = build()
            current.wait_stream(side)
        if ignored:
            check_ignored_out_of_reducer(module, wrapped, ignored)
        if self.backend is not None:
            wrapped.register_comm_hook(self.backend, gradient_hook)
        self._ddp_wrappers.add(wrapped)
        return wrapped

    def wrap_for_training(self, module, cfg, *, name: str = "module"):
        """Wrap ``module`` per ``cfg.shard_strategy``: dispatch → compile →
        validate. Shared by any owner (algo, critic, …); a bad strategy fails
        here at setup, not mid-update."""
        if self.backend is not None:
            cfg.validate_membership_change()
        if cfg.shard_strategy == "ddp":
            wrapped = self.wrap_ddp(
                module,
                find_unused_parameters=cfg.find_unused_parameters,
                static_graph=cfg.static_graph,
                bucket_cap_mb=cfg.bucket_cap_mb,
                gradient_as_bucket_view=cfg.gradient_as_bucket_view,
                ignored_parameters=cfg.ignored_parameters,
            )
        elif cfg.shard_strategy in ("fsdp", "fsdp_hsdp"):
            wrapped = self.wrap_fsdp(module)
        else:
            raise ValueError(f"Unknown shard_strategy: {cfg.shard_strategy!r}")

        self.validate_wrapped(wrapped, cfg, name=name)  # before compile masks the type
        if cfg.compile_mode is not None:
            import torch
            wrapped = torch.compile(wrapped, mode=cfg.compile_mode, dynamic=cfg.compile_dynamic)
        return wrapped

    def validate_wrapped(self, module, cfg, *, name: str) -> None:
        """Assert ``module`` is DDP-wrapped when distributed training needs it."""
        if (self.is_distributed and cfg.shard_strategy == "ddp"
                and not isinstance(module, nn.parallel.DistributedDataParallel)):
            raise RuntimeError(
                f"{name}: distributed run expects a DDP-wrapped module, "
                f"got {type(module).__name__}. Gradients would not sync.")

    def wrap_fsdp(self, module, *, sharding_strategy=None,
                  mixed_precision=None, **kwargs):
        """Wrap a module with FullyShardedDataParallel.

        Placeholder — full implementation is gated by VLA-scale work. The seam
        exists now so PPO's wrap call site can dispatch on PPOConfig.shard_strategy
        without an architectural change later.

        See docs/superpowers/specs/2026-05-20-intra-node-multi-learner-design.md
        §FSDP-readiness for the migration plan.
        """
        raise NotImplementedError(
            "FSDP wrapping not yet implemented. See spec "
            "docs/superpowers/specs/2026-05-20-intra-node-multi-learner-design.md "
            "§FSDP-readiness for the migration plan.")

    def backward_step(
        self,
        loss: Tensor,
        optimizer: torch.optim.Optimizer,
        *param_groups: Iterable[Tensor],
        scaler: Optional[torch.amp.GradScaler] = None,
        max_grad_norm: float = 1.0,
        allreduce_params: Optional[Iterable[Tensor]] = None,
        fail_on_nonfinite: bool = False,
    ) -> Tensor:
        """Local optimizer step: zero → backward → clip → step.

        No gradient sync — DDP's autograd hooks already all-reduce during
        ``backward()``. ``param_groups`` are the iterables to clip (the
        optimizer holds the same params). ``allreduce_params`` are averaged by
        hand between the backward and the clip: parameters no DDP-wrapped module
        owns (SAC's ``log_alpha``, a shared trunk).

        Returns:
            The **pre-clip** total gradient norm, 0-dim and on-device. It says
            whether ``max_grad_norm`` — not the configured learning rate — is
            setting the step size, which is the difference between a network
            that is training slowly and one whose updates are being rescaled
            every step. Callers that do not log it can ignore it.
        """
        # Materialize once: clip_grad_norm_ on an exhausted generator silently
        # skips clipping (the bug DAgger vision distill hit).
        params = [p for pg in param_groups for p in pg]
        optimizer.zero_grad(set_to_none=True)

        # `is_enabled()`, not `is not None`: every algorithm constructs a
        # GradScaler unconditionally and passes it, disabled when amp is off, so
        # `scaler is not None` was always true and the non-finite guard below was
        # unreachable. A disabled scaler does not check anything — `step()` calls
        # the optimizer straight through — so an inf gradient stepped, and with
        # clip_grad_norm_ having turned it into NaN across every parameter.
        scaling = scaler is not None and scaler.is_enabled()

        if scaling:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        if allreduce_params is not None:
            self.allreduce_gradient_mean(allreduce_params)

        total_norm = torch.nn.utils.clip_grad_norm_(
            params, max_grad_norm, error_if_nonfinite=fail_on_nonfinite and not scaling
        )

        if scaling:
            scaler.step(optimizer)   # scaler skips inf/nan itself
            scaler.update()
        elif skips_nonfinite_on_device(optimizer):
            # Hand the verdict to the optimizer as a tensor rather than reading
            # it: a fused kernel applies or skips the update per parameter on
            # device, so the step costs no host synchronization. This is the
            # protocol GradScaler itself uses for the same reason — see its
            # `step`, which bypasses `_maybe_opt_step` (and its `.item()`) when
            # the optimizer advertises support.
            nonfinite = (~torch.isfinite(total_norm)).float()
            optimizer.grad_scale = None
            optimizer.found_inf = nonfinite
            try:
                optimizer.step()
            finally:
                # GradScaler deletes both after stepping. Left attached they
                # would decide the *next* step too, so a single spike would
                # silently freeze the parameters from then on.
                del optimizer.grad_scale, optimizer.found_inf
            self.count_nonfinite_skip(nonfinite)
        elif bool(torch.isfinite(total_norm)):
            optimizer.step()
        else:
            # A non-finite total norm makes clip_grad_norm_ scale every grad
            # by max_norm/inf → 0·inf = NaN; stepping would poison ALL params
            # in one update (the async 3:1 blow-up autopsy: 100% of the policy
            # Adam group NaN'd in a single step). Skip — mirrors GradScaler's
            # inf/nan step-skip on the AMP path.
            optimizer.zero_grad(set_to_none=True)
            self.note_nonfinite_skip("backward_step")
        return total_norm

    def note_nonfinite_skip(self, where: str) -> None:
        """The host-read protocol's skip where it clips: count it on the host and warn once per
        skip on rank 0. :meth:`backward_step`'s unfused branch and ``OptimizerStep._step``'s
        accumulated-gradient branch (the shared trunk) take this path when their optimizer cannot
        consume the verdict on device; an unclipped host-read step drops its non-finite gradient
        on the device and counts through :meth:`count_nonfinite_skip` instead."""
        self._nonfinite_grad_skips += 1
        if self.is_rank0:
            _log.warning(
                "%s: non-finite grad norm — step SKIPPED (total skips: %d)",
                where,
                self._nonfinite_grad_skips,
            )

    def allreduce_gradient_mean(self, params: Iterable[Tensor]) -> None:
        """Average gradients across ranks for parameters DDP does not own.

        DDP installs autograd hooks on every parameter inside a wrapped module,
        so :meth:`backward_step` needs no explicit sync. A standalone learnable
        tensor — SAC's ``log α``, which belongs to no module — has no such hook:
        without this its gradient stays rank-local and every rank would tune a
        different temperature while sharing one policy. Call between
        ``backward()`` and ``optimizer.step()``. No-op on a single rank.
        """
        if not self.is_distributed:
            return
        import torch.distributed as dist
        for param in params:
            if param.grad is None:
                continue
            self.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad /= self.world_size

    def broadcast_lr(self, lr: float) -> float:
        """Broadcast learning rate from rank 0. Returns the broadcast value."""
        if not self.is_distributed:
            return lr
        lr_tensor = torch.tensor([lr], device=self.device)
        self.broadcast(lr_tensor)
        return lr_tensor.item()

    def mean_scalar(self, x: float) -> float:
        """All-reduce-mean a scalar across ranks. Mirrors rl_games' KL
        averaging before the LR-adaptive scheduler decides its update —
        without this each rank's local KL noise drives a different
        adapt() decision."""
        if not self.is_distributed:
            return x
        t = torch.tensor([x], device=self.device)
        self.all_reduce(t)
        return (t.item() / self.world_size)

    def sum_scalar(self, x: float) -> float:
        """All-reduce-sum a scalar across ranks."""
        if not self.is_distributed:
            return x
        value = torch.tensor([x], device=self.device)
        self.all_reduce(value)
        return value.item()

    def all_ranks(self, flag: bool) -> bool:
        """True only when every rank passes ``flag`` (a one-element MIN all-reduce).

        Branches that run collectives — the off-policy gradient loop — must be
        taken by all ranks or none; a rank skipping alone leaves its peers
        blocked in NCCL. One tiny collective per call.
        """
        if not self.is_distributed:
            return bool(flag)
        import torch.distributed as dist
        value = torch.tensor([1 if flag else 0], device=self.device)
        self.all_reduce(value, op=dist.ReduceOp.MIN)
        return bool(value.item())

    def agree_phase_status(
        self, local_status: "PhaseStatus", detail: str = "", *, group: Any = None
    ) -> "PhaseOutcome":
        """ONE matching collective (an object all-gather) that ends an ordered phase on every rank.

        Every rank contributes an explicit :class:`PhaseStatus` enum value plus a short detail
        string; the outcome carries the per-rank statuses and the worst status (max enum value).
        Unlike :meth:`all_ranks` (a boolean MIN), a status code is never coerced: ``OK`` is ``OK``
        only when every rank said ``OK``, and the originating rank(s) of a failure are named. A rank
        that cannot vote (killed, hung) does not return from this call: the process-group timeout
        aborts the collective on its peers, which is the launcher's job to supervise. ``group`` selects
        the process group the exchange runs on (``None`` = the default group).
        """
        status = PhaseStatus(local_status)
        if not self.is_distributed:
            self._object_group(group)
            return PhaseOutcome(statuses=[status], details=[str(detail)])
        payload = (int(status), str(detail))
        # group travels only when given, so an existing wrapper of all_gather_object keeps working
        gathered = self.all_gather_object(payload) if group is None else self.all_gather_object(payload, group=group)
        return PhaseOutcome(statuses=[PhaseStatus(int(code)) for code, _ in gathered],
                            details=[str(d) for _, d in gathered])

    def union_strings(self, values: Iterable[str]) -> list[str]:
        """Return the sorted union of strings supplied by every rank."""
        gathered_values = self.all_gather_object(sorted(set(values)))
        return sorted({value for rank_values in gathered_values for value in rank_values})


def raise_if_distributed_phase_failed(
    dist_ctx: DistributedContext | None,
    phase: str,
    local_error: BaseException | None,
) -> None:
    """Agree local failures at a common boundary before entering later collectives.

    The originating rank retains its exception, including interrupts and exits;
    peers receive the phase name.
    With no distributed context, this simply propagates the local exception.
    """
    failed = local_error is not None
    if dist_ctx is not None and dist_ctx.world_size > 1:
        failed = dist_ctx.any_bool(failed)
    if local_error is not None:
        raise local_error
    if failed:
        raise RuntimeError(f"distributed {phase} failed on another rank")


@contextmanager
def distributed_phase(
    dist_ctx: DistributedContext | None, phase: str, *, synchronize: bool = True
) -> Iterator[None]:
    """Agree failures after local work, before any subsequent collective.

    The body must not contain unmatched collectives; their owner coordinates
    errors inside them. Interrupts and exits from local work participate in the
    agreement before propagating. ``synchronize=False`` lets an enclosing phase
    perform the agreement when no intervening collective needs a separate boundary.
    """
    if not synchronize:
        yield
        return
    local_error: BaseException | None = None
    try:
        yield
    except BaseException as error:
        local_error = error
    raise_if_distributed_phase_failed(dist_ctx, phase, local_error)
