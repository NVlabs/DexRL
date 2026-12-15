from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor

from dex_rl.utils.distributed import DistributedContext


def clamp_finite(x: Tensor, clip: float) -> Tensor:
    """``x.clamp(-clip, clip)`` for the finite entries only. ``clamp()`` would launder ±inf into a
    plausible ±clip; a poisoned value has to stay non-finite so the loss it feeds fails loud (and the
    normalizer that produced it skipped its statistics, see ``RunningNorm.update``)."""
    return torch.where(torch.isfinite(x), x.clamp(-clip, clip), x)


class RunningNorm(nn.Module):
    """Online running mean/variance normalizer (Welford's algorithm).

    State lives in registered GPU buffers — safe across CUDA graph replays.
    clip (if set) clamps normalized output to [-clip, clip]. ``skipped`` counts the
    batches ``update`` refused as non-finite (see there).

    """

    mean: Tensor
    var: Tensor
    count: Tensor
    skipped: Tensor
    _synced_n: Tensor
    _synced_sum_x: Tensor
    _synced_sum_xsq: Tensor

    def __init__(
        self,
        shape: int | tuple[int, ...],
        eps: float = 1e-5,
        clip: float | None = None,
        initial_count: float = 0.0,
        *,
        variance_correction: int = 0,
        synchronize_on_update: bool = False,
        output_dtype: torch.dtype | None = None,
    ) -> None:
        """Allocate running moments and their distributed merge snapshot.

        Args:
            shape: Normalized feature shape,.
            eps: Positive denominator stabilizer.
            clip: Optional symmetric bound on normalized finite values.
            initial_count: Weight of the initial zero-mean, unit-variance prior.
            variance_correction: Zero for population or one for sample batch variance.
            synchronize_on_update: Reduce each fresh batch across ranks before updating.
            output_dtype: Optional normalized-feature dtype; otherwise preserve input dtype.
        """
        super().__init__()
        if isinstance(shape, int):
            shape = (shape,)
        shape = tuple(shape)
        if isinstance(variance_correction, bool) or variance_correction not in (0, 1):
            raise ValueError("variance_correction must be 0 or 1")
        if not isinstance(synchronize_on_update, bool):
            raise ValueError("synchronize_on_update must be boolean")
        if output_dtype is not None and not output_dtype.is_floating_point:
            raise ValueError("output_dtype must be floating point")
        self.eps = eps
        self.clip = clip
        self.feature_shape = shape
        self.variance_correction = variance_correction
        self.synchronize_on_update = synchronize_on_update
        self.output_dtype = output_dtype
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float64))
        self.register_buffer("count", torch.full((1,), float(initial_count), dtype=torch.float64))
        # Snapshot of (n, Σx, Σx²) at the last cross-rank merge; non-persistent,
        # backfilled on load. Σx² seeds to (var+mean²)·count=initial_count, NOT 0
        # — a zero seed makes the first merge re-add baseline per rank, inflating var.
        self.register_buffer(
            "_synced_n",
            torch.full((1,), float(initial_count), dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_synced_sum_x", torch.zeros(shape, dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_synced_sum_xsq",
            torch.full(shape, float(initial_count), dtype=torch.float64),
            persistent=False,
        )
        # Batches ``update`` skipped as non-finite. A device counter, so the skip costs no
        # host read; the algorithms report the sum with their update metrics
        # (``normalizer_skipped_batches``, see ``Algorithm.normalizer_skipped_batches``),
        # which is where a poisoned stream becomes visible on a learner that has no
        # non-finite scan of its own. Non-persistent: a diagnostic, and a new persistent
        # buffer would refuse every checkpoint written before it.
        self.register_buffer("skipped", torch.zeros((1,), dtype=torch.float64), persistent=False)

    def validate_shape(self, x: Tensor) -> None:
        # Metadata only: no device operation or host synchronization. Dynamo guards
        # these static dimensions once when compiling the normalized policy.
        shape = self.feature_shape
        if x.ndim < len(shape) or (shape and x.shape[-len(shape):] != shape):
            raise ValueError(f"feature shape {tuple(x.shape)} does not end in {tuple(shape)}")

    @torch.no_grad()
    def update(self, x: Tensor, *, valid: Tensor | None = None) -> None:
        """Batch Welford update. x shape: (N, *feature_dims). Optional bool ``valid``
        matches the sample axes and excludes padding before any arithmetic."""
        self.validate_shape(x)
        if valid is not None:
            sample_shape = x.shape[:x.ndim - len(self.feature_shape)]
            if valid.dtype != torch.bool or valid.shape != sample_shape:
                raise ValueError(f"valid must be bool with sample shape {tuple(sample_shape)}")
            valid = valid.reshape(-1)
        x = (
            x
            .detach()
            .to(dtype=torch.float64)
            .reshape(-1, *self.feature_shape)
        )
        local_n = x.shape[0]
        n: int | Tensor = local_n
        mask = None
        if valid is not None:
            mask = valid.view(-1, *([1] * len(self.feature_shape)))
            x = torch.where(mask, x, 0.0)
            n = valid.sum(dtype=torch.float64)
        synchronized = (
            self.synchronize_on_update and dist.is_initialized() and dist.get_world_size() > 1
        )
        if synchronized:
            # Sum and count share one collective. Keep the centered second
            # pass: E[x²] - E[x]² loses small variances at large offsets.
            moments = torch.empty(self.mean.numel() + 1, dtype=torch.float64, device=x.device)
            moments[:-1].copy_(x.sum(0).reshape(-1))
            if valid is None:
                moments[-1].fill_(local_n)
            else:
                moments[-1].copy_(n)
            dist.all_reduce(moments)
            batch_sum = moments[:-1].view_as(self.mean)
            n = moments[-1]
            if valid is None and local_n <= self.variance_correction:
                global_n = int(n.item())
                if global_n == 0:
                    return
                if global_n <= self.variance_correction:
                    raise ValueError("Sample variance requires at least two global rows")
            if valid is not None and self.variance_correction and bool(
                (n > 0) & (n <= self.variance_correction)
            ):
                raise ValueError("Sample variance requires at least two global rows")
            batch_mean = batch_sum / (n if valid is None else n.clamp_min(1))
            centered_square = (x - batch_mean).square()
            if mask is not None:
                centered_square = torch.where(mask, centered_square, 0.0)
            centered_square_sum = centered_square.sum(0)
            dist.all_reduce(centered_square_sum)
            divisor = n - self.variance_correction
            batch_var = centered_square_sum / (divisor if valid is None else divisor.clamp_min(1))
        elif valid is not None:
            if self.variance_correction and bool((n > 0) & (n <= self.variance_correction)):
                raise ValueError("Sample variance requires at least two rows")
            batch_mean = x.sum(0) / n.clamp_min(1)
            centered_square = torch.where(mask, (x - batch_mean).square(), 0.0)
            batch_var = centered_square.sum(0) / (n - self.variance_correction).clamp_min(1)
        else:
            if local_n == 0:
                return  # nothing fresh in this batch: a no-op, not a skipped update
            if local_n <= self.variance_correction:
                raise ValueError("Sample variance requires at least two rows")
            batch_mean = x.mean(0)
            batch_var = x.var(
                0, correction=self.variance_correction
            )  # population by default; sample variance is undefined at n=1
        # One poisoned batch (inf reward / NaN obs) would corrupt the fp64
        # running stats PERMANENTLY — every later normalize() then emits
        # NaN. Skip the update instead (async blow-up hardening); the
        # normalizer just stays one batch staler. The verdict stays on the
        # device — a host read here is a full synchronization on every update,
        # and it would end a CUDA graph capture — so the skip is applied with
        # `where` and counted in ``skipped``. The skip is silent here by design;
        # visibility comes from two places. normalize() passes non-finite values
        # through the clip, so they reach the losses, and dex-rl's own training
        # loop (utils/training.py) raises on the first non-finite update metric.
        # A learner without that scan (dex-scale's) sees the count instead: every
        # algorithm reports it as ``normalizer_skipped_batches``.
        finite = torch.isfinite(batch_mean).all() & torch.isfinite(batch_var).all()
        total = self.count + n
        divisor = total if valid is None else total.clamp_min(1)
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * (n / divisor)
        new_var = (
            self.var * self.count + batch_var * n + delta**2 * self.count * n / divisor
        ) / divisor
        if synchronized:
            finite &= (
                torch.isfinite(new_mean).all()
                & torch.isfinite(new_var).all()
                & torch.isfinite(total).all()
            )
        take = finite if valid is None else finite & (n > 0)
        self.mean.copy_(torch.where(take, new_mean, self.mean))
        self.var.copy_(torch.where(take, new_var.clamp(min=0), self.var))
        self.count.copy_(torch.where(take, total, self.count))
        skipped = ~finite if valid is None else ~finite & (n > 0)
        self.skipped.add_(skipped.to(self.skipped.dtype))
        if self.synchronize_on_update:
            self._synced_n.copy_(torch.where(take, self.count, self._synced_n))
            self._synced_sum_x.copy_(
                torch.where(take, self.mean * self.count, self._synced_sum_x)
            )
            self._synced_sum_xsq.copy_(
                torch.where(
                    take, (self.var + self.mean.square()) * self.count, self._synced_sum_xsq
                )
            )

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        """Load the persistent buffers, then rebuild the non-persistent merge snapshot from them.

        Ranks restoring one checkpoint must see zero delta at their first merge, or each
        would re-contribute the same baseline samples.
        """
        # Backfill non-persistent _synced_* so the first merge after load sees
        # zero delta (ranks sharing a checkpoint must not double-count).
        super()._load_from_state_dict(state_dict, prefix, local_metadata,
                                       strict, missing_keys,
                                       unexpected_keys, error_msgs)
        if all(prefix + key in state_dict for key in ("mean", "var", "count")):
            self.rebase_merge_snapshot()

    @torch.no_grad()
    def rebase_merge_snapshot(self) -> None:
        """Mark current statistics as shared history at a membership boundary.

        Call only after old-member deltas have merged and every new member has
        received the same state. Otherwise observations would be lost or counted
        twice. Buffer publication cursors are deliberately outside this operation.
        """
        self._synced_n.copy_(self.count)
        self._synced_sum_x.copy_(self.mean * self.count)
        self._synced_sum_xsq.copy_(
            (self.var + self.mean * self.mean) * self.count)

    def normalize(self, x: Tensor) -> Tensor:
        """Standardize features, preserving nonfinite values."""
        self.validate_shape(x)
        features = x
        if self.output_dtype is not None:
            features = features.to(dtype=self.output_dtype)
        mean = self.mean.to(dtype=features.dtype)
        var = self.var.to(dtype=features.dtype)
        out = (features - mean) / torch.sqrt(var + self.eps)
        if self.clip is not None:
            out = clamp_finite(out, self.clip)
        return out

    def denormalize(self, x: Tensor) -> Tensor:
        """Invert :meth:`normalize`; clipping applies only to normalized features."""
        self.validate_shape(x)
        features = x
        if self.output_dtype is not None:
            features = features.to(dtype=self.output_dtype)
        if self.clip is not None:
            # A plain clamp, not clamp_finite: the actor path pays this once per rollout step,
            # and the input is the network's own prediction, not a stream that can carry a
            # poisoned value into the statistics (that guard is normalize()'s).
            features = features.clamp(-self.clip, self.clip)
        mean = self.mean.to(dtype=features.dtype)
        var = self.var.to(dtype=features.dtype)
        out = features * torch.sqrt(var + self.eps) + mean
        return out

    def forward(
        self, x: Tensor, denorm: bool = False, update_stats: Optional[bool] = None
    ) -> Tensor:
        """Normalize, or denormalize with ``denorm``, optionally advancing the statistics first.

        ``update_stats`` defaults to training mode and not denormalizing. Attached
        normalizers are kept in eval mode and advanced explicitly through :meth:`update`,
        so a module call never touches statistics unless a caller opts in.
        """
        if update_stats is None:
            update_stats = self.training and not denorm
        if update_stats:
            self.update(x)
        return self.denormalize(x) if denorm else self.normalize(x)

    def summary(self) -> str:
        """One-line description for the architecture summary (:class:`Summarizable`)."""
        return f"RunningNorm  shape={tuple(self.feature_shape)}  clip={self.clip}"

    @torch.no_grad()
    def merge_across_ranks(self, dist_ctx: DistributedContext | None = None) -> None:
        """Cluster-wide delta-snapshot Welford merge (3 allreduces).

        Each rank contributes only its delta since the last merge; deltas
        SUM cleanly since each sample is owned by exactly one rank. Delegates
        to merge_running_norms_across_ranks (prefer that with a list to merge
        many norms in 3 allreduces, not 3×N). No-op outside DDP / world_size 1.
        """
        merge_running_norms_across_ranks([self], dist_ctx=dist_ctx)


@torch.no_grad()
def merge_running_norms_across_ranks(norms, *, dist_ctx: DistributedContext | None = None) -> None:
    """Batched delta-snapshot Welford merge over many norms.

    Numerically identical to per-norm merges, but emits exactly ONE all-reduce
    regardless of norm count: every norm's flattened count / sum_x / sum_xsq
    deltas are packed into one float64 vector (SUM is elementwise, so packing
    changes no value), avoiding 3×N tiny NCCL ops at multi-node scale. No-op
    outside DDP, world_size 1, or empty norms. No host read: the off-policy
    ``reward_std`` path runs this once per gradient step.
    """
    context = DistributedContext.from_initialized() if dist_ctx is None else dist_ctx
    if not context.is_distributed:
        return
    norms = [norm for norm in norms if not norm.synchronize_on_update]
    if not norms:
        return

    # Per-norm delta = current sufficient stats − last-synced snapshot, flattened.
    delta_n_parts, delta_sx_parts, delta_xx_parts = [], [], []
    for n in norms:
        cur_n  = n.count.clone()
        cur_sx = n.mean * n.count
        cur_xx = (n.var + n.mean * n.mean) * n.count
        delta_n_parts.append((cur_n  - n._synced_n).flatten())
        delta_sx_parts.append((cur_sx - n._synced_sum_x).flatten())
        delta_xx_parts.append((cur_xx - n._synced_sum_xsq).flatten())

    delta_n_flat  = torch.cat(delta_n_parts)
    delta_sx_flat = torch.cat(delta_sx_parts)
    delta_xx_flat = torch.cat(delta_xx_parts)

    sizes = [delta_n_flat.numel(), delta_sx_flat.numel(), delta_xx_flat.numel()]
    packed = torch.cat((delta_n_flat, delta_sx_flat, delta_xx_flat))
    context.all_reduce(packed)
    delta_n_flat, delta_sx_flat, delta_xx_flat = torch.split(packed, sizes)

    # Split per-norm and apply; count is (1,) while mean/var share feature_shape,
    # so track the two offsets independently.
    n_off, x_off = 0, 0
    for n in norms:
        n_size = n.count.numel()
        x_size = n.mean.numel()

        d_n  = delta_n_flat [n_off : n_off + n_size].reshape_as(n.count)
        d_sx = delta_sx_flat[x_off : x_off + x_size].reshape_as(n.mean)
        d_xx = delta_xx_flat[x_off : x_off + x_size].reshape_as(n.mean)
        n_off += n_size
        x_off += x_size

        new_n  = n._synced_n     + d_n
        new_sx = n._synced_sum_x   + d_sx
        new_xx = n._synced_sum_xsq + d_xx

        # A norm with no aggregate samples yet keeps its state — decided on device with
        # ``torch.where`` (``count`` is ``(1,)`` and broadcasts over the feature shape),
        # not by reading ``new_n`` on the host.
        counted = new_n > 0
        safe_n = torch.where(counted, new_n, torch.ones_like(new_n))
        new_mean = new_sx / safe_n
        new_var  = (new_xx / safe_n - new_mean * new_mean).clamp(min=0)

        n.count.copy_(torch.where(counted, new_n, n.count))
        n.mean.copy_(torch.where(counted, new_mean, n.mean))
        n.var.copy_(torch.where(counted, new_var, n.var))

        # Resnapshot so the next merge subtracts THIS baseline, else it re-includes the same data.
        n._synced_n.copy_(torch.where(counted, new_n, n._synced_n))
        n._synced_sum_x.copy_(torch.where(counted, new_sx, n._synced_sum_x))
        n._synced_sum_xsq.copy_(torch.where(counted, new_xx, n._synced_sum_xsq))



def skipped_batches(norms) -> Tensor:
    """Sum of ``RunningNorm.skipped`` over ``norms``, as a 0-dim tensor on their device.

    Read it on the host once, at log time — never per step. ``norms`` all live on the
    algorithm's device; an empty list gives a CPU zero.
    """
    norms = list(norms)
    if not norms:
        return torch.zeros((), dtype=torch.float64)
    return torch.stack([n.skipped.reshape(()) for n in norms]).sum()


class RunningNormDict(nn.Module):
    """Per-key running normalizer for dict observations (rl_games RunningMeanStdObs semantics).

    Independent RunningNorm per key; keys in ignore_keys pass through unchanged
    (e.g. goal obs that must preserve raw scale).
    """

    def __init__(
        self,
        shapes: Dict[str, tuple],
        ignore_keys: Optional[List[str]] = None,
        eps: float = 1e-5,
        clip: float | None = 5.0,
        initial_count: float = 1.0,
    ) -> None:
        """Build one :class:`RunningNorm` per declared key, skipping ``ignore_keys``.

        ``shapes`` are the per-env shapes from ``obs_specs``; every child shares
        ``eps``/``clip``/``initial_count``.
        """
        super().__init__()
        self._ignore = set(ignore_keys or [])
        self.norms = nn.ModuleDict({
            k: RunningNorm(shape, eps=eps, clip=clip, initial_count=initial_count)
            for k, shape in shapes.items()
            if k not in self._ignore
        })

    def _check_declared_keys(self, obs: Dict[str, Tensor], op: str) -> None:
        """Raise ``KeyError`` naming ``op`` when ``obs`` lacks a key this normalizer tracks."""
        for key, norm in self.norms.items():
            if key in obs:
                try:
                    norm.validate_shape(obs[key])
                except ValueError as error:
                    raise ValueError(
                        f"observation {key!r} has feature shape {tuple(obs[key].shape[-norm.mean.ndim:])} "
                        f"but the normalizer was trained on {tuple(norm.mean.shape)}; "
                        "checkpoint and environment disagree") from error
        missing = [k for k in self.norms if k not in obs]
        if missing:
            raise KeyError(
                f"RunningNormDict.{op}: missing declared keys {missing}; "
                f"got {sorted(obs)}, declared {sorted(self.norms)}.")

    def normalize(self, obs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Normalize tracked keys; ignored and undeclared keys pass through unchanged."""
        self._check_declared_keys(obs, "normalize")
        return {
            k: self.norms[k].normalize(v) if k in self.norms else v
            for k, v in obs.items()
        }

    def denormalize(self, obs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Invert :meth:`normalize` per tracked key; other keys pass through unchanged."""
        self._check_declared_keys(obs, "denormalize")
        return {
            k: self.norms[k].denormalize(v) if k in self.norms else v
            for k, v in obs.items()
        }

    def update(self, obs: Dict[str, Tensor], *, valid: Tensor | None = None) -> None:
        """Advance each tracked key's statistics from ``obs``; extra keys are ignored."""
        self._check_declared_keys(obs, "update")
        for k, v in obs.items():
            if k in self.norms:
                self.norms[k].update(v, valid=valid)

    def forward(
        self, obs: Dict[str, Tensor], denorm: bool = False,
        update_stats: Optional[bool] = None,
    ) -> Dict[str, Tensor]:
        """Normalize, or denormalize with ``denorm``, optionally advancing the statistics first.

        Same defaults as :meth:`RunningNorm.forward`. :meth:`Policy.normalize_obs` reaches
        this path on every forward; the attached normalizer stays in eval mode and is
        advanced explicitly by :func:`advance_obs_stats`, so statistics never move here.
        """
        if update_stats is None:
            update_stats = self.training and not denorm
        if update_stats:
            self.update(obs)
        return self.denormalize(obs) if denorm else self.normalize(obs)

    def summary(self) -> str:
        """Multi-line description listing each tracked key's shape and the ignored keys."""
        lines = ["RunningNormDict"]
        for key in sorted(self.norms.keys()):
            norm = self.norms[key]
            lines.append(f"  {key}: shape={tuple(norm.mean.shape)}")
        if self._ignore:
            lines.append(f"  ignored: {', '.join(sorted(self._ignore))}")
        return "\n".join(lines)

    def merge_across_ranks(self, dist_ctx: DistributedContext | None = None) -> None:
        """Batched delta-snapshot Welford merge across all child norms (3 allreduces total).

        Numerically identical to per-child merges; see merge_running_norms_across_ranks.
        """
        merge_running_norms_across_ranks(list(self.norms.values()), dist_ctx=dist_ctx)


def collect_running_norms(*top_modules) -> list:
    """One-shot discovery of every reachable RunningNorm, to cache at setup and
    iterate on the hot path instead of re-walking the module tree each iter.

    Top entries may be nn.Module (walked via modules()) or wrappers holding
    .net / .obs_normalizer / .value_normalizer (walked via attribute lookup).
    """
    norms: list = []
    seen = set()

    def _add(n):
        """Record ``n`` once when it is a :class:`RunningNorm` (deduplicated by identity)."""
        if isinstance(n, RunningNorm) and id(n) not in seen:
            norms.append(n)
            seen.add(id(n))

    def _walk(obj):
        """Collect from an ``nn.Module``'s submodules, or from a holder's ``net`` and
        ``obs_normalizer`` / ``value_normalizer`` attributes."""
        if obj is None:
            return
        if isinstance(obj, nn.Module):
            for m in obj.modules():
                _add(m)
            return
        _walk(getattr(obj, "net", None))
        _add(getattr(obj, "obs_normalizer", None))
        _add(getattr(obj, "value_normalizer", None))

    for top in top_modules:
        _walk(top)
    return norms


def advance_obs_stats(normalizer: "RunningNormDict", batch: Dict[str, Tensor],
                      fresh: Optional[Tensor]) -> None:
    """Advance ``normalizer``'s statistics from the rows of ``batch`` that
    ``fresh`` marks (the algorithm's fresh-row mask, see
    :meth:`dex_rl.core.algorithm.Algorithm._fresh_rows`), for every key the
    normalizer tracks that the batch carries. ``fresh=None`` means every row is
    fresh and this is exactly ``normalizer.update(batch)``; a minibatch with no
    fresh row advances nothing."""
    obs = {k: batch[k] for k in normalizer.norms if k in batch}
    if not obs:
        return
    if fresh is None:
        normalizer.update(obs)
    elif bool(fresh.any()):
        normalizer.update({k: v[fresh] for k, v in obs.items()})
