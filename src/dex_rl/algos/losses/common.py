"""Shared loss building blocks: diagnostic helpers and the generic
auxiliary-prediction loss (built from plain l1/l2/mse/huber terms)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch import Tensor

from dex_rl.core.losses import Loss
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.microbatch import WHOLE_MINIBATCH_PREFIX

CLIP_DIAGNOSTICS = ("clip_frac", "old_approx_kl", "approx_kl", "kl_vs_behavior")
ENSEMBLE_REDUCTIONS = ("min", "mean", "first")


def pooled_valid_denominator(valid: Tensor, dist: DistributedContext) -> Tensor:
    """Return the global usable count divided by the learner count.

    Every learner must call this collective. Clamp only the globally summed
    count, so empty ranks add no fictitious samples. Dividing by world size
    compensates DDP's gradient mean, yielding gradients of the pooled loss.
    The resulting rank-local loss values must themselves be rank-averaged for
    reporting; MetricAccumulator does that once at the update boundary.
    """
    if valid.dtype != torch.bool:
        raise ValueError("Validity masks must have bool dtype.")
    count = valid.sum()
    dist.all_reduce(count)
    denominator = count.clamp_min(1)
    if dist.is_distributed:
        denominator = denominator / dist.world_size
    return denominator


def gaussian_kl(old_mu, old_sigma, new_mu, new_sigma):
    """Analytic KL(new || old) for diagonal Gaussian policies."""
    eps = 1e-5
    old_sigma = old_sigma.clamp(min=eps)
    new_sigma = new_sigma.clamp(min=eps)
    return (torch.log(old_sigma / new_sigma + eps)
            + (new_sigma ** 2 + (old_mu - new_mu) ** 2) / (2.0 * (old_sigma ** 2 + eps))
            - 0.5).sum(dim=-1)


@torch.no_grad()
def explained_variance(predictions: Tensor, targets: Tensor,
                       eps: float = 1e-8) -> Tensor:
    """1 - Var(targets - predictions) / Var(targets).

    Distribution-free measure of how much of the variance in
    ``targets`` the ``predictions`` capture. 1 = perfect, 0 = no better
    than predicting the mean, negative = worse than the mean. Returns
    0.0 when ``Var(targets)`` is degenerate.

    Returns a 0-dim tensor, and computes in fp32: it is reported through the
    metrics channel from inside a loss, so it runs under autocast on inputs
    that can be bf16, and it is a ratio of variances.
    """
    predictions, targets = predictions.float(), targets.float()
    var_t = targets.var(unbiased=False)
    # torch.where rather than an early return: reading `var_t` to branch on the
    # host is a device synchronization, which is the cost this channel exists to
    # avoid. The clamp keeps the unselected branch finite.
    return torch.where(
        var_t < eps,
        torch.zeros_like(var_t),
        1.0 - (targets - predictions).var(unbiased=False) / var_t.clamp(min=eps))


@torch.no_grad()
def approx_kl(log_prob_new: Tensor, log_prob_old: Tensor) -> Tensor:
    """Schulman k3 estimator: ``E[(r - 1) - log(r)]``.

    Low-variance, always-non-negative estimate of KL(old || new).
    Reusable by any algorithm that pairs new- and old-policy log probs.
    Returns a 0-dim tensor, in fp32 — see :func:`explained_variance`.

    Reference: http://joschu.net/blog/kl-approx.html
    """
    return _k3_estimator((log_prob_new - log_prob_old).float())


def _k3_estimator(logratio: Tensor) -> Tensor:
    """Schulman k3 from a log-ratio the caller already has: ``E[(r-1) - log r]``.

    Split out so a caller holding the log-ratio for another purpose does not
    subtract it a second time inside :func:`approx_kl`.
    """
    return ((logratio.exp() - 1) - logratio).mean()


@torch.no_grad()
def clip_diagnostics(clipped_ratio: Tensor, log_prob_new: Tensor,
                     log_prob_behavior: Tensor, clip_eps: float,
                     clip_eps_high: float) -> dict[str, Tensor]:
    """The :data:`CLIP_DIAGNOSTICS` for one minibatch.

    ``clipped_ratio`` is the ratio the calling surrogate actually clamps —
    π_θ/μ for behaviour-anchored PPO, π_θ/π_p for the decoupled variant — so
    ``clip_frac`` counts the samples whose objective was really clipped rather
    than the samples some other ratio would have clipped.

    The KL estimates stay anchored on the behaviour policy in every surrogate:
    they measure how far the data has drifted from the policy that collected it,
    which is a property of the rollout rather than of the clip.
    """
    # fp32 throughout: this runs inside the autocast region, and bf16 carries
    # about three decimal digits — enough to move a sample across the band edge.
    logratio = (log_prob_new - log_prob_behavior).float()
    kl = _k3_estimator(logratio)
    ratio = clipped_ratio.float()
    clipped = (ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps_high)
    return {
        "clip_frac":     clipped.float().mean(),
        "old_approx_kl": (-logratio).mean(),
        "approx_kl":     kl,
        # KL from the sampling-time policy: a deliberate alias of approx_kl,
        # kept under its own name because it is the signal that tunes the
        # decoupled surrogate's behave_weight_threshold and reads as off-policy
        # drift rather than as a trust-region measurement.
        "kl_vs_behavior": kl,
    }


def reduce_ensemble(q_values: Tensor, reduction: str) -> Tensor:
    """Collapse the leading ensemble axis: ``(K, B)`` → ``(B,)``, or
    ``(K, B, T)`` → ``(B, T)`` for a recurrent update."""
    if q_values.dim() < 2:
        raise ValueError(
            f"expected (K, B[, T]) ensemble values, got {tuple(q_values.shape)}")
    if reduction == "min":
        return q_values.min(dim=0).values
    if reduction == "mean":
        return q_values.mean(dim=0)
    if reduction == "first":
        return q_values[0]
    raise ValueError(
        f"reduction must be one of {ENSEMBLE_REDUCTIONS}, got {reduction!r}")


def reduce_ensemble_distribution(
    probs: Tensor, support: Tensor, reduction: str
) -> Tensor:
    """Collapse the ensemble axis of ``(K, B, A)`` probabilities to ``(B, A)``.

    ``min`` keeps the *whole distribution* of the member with the lowest expected
    value rather than taking a pointwise minimum, which would not be a
    distribution at all. ``mean`` mixes them, which is a valid distribution
    because the mixture of categoricals on a shared support is categorical.
    Same vocabulary as :func:`reduce_ensemble`, so ``target.reduction`` keeps its
    meaning across the scalar and distributional critics.
    """
    if probs.dim() != 3:
        raise ValueError(
            f"expected (K, B, A) ensemble probabilities, got {tuple(probs.shape)}")
    if reduction == "mean":
        return probs.mean(dim=0)
    if reduction == "first":
        return probs[0]
    if reduction == "min":
        values = (probs * support).sum(dim=-1)                  # (K, B)
        pick = values.argmin(dim=0)                             # (B,)
        index = pick[None, :, None].expand(1, -1, probs.shape[-1])
        return probs.gather(0, index)[0]
    raise ValueError(
        f"reduction must be one of {ENSEMBLE_REDUCTIONS}, got {reduction!r}")


def project_categorical_target(
    *,
    next_logits: Tensor,
    nstep_reward: Tensor,
    discount: Tensor,
    bootstrap_mask: Tensor,
    support: Tensor,
    reduction: str = "min",
    alpha: Tensor | None = None,
    next_log_prob: Tensor | None = None,
    nstep_log_prob: Tensor | None = None,
) -> Tensor:
    """The C51 analogue of :func:`compute_q_target`: a projected target *distribution*.

    Same target, one level up. Where :func:`compute_q_target` computes a scalar
    ``y = R_n + γ^K·mask·[Q'(s',a') − α·log π]``, this shifts and scales the whole
    next-state distribution by substituting ``support`` for ``Q'(s', a')``::

        z = (R_n − α·Σlog π) + γ^K·mask·(support − α·log π(a'|s'))

    and redistributes the mass back onto ``support`` after clamping ``z`` into
    ``[v_min, v_max]``. The two agree exactly when the next distribution is a point
    mass, which is what the test asserts. Folding the entropy term into the
    projected quantity rather than adding it to a value is what keeps a soft target
    expressible on a fixed support — the arrangement FastSAC uses.

    Members are projected **before** the ensemble is reduced, matching FastTD3: the
    projection is linear in the probabilities, so this is immaterial for ``mean``,
    but ``min`` selects between distributions and the clamp makes the two orders
    differ.

    A recurrent update scores a whole window at once, so its batch axis is
    ``(B, T)`` rather than ``(B,)``. Every term here is elementwise across that
    axis, so the leading batch dimensions are folded into one on the way in and
    restored on the way out — the same fold :class:`QValueLoss` applies to its
    per-sample errors.

    Args:
        next_logits:    ``(K, *B, A)`` target-ensemble logits at ``(s', a')``.
        nstep_reward:   ``(*B,)`` discounted reward accumulated over the window.
        discount:       ``(*B,)`` ``γ^K`` for the ``K`` steps actually accumulated.
        bootstrap_mask: ``(*B,)`` 0 where the window ended in a termination.
        support:        ``(A,)`` atom locations, ascending and evenly spaced.
        reduction:      Ensemble reduction, see :data:`ENSEMBLE_REDUCTIONS`.
        alpha:          Entropy temperature; with *next_log_prob* makes the target soft.
        next_log_prob:  ``(*B,)`` ``log π(a'|s')`` of the sampled target action.
        nstep_log_prob: ``(*B,)`` discounted, survival-masked interior entropy sum.

    Returns:
        ``(*B, A)`` target probabilities, detached, each row summing to 1.

    Raises:
        ValueError: If exactly one of *alpha* / *next_log_prob* is given, or the
            shapes are not ``(K, *B, A)`` / ``(*B,)`` / ``(A,)``.
    """
    if (alpha is None) != (next_log_prob is None):
        raise ValueError(
            "alpha and next_log_prob define the soft-Q entropy term together — "
            "pass both (SAC) or neither (TD3).")
    if nstep_log_prob is not None and alpha is None:
        raise ValueError(
            "nstep_log_prob is the multi-step entropy correction and needs a "
            "temperature; pass alpha, or omit both.")
    if next_logits.dim() < 3:
        raise ValueError(
            f"project_categorical_target expects (K, *B, A) logits, got "
            f"{tuple(next_logits.shape)}.")
    if support.dim() != 1 or support.numel() != next_logits.shape[-1]:
        raise ValueError(
            f"support must be (A,) matching the logits' last dim, got "
            f"{tuple(support.shape)} against {tuple(next_logits.shape)}.")

    # The batch axes come from the logits; a disagreement here would otherwise
    # only surface as a size mismatch deep in the scatter, if at all.
    batch_shape = next_logits.shape[1:-1]
    if nstep_reward.shape != batch_shape:
        raise ValueError(
            f"nstep_reward must match the logits' batch dims "
            f"{tuple(batch_shape)}, got {tuple(nstep_reward.shape)}.")
    next_logits = next_logits.reshape(next_logits.shape[0], -1, next_logits.shape[-1])
    nstep_reward = nstep_reward.reshape(-1)
    discount = discount.reshape(-1)
    bootstrap_mask = bootstrap_mask.reshape(-1)
    if next_log_prob is not None:
        next_log_prob = next_log_prob.reshape(-1)
    if nstep_log_prob is not None:
        nstep_log_prob = nstep_log_prob.reshape(-1)

    num_atoms = support.numel()
    v_min, v_max = support[0], support[-1]
    delta_z = (v_max - v_min) / (num_atoms - 1)

    # Where each atom of the next distribution lands under the Bellman update.
    bootstrap = (discount * bootstrap_mask).unsqueeze(1)          # (B, 1)
    reward = nstep_reward.unsqueeze(1)                            # (B, 1)
    shifted_support = support.unsqueeze(0)                        # (1, A)
    if alpha is not None:
        shifted_support = shifted_support - alpha * next_log_prob.unsqueeze(1)
        if nstep_log_prob is not None:
            reward = reward - alpha * nstep_log_prob.unsqueeze(1)
    target_z = (reward + bootstrap * shifted_support).clamp(v_min, v_max)  # (B, A)

    # Split each atom's mass between the two bins it falls between. The
    # integer case would otherwise put all of it on one index and lose it.
    #
    # `target_z` is already inside the support, so `b <= num_atoms - 1` exactly —
    # but `delta_z` is a rounded float32 quotient, so `b` can come back a single
    # ULP above that and `ceil` then names a bin the support does not have. The
    # clamp restores the invariant the line above establishes; it is not covering
    # for an out-of-range target. Whether a given support rounds this way is a
    # property of the specific float and the device: at 101 atoms, 4.8% of widths
    # do it on CPU and 31.6% on CUDA, and they are not the same widths.
    b = ((target_z - v_min) / delta_z).clamp(0.0, float(num_atoms - 1))
    lower = b.floor().long()
    upper = b.ceil().long()
    is_integer = lower == upper
    lower_mask = is_integer & (lower > 0)
    upper_mask = is_integer & (lower == 0)
    lower = torch.where(lower_mask, lower - 1, lower)
    upper = torch.where(upper_mask, upper + 1, upper)

    members, batch, _ = next_logits.shape
    probs = F.softmax(next_logits, dim=-1)
    flat_probs = probs.reshape(members * batch, num_atoms)
    lower_flat = lower.unsqueeze(0).expand(members, -1, -1).reshape(-1, num_atoms)
    upper_flat = upper.unsqueeze(0).expand(members, -1, -1).reshape(-1, num_atoms)
    weight_lower = (upper.to(b.dtype) - b).unsqueeze(0).expand(members, -1, -1)
    weight_upper = (b - lower.to(b.dtype)).unsqueeze(0).expand(members, -1, -1)

    projected = torch.zeros_like(flat_probs)
    projected.scatter_add_(
        1, lower_flat, flat_probs * weight_lower.reshape(-1, num_atoms))
    projected.scatter_add_(
        1, upper_flat, flat_probs * weight_upper.reshape(-1, num_atoms))
    projected = projected.view(members, batch, num_atoms)

    reduced = reduce_ensemble_distribution(projected, support, reduction)
    return reduced.reshape(*batch_shape, num_atoms).detach()


@dataclass
class AuxLossConfig:
    """Configuration for a single auxiliary prediction loss.

    ``prediction_key`` is the bus key written by the in-graph block;
    ``target_key`` is the buffer key from ``info["aux_info"]``.
    """
    prediction_key: str
    target_key:     str
    loss_type:      str   = "l2"    # "l2", "mse", "l1", "huber"
    loss_coef:      float = 1.0
    normalize:      bool  = False   # normalize GT by running variance


def _compute_aux_loss(pred: Tensor, gt: Tensor, loss_type: str,
                      weights=1.0) -> Tensor:
    """Single-output auxiliary loss."""
    diff = pred - gt
    if loss_type == "l2":
        return (diff * weights * diff).sum(-1).sqrt().mean()
    elif loss_type == "mse":
        return (diff * weights * diff).mean()
    elif loss_type == "l1":
        return (diff.abs() * weights).mean()
    elif loss_type == "huber":
        return F.smooth_l1_loss(pred * weights, gt * weights)
    else:
        raise ValueError(f"Unknown aux loss type: {loss_type!r}")


class AuxLoss(Loss):
    """Weighted sum of per-prediction auxiliary losses.

    Iterates over a list of :class:`AuxLossConfig` entries, applying
    ``loss_coef`` and optional Welford normalization per entry.
    Registered once per algo with ``weight=1.0``; ``loss_coef`` drives
    the per-prediction scale.

    Reports each entry's unweighted loss under its ``prediction_key``, so a
    single ``aux_loss`` scalar summing several predictions can still be read
    per-prediction.

    ``mask_key`` optionally names one shared validity mask for every spec.
    Masked losses average usable
    predictions across batch, time and chunk dimensions and learner ranks.
    Invalid labels contribute neither loss, denominator nor running statistics.
    A micro-batch divides by its whole minibatch's count and weighs by statistics
    that advanced once over the whole minibatch (:meth:`whole_minibatch`).
    Production algorithms pass their distributed context explicitly. Omitting
    it keeps standalone losses local, even inside an initialized process group.

    Configured via ``algo_cfg.aux_specs``::

        aux_specs:
          - prediction_key: pred_object_pos
            target_key:     aux_object_pos
            loss_type:      l2
            loss_coef:      50.0
            normalize:      true
    """

    # Resolved in __init__; the placeholder advertises that one metric is
    # reported per configured prediction (e.g. ``pred_object_pos``).
    produces = ("<prediction_key>",)

    def __init__(self, specs: List[AuxLossConfig], *, mask_key: str | None = None,
                 dist_ctx: DistributedContext | None = None, **kw):
        super().__init__(**kw)
        self.specs = specs
        self.mask_key = mask_key
        self.dist = dist_ctx if dist_ctx is not None else DistributedContext()
        # Running variance estimators for normalized losses, keyed by prediction_key.
        self._running_mean:  Dict[str, Tensor] = {}
        self._running_var:   Dict[str, Tensor] = {}
        self._running_count: Dict[str, int | Tensor] = {}
        # What a micro-batch is handed in place of its own (whole_minibatch): the minibatch's
        # usable-label count and, per normalized prediction, its inverse-std weights.
        self._denominator_key = f"{WHOLE_MINIBATCH_PREFIX}{self.name}_denominator"
        self._weights_keys = {
            c.prediction_key: f"{WHOLE_MINIBATCH_PREFIX}{self.name}_{c.prediction_key}_weights"
            for c in specs
            if c.normalize
        }
        self.consumes = (
            tuple(k for c in specs for k in (c.prediction_key, c.target_key))
            + ((mask_key, self._denominator_key) if mask_key is not None else ())
            + tuple(self._weights_keys.values())
        )
        self.produces = tuple(c.prediction_key for c in specs)

    def whole_minibatch(
        self, view: Mapping[str, Tensor], idx: Tensor | slice, parts: int
    ) -> Dict[str, Tensor]:
        """The minibatch's usable-label count, pooled over the ranks and divided among its
        ``parts`` micro-batches, whose losses the optimizer step weights ``1 / parts``; and for
        a normalized prediction the inverse-std weights, after the running statistics advanced
        over the whole minibatch's labels as :meth:`compute` advances them on a minibatch taken
        whole. Every rank calls this once per minibatch (one collective under a mask)."""
        handed: Dict[str, Tensor] = {}
        valid = view[self.mask_key][idx] if self.mask_key is not None else None
        if valid is not None:
            handed[self._denominator_key] = pooled_valid_denominator(valid, self.dist) / parts
        for c in self.specs:
            if not c.normalize:
                continue
            gt = view[c.target_key][idx]
            if valid is not None:
                gt = torch.where(valid[..., None], gt, 0.0)
            handed[self._weights_keys[c.prediction_key]] = self._update_running_stats(
                c.prediction_key, gt, valid
            )
        return handed

    def compute(self, **kw) -> tuple[Tensor, dict[str, Tensor]]:
        total = next(kw[c.prediction_key] for c in self.specs).new_zeros((), dtype=torch.float32)
        per_prediction: dict[str, Tensor] = {}
        valid = kw[self.mask_key] if self.mask_key is not None else None
        valid_denominator = None
        if self._denominator_key in kw:
            valid_denominator = kw[self._denominator_key]
        elif valid is not None:
            valid_denominator = pooled_valid_denominator(valid, self.dist)
        for c in self.specs:
            pred = kw[c.prediction_key]
            gt   = kw[c.target_key]
            if valid is not None:
                if (
                    pred.shape != gt.shape
                    or valid.shape != gt.shape[:-1]
                ):
                    raise ValueError(
                        "Auxiliary predictions/targets must match (..., D) and bool validity (...)"
                    )
                pred = torch.where(valid[..., None], pred, 0.0)
                gt = torch.where(valid[..., None], gt, 0.0)
            if not c.normalize:
                weights = 1.0
            elif self._weights_keys[c.prediction_key] in kw:
                weights = kw[self._weights_keys[c.prediction_key]]
            else:
                weights = self._update_running_stats(c.prediction_key, gt, valid)
            if valid is None:
                loss = _compute_aux_loss(pred, gt, c.loss_type, weights)
            else:
                diff = pred - gt
                if c.loss_type == "l2":
                    per_slot = torch.linalg.vector_norm(
                        diff * weights.sqrt() if isinstance(weights, Tensor) else diff, dim=-1
                    )
                elif c.loss_type == "mse":
                    per_slot = (diff.square() * weights).mean(-1)
                elif c.loss_type == "l1":
                    per_slot = (diff.abs() * weights).mean(-1)
                elif c.loss_type == "huber":
                    per_slot = F.smooth_l1_loss(
                        pred * weights, gt * weights, reduction="none"
                    ).mean(-1)
                else:
                    raise ValueError(f"Unknown aux loss type: {c.loss_type!r}")
                loss = torch.where(valid, per_slot, 0.0)
                loss = loss.sum() / valid_denominator
            per_prediction[c.prediction_key] = loss
            total = total + c.loss_coef * loss
        return total, per_prediction

    def _update_running_stats(self, key: str, gt: Tensor, valid: Tensor | None = None) -> Tensor:
        """Update running std and return inverse-std weights for normalization."""
        # Flatten all leading (batch/time) dims so (B, T, D) tracks per-feature
        # (D,) stats, not per-time-offset (T, D). Population variance: combined
        # via M2 below and NaN-free at n=1.
        if valid is not None:
            samples = gt.detach().float()
            mask = valid.unsqueeze(-1)
            reduce_dims = tuple(range(samples.ndim - 1))
            n = valid.sum()
            safe_n = n.clamp(min=1)
            batch_mean = torch.where(mask, samples, 0.0).sum(reduce_dims) / safe_n
            batch_var = (
                torch.where(mask, (samples - batch_mean).square(), 0.0).sum(reduce_dims) / safe_n
            ).clamp(min=1e-8)
            if key not in self._running_var:
                self._running_mean[key] = torch.zeros_like(batch_mean)
                self._running_var[key] = torch.zeros_like(batch_var)
                self._running_count[key] = n.new_zeros(())
            old_count = self._running_count[key]
            assert isinstance(old_count, Tensor)
            new_count = old_count + n
            safe_count = new_count.clamp(min=1)
            delta = batch_mean - self._running_mean[key]
            mean = self._running_mean[key] + delta * (n / safe_count)
            var = (
                self._running_var[key] * old_count
                + batch_var * n
                + delta.square() * old_count * n / safe_count
            ) / safe_count
            self._running_mean[key].copy_(torch.where(n > 0, mean, self._running_mean[key]))
            self._running_var[key].copy_(torch.where(n > 0, var, self._running_var[key]))
            old_count.copy_(new_count)
            return self._running_var[key].sqrt().clamp(min=1e-3).reciprocal()
        gt_flat = gt.detach().float().reshape(-1, gt.shape[-1])
        batch_mean = gt_flat.mean(dim=0)
        batch_var  = gt_flat.var(dim=0, unbiased=False).clamp(min=1e-8)
        n          = gt_flat.shape[0]

        if key not in self._running_var:
            self._running_mean[key]  = batch_mean.clone()
            self._running_var[key]   = batch_var.clone()
            self._running_count[key] = n
        else:
            old_count = self._running_count[key]
            new_count = old_count + n
            delta = batch_mean - self._running_mean[key]
            self._running_mean[key].add_(delta * (n / new_count))
            m_a = self._running_var[key] * old_count
            m_b = batch_var * n
            self._running_var[key].copy_(
                (m_a + m_b + delta ** 2 * old_count * n / new_count) / new_count)
            self._running_count[key] = new_count

        # floor near-zero var so 1/std doesn't blow up on constant channels
        std = self._running_var[key].sqrt().clamp(min=1e-3)
        return 1.0 / std
