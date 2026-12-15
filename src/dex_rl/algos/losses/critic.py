"""Critic (value-function) losses."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from dex_rl.algos.losses.common import (
    ENSEMBLE_REDUCTIONS,
    explained_variance,
    project_categorical_target,
    reduce_ensemble,
)
from dex_rl.core.losses import Loss

Q_LOSS_TYPES = ("mse", "huber")


class ValueLoss(Loss):
    """MSE value loss with optional clipping.

    ``report_metrics=False`` drops the two reported metrics (``produces`` becomes
    empty): an owner that reports the explained variance once per update from the
    step's diagnostics keeps the per-minibatch variance and mean off its default
    path."""
    consumes = ("value_new", "returns", "old_value")
    produces = ("value_mse", "explained_variance")

    def __init__(self, clip_value=True, clip_eps=0.2, report_metrics=True, **kw):
        super().__init__(**kw)
        self.clip_value = clip_value
        self.clip_eps = clip_eps
        self.report_metrics = bool(report_metrics)
        if not self.report_metrics:
            self.produces = ()

    def compute(self, value_new, returns, old_value=None, **kw):
        if self.clip_value and old_value is not None:
            v_clip = old_value + (value_new - old_value).clamp(
                -self.clip_eps, self.clip_eps)
            loss = torch.max(
                (value_new - returns) ** 2, (v_clip - returns) ** 2,
            ).mean()
        else:
            loss = F.mse_loss(value_new, returns)      # the fused kernel on the default path
        if not self.report_metrics:
            return loss, {}
        with torch.no_grad():
            predictions, targets = value_new.float(), returns.float()
            metrics = {
                # Unclipped, so the number means the same thing whether or not
                # value clipping is on — unlike the loss above.
                "value_mse": ((predictions - targets) ** 2).mean(),
                "explained_variance": explained_variance(predictions, targets),
            }
        return loss, metrics


def compute_q_target(
    *,
    next_q_values: Tensor,
    nstep_reward: Tensor,
    discount: Tensor,
    bootstrap_mask: Tensor,
    reduction: str = "min",
    alpha: Tensor | None = None,
    next_log_prob: Tensor | None = None,
    nstep_log_prob: Tensor | None = None,
) -> Tensor:
    """Assemble the TD target from the replay window and the bootstrap values.

    ``y = R_n + γ^K · mask · [ reduce_i Q'_i(s', a') − α·log π(a'|s') ]``, where
    the first three terms come from the replay window
    (:func:`~dex_rl.utils.returns.compute_n_step_rewards`) and the bracket is the
    value of the bootstrap state. SAC and TD3 differ only in how ``a'`` was
    produced and whether the entropy term is present.

    Kept a module function rather than folded into :class:`QValueLoss` so the
    projection and the scalar target read as the same operation at two levels of
    detail — :func:`project_categorical_target` is its distributional twin.

    Args:
        next_q_values:  ``(K, B)`` target-ensemble ``Q'(s', a')``.
        nstep_reward:   ``(B,)`` discounted reward accumulated over the window.
        discount:       ``(B,)`` ``γ^K`` for the ``K`` steps actually accumulated.
        bootstrap_mask: ``(B,)`` 0 where the window ended in a termination.
        reduction:      Ensemble reduction, see :data:`ENSEMBLE_REDUCTIONS`.
        alpha:          Entropy temperature. Together with *next_log_prob* this
                        makes the target a **soft** Q value (SAC); omit both for
                        the plain Q of TD3.
        next_log_prob:  ``(B,)`` ``log π(a'|s')`` of the sampled target action.
        nstep_log_prob: ``(B,)`` discounted, survival-masked sum of
                        ``log π(a_k|s_k)`` over the window's interior steps.
                        Unrolling the soft Bellman equation puts an entropy term
                        at every step from t+1 on, not only at the bootstrap; a
                        one-step target has no interior and needs none. Already
                        discounted by the buffer, so it is added outside
                        ``discount``.

    Returns:
        ``(B,)`` target values, detached from the actor and critic graphs.

    Raises:
        ValueError: If exactly one of *alpha* / *next_log_prob* is given.
    """
    if (alpha is None) != (next_log_prob is None):
        raise ValueError(
            "alpha and next_log_prob define the soft-Q entropy term together — "
            "pass both (SAC) or neither (TD3).")

    if nstep_log_prob is not None and alpha is None:
        raise ValueError(
            "nstep_log_prob is the multi-step entropy correction and needs a "
            "temperature; pass alpha, or omit both.")

    next_value = reduce_ensemble(next_q_values, reduction)
    if alpha is not None:
        next_value = next_value - alpha * next_log_prob
    target = nstep_reward + discount * bootstrap_mask * next_value
    if nstep_log_prob is not None:
        target = target - alpha * nstep_log_prob
    return target.detach()


class QValueLoss(Loss):
    """TD regression of every critic in the ensemble onto the target it builds.

    One class serves SAC and TD3: they differ only in whether the bootstrap
    value carries the entropy correction, and that follows from whether a
    temperature reaches the context at all. The target is built here rather than
    handed in finished, so the critic objective owns its own arithmetic the way
    :class:`SACActorLoss` and :class:`TD3ActorLoss` own theirs.

    The per-member losses are **summed**, not averaged: each critic then sees the
    same gradient it would as a lone network, so growing the ensemble does not
    quietly scale the critic learning rate down. Matches CleanRL's
    ``qf_loss = qf1_loss + qf2_loss``.
    """
    consumes = ("q_values", "next_q_values", "nstep_reward", "discount",
                "bootstrap_mask", "alpha", "next_log_prob", "nstep_log_prob")
    produces = ("q_target_mean",)

    def __init__(self, loss_type: str = "mse", reduction: str = "min", **kw):
        super().__init__(**kw)
        if loss_type not in Q_LOSS_TYPES:
            raise ValueError(
                f"Unknown Q loss type {loss_type!r}. Choose from {Q_LOSS_TYPES}")
        self.loss_type = loss_type
        self.reduction = reduction

    def compute(self, q_values, next_q_values, nstep_reward, discount,
                bootstrap_mask, alpha=None, next_log_prob=None,
                nstep_log_prob=None, **kw):
        q_target = compute_q_target(
            next_q_values=next_q_values, nstep_reward=nstep_reward,
            discount=discount, bootstrap_mask=bootstrap_mask,
            reduction=self.reduction, alpha=alpha, next_log_prob=next_log_prob,
            nstep_log_prob=nstep_log_prob)
        target = q_target.unsqueeze(0).expand_as(q_values)
        if self.loss_type == "huber":
            per_sample = F.smooth_l1_loss(q_values, target, reduction="none")
        else:
            per_sample = F.mse_loss(q_values, target, reduction="none")
        # Average every non-ensemble axis, then sum members. ``flatten(1)`` folds
        # the time axis of a recurrent update in with the batch, so a sequence
        # contributes one averaged term rather than one per timestep.
        loss = per_sample.flatten(1).mean(dim=1).sum()
        # Reported rather than rebuilt by the algorithm: the target is already
        # detached, and this is the only place it exists.
        return loss, {"q_target_mean": q_target.mean()}


class CategoricalQValueLoss(Loss):
    """Cross-entropy of every critic against the projected target distribution.

    The distributional counterpart of :class:`QValueLoss`, and it consumes exactly
    the same context — what changes is that ``q_values`` carries logits over a
    support rather than scalars, so the objective is
    ``−Σ p_target·log softmax(logits)`` instead of a regression.

    Members are summed and the batch averaged, as :class:`QValueLoss` does, so a
    larger ensemble does not quietly scale the critic learning rate down.
    """
    consumes = ("q_values", "next_q_values", "nstep_reward", "discount",
                "bootstrap_mask", "alpha", "next_log_prob", "nstep_log_prob")
    produces = ("q_target_mean", "support_saturation")

    def __init__(self, support: Tensor, reduction: str = "min", **kw):
        super().__init__(**kw)
        if reduction not in ENSEMBLE_REDUCTIONS:
            raise ValueError(
                f"reduction must be one of {ENSEMBLE_REDUCTIONS}, got {reduction!r}")
        self.support = support
        self.reduction = reduction

    def compute(self, q_values, next_q_values, nstep_reward, discount,
                bootstrap_mask, alpha=None, next_log_prob=None,
                nstep_log_prob=None, **kw):
        target = project_categorical_target(
            next_logits=next_q_values, nstep_reward=nstep_reward,
            discount=discount, bootstrap_mask=bootstrap_mask,
            support=self.support, reduction=self.reduction, alpha=alpha,
            next_log_prob=next_log_prob, nstep_log_prob=nstep_log_prob)
        log_probs = F.log_softmax(q_values, dim=-1)             # (K, *B, A)
        per_member = -(target.unsqueeze(0) * log_probs).sum(dim=-1)
        # Average every non-ensemble axis, then sum members, as QValueLoss does:
        # ``flatten(1)`` folds the time axis of a recurrent update in with the
        # batch, so a sequence contributes one averaged term rather than one per
        # timestep.
        loss = per_member.flatten(1).mean(dim=1).sum()
        with torch.no_grad():
            metrics = {
                "q_target_mean": (target * self.support).sum(-1).mean(),
                # A categorical critic cannot diverge, so the runaway
                # `q_divergence_limit` watches for is replaced by a quieter
                # failure: mass piling into the end bins means the support is too
                # narrow and every target past it is being clipped, which biases
                # the value while every other metric stays healthy.
                "support_saturation": (target[..., 0] + target[..., -1]).mean(),
            }
        return loss, metrics
