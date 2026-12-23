"""Losses on the policy: PPO clip surrogates, entropy, action bounds, and
behavioral cloning (imitation or a regularizer toward a reference policy)."""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor

from dex_rl.algos.losses.common import (
    CLIP_DIAGNOSTICS,
    ENSEMBLE_REDUCTIONS,
    clip_diagnostics,
    pooled_valid_denominator,
    reduce_ensemble,
)
from dex_rl.core.losses import Loss
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.microbatch import WHOLE_MINIBATCH_PREFIX


def bounds_loss_fn(mu, soft_bound=1.1):
    """Penalise mean actions outside +/-soft_bound."""
    return (torch.clamp_max(mu + soft_bound, 0.0) ** 2
            + torch.clamp_min(mu - soft_bound, 0.0) ** 2).sum(dim=-1)


def reg_loss_fn(mu):
    """L2 penalty on action means."""
    return (mu * mu).sum(dim=-1)


class PPOClipLoss(Loss):
    """Clipped surrogate policy loss.

    The clip ratio is anchored on the behavior policy (the log-prob stored at
    sampling time) — standard PPO. Target-anchored variants live in
    :class:`PPOClipLossWithTarget` / :class:`DecoupledPPOLoss`."""
    consumes = ("log_prob_new", "log_prob_behavior", "advantage")
    produces = CLIP_DIAGNOSTICS

    def __init__(self, clip_eps=0.2, **kw):
        super().__init__(**kw)
        self.clip_eps = clip_eps

    def compute(self, log_prob_new, log_prob_behavior, advantage, **kw):
        ratio = (log_prob_new - log_prob_behavior).exp()
        loss = -torch.min(
            ratio * advantage,
            ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantage,
        ).mean()
        return loss, clip_diagnostics(ratio, log_prob_new, log_prob_behavior,
                                      self.clip_eps, self.clip_eps)


class PPOClipLossWithTarget(Loss):
    """IMPACT clipped-target surrogate.

    Anchors the PPO clip to a target actor π_t while importance-correcting from
    the behavior policy μ that collected the (possibly off-policy) data::

        clipped_rho = clamp(exp(log_prob_behavior − log_prob_target), max=target_ratio_clip)  # clamp(μ/π_t)
        ratio       = clipped_rho · exp(log_prob_new − log_prob_behavior)                       # · (π_θ/μ)

    ``log_prob_behavior`` is the behavior (μ) log-prob; ``log_prob_target`` the target
    actor's. Reduces exactly to :class:`PPOClipLoss` when ``log_prob_target ==
    log_prob_behavior`` (then ``clipped_rho == 1`` for ``target_ratio_clip >= 1``).

    ``surrogate_clip`` selects the PPO clipping style: ``"standard"`` (min / ±ε)
    or ``"dual_clip"`` (additionally floors the objective at
    ``dual_clip_c·advantage`` for negative-advantage samples).
    """
    consumes = ("log_prob_new", "log_prob_behavior", "log_prob_target", "advantage")
    produces = CLIP_DIAGNOSTICS

    def __init__(self, clip_eps=0.2, target_ratio_clip=1.0,
                 surrogate_clip="standard", dual_clip_c=3.0, **kw):
        super().__init__(**kw)
        if surrogate_clip not in ("standard", "dual_clip"):
            raise ValueError(
                f"surrogate_clip must be 'standard' or 'dual_clip', "
                f"got {surrogate_clip!r}")
        if surrogate_clip == "dual_clip" and dual_clip_c <= 1.0:
            raise ValueError(
                f"dual_clip_c must be > 1.0, got {dual_clip_c}")
        if not target_ratio_clip > 0.0:
            raise ValueError(f"target_ratio_clip must be > 0.0, got {target_ratio_clip}")
        self.clip_eps = clip_eps
        self.target_ratio_clip = target_ratio_clip
        self._log_target_ratio_clip = math.log(target_ratio_clip)
        self.surrogate_clip = surrogate_clip
        self.dual_clip_c = dual_clip_c

    def compute(self, log_prob_new, log_prob_behavior, log_prob_target, advantage, **kw):
        # Combine the two ratios before exponentiating: separately they can
        # underflow/overflow even when their product is exactly one.
        log_ratio = torch.minimum(
            log_prob_new - log_prob_target,
            log_prob_new - log_prob_behavior + self._log_target_ratio_clip)
        ratio = log_ratio.exp()
        surr1 = ratio * advantage
        surr2 = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantage
        objective = torch.min(surr1, surr2)
        if self.surrogate_clip == "dual_clip":
            objective = torch.where(
                advantage < 0,
                torch.max(objective, self.dual_clip_c * advantage),
                objective)
        return -objective.mean(), clip_diagnostics(
            ratio, log_prob_new, log_prob_behavior, self.clip_eps, self.clip_eps)


class DecoupledPPOLoss(Loss):
    """RLinf "decoupled PPO" surrogate.

    Decouples the trust-region clip from the off-policy correction (contrast
    :class:`PPOClipLossWithTarget`, which folds both into one smoothly-IS-clipped
    ratio). With the proximal policy π_p mapped to the target/trace snapshot::

        r_prox  = exp(log_prob_new − log_prob_target)        = π_θ/π_p
        w_behav = exp(log_prob_target − log_prob_behavior)        = π_p/μ
        pg      = max(−A·r_prox, −A·clip(r_prox, 1−ε_lo, 1+ε_hi))   # PPO clip on r_prox ONLY
        pg      = min(pg, c·|A|)  if surrogate_clip="dual_clip"      # dual-clip the UNWEIGHTED loss (Ye 2020)
        L       = w_behav · pg                                # explicit UN-clipped behavior weight, AFTER dual-clip
        drop tokens with w_behav > behave_weight_threshold    # hard off-policy mask
        loss    = masked_mean(L)

    Note the ORDER (matches RLinf ``compute_decoupled_ppo_actor_loss``): the
    dual-clip caps the *unweighted* ``pg`` at ``c·|A|``, THEN the behavior weight
    multiplies — i.e. ``w_behav·min(pg, c·|A|)``, not ``min(w_behav·pg, c·|A|)``;
    the two differ whenever ``w_behav≠1`` and the cap binds.

    The off-policy tail is bounded by one of two mechanisms:

    * **hard mask** (``behave_weight_threshold``) — drop tokens with ``w_behav`` >
      threshold (RLinf). ``None`` disables it.
    * **soft cap** (``imp_samp_max``) — PPO-EWMA's importance-sampling cap. Clamp
      the behavior reference up to ``μ_adj = max(μ, π_θ.detach()/imp_samp_max)``
      so the full off-policy weight ``π_θ/μ`` (the unclipped branch) is bounded by
      ``imp_samp_max``; equivalently ``w_behav = π_p/μ_adj``. Reproduces
      ``logp_adj = max(logp, newlogp.detach() − log(imp_samp_max))`` from
      openai/ppo-ewma ``ppo.py``. ``None`` disables it. The two mechanisms are
      independent; the PPO-EWMA variant uses the soft cap with the hard mask off.

    Reduces to :class:`PPOClipLoss` (ratio π_θ/μ) when ``log_prob_target ==
    log_prob_behavior``, the dual-clip is off, and neither cap binds (``w_behav==1``).
    ``log_prob_behavior`` is the behavior μ; ``log_prob_target`` the proximal/target π_p.
    Reference: RLinf ``compute_decoupled_ppo_actor_loss``; openai/ppo-ewma.
    """
    consumes = ("log_prob_new", "log_prob_behavior", "log_prob_target", "advantage")
    produces = CLIP_DIAGNOSTICS + ("kept_frac",)

    def __init__(self, clip_eps=0.2, clip_eps_high=None,
                 behave_weight_threshold=2.0, surrogate_clip="dual_clip",
                 dual_clip_c=3.0, imp_samp_max=None, **kw):
        super().__init__(**kw)
        if surrogate_clip not in ("standard", "dual_clip"):
            raise ValueError(
                f"surrogate_clip must be 'standard' or 'dual_clip', "
                f"got {surrogate_clip!r}")
        if surrogate_clip == "dual_clip" and dual_clip_c <= 1.0:
            raise ValueError(f"dual_clip_c must be > 1.0, got {dual_clip_c}")
        if behave_weight_threshold is not None and behave_weight_threshold <= 0.0:
            raise ValueError(
                f"behave_weight_threshold must be > 0 or None, "
                f"got {behave_weight_threshold}")
        if imp_samp_max is not None and imp_samp_max <= 0.0:
            raise ValueError(
                f"imp_samp_max must be > 0 or None, got {imp_samp_max}")
        self.clip_eps = clip_eps
        self.clip_eps_high = clip_eps if clip_eps_high is None else clip_eps_high
        self.behave_weight_threshold = behave_weight_threshold
        self.surrogate_clip = surrogate_clip
        self.dual_clip_c = dual_clip_c
        self.imp_samp_max = imp_samp_max
        self._log_imp_samp_max = (None if imp_samp_max is None
                                  else math.log(imp_samp_max))
        self._log_behave_weight_threshold = (None if behave_weight_threshold is None
                                              else math.log(behave_weight_threshold))

    def compute(self, log_prob_new, log_prob_behavior, log_prob_target, advantage, **kw):
        log_r_prox = log_prob_new - log_prob_target
        log_prob_sampled = log_prob_behavior      # the true μ, before any cap
        if self._log_imp_samp_max is not None:
            # PPO-EWMA soft IS cap: raise the behavior reference so π_θ/μ ≤ M.
            log_prob_behavior = torch.maximum(
                log_prob_behavior, log_prob_new.detach() - self._log_imp_samp_max)
        log_w_behav = log_prob_target - log_prob_behavior
        if self._log_behave_weight_threshold is None:
            keep = torch.ones_like(log_w_behav, dtype=torch.bool)
            loss_log_r_prox = log_r_prox
        else:
            keep = log_w_behav <= self._log_behave_weight_threshold
            # Mask before exp and multiplication: inf*0 poisons the loss, and
            # masking an exponential afterward still gives 0*inf in backward.
            loss_log_r_prox = torch.where(keep, log_r_prox, 0.0)
            log_w_behav = torch.where(keep, log_w_behav, 0.0)
            advantage = torch.where(keep, advantage, 0.0)
        r_prox = loss_log_r_prox.exp()                               # π_θ/π_p
        w_behav = log_w_behav.exp()                                  # π_p/μ(_adj)
        surr1 = -advantage * r_prox
        surr2 = -advantage * r_prox.clamp(1.0 - self.clip_eps,
                                          1.0 + self.clip_eps_high)
        pg = torch.max(surr1, surr2)                             # PPO loss (max form)
        if self.surrogate_clip == "dual_clip":
            # Dual-clip the UNWEIGHTED loss at c·|A| (binds only A<0) BEFORE the
            # behavior reweighting — RLinf does min(pg, sign(A)·c·A) then ×w_behav.
            pg = torch.min(pg, self.dual_clip_c * advantage.abs())
        loss = w_behav * pg                                      # un-clipped behavior weight, AFTER dual-clip
        masked = (loss * keep).sum() / keep.sum().clamp(min=1.0)
        # r_prox is the ratio this surrogate clips, not π_θ/μ — the clip and the
        # off-policy correction are decoupled here, which is the whole point.
        # The KL estimates take the uncapped μ: the soft cap is a variance
        # device on the weight, not a claim about what collected the data.
        # Diagnostics still describe every original row, including rejected ones.
        with torch.no_grad():
            diagnostic_ratio = (r_prox if self._log_behave_weight_threshold is None
                                else log_r_prox.exp())
        metrics = clip_diagnostics(diagnostic_ratio, log_prob_new, log_prob_sampled,
                                   self.clip_eps, self.clip_eps_high)
        with torch.no_grad():
            # Fraction of tokens the hard off-policy mask kept: the signal that
            # says whether behave_weight_threshold is binding on this data.
            metrics["kept_frac"] = keep.float().mean()
        return masked, metrics


class EntropyLoss(Loss):
    """Negative entropy (minimised -> maximises entropy)."""
    consumes = ("entropy",)

    def compute(self, entropy, **kw):
        return -entropy.mean(), {}


class BoundsLoss(Loss):
    """Action regularization / bounds penalty.

    Reads ``loc`` from the algo's loss context (populated by the
    policy's last forward pass via ``policy.get_dist_params()``).
    No reach-back into the action head module.
    """
    consumes = ("loc",)

    BOUND_LOSS_TYPES = ("bound", "regularisation")

    def __init__(self, bound_loss_type="bound", soft_bound=1.1, **kw):
        super().__init__(**kw)
        if bound_loss_type not in self.BOUND_LOSS_TYPES:
            raise ValueError(
                f"bound_loss_type must be one of {self.BOUND_LOSS_TYPES}, got {bound_loss_type!r}")
        self.bound_loss_type = bound_loss_type
        self.soft_bound = soft_bound

    def compute(self, loc, **kw):
        if self.bound_loss_type == "regularisation":
            return reg_loss_fn(loc).mean(), {}
        return bounds_loss_fn(loc, self.soft_bound).mean(), {}


class PreTanhPenalty(Loss):
    """Keep TD3's raw actor mean trainable beyond tanh saturation.

    ``bound`` is zero inside ``±soft_bound`` and quadratic outside; ``l2`` pulls
    the entire mean toward zero. Both sum over actions and average over samples.
    The loss registry applies ``weight`` once. Diagnostics share the actor forward
    and stay on device until the ordinary update-level metric collection. Both
    diagnostics are averaged over actor steps on the reporting rank, so
    ``pre_tanh_absmax`` reports the mean of batch maxima, not an update-wide maximum.
    Schema validation belongs to ``parse_pre_tanh_penalty_cfg`` at construction.
    """
    consumes = ("pre_tanh_loc",)
    produces = ("pre_tanh_abs_mean", "pre_tanh_absmax")

    def __init__(self, penalty: str, soft_bound: float | None, **kw: str | float) -> None:
        super().__init__(**kw)
        self.penalty = penalty
        self.soft_bound = soft_bound

    def compute(self, pre_tanh_loc: Tensor, **kw: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # Keep squares and accumulated diagnostics finite and accurate under AMP.
        pre_tanh_loc = pre_tanh_loc.float()
        if self.penalty == "bound":
            loss = bounds_loss_fn(pre_tanh_loc, self.soft_bound).mean()
        elif self.penalty == "l2":
            loss = reg_loss_fn(pre_tanh_loc).mean()
        else:
            raise ValueError(f"unhandled pre-tanh penalty {self.penalty!r}")
        with torch.no_grad():
            absolute = pre_tanh_loc.abs()
            metrics = {"pre_tanh_abs_mean": absolute.mean(),
                       "pre_tanh_absmax": absolute.max()}
        return loss, metrics


def _q_pi_mean(q_values_pi: Tensor, reduction: str) -> Tensor:
    """Mean Q at the policy's own action, as the actor objective reduces it.

    Read beside ``q_mean`` (Q at the *stored* action), this is the improvement
    the critic believes the actor has found. A critic whose Q barely depends on
    the action reports the two as equal while its TD loss converges and every
    other metric stays healthy — the same silent failure
    ``_validate_critic_action_path`` guards at construction, but as it develops
    during training rather than as a property of the initial weights.
    """
    return reduce_ensemble(q_values_pi, reduction).mean()


class SACActorLoss(Loss):
    """Soft policy-improvement step: ``E[ α·log π(a|s) − min_i Q_i(s, a) ]``.

    ``a`` is a fresh reparameterized sample from the current policy, so the
    gradient flows into the actor through both the log-probability and the
    critic. The min over the ensemble is SAC's clipped double-Q.

    Reference: Haarnoja et al. 2018 eq. 12; CleanRL ``sac_continuous_action.py``.
    """
    consumes = ("q_values_pi", "log_prob_pi", "alpha")
    produces = ("policy_entropy", "q_pi_mean")

    def __init__(self, reduction: str = "min", **kw):
        super().__init__(**kw)
        if reduction not in ENSEMBLE_REDUCTIONS:
            raise ValueError(
                f"reduction must be one of {ENSEMBLE_REDUCTIONS}, got {reduction!r}")
        self.reduction = reduction

    def compute(self, q_values_pi, log_prob_pi, alpha, **kw):
        loss = (alpha * log_prob_pi
                - reduce_ensemble(q_values_pi, self.reduction)).mean()
        with torch.no_grad():
            # The sampled-action entropy estimate the temperature is tuned
            # against, from the same log-probs this objective just used.
            metrics = {"policy_entropy": -log_prob_pi.mean(),
                       "q_pi_mean": _q_pi_mean(q_values_pi, self.reduction)}
        return loss, metrics


class TD3ActorLoss(Loss):
    """Deterministic policy gradient: ``−Q(s, π(s))`` under ``reduction``.

    The paper scores against the **first** critic only — the min is a target
    correction there, and applying it to the actor as well biases the policy
    gradient toward whichever critic is currently most pessimistic. ``first``
    keeps that behaviour; the shipped configs use ``min``, which ant measured
    better on this stack (122.5 against 114.4 final reward).

    Reference: Fujimoto et al. 2018 §5.2; CleanRL ``td3_continuous_action.py``.
    """
    consumes = ("q_values_pi",)
    produces = ("q_pi_mean",)

    def __init__(self, reduction: str = "first", **kw):
        super().__init__(**kw)
        if reduction not in ENSEMBLE_REDUCTIONS:
            raise ValueError(
                f"reduction must be one of {ENSEMBLE_REDUCTIONS}, got {reduction!r}")
        self.reduction = reduction

    def compute(self, q_values_pi, **kw):
        with torch.no_grad():
            metrics = {"q_pi_mean": _q_pi_mean(q_values_pi, self.reduction)}
        return -reduce_ensemble(q_values_pi, self.reduction).mean(), metrics


class TemperatureLoss(Loss):
    """Automatic entropy tuning: drive ``E[log π]`` to ``−target_entropy``.

    ``L(α) = E[ −α·(log π(a|s) + H̄) ]`` with the log-probability detached, so
    α rises while the policy is more deterministic than the target entropy and
    falls once it is more stochastic. Owns ``log_alpha`` (optimizing the log
    keeps α positive without a constraint).

    Follows CleanRL's parameterization, which differentiates through
    ``exp(log α)``; rlkit and SB3 instead differentiate ``log α`` directly,
    which scales the α gradient differently but has the same fixed point.

    Reference: Haarnoja et al. 2018 (Soft Actor-Critic Algorithms and
    Applications) eq. 18.
    """
    consumes = ("log_prob_pi",)

    def __init__(self, log_alpha: Tensor, target_entropy: float, **kw):
        super().__init__(**kw)
        self.log_alpha = log_alpha
        self.target_entropy = target_entropy

    def compute(self, log_prob_pi, **kw):
        loss = (-self.log_alpha.exp()
                * (log_prob_pi.detach() + self.target_entropy)).mean()
        return loss, {}
BC_LOSS_TYPES = ("mse", "weighted_l2", "weighted_mse", "smooth_l1", "kl")


class BCLoss(Loss):
    """Behavioral cloning loss for teacher→student distillation.

    Distribution-agnostic via the student head's
    :meth:`distribution_from_params` and :meth:`distribution`.  Teacher
    params are written under ``teacher_<name>`` keys mirroring
    ``head.dist_param_specs`` (e.g. ``teacher_loc`` / ``teacher_scale``
    for Gaussian).

    Loss types:
        ``"kl"``:          ``kl_divergence(teacher, student)`` — works for
                           any registered torch distribution pair.
                           Distribution-agnostic.
        ``"weighted_l2"``: weighted L2 on loc + weighted L2 on scale (Gaussian-only).
        ``"weighted_mse"``: weighted MSE on loc + weighted MSE on scale (Gaussian-only).
        ``"smooth_l1"``:   weighted L2 on loc + smooth-L1 on scale (Gaussian-only).
        ``"mse"``:         plain MSE on loc (Gaussian-only,
                           backwards-compatible).

    Weights are inverse-variance: ``(1 / scale_teacher)^2``, computed
    from the first sample in the batch (constant across the batch).

    Inputs: ``"emb"`` plus a ``teacher_<param>`` key per entry of the
    student head's ``dist_param_specs`` (resolved in ``__init__``).  The
    class-level ``consumes`` shows the placeholder; ``self.consumes`` is
    overwritten with the resolved tuple at construction time.

    Masked chunks average over valid controls across the supplied distributed
    context. The local numerator is scaled for DDP's gradient averaging; an
    omitted context keeps standalone losses local, even in an initialized group.
    """

    # Resolved in __init__; the second entry is a placeholder advertising
    # the dynamic teacher-param keys (e.g. teacher_loc, teacher_scale).
    consumes = ("emb", "teacher_<param>")

    def __init__(self, student_action_head, loss_type: str = "smooth_l1",
                 dist_ctx: DistributedContext | None = None, **kw):
        super().__init__(**kw)
        if loss_type not in BC_LOSS_TYPES:
            raise ValueError(
                f"Unknown BC loss type {loss_type!r}. "
                f"Choose from {BC_LOSS_TYPES}")
        self.loss_type = loss_type
        self.student_head = student_action_head
        self.dist = dist_ctx if dist_ctx is not None else DistributedContext()
        # Teacher param keys mirror student dist_param_specs; resolve the
        # placeholder above into real keys the registry can route.
        self._teacher_keys = tuple(
            f"teacher_{s.name}" for s in student_action_head.dist_param_specs
        )
        self.consumes = ("emb",) + self._teacher_keys + student_action_head.distribution_context_keys
        # What a micro-batch is handed in place of its own count (whole_minibatch).
        self._denominator_key = f"{WHOLE_MINIBATCH_PREFIX}{self.name}_denominator"
        if student_action_head.action_chunk_size > 1:
            self.consumes += ("action_valid_mask", self._denominator_key)

    def whole_minibatch(
        self, view: Mapping[str, Tensor], idx: Tensor | slice, parts: int
    ) -> dict[str, Tensor]:
        """Under action chunks, the minibatch's valid-control count, pooled over the ranks and
        divided among its ``parts`` micro-batches, whose losses the optimizer step weights
        ``1 / parts``. Every rank calls this once per minibatch (one collective)."""
        if self.student_head.action_chunk_size == 1:
            return {}
        valid = view["action_valid_mask"][idx]
        return {self._denominator_key: pooled_valid_denominator(valid, self.dist) / parts}

    def compute(self, emb, **kw):
        # Pull teacher params out of kwargs by mirrored key.
        teacher_params = {
            k.removeprefix("teacher_"): kw[k] for k in self._teacher_keys
            if k in kw
        }

        student_dist = self.student_head.distribution_from_context(emb, kw)
        action_valid_mask = kw.get("action_valid_mask")
        if self._denominator_key in kw:
            valid_denominator = kw[self._denominator_key]
        elif action_valid_mask is not None:
            valid_denominator = pooled_valid_denominator(action_valid_mask, self.dist)

        def reduce_chunk_loss(loss: Tensor) -> Tensor:
            if action_valid_mask is None:
                return loss.mean()
            if action_valid_mask.shape != loss.shape:
                raise ValueError(
                    "action_valid_mask must match the BC batch and chunk axes; "
                    f"got {tuple(action_valid_mask.shape)} versus {tuple(loss.shape)}."
                )
            return torch.where(
                action_valid_mask,
                loss,
                torch.zeros_like(loss),
            ).sum() / valid_denominator

        if self.loss_type == "kl":
            if action_valid_mask is not None:
                student_params = self.student_head.params_from_distribution(student_dist)
                kl = self.student_head.kl_from_params(
                    teacher_params,
                    student_params,
                    action_valid_mask,
                )
                return kl.sum() / valid_denominator, {}
            teacher_dist = self.student_head.distribution_from_params(
                teacher_params)
            kl = torch.distributions.kl_divergence(teacher_dist, student_dist)
            # Distribution event dimensions are already reduced by KL. Only
            # remaining feature axes, beyond the embedding's samples, sum here.
            sample_ndim = emb.ndim - 1
            if kl.ndim > sample_ndim:
                kl = kl.sum(dim=tuple(range(sample_ndim, kl.ndim)))
            return kl.mean(), {}

        student_params = self.student_head.params_from_distribution(student_dist)
        if "loc" not in teacher_params or "loc" not in student_params:
            raise ValueError(
                f"BC loss type {self.loss_type!r} requires Gaussian "
                f"location parameters; got {list(teacher_params)}. "
                f"Use loss_type='kl' for non-Gaussian distillation.")
        # Regress base Gaussian parameters on both sides, including squashed
        # heads. Truncated moments would mismatch the teacher's stored loc/scale;
        # tanh moments have no closed form. KL compares the full distributions.
        mu_teacher = teacher_params["loc"]
        mu = student_params["loc"]

        if self.loss_type == "mse":
            loss = F.mse_loss(mu, mu_teacher, reduction="none").mean(dim=-1)
            return reduce_chunk_loss(loss), {}

        # Variance-weighted losses are defined for diagonal Gaussians. Full
        # covariance heads can distill their complete distribution via KL.
        if "scale" not in teacher_params or "scale" not in student_params:
            raise ValueError(
                f"BC loss type {self.loss_type!r} requires diagonal Gaussian "
                f"loc/scale parameters; got {list(teacher_params)}. "
                "Use loss_type='kl' for full-covariance distillation."
            )
        sigma_teacher = teacher_params["scale"]
        sigma = student_params["scale"]

        # Flatten only batch/sequence axes: each action offset keeps its own
        # first-sample inverse variance, constant across the batch.
        event_shape = (self.student_head.action_chunk_size, sigma_teacher.shape[-1])
        weights = sigma_teacher.reshape(-1, *event_shape)[0].reciprocal().square()

        diff_mu = mu - mu_teacher
        weighted_sq_mu = diff_mu * (weights * diff_mu)

        if self.loss_type == "weighted_l2":
            mu_loss = weighted_sq_mu.sum(dim=-1).sqrt()
            diff_s = sigma - sigma_teacher
            sigma_loss = (diff_s * (weights * diff_s)).sum(dim=-1).sqrt()

        elif self.loss_type == "weighted_mse":
            mu_loss = weighted_sq_mu.mean(dim=-1)
            diff_s = sigma - sigma_teacher
            sigma_loss = (diff_s * (weights * diff_s)).mean(dim=-1)

        elif self.loss_type == "smooth_l1":
            mu_loss = weighted_sq_mu.sum(dim=-1).sqrt()
            sigma_loss = F.smooth_l1_loss(
                sigma, sigma_teacher, reduction="none").mean(dim=-1)

        return reduce_chunk_loss(mu_loss + sigma_loss), {}
