"""Concrete losses for policy-gradient and off-policy algorithms, by role.

The abstract ``Loss`` / ``LossRegistry`` live in :mod:`dex_rl.core.losses`;
this package holds the concrete terms. Every loss's ``compute`` returns
``(scalar, metrics)`` — the registry logs the scalar under the loss ``name``
and each metric under the keys the loss declares in ``produces``. Imports are
flat: ``from dex_rl.algos.losses import PPOClipLoss, ValueLoss, ...``.
"""
from dex_rl.algos.losses.common import (
    CLIP_DIAGNOSTICS,
    ENSEMBLE_REDUCTIONS,
    AuxLoss,
    AuxLossConfig,
    approx_kl,
    clip_diagnostics,
    explained_variance,
    gaussian_kl,
    project_categorical_target,
    reduce_ensemble,
    reduce_ensemble_distribution,
)
from dex_rl.algos.losses.critic import (
    Q_LOSS_TYPES,
    CategoricalQValueLoss,
    QValueLoss,
    ValueLoss,
    compute_q_target,
)
from dex_rl.algos.losses.mirror import MirrorLoss
from dex_rl.algos.losses.policy import (
    BC_LOSS_TYPES,
    BCLoss,
    BoundsLoss,
    DecoupledPPOLoss,
    EntropyLoss,
    PPOClipLoss,
    PPOClipLossWithTarget,
    PreTanhPenalty,
    SACActorLoss,
    TD3ActorLoss,
    TemperatureLoss,
    bounds_loss_fn,
    reg_loss_fn,
)

__all__ = [
    "approx_kl",
    "AuxLoss",
    "AuxLossConfig",
    "BC_LOSS_TYPES",
    "BCLoss",
    "bounds_loss_fn",
    "BoundsLoss",
    "CategoricalQValueLoss",
    "clip_diagnostics",
    "CLIP_DIAGNOSTICS",
    "compute_q_target",
    "DecoupledPPOLoss",
    "ENSEMBLE_REDUCTIONS",
    "EntropyLoss",
    "explained_variance",
    "gaussian_kl",
    "MirrorLoss",
    "PPOClipLoss",
    "PPOClipLossWithTarget",
    "PreTanhPenalty",
    "project_categorical_target",
    "Q_LOSS_TYPES",
    "QValueLoss",
    "reduce_ensemble",
    "reduce_ensemble_distribution",
    "reg_loss_fn",
    "SACActorLoss",
    "TD3ActorLoss",
    "TemperatureLoss",
    "ValueLoss",
]
