"""Policy equivariance regularization, without synthetic PPO rollout samples."""

import torch.nn.functional as F
from torch import Tensor

from dex_rl.core.losses import Loss


class MirrorLoss(Loss):
    """Match the reflected-input mean to the reflected original policy mean.

    Only the reflected-input prediction receives gradients from this term. The
    original prediction remains the PPO-trained teacher for this minibatch.
    This loss regularizes the mean, not the Gaussian exploration covariance.
    """

    consumes = ("mirrored_mean", "mirror_target")

    def compute(
        self, mirrored_mean: Tensor, mirror_target: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        return F.mse_loss(mirrored_mean, mirror_target.detach()), {}
