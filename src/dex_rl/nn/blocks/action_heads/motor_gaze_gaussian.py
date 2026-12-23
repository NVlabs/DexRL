"""A Gaussian action head over [motor | gaze] whose likelihood counts the motor dims only."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from dex_rl.nn.blocks.action_heads.gaussian import (
    GaussianActionHeadBlock,
    GaussianActionHeadConfig,
)
from neural_blocks import register_block


@dataclass
class MotorGazeGaussianActionHeadConfig(GaussianActionHeadConfig):
    """Config for :class:`MotorGazeGaussianActionHeadBlock`."""

    # How many trailing action dims are the gaze.
    gaze_action_dim: int = field(kw_only=True)


@register_block
class MotorGazeGaussianActionHeadBlock(GaussianActionHeadBlock):
    """A diagonal Gaussian over [motor | gaze] whose likelihood counts the motor dims only.

    The head samples and reports the whole action, gaze included, but its ``log_prob``,
    ``entropy`` and KL sum over the leading motor dims alone. A policy-gradient loss on
    them therefore trains the motor action and leaves the gaze to whatever supervises its
    mean and scale directly: a gaze cloned toward a narrow teacher distribution would
    otherwise dominate the likelihood ratio.

    A decision of several controls moves the gaze once, with its first control: the policy
    looks once per decision, so a later control's gaze move would answer nothing it has
    seen. The gaze part of the later controls is zero in ``action`` and ``mode``, which
    holds the gaze, and only the first control's gaze ``loc`` and ``scale`` mean anything.

    The gaze's rows of the mean layer start at zero, so the untrained gaze holds still. A
    network-level ``weight_init`` re-initialises the whole layer, those rows included.
    """

    config_cls = MotorGazeGaussianActionHeadConfig

    def __init__(self, cfg: MotorGazeGaussianActionHeadConfig) -> None:
        super().__init__(cfg)
        if not 0 < cfg.gaze_action_dim < cfg.action_dim:
            raise ValueError(
                f"gaze_action_dim must leave motor dims in an action of {cfg.action_dim}, "
                f"got {cfg.gaze_action_dim}"
            )
        if self._full_covariance or self._squash != "none":
            raise ValueError(
                "the motor and gaze dims must be independent, unsquashed Gaussians for their "
                f"likelihoods to separate; got sigma_mode={cfg.sigma_mode!r}, "
                f"squash={cfg.squash!r}"
            )
        self._motor_action_dim = cfg.action_dim - cfg.gaze_action_dim
        if cfg.action_chunk_size > 1 and self.predict_outputs.get("mode") != "mode":
            raise ValueError(
                "a chunked motor/gaze head must wire `mode: mode` in its predict_outputs: a "
                "deterministic rollout executes the bus key `mode` and otherwise the mean, "
                "whose later controls would each move the gaze; got "
                f"{self.predict_outputs.get('mode')!r}"
            )
        with torch.no_grad():
            self.mean_layer.weight.view(*self._action_shape, -1)[
                ..., self._motor_action_dim :, :
            ] = 0
            self.mean_layer.bias.view(self._action_shape)[..., self._motor_action_dim :] = 0

    def _reduce_event(self, x: Tensor) -> Tensor:
        return x[..., : self._motor_action_dim].sum(dim=self._event_dims)

    def _predict_impl(self, emb: Tensor, log_std: Tensor | None = None) -> dict[str, Tensor]:
        output = super()._predict_impl(emb, log_std=log_std)
        if self._action_chunk_size == 1:
            return output
        # The base head sums every dim of each control's likelihood.
        terms = self._diagonal_distribution(output["loc"], output["scale"]).log_prob(
            output["action"]
        )
        output["per_control_log_prob"] = terms[..., : self._motor_action_dim].sum(dim=-1)
        output["action"][..., 1:, self._motor_action_dim :] = 0.0
        # The mode is the mean itself, which the learner reads whole.
        mode = output["mode"].clone()
        mode[..., 1:, self._motor_action_dim :] = 0.0
        output["mode"] = mode
        return output
