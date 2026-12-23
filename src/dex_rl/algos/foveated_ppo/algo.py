"""PPO for a policy that also moves its gaze: the motor action learns by PPO, the gaze by
cloning the env's teacher.

The policy's action is [motor | gaze]. Its head scores only the motor dims
(``MotorGazeGaussianActionHeadBlock``), so PPO's surrogate, entropy bonus and KL are the
motor's. The gaze's mean is regressed onto the teacher's label wherever the label is valid,
and its scale onto a narrow teacher scale, so the executed gaze settles on the label.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from dex_rl.algos.losses import AuxLossConfig
from dex_rl.algos.losses.common import pooled_valid_denominator
from dex_rl.algos.ppo.algo import PPO
from dex_rl.algos.ppo.assembly import assemble_ppo_rollout_policy
from dex_rl.core.buffer import Buffer
from dex_rl.core.losses import Loss
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.types import TensorSpec
from dex_rl.models.critics.critic import Critic
from dex_rl.models.factory import build_critic, build_policy
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.nn.blocks.action_heads.motor_gaze_gaussian import MotorGazeGaussianActionHeadBlock
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.microbatch import WHOLE_MINIBATCH_PREFIX
from neural_blocks import BlockGraph

FOVEATED_PPO = "foveated_ppo"
GAZE_BC_KEYS = frozenset({"weight", "scale"})

GAZE_TEACHER_ACTION_KEY = "gaze_teacher_action"
"""An env's per-step label in its step info: the gaze action that looks at the target,
(num_envs, gaze_action_dim)."""

GAZE_TEACHER_VALID_KEY = "gaze_teacher_valid"
"""Whether that label is usable, 1.0 or 0.0, (num_envs, 1)."""


def executed_gaze_params(
    loc: Tensor, scale: Tensor, *, gaze_action_dim: int, chunked: bool
) -> tuple[Tensor, Tensor]:
    """The executed gaze move's mean and scale from a motor/gaze head's ``loc`` and ``scale``.

    Args:
        loc: The head's mean, (..., action_dim), or (..., chunk, action_dim) when chunked.
        scale: The head's scale, shaped as ``loc``.
        gaze_action_dim: How many trailing action dims are the gaze.
        chunked: Whether the head decides several controls at a time; the gaze then moves
            with the first, whose parameters are the move's.

    Returns:
        The gaze's mean and scale, each (..., gaze_action_dim).
    """
    if chunked:
        loc, scale = loc[..., 0, :], scale[..., 0, :]
    return loc[..., -gaze_action_dim:], scale[..., -gaze_action_dim:]


class GazeBCLoss(Loss):
    """Clone the gaze's distribution onto the teacher's: its mean onto the label and its
    scale onto a narrow teacher scale, over the samples whose label is valid.

    Per sample the loss is the Euclidean distance between the gaze mean and the label plus
    the smooth-L1 distance of each gaze scale from ``scale``, averaged over the gaze dims.
    The mean over valid samples is pooled across learner ranks, and a micro-batch is weighed
    by its whole minibatch's count of them (:meth:`whole_minibatch`).
    """

    produces = ("gaze_bc_distance", "gaze_bc_scale", "gaze_bc_valid_fraction")

    def __init__(self, *, scale: float, dist_ctx: DistributedContext, **kw: Any) -> None:
        """
        Args:
            scale: The teacher's gaze scale, which the policy's is pulled onto.
            dist_ctx: The learner's distributed context.
            **kw: The base loss's name and weight.
        """
        super().__init__(**kw)
        if not scale > 0.0:
            raise ValueError(f"the teacher's gaze scale must be positive, got {scale}")
        self.scale = scale
        self._dist = dist_ctx
        # What a micro-batch is handed in place of its own count (whole_minibatch).
        self._denominator_key = f"{WHOLE_MINIBATCH_PREFIX}{self.name}_denominator"
        self.consumes = (
            "gaze_loc",
            "gaze_scale",
            GAZE_TEACHER_ACTION_KEY,
            GAZE_TEACHER_VALID_KEY,
            self._denominator_key,
        )

    def whole_minibatch(
        self, view: Mapping[str, Tensor], idx: Tensor | slice, parts: int
    ) -> dict[str, Tensor]:
        """The minibatch's valid-label count, pooled over the ranks and divided among its
        ``parts`` micro-batches, whose losses the optimizer step weights ``1 / parts``. Every
        rank calls this once per minibatch (one collective)."""
        valid = view[GAZE_TEACHER_VALID_KEY][idx]
        return {self._denominator_key: pooled_valid_denominator(valid, self._dist) / parts}

    def compute(
        self,
        gaze_loc: Tensor,
        gaze_scale: Tensor,
        gaze_teacher_action: Tensor,
        gaze_teacher_valid: Tensor,
        **kw: Any,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Args are (..., gaze_dim) means, scales and labels, and a (...) bool validity."""
        # Masked before the norm: a label that is not finite where it is not valid would
        # otherwise reach the mean's gradient through the norm's backward.
        residual = torch.where(
            gaze_teacher_valid.unsqueeze(-1), gaze_loc - gaze_teacher_action, 0.0
        )
        distance = torch.linalg.vector_norm(residual, dim=-1)
        spread = F.smooth_l1_loss(
            gaze_scale, torch.full_like(gaze_scale, self.scale), reduction="none"
        ).mean(dim=-1)
        if self._denominator_key in kw:
            denominator = kw[self._denominator_key]
        else:
            denominator = pooled_valid_denominator(gaze_teacher_valid, self._dist)
        loss = torch.where(gaze_teacher_valid, distance + spread, 0.0).sum() / denominator
        with torch.no_grad():
            metrics = {
                "gaze_bc_distance": torch.where(gaze_teacher_valid, distance, 0.0).sum()
                / denominator,
                "gaze_bc_scale": gaze_scale.mean(),
                "gaze_bc_valid_fraction": gaze_teacher_valid.float().mean(),
            }
        return loss, metrics


class GazeTeacherRolloutPolicy(RolloutPolicy):
    """Records, with each decision, the env's gaze label for the state it is taken in.

    The label arrives in a step's info, which describes the state the next decision is
    taken in: :meth:`observe_step` keeps it and the decision's record takes it. A decision
    moves the gaze once, whatever its number of controls, so it has one label.
    """

    def observe_step(self, info: dict[str, Any] | None) -> None:
        super().observe_step(info)
        if info is None:
            raise ValueError(
                "the gaze teacher's label comes with each observation's info, the reset's "
                "included; the collector passed none"
            )
        aux = info["aux_info"]
        # The env reuses its buffers at the next step, after this record is written.
        self._teacher_action = aux[GAZE_TEACHER_ACTION_KEY].clone()
        self._teacher_valid = aux[GAZE_TEACHER_VALID_KEY].squeeze(-1) > 0.5

    def is_observed_aux_key(self, name: str) -> bool:
        return name in (
            GAZE_TEACHER_ACTION_KEY,
            GAZE_TEACHER_VALID_KEY,
        ) or super().is_observed_aux_key(name)

    def extra_records(self, obs: dict[str, Tensor], extras: dict[str, Tensor]) -> dict[str, Tensor]:
        return {
            GAZE_TEACHER_ACTION_KEY: self._teacher_action,
            GAZE_TEACHER_VALID_KEY: self._teacher_valid,
        }


def gaze_teacher_rollout_policy(
    stock: RolloutPolicy,
    *,
    policy: ComposedPolicy,
    critic: Critic | None,
    vision_obs_keys: list[str],
) -> GazeTeacherRolloutPolicy:
    """PPO's rollout policy, recording the gaze teacher's label with each decision.

    Args:
        stock: The rollout policy PPO built, whose discount, collection geometry and
            auxiliary targets the new one keeps.
        policy: The policy that acts.
        critic: The critic that values each decision's state, if the run has one.
        vision_obs_keys: The run's ``algo_cfg.vision_obs_keys``. The stock policy's image
            augmentation is not carried over, so a run that asks for it is refused.

    Raises:
        ValueError: ``vision_obs_keys`` names an image key.
    """
    if vision_obs_keys:
        raise ValueError(
            f"{FOVEATED_PPO} collects without image augmentation: algo_cfg.vision_obs_keys "
            f"must be empty, got {vision_obs_keys}"
        )
    # Everything PPO gives its rollout policy is named here, at construction and after it:
    # a field PPO's gains is carried only once it is added to this list. The observation
    # transform is the one left out, hence the refusal above.
    rollout_policy = GazeTeacherRolloutPolicy(
        policy=policy,
        critic=critic,
        discount=stock.discount,
        aux_target_shapes=stock.aux_target_shapes,
    )
    rollout_policy.decision_horizon = stock.decision_horizon
    rollout_policy.decision_seq_length = stock.decision_seq_length
    rollout_policy.decision_snapshot_stride = stock.decision_snapshot_stride
    return rollout_policy


class FoveatedPPO(PPO):
    """PPO on the motor action with the gaze cloned from the env's teacher.

    ``algo_cfg.gaze_bc`` states the cloning loss: its ``weight`` and the teacher's ``scale``.
    """

    EXTRA_CONFIG_KEYS = frozenset({"gaze_bc"})

    def __init__(
        self,
        policy: ComposedPolicy,
        buffer: Buffer | None,
        cfg: dict[str, Any],
        critic: BlockGraph | None = None,
        critic_cfg: dict[str, Any] | None = None,
        aux_spec: list[AuxLossConfig] | None = None,
        dist_ctx: DistributedContext | None = None,
        num_updates: int = 0,
        *,
        rollout_horizon: int | None = None,
    ) -> None:
        head = policy.action_head
        if not isinstance(head, MotorGazeGaussianActionHeadBlock):
            raise ValueError(
                f"{FOVEATED_PPO} needs a MotorGazeGaussianActionHeadBlock action head, whose "
                f"likelihood leaves the gaze out; got {type(head).__name__}"
            )
        if head.cfg.sigma_mode == "fixed":
            raise ValueError(
                f"{FOVEATED_PPO} pulls the gaze's scale onto algo_cfg.gaze_bc.scale, which a "
                "fixed sigma cannot follow; the action head needs a trained sigma_mode, got "
                "'fixed'"
            )
        gaze_bc = cfg["gaze_bc"]
        if set(gaze_bc) != GAZE_BC_KEYS:
            raise ValueError(
                f"algo_cfg.gaze_bc takes exactly {sorted(GAZE_BC_KEYS)}, got {sorted(gaze_bc)}"
            )
        # Read before the base constructor, which registers the losses.
        self._gaze_bc_weight = float(gaze_bc["weight"])
        self._gaze_bc_scale = float(gaze_bc["scale"])
        self._gaze_action_dim: int = head.cfg.gaze_action_dim
        self._chunked: bool = head.cfg.action_chunk_size > 1
        super().__init__(
            policy,
            buffer,
            cfg,
            critic=critic,
            critic_cfg=critic_cfg,
            aux_spec=aux_spec,
            dist_ctx=dist_ctx,
            num_updates=num_updates,
            rollout_horizon=rollout_horizon,
        )
        self.rollout_policy = gaze_teacher_rollout_policy(
            self.rollout_policy,
            policy=self.policy,
            critic=self.critic,
            vision_obs_keys=self.vision_obs_keys,
        )

    def algo_tensor_specs(self) -> list[TensorSpec]:
        return [
            *super().algo_tensor_specs(),
            TensorSpec(GAZE_TEACHER_ACTION_KEY, (self._gaze_action_dim,)),
            TensorSpec(GAZE_TEACHER_VALID_KEY, (), dtype="bool"),
        ]

    def register_losses(self) -> None:
        super().register_losses()
        self.losses.add(
            GazeBCLoss(
                name="gaze_bc_loss",
                weight=self._gaze_bc_weight,
                scale=self._gaze_bc_scale,
                dist_ctx=self.dist,
            )
        )

    def build_loss_context(
        self, batch: dict[str, Tensor], bus: dict[str, Tensor]
    ) -> dict[str, Any]:
        ctx = super().build_loss_context(batch, bus)
        head = self.policy.action_head
        # From the embedding, as the KL snapshot is: the base context hands on the forward's
        # embedding and not its mean and scale, whose bus keys are the config's to name, and
        # the head's layers over the embedding are a Linear or two.
        params = head.params_from_distribution(
            head.distribution_from_context(
                ctx["emb"], {key: ctx[key] for key in head.distribution_context_keys}
            )
        )
        ctx["gaze_loc"], ctx["gaze_scale"] = executed_gaze_params(
            params["loc"],
            params["scale"],
            gaze_action_dim=self._gaze_action_dim,
            chunked=self._chunked,
        )
        ctx[GAZE_TEACHER_ACTION_KEY] = batch[GAZE_TEACHER_ACTION_KEY]
        ctx[GAZE_TEACHER_VALID_KEY] = batch[GAZE_TEACHER_VALID_KEY]
        return ctx

    def _compute_kl(
        self, batch: dict[str, Tensor], log_prob_new: Tensor, kl_snap: dict[str, Tensor] | None
    ) -> Tensor:
        """The motor's KL, whatever the decision's number of controls.

        A decision of one control carries no ``action_valid_mask``, and the base KL then sums
        every dim of the head's Normal, the gaze's included. The head's own KL counts the
        motor dims alone, so it is asked here with every control valid.
        """
        if kl_snap is None or "action_valid_mask" in batch:
            return super()._compute_kl(batch, log_prob_new, kl_snap)
        reference = {name: batch[name].reshape(kl_snap[name].shape) for name in kl_snap}
        every_control = torch.ones_like(log_prob_new, dtype=torch.bool)
        kl = self.policy.action_head.kl_from_params(reference, kl_snap, every_control)
        return kl.mean().detach()


def assemble_foveated_ppo(
    *,
    exp: Any,
    dist_ctx: DistributedContext | None,
    buffer: Buffer | None = None,
    **_: Any,
) -> FoveatedPPO:
    """Build the algorithm from a resolved training run config, as PPO's assembler does.

    Args:
        exp: The run config, with its env info resolved.
        dist_ctx: The learner's distributed context.
        buffer: Storage to bind now; the host binds one later when this is None.
    """
    device = dist_ctx.device if dist_ctx is not None else exp.device
    policy = build_policy(exp.policy, num_envs=exp.num_envs, device=device)
    critic = build_critic(
        exp.critic, exp.env_info.critic_obs_dim, num_envs=exp.num_envs, device=device
    )
    raw = exp.algo_cfg.get("aux_specs")
    aux_specs = None if raw is None else [AuxLossConfig(**entry) for entry in raw]
    return FoveatedPPO.setup(
        exp=exp, policy=policy, buffer=buffer, critic=critic, aux_spec=aux_specs, dist_ctx=dist_ctx
    )


def assemble_foveated_rollout_policy(
    *, exp: Any, dist_ctx: DistributedContext | None = None, **kw: Any
) -> GazeTeacherRolloutPolicy:
    """Build the rollout policy alone, for a host that collects in another process.

    Args:
        exp: The run config, with its env info resolved.
        dist_ctx: The collecting process's distributed context.
        **kw: The remaining arguments of PPO's rollout-policy assembler.
    """
    stock = assemble_ppo_rollout_policy(exp=exp, dist_ctx=dist_ctx, **kw)
    return gaze_teacher_rollout_policy(
        stock,
        policy=stock.policy,
        critic=stock.critic,
        vision_obs_keys=list(exp.algo_cfg["vision_obs_keys"] or []),
    )
