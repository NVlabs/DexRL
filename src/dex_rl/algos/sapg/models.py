"""Coefficient-conditioned SAPG blocks composed with the shared policy and action head."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from torch import Tensor

from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.nn.blocks.action_heads.gaussian import GaussianActionHeadBlock
from dex_rl.nn.blocks.encoders.base import EncoderBlock
from dex_rl.nn.blocks.fusion.base import FusionBlock
from neural_blocks import Block, BlockConfig, StatefulBlock, register_block
from neural_blocks.core.spec import bus_keys


@dataclass
class SapgSliceConfig(BlockConfig):
    """``x[..., start:stop]`` on the last dimension; ``stop: null`` slices to the end, negative
    indices count from the end."""

    start: int
    stop: Optional[int] = field(default=None, kw_only=True)


@register_block
class SapgSliceBlock(FusionBlock):
    """A column range of a bus tensor as its own bus tensor: SAPG's coefficient slice, the
    privileged critic's task one-hot / goal slice (the FiLM path), any fixed sub-vector."""

    config_cls = SapgSliceConfig

    def __init__(self, cfg: SapgSliceConfig) -> None:
        super().__init__(cfg)
        # list wiring (SAPG's ``outputs: [features]``) takes the bare tensor, dict wiring
        # (``outputs: {embedding: <key>}``, the FusionBlock convention) the keyed form
        self._dict_output = isinstance(cfg.outputs, dict)

    def _forward_impl(self, x: Tensor):
        out = x[..., self.cfg.start : self.cfg.stop]
        return {"embedding": out} if self._dict_output else out


@dataclass
class SapgCoefficientEmbeddingConfig(BlockConfig):
    num_blocks: int
    embedding_dim: int


@register_block
class SapgCoefficientEmbeddingBlock(EncoderBlock):
    config_cls = SapgCoefficientEmbeddingConfig

    def __init__(self, cfg: SapgCoefficientEmbeddingConfig) -> None:
        super().__init__(cfg)
        self.table = torch.nn.Embedding(cfg.num_blocks, cfg.embedding_dim)

    def _forward_impl(self, coefficient: Tensor) -> dict[str, Tensor]:
        value = self.table(coefficient)
        return {"embedding": value.reshape(*coefficient.shape[:-1], self.cfg.embedding_dim)}


@dataclass
class SapgCoefficientLogStdConfig(BlockConfig):
    num_blocks: int
    action_dim: int
    log_std_init: float


@register_block
class SapgCoefficientLogStdBlock(EncoderBlock):
    """Select a learned diagonal log-standard-deviation row by coefficient ID."""

    config_cls = SapgCoefficientLogStdConfig

    def __init__(self, cfg: SapgCoefficientLogStdConfig) -> None:
        super().__init__(cfg)
        if not isinstance(cfg.outputs, dict) or "log_std" not in cfg.outputs:
            raise ValueError(
                "Coefficient log-std blocks require an explicit outputs.log_std connection"
            )
        if isinstance(cfg.log_std_init, bool) or not math.isfinite(cfg.log_std_init):
            raise ValueError("Coefficient log_std_init must be finite")
        self.table = torch.nn.Embedding(cfg.num_blocks, cfg.action_dim)
        torch.nn.init.constant_(self.table.weight, cfg.log_std_init)

    def _forward_impl(self, coefficient: Tensor) -> dict[str, Tensor]:
        value = self.table(coefficient)
        return {"log_std": value.reshape(*coefficient.shape[:-1], self.cfg.action_dim)}


def validate_sapg_policy(policy: ComposedPolicy) -> None:
    """Validate the shared recurrent trunk, conditioning input, and Gaussian head."""
    head = policy.action_head
    if not isinstance(head, GaussianActionHeadBlock) or head.cfg.sigma_mode != "external_diagonal":
        raise ValueError("SAPG requires a Gaussian head with externally conditioned log_std")
    if head.cfg.squash != "none" or head.cfg.mean_activation != "none":
        raise ValueError("SAPG requires an unsquashed Gaussian without mean activation")
    stateful = []
    producers = []
    scale_key = head.distribution_context_keys[0]
    for block in policy.blocks.values():
        if not isinstance(block, Block):
            raise TypeError("SAPG graphs must contain neural-network blocks")
        if isinstance(block, StatefulBlock):
            stateful.append(block)
        if scale_key in bus_keys(block.outputs):
            producers.append(block)
    if len(stateful) != 1 or set(policy.rnn_components()) != {"actor"}:
        raise ValueError("SAPG policy requires one shared recurrent actor/value trunk")
    if len(producers) != 1 or not isinstance(producers[0], SapgCoefficientLogStdBlock):
        raise ValueError("SAPG log_std must come from one coefficient table")
    scale = producers[0]
    if scale.cfg.inputs != {"coefficient": "sapg_coefficient"}:
        raise ValueError("SAPG scale lookup must read sapg_coefficient")
    if policy.obs_specs["sapg_coefficient"].dtype != "int64":
        raise ValueError("SAPG conditioning must be an integer block ID")


def build_sapg_policy(policy_cfg: dict[str, Any], *, num_envs: int) -> ComposedPolicy:
    """Construct a policy using the canonical integer conditioning layout.

    Args:
        policy_cfg: Resolved graph and observation configuration.
        num_envs: Number of parallel recurrent states and packing-buffer rows.

    Returns:
        The shared composed policy with validated SAPG wiring.
    """
    policy = SapgPlaybackPolicy(copy.deepcopy(policy_cfg), num_envs=num_envs)
    validate_sapg_policy(policy)
    return policy


SapgPolicy = build_sapg_policy


class SapgPlaybackPolicy(ComposedPolicy):
    """Supply the exploit block for inference; observations are packed by the host."""

    def inference_inputs(self, obs):
        """Supply the fixed exploit ID at an inference boundary."""
        if "sapg_coefficient" not in obs:
            table = next(
                block.table
                for block in self.blocks.values()
                if isinstance(block, SapgCoefficientLogStdBlock)
            )
            x = obs["obs"]
            obs = {
                **obs,
                "sapg_coefficient": torch.full(
                    (*x.shape[:-1], 1),
                    table.num_embeddings - 1,
                    dtype=torch.int64,
                    device=x.device,
                ),
            }
        return obs

    def predict(self, obs):
        return super().predict(self.inference_inputs(obs))
