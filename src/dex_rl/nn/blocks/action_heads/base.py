"""Base class for all action-head Blocks."""
from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from typing import Dict, List

import torch
from torch import Tensor

from dex_rl.core.types import TensorSpec
from dex_rl.nn.blocks.heads.base import HeadBlock


class ActionHeadBlock(HeadBlock):
    """Distribution-agnostic contract for action heads.

    Concrete subclasses must implement the four distribution methods.
    ``ComposedPolicy.action_head`` uses ``isinstance(m, ActionHeadBlock)``
    to locate the head in the graph.
    """

    _forward_impl: Callable[..., dict[str, Tensor]]
    _predict_impl: Callable[..., dict[str, Tensor]]

    pg_action_key: str = "action"
    pg_action_specs: List[TensorSpec] = []

    @property
    def action_chunk_size(self) -> int:
        """Number of control-step actions produced by one policy inference."""
        return 1

    @property
    @abstractmethod
    def dist_param_specs(self) -> List[TensorSpec]:
        """Bus-slot specs for the distribution params this head writes."""

    @abstractmethod
    def distribution(self, emb: Tensor) -> torch.distributions.Distribution:
        """Build the distribution from an embedding tensor."""

    @property
    def distribution_context_keys(self) -> tuple[str, ...]:
        """Additional graph outputs required to reconstruct a distribution."""
        return ()

    def distribution_from_context(
        self, emb: Tensor, context: dict[str, Tensor]
    ) -> torch.distributions.Distribution:
        """Build from an embedding and any explicitly routed conditioning inputs."""
        return self.distribution(emb)

    @abstractmethod
    def distribution_from_params(
        self, params: Dict[str, Tensor],
    ) -> torch.distributions.Distribution:
        """Rebuild a distribution from stored param tensors."""

    @abstractmethod
    def params_from_distribution(
        self, dist: torch.distributions.Distribution,
    ) -> Dict[str, Tensor]:
        """Extract param tensors from a distribution object."""

    def action_statistics_from_params(
        self,
        params: Dict[str, Tensor],
        action: Tensor,
        action_valid_mask: Tensor,
    ) -> Dict[str, Tensor]:
        """Score only the executed prefix of a predicted action chunk."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support partially executed action chunks."
        )

    def action_log_prob_from_params(
        self,
        params: Dict[str, Tensor],
        action: Tensor,
        action_valid_mask: Tensor,
    ) -> Tensor:
        """Score an executed prefix without requiring other distribution statistics.

        Heads may specialize this for collection; the default preserves custom
        heads implementing the existing statistics interface.
        """
        return self.action_statistics_from_params(params, action, action_valid_mask)["log_prob"]

    def kl_from_params(
        self,
        reference_params: Dict[str, Tensor],
        current_params: Dict[str, Tensor],
        action_valid_mask: Tensor,
    ) -> Tensor:
        """Return per-sample KL over only executed chunk actions."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support partially executed action chunks."
        )
