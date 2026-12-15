"""Policy — shared base class for all dex-rl policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional

import torch.nn as nn
from torch import Tensor

from dex_rl.core.types import TensorSpec

if TYPE_CHECKING:
    from dex_rl.nn.blocks.action_heads.base import ActionHeadBlock

PolicyState = (
    Tensor | tuple["PolicyState", ...] | list["PolicyState"] | dict[str, "PolicyState"] | None
)


#: Registered names of the normalizer submodules; their state lives under
#: these prefixes in the owner's ``state_dict()``. The obs slot is shared by
#: policies and critics (``Critic`` registers its input normalizer under it,
#: and ``load_critic`` finds the statistics there); the value slot is a
#: policy's alone.
OBS_NORMALIZER_MODULE = "_obs_norm_module"
VALUE_NORMALIZER_MODULE = "_value_norm_module"

class Policy(nn.Module, ABC):
    """Shared base for all RL policies.

    Provides concrete implementations of the plumbing every policy needs:
    obs/value normalizers, recurrent state lifecycle defaults, and bias
    initialization. Concrete policies such as ComposedPolicy inherit
    this and implement their own predict() / forward() logic.
    """

    is_recurrent: bool = False

    # Subclasses must assign these in __init__.
    obs_specs: Dict[str, TensorSpec]
    obs_keys: List[str]
    predict_bus_specs: Dict[str, TensorSpec]

    @property
    def action_spec(self) -> TensorSpec:
        """The per-decision action event; multi-control heads include a chunk axis."""
        return self.predict_bus_specs["action"]

    @property
    @abstractmethod
    def action_head(self) -> ActionHeadBlock | None:
        """Action head module used by dex-rl algorithms."""

    @property
    def action_emb_key(self) -> str | None:
        """Bus key carrying the embedding fed to the action head.

        Algorithms read the actor embedding from the forward output under this
        key (for analytical KL, distillation, …) instead of hardcoding a name.
        Default ``"emb"`` — the conventional key a simple policy emits; policies
        whose routing is config-driven override this (see
        :class:`ComposedPolicy`), and a policy with no actor embedding returns
        ``None``."""
        return "emb"

    @abstractmethod
    def forward(self, bus: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Training path: consume bus dict, return bus dict."""

    @abstractmethod
    def predict(self, bus: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Rollout path: consume bus dict, return bus dict."""




    def dist_param_keys(self) -> tuple[str, ...]:
        """Predict-output keys the rollout record stores as distribution snapshots.

        Policies with stored distribution parameters override this; policies
        that require no snapshots return an empty tuple.
        """
        return ()

    # ------------------------------------------------------------------
    # Normalizers
    # ------------------------------------------------------------------

    @property
    def obs_normalizer(self) -> Optional[nn.Module]:
        """Attached obs normalizer (the ``OBS_NORMALIZER_MODULE`` submodule), or ``None``."""
        return self._modules.get(OBS_NORMALIZER_MODULE)

    def set_obs_normalizer(self, normalizer: nn.Module) -> None:
        """Register ``normalizer`` under ``OBS_NORMALIZER_MODULE`` so its statistics ride the
        policy's ``state_dict`` (checkpoints, DDP broadcast, IPC) at one fixed prefix that
        ``load_critic`` / ``load_policy`` also read.
        """
        self.add_module(OBS_NORMALIZER_MODULE, normalizer)

    @property
    def value_normalizer(self) -> Optional[nn.Module]:
        """Attached value-target normalizer (``VALUE_NORMALIZER_MODULE`` submodule), or ``None``."""
        return self._modules.get(VALUE_NORMALIZER_MODULE)

    def set_value_normalizer(self, normalizer: nn.Module) -> None:
        """Register ``normalizer`` under ``VALUE_NORMALIZER_MODULE``; the rollout side
        denormalizes stored values through it and ``load_policy`` finds it at that prefix.
        """
        self.add_module(VALUE_NORMALIZER_MODULE, normalizer)

    def normalize_obs(self, obs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Apply obs normalizer. Returns obs unchanged if none is attached."""
        if self.obs_normalizer is None:
            return obs
        return self.obs_normalizer(obs)

    def value_statistics_keys(self, state: Mapping[str, Any]) -> list[str]:
        """The keys of ``state`` (this policy's state dict or a checkpoint's) holding the value
        statistics: every key under the pooled value normalizer's prefix, matched on the state
        alone so a donor's pooled statistics are recognized by a target without a normalizer. A
        weights-only initialization leaves these keys out and the ``value_normalizer`` warm-start
        component carries exactly them."""
        prefix = f"{VALUE_NORMALIZER_MODULE}."
        return [key for key in state if key.startswith(prefix)]

    def summary(self) -> str:
        """Architecture summary (named_children walk). Subclasses may override."""
        from dex_rl.utils.logger import policy_summary
        return policy_summary(self)

    # ------------------------------------------------------------------
    # Recurrent state — default no-ops for stateless policies
    # ------------------------------------------------------------------

    def reset(self, dones: Tensor) -> None:
        """Reset recurrent state for terminated envs. Default: no-op."""

    def get_state(self) -> PolicyState:
        """Return recurrent state. Stateless policies return ``None``."""
        return None

    def set_state(self, state: PolicyState) -> None:
        """Restore recurrent state. Stateless policies accept only ``None``."""
        if state is not None:
            raise ValueError("A stateless policy cannot restore recurrent state")

    def rnn_components(self) -> Dict[str, Callable]:
        """Recurrent components keyed by role name. Default: empty (stateless)."""
        return {}

    def get_hidden_states(self):
        """Current hidden states. Returns None for stateless policies."""
        return None

    def set_hidden_states(self, *states: Tensor) -> None:
        """Restore hidden states. Default: no-op."""

    def get_critic_hidden_states(self):
        """Critic hidden states for actor-critic. Returns None when shared."""
        return None

    def set_critic_hidden_states(self, *states: Tensor) -> None:
        """Restore critic hidden states. Default: no-op."""

    def load_rnn_state(self, state: Dict[str, Tensor]) -> None:
        """Load per-window recurrent state into the policy for a BPTT training
        forward — the inverse of the rollout snapshot.

        ``state`` carries the buffer's ``_rnn_{component}_{i}`` entries (env-major,
        the same keys :meth:`rnn_components` declared). The policy owns its key
        scheme, state arity, and layout conversion, so the algorithm stays
        agnostic to the recurrent architecture (LSTM / GRU / SSM / hierarchical).
        Default: no-op (stateless)."""

    # ------------------------------------------------------------------
    # Weight init
    # ------------------------------------------------------------------

    def _zero_biases(self) -> None:
        """Zero all Linear biases (matches rl_games default initialization).

        A Linear may opt out by setting ``preserve_bias = True`` — e.g. an
        action head's ``sigma_layer`` whose bias encodes ``log_std_init``.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear) and m.bias is not None:
                if getattr(m, "preserve_bias", False):
                    continue
                nn.init.zeros_(m.bias)
