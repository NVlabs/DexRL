"""ComposedPolicy — RL policy wrapping a neural_blocks BlockGraph.

Has a BlockGraph (not is-a) so the policy inheritance hierarchy stays
clean: ComposedPolicy(Policy) rather than ComposedPolicy(Policy, BlockGraph).

RL-specific concerns layered on top of the graph:
  - Obs normalization (normalize_obs, obs_normalizer)            [from Policy]
  - Role-aware RNN state management (rnn_components, get/set_hidden_states)
  - Action-head / encoder caching (action_head, dist_param_keys)
  - Graph validation (block type ordering, encoder tracing)

Entry points:
  forward(bus) -> bus   — training path: normalizes obs, runs graph.forward
  predict(obs) -> bus   — rollout path:  normalizes obs, runs graph.predict
  reset(dones)          — zero RNN state for finished envs
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

from torch import Tensor

from dex_rl.core.policy import Policy, PolicyState
from dex_rl.core.roles import one_block
from dex_rl.core.types import VALUE_KEY, TensorSpec, rnn_state_key
from dex_rl.nn import blocks  # noqa: F401  — trigger block registration
from dex_rl.nn.blocks.action_heads.base import ActionHeadBlock
from dex_rl.nn.blocks.heads.base import HeadBlock
from dex_rl.utils.bus_shapes import infer_predict_bus_specs
from dex_rl.utils.running_norm import RunningNormDict
from dex_rl.utils.weight_init import DEFAULT_WEIGHT_INIT, apply_weight_init, validate_weight_init
from neural_blocks import BlockGraph, BlockGraphConfig
from neural_blocks.core.block import Block as NNBlock
from neural_blocks.core.block import StatefulBlock, bus_keys


class ComposedPolicy(Policy):
    """RL policy wrapping a :class:`BlockGraph`.

    ``self._graph`` is the underlying BlockGraph. All state lifecycle
    (get/set/reset/detach) delegates to it. ``self.blocks`` is a property
    alias for ``self._graph.blocks``.
    """

    def __init__(
        self,
        policy_cfg: Dict[str, Any],
        *,
        num_envs: Optional[int] = None,
    ) -> None:
        """Build the graph from ``policy_cfg["graph"]``, validate it and bind the obs contract.

        Zeroes biases, applies ``policy.weight_init`` (written back so the saved run
        config records it), and requires ``obs_specs`` — the declared input shapes and
        dtypes that ``predict_bus_specs`` and the one-time bus check derive from.
        ``num_envs`` sizes lazily initialised recurrent state.
        """
        super().__init__()
        self._graph = BlockGraph.from_config(
            BlockGraphConfig.from_dict(policy_cfg["graph"], verbose=False)
        )
        self._validate_graph()
        self._num_envs: Optional[int] = num_envs
        self._zero_biases()
        # ``policy.weight_init`` (see dex_rl.utils.weight_init); written back so the
        # saved run config records the effective value.
        policy_cfg.setdefault("weight_init", DEFAULT_WEIGHT_INIT)
        apply_weight_init(self._graph, validate_weight_init(
            policy_cfg["weight_init"], where="policy.weight_init"))

        # obs_specs is required — declares input tensor shapes and dtypes.
        if "obs_specs" not in policy_cfg:
            raise ValueError(
                "policy config must include 'obs_specs' declaring the observation "
                "tensor(s). Example:\n"
                "  obs_specs:\n"
                "    obs: {shape: [42], dtype: float32}"
            )
        self.obs_specs: Dict[str, TensorSpec] = {
            k: TensorSpec(k, tuple(v["shape"]), dtype=v.get("dtype", "float32"))
            for k, v in policy_cfg["obs_specs"].items()
        }
        self.obs_keys = list(self.obs_specs.keys())
        self._bus_validated = False  # obs-key check runs once (keys are fixed)
        # An input read as the env wrote it is the observation itself: behind a block that
        # copies it to another bus key, ``set_obs_normalizer`` would not see the key the
        # normalizer tracks.
        for key, reader in self._unnormalized_inputs.items():
            if key not in self.obs_specs:
                raise ValueError(
                    f"{reader} as the env wrote it, so it must be wired to an observation "
                    f"(obs_specs: {sorted(self.obs_specs)}), not to the bus key {key!r}")

        head = self.action_head
        if head is not None and isinstance(head.predict_outputs, dict):
            sampled_key = head.predict_outputs.get("per_control_log_prob")
            if sampled_key is not None:
                if sampled_key in self.obs_specs:
                    raise ValueError(
                        f"per_control_log_prob output collides with input {sampled_key!r}"
                    )
                for name, block in self.blocks.items():
                    if block is head:
                        policy_cfg["graph"][name]["predict_outputs"] = dict(head.predict_outputs)
                    elif sampled_key in bus_keys(block.predict_outputs):
                        raise ValueError(
                            f"per_control_log_prob output collides with block {name!r}: {sampled_key!r}"
                        )

        self.predict_bus_specs = infer_predict_bus_specs(self._graph, self.obs_specs)

    # ------------------------------------------------------------------
    # BlockGraph delegation
    # ------------------------------------------------------------------

    @property
    def blocks(self):
        """The graph's ``nn.ModuleDict`` of blocks (iterate ``.values()``)."""
        return self._graph.blocks

    def configure_auxiliary_predictions(
        self, prediction_keys: tuple[str, ...], chunk_size: int
    ) -> None:
        """Validate declared auxiliary events without changing their producers."""
        for key in prediction_keys:
            if key not in self.predict_bus_specs:
                raise ValueError(
                    f"aux_spec prediction_key {key!r} not found in policy predict_bus_specs"
                )
            one_block(self.blocks, key, owner="policy auxiliary prediction")
            shape = self.predict_bus_specs[key].shape
            valid_shape = len(shape) == 1 if chunk_size == 1 else (
                len(shape) == 2 and shape[0] == chunk_size
            )
            if not valid_shape:
                expected = "(D,)" if chunk_size == 1 else f"({chunk_size}, D)"
                raise ValueError(
                    f"Auxiliary prediction {key!r} requires {expected}, got {shape}"
                )

    @property
    def is_recurrent(self) -> bool:
        """Whether the graph holds any ``StatefulBlock``; selects the sequence training path."""
        return self._graph.is_recurrent

    def get_state(self) -> PolicyState:
        """Snapshot the graph's per-block recurrent state keyed by block name."""
        return self._graph.get_state()

    def set_state(self, state: PolicyState) -> None:
        """Restore a :meth:`get_state` snapshot; non-dict raises, absent block keys are skipped."""
        if not isinstance(state, dict):
            raise TypeError(f"ComposedPolicy state must be a dict, got {type(state).__name__}")
        self._graph.set_state(state)

    def reset_state(self, dones: Tensor) -> None:
        """Zero recurrent state for envs flagged in ``dones`` across every stateful block."""
        self._graph.reset_state(dones)

    def detach_state(self) -> None:
        """Detach recurrent state from autograd between training windows."""
        self._graph.detach_state()

    def clear_state(self) -> None:
        """Drop recurrent state; the next forward re-initialises zeros at its own batch size."""
        self._graph.clear_state()

    # ------------------------------------------------------------------
    # Entry points (thin wrappers — normalization then graph)
    # ------------------------------------------------------------------

    def forward(self, bus: Dict[str, Tensor], *, detach_block: str | None = None) -> Dict[str, Tensor]:
        """Normalize observations and evaluate the training graph.

        Args:
            bus: Training inputs, including the action being scored.
            detach_block: Cut gradients at this block's outputs for this call.
                Shared actor/critic encoders use this to keep the actor head
                inside the DDP forward while training the encoder from Q loss.
        """
        bus = self._build_bus(bus)
        if detach_block is None:
            return self._graph.forward(bus)
        if detach_block not in self._graph.blocks:
            raise ValueError(f"Unknown block to detach: {detach_block!r}")
        # Mirrors BlockGraph.forward until its public API supports a detach boundary.
        for name, block in self._graph.blocks.items():
            outputs = block.forward(bus)
            if name == detach_block:
                outputs = {key: value.detach() for key, value in outputs.items()}
            bus.update(outputs)
        return bus




    def predict(self, obs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Prepares and normalizes obs, then runs the graph predict."""
        return self._graph.predict(self._build_bus(obs))

    def set_obs_normalizer(self, normalizer: RunningNormDict) -> None:
        """Attach the obs normalizer, as :meth:`Policy.set_obs_normalizer` does.

        Raises:
            ValueError: ``normalizer`` tracks an observation key that a block reads as the env
                wrote it (the block's ``unnormalized_inputs``): whitened, the block would
                read another value without a word. The key belongs in
                ``normalization.obs.ignore_keys``.
        """
        for key, reader in self._unnormalized_inputs.items():
            if key in normalizer.norms:
                raise ValueError(
                    f"{reader} from the observation {key!r} as the env wrote it, but the "
                    f"observation normalizer tracks {key!r}: list it in "
                    f"normalization.obs.ignore_keys")
        super().set_obs_normalizer(normalizer)

    # ------------------------------------------------------------------
    # Recurrence
    # ------------------------------------------------------------------

    def reset(self, dones: Tensor) -> None:
        """Zero state for finished envs."""
        self._graph.reset_state(dones)

    def rnn_components(self) -> Dict[str, Callable]:
        """Map role name -> state getter for each recurrent encoder.

        ``"actor"`` is the encoder whose output feeds the action head.
        ``"critic"`` is added only when a distinct encoder feeds the value
        head (actor-critic). Algos use this map to snapshot
        per-component RNN state into the rollout buffer.

        The returned getters lazy-init the block's state on first call
        so callers can read shape information at algo construction time
        (when the block hasn't run a forward yet).
        """
        components: Dict[str, Callable] = {}
        if self._actor_encoder is not None:
            components["actor"] = self._eager_state_getter(self._actor_encoder)
        if self._critic_encoder is not None:
            components["critic"] = self._eager_state_getter(self._critic_encoder)
        return components

    def get_hidden_states(self) -> Optional[Tuple[Tensor, Tensor]]:
        """Hidden state of the StatefulBlock that encodes inputs for the action head."""
        if self._actor_encoder is None:
            return None
        return self._eager_state_getter(self._actor_encoder)()

    def set_hidden_states(self, h: Tensor, c: Tensor) -> None:
        """Restore state of the StatefulBlock that encodes inputs for the action head."""
        if self._actor_encoder is not None:
            self._actor_encoder.set_state((h, c))

    def get_critic_hidden_states(self) -> Optional[Tuple[Tensor, Tensor]]:
        """Hidden state of the value head's encoder, or ``None`` when shared."""
        if self._critic_encoder is None:
            return None
        return self._eager_state_getter(self._critic_encoder)()

    def set_critic_hidden_states(self, h: Tensor, c: Tensor) -> None:
        """Restore state of the value head's encoder (only when distinct)."""
        if self._critic_encoder is not None:
            self._critic_encoder.set_state((h, c))

    def load_rnn_state(self, state: Dict[str, Tensor]) -> None:
        """Load per-window ``_rnn_{actor,critic}_{i}`` initials into the encoders.

        Iterates each recurrent encoder with the arity actually stored (LSTM 2,
        GRU 1), so the algorithm needs no key or arity knowledge. The batch-first
        ``(B, layers, U)`` → cuDNN ``(layers, B, U)`` permute is this policy's own
        layout concern. With ``layers == 1`` the permute is already contiguous, so
        the state may ALIAS the batch tensor — safe under grad (the block clones
        its state update), but no_grad callers must clone the batch's ``_rnn_*``
        entries first (see PPO's target pre-pass / target seeding), and no caller
        may ``reset`` between seeding and the forward: ``LSTMEncoderBlock.reset_state``
        writes in place whatever the grad mode, so it would zero the snapshot."""
        encoders: Dict[str, StatefulBlock] = {}
        if self._actor_encoder is not None:
            encoders["actor"] = self._actor_encoder
        if self._critic_encoder is not None:
            encoders["critic"] = self._critic_encoder
        for name, block in encoders.items():
            loaded, i = [], 0
            while (t := state.get(rnn_state_key(name, i))) is not None:
                loaded.append(t.permute(1, 0, 2).contiguous())
                i += 1
            if loaded:
                block.set_state(tuple(loaded))

    # ------------------------------------------------------------------
    # Action head / distribution param inspection
    # ------------------------------------------------------------------

    @property
    def action_head(self) -> Optional[ActionHeadBlock]:
        """First :class:`ActionHeadBlock` in the graph, or ``None``."""
        return self._action_head

    @property
    def action_emb_key(self) -> Optional[str]:
        """Bus key feeding the action head's embedding input, from the head's
        declared ``inputs['emb']`` routing — the same single source
        :meth:`_resolve_encoder` reads. ``None`` when there is no action head.
        Raises if a head is present but declares no ``emb`` input (a real
        mis-wiring — the head cannot receive its embedding)."""
        head = self._action_head
        if head is None:
            return None
        inputs = head.cfg.inputs or {}
        if "emb" not in inputs:
            raise ValueError(
                f"action head {type(head).__name__} declares no 'emb' input; "
                f"cannot resolve the actor-embedding bus key. Add inputs.emb to "
                f"the head config.")
        return inputs["emb"]

    def dist_param_keys(self) -> Tuple[str, ...]:
        """Bus keys for the action-head's distribution params."""
        head = self.action_head
        if head is None:
            return ()
        return tuple(s.name for s in head.dist_param_specs)

    def env_stated_values(self) -> Dict[str, Tuple[int, str]]:
        """What an env's first info must state for this policy to read its observations:
        each aux key with the int64 value a block holds for it and a phrase naming that
        block (class attr ``env_stated_buffers`` = aux key -> buffer name). The rollout
        policy checks the env's first info against them and keeps the keys out of the
        buffer. Used by InstructionTokensBlock for the digest of the vocabulary its rows
        are. Fixed once the graph is built: resolved in :meth:`_validate_graph`."""
        return self._env_stated

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_graph(self) -> None:
        """Validate block types and ordering; cache all per-block lookups."""
        seen_head = False
        # These four are convenience refs to blocks already owned by
        # self._graph.blocks. Bind via object.__setattr__ so nn.Module does NOT
        # register them as a second child path: double-registration emits every
        # weight twice in named_parameters(), which for the shared cuDNN LSTM
        # flat-weight storage breaks CUDA-IPC aliasing on torch<2.6 (the one
        # storage gets opened once per duplicate name → split mapping).
        object.__setattr__(self, "_action_head", None)
        object.__setattr__(self, "_value_head", None)
        _emb_producer: Dict[str, StatefulBlock] = {}

        for block in self.blocks.values():
            if not isinstance(block, NNBlock):
                raise TypeError(
                    f"Block {block!r} is not a neural_blocks.Block subclass."
                )
            is_head = isinstance(block, HeadBlock)
            if seen_head and not is_head:
                raise ValueError(
                    f"Non-head block {block!r} appears after a head block. "
                    f"All heads must come last in the graph."
                )
            seen_head = seen_head or is_head
            if self._action_head is None and isinstance(block, ActionHeadBlock):
                object.__setattr__(self, "_action_head", block)
            if isinstance(block, StatefulBlock):
                outputs = block.cfg.outputs or {}
                bus_keys = outputs.values() if isinstance(outputs, dict) else outputs
                for bus_key in bus_keys:
                    _emb_producer[bus_key] = block
        # The value head is whatever block declares the ``value`` bus key (PPO's value loss reads
        # it there); it is resolved only to find the critic encoder, so a graph without one (an
        # off-policy actor) is legal, and two writers are refused by name.
        value_head = one_block(self.blocks, VALUE_KEY, owner=type(self).__name__, optional=True)
        object.__setattr__(self, "_value_head", None if value_head is None else value_head[1])

        # The bus keys a block must be handed as the env wrote them: what its
        # ``unnormalized_inputs`` (input NAMES, opt-in) are wired to,
        # in training and at rollout. ``set_obs_normalizer`` refuses a normalizer of one.
        unnormalized: Dict[str, str] = {}
        for name, block in self.blocks.items():
            for port in getattr(block, "unnormalized_inputs", ()):
                reader = f"policy block {name!r} ({type(block).__name__}) reads its {port!r} input"
                for spec in (block.inputs, block.predict_inputs):
                    if not isinstance(spec, dict) or port not in spec:
                        raise ValueError(
                            f"{reader} as the env wrote it, so its inputs and predict_inputs "
                            f"must be mappings naming {port!r}; declared: {spec!r}")
                    unnormalized[spec[port]] = reader
        object.__setattr__(self, "_unnormalized_inputs", unnormalized)
        # What an env's first info must state for the policy to read its observations: an aux
        # key with the int64 a block holds for it (the block's ``env_stated_buffers``, aux key
        # -> buffer name, opt-in) and a phrase naming that block.
        env_stated: Dict[str, Tuple[int, str]] = {}
        for name, block in self.blocks.items():
            for key, buffer in getattr(block, "env_stated_buffers", {}).items():
                holder = f"policy block {name!r} ({type(block).__name__}) holds as {buffer!r}"
                if key in env_stated:
                    raise ValueError(
                        f"{holder} what the env states as {key!r}, and "
                        f"{env_stated[key][1]} the same; at most one block may")
                env_stated[key] = (int(getattr(block, buffer)), holder)
        object.__setattr__(self, "_env_stated", env_stated)

        object.__setattr__(self, "_actor_encoder",
                           self._resolve_encoder(self._action_head, _emb_producer))
        _critic_enc = self._resolve_encoder(self._value_head, _emb_producer)
        object.__setattr__(self, "_critic_encoder",
                           None if _critic_enc is self._actor_encoder else _critic_enc)

    @staticmethod
    def _resolve_encoder(head_block, emb_producer: Dict) -> Optional[StatefulBlock]:
        """Stateful block feeding ``head_block``'s ``emb`` input; ``None`` if absent or stateless.

        Reads the head's declared ``inputs['emb']`` wiring, the same single source as
        :attr:`action_emb_key`, so the actor/critic roles follow the config, not a name.
        """
        if head_block is None:
            return None
        emb_bus_key = (head_block.cfg.inputs or {}).get("emb")
        if emb_bus_key is None:
            return None
        return emb_producer.get(emb_bus_key)

    def _build_bus(self, obs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Normalized obs as a fresh bus dict; the ``obs_specs`` key check runs once per instance.

        Keys are fixed at construction, so a missing key can only be a wiring error that
        the first call surfaces as ``KeyError`` naming both key sets.
        """
        if not self._bus_validated:  # one-time; obs_keys are fixed at construction
            missing = [k for k in self.obs_keys if k not in obs]
            if missing:
                raise KeyError(
                    f"ComposedPolicy: obs missing obs_specs keys {missing}; "
                    f"got {sorted(obs)}, declared {self.obs_keys}.")
            self._bus_validated = True
        return dict(self.normalize_obs(obs))

    def _eager_state_getter(self, block: StatefulBlock) -> Callable:
        """Return a callable that yields block's state, lazy-initing on first call."""
        def _get():
            """The block's state, initialised at ``num_envs`` on the parameters' device and
            dtype on the first call."""
            state = block.get_state()
            if state is None and self._num_envs is not None:
                ref = next(self.parameters(), None)
                device = ref.device if ref is not None else "cpu"
                dtype  = ref.dtype  if ref is not None else None
                block.set_state(block.init_state(self._num_envs, device, dtype))
                state = block.get_state()
            return state
        return _get
