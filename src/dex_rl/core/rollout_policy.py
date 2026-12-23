"""Rollout policy — wraps a policy for data collection.

The collector calls ``rollout_policy.act(obs)`` and gets a ``RolloutRecord``
with everything needed for the buffer write.

The policy itself handles obs normalization (normalizer is a model sub-module).
This wrapper adds: value denormalization, RNN state management, and packing
results into a RolloutRecord.

Decouples rollout from training. In single-process mode, PPO creates one
internally. In dex_scale distributed mode, the rollout worker creates one
independently.

Network-sharing contract (single-process and dex_scale IPC)
-----------------------------------------------------------

Two methods define what a rollout policy owns:

- :meth:`networks_for_sharing` — modules that are IPC-aliased to the
  learner (keys: ``model``, ``central_value_net``; configurable per algo
  via ``algo_cfg.share_networks``). Must match keys returned by
  :meth:`Algorithm.networks_for_sharing` on the learner.
- :meth:`networks` — superset including any rollout-only modules
  (e.g. DAgger's frozen teacher). Used for memory accounting and
  shutdown cleanup; never IPC-aliased.

To make a module rollout-only:

1. Construct it in the ``RolloutPolicy`` subclass (NOT in
   ``Algorithm.__init__``).
2. Override :meth:`networks` to include it.
3. Do NOT add it to :meth:`networks_for_sharing` (rollout or learner).

There is no flag — the structural absence from both ``networks_for_sharing``
methods is the contract.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Protocol, Tuple

import torch
from torch import Tensor

from dex_rl.core.policy import Policy
from dex_rl.core.types import CRITIC_OBS_KEY, RolloutRecord, is_rnn_state_key, rnn_state_key

if TYPE_CHECKING:
    from dex_rl.models.critics.critic import Critic
    from dex_rl.models.critics.q_critic import QCritic


from dex_rl.core.reward_statistics import RewardStatisticsCollector


class ObsTransform(Protocol):
    """The obs transform a :class:`RolloutPolicy` applies before the policy acts.

    Called with the obs dict and the step's depth masks (``None`` when the env emitted
    none); returns the obs dict the policy consumes. ``reset`` clears per-env state for
    finished environments (per-episode augmentation draws).
    """

    def __call__(self, obs: Dict[str, Tensor], masks: Optional[Dict[str, Tensor]] = None) -> Dict[str, Tensor]: ...

    def reset(self, dones: Tensor) -> None: ...


def check_env_stated(
    env_stated: Mapping[str, Tuple[int, str]], info: Optional[Dict[str, Any]]
) -> None:
    """Refuse an env whose info does not state what a policy's blocks hold.

    Args:
        env_stated: The policy's ``env_stated_values``: aux key -> the int64 a block holds
            for it and a phrase naming that block.
        info: The env's info, whose ``aux_info`` states each key as int64 (num_envs, 1).

    Raises:
        ValueError: ``info`` is None or lacks a key, a value is not int64 (num_envs, 1), or
            some env's is not the block's.
    """
    for key, (held, holder) in env_stated.items():
        if info is None:
            raise ValueError(
                f"the policy was handed no info to read {key} from: the env's first info "
                f"must state what {holder}"
            )
        aux = info.get("aux_info", {})
        if key not in aux:
            raise ValueError(
                f"the env's info carries no {key}, which must state what {holder}: its "
                f"aux_info has {sorted(aux)}"
            )
        stated = aux[key]
        if stated.dtype != torch.int64 or stated.ndim != 2 or stated.shape[1] != 1:
            raise ValueError(
                f"the env's {key} is {stated.dtype} {tuple(stated.shape)}, not torch.int64 "
                "(num_envs, 1); a float does not carry an int64's 63 bits"
            )
        # Every env's row: each env's observations index what its own row states.
        differing = stated[stated != held]
        if differing.numel():
            raise ValueError(
                f"the env's {key} is {int(differing[0])}, not the {held} that {holder}, in "
                f"{differing.numel()} of {stated.shape[0]} envs: the env and the policy were "
                "built for different ones"
            )


class RolloutPolicy:
    """Wraps a policy for rollout data collection.

    The policy handles obs normalization internally (normalizer is a sub-module).
    This wrapper adds value denormalization and RNN state management.

    Args:
        policy:           The underlying policy (with normalizers as sub-modules).
        critic:      Optional critic for value estimation.
        critic_obs_keys:  Raw env obs keys the collector should assemble into
                          ``critic_obs`` when there is no critic to
                          take them from — an off-policy Q network reading
                          privileged state needs the same slice a
                          :class:`Critic` would.
        q_critic:         Off-policy Q ensemble whose recurrent state must be
                          advanced during rollout (``critic_state_init: stored``
                          only). Its state is snapshotted alongside the actor's;
                          the wrapper does not own it for IPC — the learner does.
        obs_transform:    Optional :class:`ObsTransform` applied to every obs dict
                          before the policy sees it (image augmentation on the
                          vision lanes). The transform receives the depth masks
                          this wrapper stashes from ``info["aux_info"]`` in
                          :meth:`observe_step`; those ``mask_*`` keys are consumed
                          here and never written to the buffer.
    """

    # Optional collector-local return tracking. Never shared as policy weights.
    reward_statistics: RewardStatisticsCollector | None = None
    decision_horizon: int | None = None
    decision_seq_length: int | None = None
    decision_snapshot_stride: int | None = None

    def __init__(
        self,
        policy: Policy,
        critic: Optional[Critic] = None,
        critic_obs_keys: Optional[list[str]] = None,
        q_critic: Optional["QCritic"] = None,
        obs_transform: Optional["ObsTransform"] = None,
        discount: float | None = None,
        aux_target_shapes: dict[str, tuple[int, ...]] | None = None,
    ) -> None:
        """Bind the actor plus its optional value critic or Q critic, and collect the RNN
        components whose state is snapshotted at window boundaries.

        ``critic_obs`` is emitted iff a critic is present or ``critic_obs_keys`` is declared,
        so a consumer either owns a critic or named the keys. Q-critic components join the
        snapshot set only when ``q_critic`` is passed (``critic_state_init: stored``).

        ``discount`` declares the algorithm's control-step discount for external
        collection hosts. Hosts must store decision inputs before advancing
        mutable environment buffers. ``aux_target_shapes`` declares future labels.
        """
        self.policy: Policy = policy
        self._per_control_log_prob_key: str | None = None
        head = policy.action_head
        if q_critic is not None and head is not None and head.action_chunk_size != 1:
            raise ValueError("Off-policy rollout state only supports action_chunk_size=1.")
        if head is not None and head.action_chunk_size > 1:
            # Heads own this optional wiring: diagonal Gaussians require and
            # declare sampled terms; full covariance instead rescores prefixes.
            if isinstance(head.predict_outputs, dict):
                self._per_control_log_prob_key = head.predict_outputs.get("per_control_log_prob")
            key = self._per_control_log_prob_key
            if key is not None and (
                key in {CRITIC_OBS_KEY, "action_valid_mask"} or is_rnn_state_key(key)
            ):
                raise ValueError(f"per_control_log_prob output collides with rollout field {key!r}")
        self.discount = discount
        self.aux_target_shapes = dict(aux_target_shapes or {})
        self.critic: Optional[Critic] = critic
        self.q_critic: Optional["QCritic"] = q_critic
        self._critic_obs_keys = critic_obs_keys
        # Whether ``critic_obs`` belongs in the rollout record. Structural: a
        # consumer either owns a critic or declared the keys.
        self._emit_critic_obs = critic is not None or bool(critic_obs_keys)
        # What the env's first info must state for the policy to read its observations (aux
        # key -> the int64 a block holds for it and a phrase naming that block), checked once
        # in ``observe_step``; empty for a policy whose blocks ask for none.
        # Non-composed policies and test doubles may omit this optional declaration.
        env_stated_values = getattr(policy, "env_stated_values", None)
        self._env_stated: Dict[str, Tuple[int, str]] = (
            dict(env_stated_values()) if callable(env_stated_values) else {}
        )
        self._env_stated_checked = False
        # Pre-allocated RNN snapshot buffers keyed by rnn_state_key(name, i).
        # Filled by ``snapshot_rnn_state()`` at BPTT window boundaries —
        # zero-alloc steady state after first call. Layout is env-major
        # ``(N, *per_env)`` to match the dex_scale buffer's storage.
        self._rnn_snapshots: Dict[str, Tensor] = {}
        self._last_obs: Dict[str, Tensor] = {}
        self._obs_transform = obs_transform
        self._last_masks: Optional[Dict[str, Tensor]] = None

        # Collect RNN components: {name: get_states_fn}. The Q critics register
        # theirs (``qcritic{c}``) only under ``critic_state_init: stored``, where
        # a q_critic is passed; the snapshot machinery then treats them exactly
        # like the actor's.
        self._rnn_components = dict(policy.rnn_components())
        if critic is not None:
            self._rnn_components["priv"] = critic.get_hidden_states
        if q_critic is not None:
            self._rnn_components.update(q_critic.rnn_components())

    @property
    def value_normalizer(self):
        """The wrapped policy's value normalizer, through which the record's value is
        denormalized.
        """
        return self.policy.value_normalizer

    @property
    def action_chunk_size(self) -> int:
        """Number of control-step actions emitted by one policy call."""
        head = self.policy.action_head
        if head is None:
            return 1
        return head.action_chunk_size

    # ------------------------------------------------------------------
    # IPC / weight sharing
    # ------------------------------------------------------------------

    def networks_for_sharing(self) -> Dict[str, torch.nn.Module]:
        """Auxiliary networks (beyond the main policy) the rollout host
        should sync from the learner via IPC.

        Mirrors :meth:`Algorithm.networks_for_sharing`. The main policy
        flows through a separate channel, so this returns only *extras* —
        a critic when present. ``{}`` for vanilla policies.

        Returns the critic's bare ``BlockGraph`` (``critic.graph``),
        not the :class:`Critic` wrapper — both IPC and the
        learner-side :meth:`Algorithm.networks_for_sharing` surface the
        same bare module under ``central_value_net``.
        """
        nets: Dict[str, torch.nn.Module] = {}
        if self.critic is not None:
            nets["central_value_net"] = self.critic.graph
        return nets

    def networks(self) -> Dict[str, torch.nn.Module]:
        """All bare nets this rollout policy owns (superset of
        networks_for_sharing). Values are ``nn.Module``s — the critic is
        its bare ``graph``, not the wrapper — so consumers can walk
        ``.parameters()`` / ``.state_dict()``."""
        nets: Dict[str, torch.nn.Module] = {"policy": self.policy}
        if self.critic is not None:
            # "priv_critic" is the network's IPC / sharing name, read by dex_scale;
            # it survives the critic rename as a cross-process contract.
            nets["priv_critic"] = self.critic.graph
        return nets

    # ------------------------------------------------------------------
    # Rollout inference
    # ------------------------------------------------------------------

    def act(self, obs: Dict[str, Tensor],
            critic_obs: Optional[Tensor] = None) -> RolloutRecord:
        """Sample an action and pack a record with borrowed observation inputs.

        ``critic_obs`` is required when a critic consumes it. The record retains
        that tensor without copying; collectors must persist consumed inputs
        before stepping the environment or otherwise mutating its observations.
        """
        obs = self.transform_obs(obs)
        self._last_obs = obs
        # Hosts reset state in place after inference; inference tensors cannot
        # be mutated outside inference_mode, so recurrent policies use no_grad.
        _ctx = torch.no_grad if self.policy.is_recurrent else torch.inference_mode
        with _ctx():
            bus = self.policy.predict(obs)
            action   = bus["action"]
            log_prob = bus["log_prob"]
            # An actor whose value lives in separate Q critics (SAC / TD3)
            # produces no value at all; the record carries None rather than a
            # placeholder the buffer would have to store.
            value    = bus["value"] if "value" in bus else None
            if value is not None and self.value_normalizer is not None:
                value = self.value_normalizer.denormalize(value.unsqueeze(-1)).squeeze(-1)

        # Advance the Q critics' recurrent state one tick (``critic_state_init:
        # stored``). It runs *after* the action is drawn but before the next
        # ``snapshot_rnn_state`` — so the collector's next boundary snapshot
        # reflects this step — and reads the critic's own observations: the
        # policy obs, plus ``critic_obs`` for a critic.
        if self.q_critic is not None:
            critic_obs_input = dict(obs)
            if critic_obs is not None:
                critic_obs_input["critic_obs"] = critic_obs
            self.q_critic.advance_rollout_state(critic_obs_input, action)

        extras: Dict[str, Tensor] = dict(self._rnn_snapshots)
        if self._per_control_log_prob_key is not None:
            extras[self._per_control_log_prob_key] = bus[self._per_control_log_prob_key]
        # Distribution params keyed by the action head's bus-output names.
        for key in self.policy.dist_param_keys():
            if key in bus and bus[key].dim() > 0:
                extras[key] = bus[key]

        # Asymmetric critic: critic overrides per-step value.
        if self.critic is not None:
            if critic_obs is None:
                raise ValueError(
                    "RolloutPolicy.act: a critic is configured but "
                    "critic_obs was not provided. Caller must pass "
                    "critic_obs from the env wrapper. None would silently "
                    "let the policy-head value mask the critic.")
            with _ctx():
                value = self.critic.estimate(
                    critic_obs, self.value_normalizer,
                    **({"inputs": obs} if self.critic.additional_obs_keys else {}),
                )

        if self._emit_critic_obs and critic_obs is None:
            # Same precondition as the critic branch above, for the other
            # Q-critic consumer reading ``critic_obs_keys``. Skipping
            # the write left the buffer's critic_obs all zeros — and nothing
            # downstream noticed; the TD loss trained on them.
            raise ValueError(
                "RolloutPolicy.act: critic_obs_keys is configured (a "
                "critic reads 'critic_obs') but critic_obs was not provided. Caller "
                "must pass critic_obs from the env wrapper; None would silently "
                "store zeros for the critic's privileged observation.")
        if self._emit_critic_obs:
            # Collectors store this consumed input before env.step can mutate it.
            extras[CRITIC_OBS_KEY] = critic_obs

        # ``extra_records`` returns additions; later keys win over the
        # auto-collected dist params (escape hatch for subclasses).
        additions = self.extra_records(obs, extras)
        if (
            self._per_control_log_prob_key is not None
            and self._per_control_log_prob_key in additions
        ):
            raise ValueError(
                "extra_records must not replace the sampled per_control_log_prob output"
            )
        extras.update(additions)
        return RolloutRecord(
            action=action,
            log_prob=log_prob,
            value=value,
            extras=extras,
        )

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    def after_chunk_step(
        self,
        completed_steps: int,
        obs: Dict[str, Tensor],
        critic_obs: Optional[Tensor],
        info: Dict[str, Any],
        done: Tensor,
        valid: Tensor,
        record: RolloutRecord,
    ) -> None:
        """Observe one control step reached while executing a policy chunk."""

    def transform_obs(self, obs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """The obs dict the policy acts on: ``obs_transform`` applied with the masks
        stashed by :meth:`observe_step` (single use: the masks are large ``(N, 1, H, W)``
        GPU tensors), or ``obs`` itself when no transform is set.

        **Override point.** Runs before ``policy.predict`` and the extras hook, on the
        rows and on the boundary frame alike; a subclass that injects keys (the SAPG
        coefficient) overrides it.
        """
        if self._obs_transform is None:
            return obs
        obs = self._obs_transform(obs, masks=self._last_masks)
        self._last_masks = None
        return obs

    def needs_observation_after_step(self, completed_steps: int) -> bool:
        """Whether a control step must return fresh inputs for the next inference."""
        return completed_steps == self.action_chunk_size

    def observation_keys_after_step(self, completed_steps: int) -> tuple[str, ...]:
        """Additional inputs needed before the next student decision."""
        return ()

    def needs_camera_after_step(self, completed_steps: int) -> bool:
        """Whether intermediate inference needs camera capture."""
        return False

    def observe_step(self, info: Optional[Dict[str, Any]]) -> None:
        """Called before every ``act`` with the env info that produced the obs about to
        be acted on: the ``reset()`` info for the first step, the ``step()`` info
        afterwards. Stashes the depth masks from ``info["aux_info"]`` (the keys
        :meth:`is_observed_aux_key` names) for the next :meth:`transform_obs`; a host
        that skips the call for a frame transforms that frame without masks, which a
        background-replacing augmentation refuses. Without an ``obs_transform`` there is
        nothing to stash and the aux dict is not scanned.

        The first info must carry every aux key the policy's blocks ask the env to state
        (``env_stated_values``), as int64 (num_envs, 1), equal to the value the block holds:
        the identity of what the env's observations index, such as an instruction
        vocabulary's digest.
        """
        if self._env_stated and not self._env_stated_checked:
            check_env_stated(self._env_stated, info)
            self._env_stated_checked = True
        if info is None or self._obs_transform is None:
            self._last_masks = None
            return
        aux = info.get("aux_info", {})
        masks = {k: v for k, v in aux.items()
                 if isinstance(v, Tensor) and self.is_observed_aux_key(k)}
        self._last_masks = masks or None

    def is_observed_aux_key(self, name: str) -> bool:
        """Whether ``info["aux_info"][name]`` is consumed by :meth:`observe_step` and
        therefore must NOT be written to the buffer as ``aux_<name>``. Only a policy
        with an ``obs_transform`` consumes the ``mask_*`` keys, that transform's
        foreground masks, never supervision targets; a key the policy's blocks ask the
        env to state is this policy's to check. Every other aux key is the host's to
        store. Collectors split env-side ``aux_info`` with this.
        """
        if name in self._env_stated:
            return True
        return self._obs_transform is not None and "mask" in name

    def extra_records(
        self,
        obs: Dict[str, Tensor],
        extras: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """Return additional named tensors to merge into the rollout's extras.

        **Override point.**  Default returns ``{}``.  Use to emit per-step
        rollout fields beyond the standard action/log_prob/value/dist_params
        — e.g. teacher distribution params (DAgger) or auxiliary targets.

        Any returned key must be backed by a matching :class:`TensorSpec`
        in the algorithm's ``algo_tensor_specs`` so the collector can
        write it into the buffer.

        Args:
            obs:    Current step's observations (post ``transform_obs``).
            extras: Read-only view of the auto-collected extras so far —
                    RNN snapshots and the action head's dist params are
                    already merged.  Returned keys overwrite anything
                    in *extras* by the same name (precedence: subclass
                    wins).
        """
        return {}

    def estimate_value(
        self,
        obs: Dict[str, Tensor],
        critic_obs: Optional[Tensor] = None,
    ) -> Tensor:
        """Horizon-end bootstrap value for GAE, preserving all RNN state.

        Computed rollout-side with the live state (the collector stores it as
        ``terminal_value``); every RNN this touches is rolled back so the
        rollout is unperturbed. critic path rebuilds critic_obs from
        ``obs`` when not given, else the policy value head.

        ``obs`` is the boundary frame already passed through :meth:`transform_obs` by the
        caller: the host observes the final step's info, transforms the frame once, stores
        it as ``terminal_<key>`` and hands that same frame here, so the stored boundary frame
        and the bootstrap agree. This method never transforms. :attr:`last_obs` is the frame
        this estimate consumed.
        """
        self._last_obs = obs
        if self.critic is not None:
            # The actor is not forwarded on this path, so its state stays untouched.
            with torch.no_grad():
                if critic_obs is None:
                    keys = self.critic_obs_keys
                    if not keys:
                        raise ValueError("Critic must declare privileged observation source keys")
                    critic_obs = (
                        torch.cat([obs[k].float() for k in keys], dim=-1)
                        if len(keys) > 1
                        else obs[keys[0]].float()
                    )
                # Restores the critic's recurrent block only; no critic holds other stateful blocks.
                priv_s = self._detach_clone_state(self.critic.get_hidden_states())
                try:
                    return self.critic.estimate(
                        critic_obs,
                        self.value_normalizer,
                        **({"inputs": obs} if self.critic.additional_obs_keys else {}),
                    )
                finally:
                    if priv_s is not None:
                        self.critic.set_hidden_states(*priv_s)

        # The whole per-block state must come out of this side forward exactly as it went in.
        policy_state = self._detach_clone_state(self.policy.get_state())
        try:
            with torch.no_grad():
                obs_in = obs if isinstance(obs, dict) else {"obs": obs}
                out = self.policy.predict(obs_in)
                if "value" not in out:
                    raise RuntimeError(
                        "estimate_value: the policy produced no value and no "
                        "critic is configured. Off-policy actors keep "
                        "their value in the Q critics, which bootstrap from stored "
                        "transitions rather than from a horizon-end estimate."
                    )
                value = out["value"]
                if self.value_normalizer is not None:
                    value = self.value_normalizer.denormalize(value.unsqueeze(-1)).squeeze(-1)
                return value
        finally:
            if policy_state is not None:
                self.policy.set_state(policy_state)

    # ------------------------------------------------------------------
    # RNN state management
    # ------------------------------------------------------------------

    def reset(self, dones: Tensor) -> None:
        """Reset per-env block state for finished environments (RNN hidden state zeroed).
        Unconditional for the policy: a stateless policy's reset is a no-op."""
        self.policy.reset(dones)
        if self.critic is not None:
            self.critic.reset(dones)
        if self.q_critic is not None:
            self.q_critic.reset_rollout_state(dones)
        if self._obs_transform is not None:
            self._obs_transform.reset(dones)

    @property
    def is_recurrent(self) -> bool:
        """Whether the wrapped policy carries recurrent state (selects ``no_grad`` over
        ``inference_mode`` in :meth:`act`).
        """
        return self.policy.is_recurrent

    @property
    def obs_keys(self):
        """Policy obs keys the collector splits the raw env dict by."""
        return self.policy.obs_keys

    @property
    def critic_obs_keys(self):
        """Raw env keys to assemble into ``critic_obs``: the privileged observation when a critic is present,
        else the declared ``critic_obs_keys`` (a Q critic reading privileged state), else
        ``None``.
        """
        if self.critic is not None:
            return [key for key in self.critic.obs_keys
                    if key not in self.critic.additional_obs_keys]
        return self._critic_obs_keys

    @property
    def last_obs(self) -> Dict[str, Tensor]:
        """Observations of the latest :meth:`act` or :meth:`estimate_value`, after
        :meth:`transform_obs`: THE STORED FRAME. A host writes a row's observation and the
        boundary (``terminal_<key>`` / ``last_<key>``) from here, never from the raw env dict,
        so what the buffer holds is exactly what the policy consumed (augmented, quantized,
        code-injected) and the bootstrap value agrees with the rows.
        """
        return self._last_obs

    # ------------------------------------------------------------------
    # RNN state helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_env_major(t: Tensor, env_axis: int) -> Tensor:
        """Move ``env_axis`` to dim 0. Returns a view (stride change), no memcpy."""
        if env_axis == 0:
            return t
        return t.movedim(env_axis, 0)

    def rnn_env_axis(self, component_name: str) -> int:
        """Which axis of this component's state tensors is the env (batch) axis.

        Override point. Default is ``1`` — the PyTorch RNN convention
        (``(layers, N, U)`` for LSTM/GRU). Custom recurrent architectures
        (Mamba, hierarchical, transformer-state) can override per-component
        if their state layout differs.
        """
        return 1

    def snapshot_rnn_state(self) -> None:
        """Snapshot live recurrent state into pre-allocated env-major buffers.

        Caller invokes at BPTT window boundaries (``step % seq_length == 0``)
        — matches rl_games' ``mb_rnn_states[step // seq_length] = s`` pattern.
        Lazy-allocates the snapshot tensors on first call; subsequent calls
        are zero-alloc strided copies.

        Stays opaque to per-tensor role and rank: each component's state is
        a flat list/tuple of tensors (LSTM=2, GRU=1, Mamba=N). The env axis
        is queried via :meth:`rnn_env_axis` and moved to dim 0 via a
        permute-view; the pre-allocated buffer shape is derived from the
        runtime tensor — no hardcoded ranks or dim positions.
        """
        if not self._rnn_components:
            return
        for name, get_states in self._rnn_components.items():
            states = get_states()
            if states is None:
                continue
            env_axis = self.rnn_env_axis(name)
            for i, s in enumerate(states):
                key = rnn_state_key(name, i)
                view = self._to_env_major(s, env_axis)   # view; no memcpy
                buf = self._rnn_snapshots.get(key)
                if (buf is None or buf.shape != view.shape
                        or buf.dtype != s.dtype or buf.device != s.device):
                    self._rnn_snapshots[key] = torch.empty(
                        view.shape, dtype=s.dtype, device=s.device,
                    )
                self._rnn_snapshots[key].copy_(view)

    def capture_rnn_state(self) -> Dict[str, Tensor]:
        """Most recent RNN snapshot in stable pre-allocated storage.

        Returns the live ``_rnn_snapshots`` dict — safe to read between
        :meth:`snapshot_rnn_state` calls. Callers must consume the values
        (or copy_ them elsewhere) before the next ``snapshot_rnn_state()``
        overwrites the underlying buffers in-place.
        """
        return self._rnn_snapshots

    @staticmethod
    def _detach_clone_state(state):
        """Recursive detach+clone for arbitrary nested state structures.

        Standard policies expose a flat list/tuple of tensors (LSTM ``[h, c]``,
        GRU ``[h]``).  Hierarchical policies may use list-of-tuples per layer
        (e.g. ``[(enc, dec), (enc, dec)]``) or other structured shapes.  We
        walk the structure and clone only the tensors at the leaves.
        """
        if state is None:
            return None
        if isinstance(state, Tensor):
            return state.detach().clone()
        if isinstance(state, (list, tuple)):
            cloned = [RolloutPolicy._detach_clone_state(s) for s in state]
            return type(state)(cloned)
        if isinstance(state, dict):
            # ComposedPolicy.get_state(): per-block state keyed by block name
            return {k: RolloutPolicy._detach_clone_state(v) for k, v in state.items()}
        return state
