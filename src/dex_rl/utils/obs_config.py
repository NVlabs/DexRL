"""Observation configuration — single source of truth for obs structure.

Resolves which env keys map to policy obs, critic obs, and teacher obs.
Created once from obs_groups (YAML or auto-detected), used by
TrainingEnv and Collector to extract observations consistently.
"""
from dataclasses import dataclass
from typing import List, Optional

import torch
from torch import Tensor


def role_key_error(name: str, channels: list[str]) -> ValueError:
    """The error for a group key that names a Dict role where a channel is expected.

    One message for both readers of the role rule: the declared space
    (``dex_rl.utils.env._check_sizable``) and the live obs dict
    (:meth:`ObsConfig.flatten`).
    """
    return ValueError(
        f"observation group key {name!r} names a role, not a channel; role {name!r} "
        f"has channels {channels}: name the channels")


def flatten_role_obs(raw_obs: dict) -> dict[str, Tensor]:
    """Flatten a role-keyed runtime obs dict into one channel namespace.

    The runtime twin of :func:`dex_rl.utils.env.flatten_role_space`, applied to
    what ``reset()`` / ``step()`` return: every top-level entry is a role; a role
    whose value is a ``dict`` contributes its children as channels, a role whose
    value is a tensor contributes one channel named after the role. A dict with no
    mapping values is already flat and is returned as is.

    Raises:
        ValueError: a role nests a mapping below its channels (dex-rl flattens one
            level and does not guess deeper), or two roles bind one channel name to
            different tensor objects. An agreeing repeat (the same tensor object,
            ``is`` -- no device sync per step) is kept once, first role wins.
    """
    if not any(isinstance(value, dict) for value in raw_obs.values()):
        return raw_obs
    channels: dict[str, Tensor] = {}
    owner: dict[str, str] = {}
    for role, value in raw_obs.items():
        leaves = value.items() if isinstance(value, dict) else [(role, value)]
        for name, leaf in leaves:
            if isinstance(leaf, dict):
                raise ValueError(
                    f"observation role {role!r} nests a mapping at channel {name!r}; "
                    f"dex-rl flattens exactly one level (role -> channel) and does not "
                    f"guess a deeper tree")
            if name in channels:
                if channels[name] is not leaf:
                    raise ValueError(
                        f"observation channel {name!r} is a different tensor in role "
                        f"{owner[name]!r} and role {role!r}; roles sharing a channel name "
                        f"must carry the same tensor because dex-rl addresses channels by "
                        f"bare name. Two observation groups that each compute a term of "
                        f"that name (a manager-based env with concatenate_terms=False) "
                        f"publish two tensors: rename the term in one group, or publish "
                        f"it in one group only")
                continue
            channels[name] = leaf
            owner[name] = role
    return channels


@dataclass
class ObsConfig:
    """Describes how raw env observations map to policy, critic, and teacher.

    Created from obs_groups (explicit YAML or auto-detected from env).
    Handles four conventions:

    1. **Isaac Lab standard**:
       env returns ``{"policy": (N,209), "critic": (N,244)}`` — convention 4's leaf roles
       → ``policy_keys=["policy"]``, ``critic_keys=["critic"]``, and :meth:`extract`
       mirrors the lone ``policy`` tensor under the legacy ``obs`` name too (the alias at
       its end), so a checkpoint keyed by either name finds its input. The alias is a
       property of the config (:attr:`emits_obs_alias`): a teacher key named ``obs``
       claims the name and no alias exists.

    2. **Dict obs with obs_groups**:
       env returns ``{"proprio": ..., "object_goal": ..., "hand_forces": ...}``
       → ``policy_keys=["proprio","object_goal",...]``,
       ``critic_keys=["hand_forces",...]``

    3. **Plain tensor** (CartPole etc):
       env returns a single tensor
       → ``policy_keys=None``, ``critic_keys=None``

    4. **Role-keyed Dict** (a manager-based env with ``concatenate_terms=False``):
       env returns ``{"policy": {"a": ..., "b": ...}, "critic": {"c": ...} | tensor,
       "teacher": {...}}``. Every role is flattened into one channel namespace by
       :func:`flatten_role_obs` — a Dict role contributes its children, a leaf role one
       channel named after itself, a deeper mapping raises, and a name two roles publish
       must be the same tensor object (two tensors raise). The groups default from the
       roles (``policy`` → ``obs``, ``critic`` → ``states``, ``teacher`` → ``teacher``;
       :func:`dex_rl.utils.env.detect_obs_groups`), so
       → ``policy_keys=["a", "b"]``, ``critic_keys=["c"]``. :func:`resolve_obs_config`
       reaches every space with a ``policy`` role through those groups and treats a
       space without one as a plain env. A bare config (no ``policy_keys``) that meets a
       role-keyed dict at runtime — a declared space that lied about ``reset()`` —
       forwards the ``policy`` role's channels alone and raises without a ``policy``
       role; a flat dict passes through whole, as in convention 3.
    """

    policy_keys: Optional[List[str]] = None
    critic_keys: Optional[List[str]] = None
    teacher_keys: Optional[List[str]] = None
    # Env obs keys forwarded alongside the policy keys without being policy
    # inputs — e.g. an exploration module's dedicated curiosity keys (the env
    # emits them per-key, but the ``policy_keys`` filter would drop them and
    # the states group only survives as the critic_obs concat). The collector
    # still stores only declared buffer fields, so forwarding is free.
    passthrough_keys: Optional[List[str]] = None
    pack_policy_obs: bool = False

    @property
    def emits_obs_alias(self) -> bool:
        """Whether :meth:`extract` mirrors the lone ``policy`` channel under the legacy
        ``obs`` name.

        A property of the resolved config, not of one call: the alias exists when
        ``policy`` is the sole policy key and no teacher key is named ``obs``. A teacher
        channel named ``obs`` owns the name -- :class:`~dex_rl.utils.env.TrainingEnv`
        forwards it under that name after the split -- so mirroring the policy tensor
        there would hand the teacher the student's observation, silently where the widths
        agree. A passthrough key named ``obs`` is the wrapper's call at construction, from
        what the env declares rather than from this predicate alone: a declared channel of
        that name -- a critic key, a teacher key, or any role's channel in the declared
        space -- keeps the request and the forwarded channel takes the name in
        :meth:`extract` before the alias is written, so the alias yields to it; where
        nothing declares one, the alias is the ``obs`` asked for and the request is
        dropped, since the env emits no such key.
        """
        return self.policy_keys == ["policy"] and "obs" not in (self.teacher_keys or ())

    def flatten(self, raw_obs: dict[str, Tensor | dict[str, Tensor]]) -> dict[str, Tensor]:
        """Flatten a role-keyed obs dict into the channel namespace this config addresses.

        The runtime twin of the space-side ``_check_sizable``: a policy, critic or
        teacher key that names a role flattened as a mapping is refused here, because
        after :func:`flatten_role_obs` that name addresses nothing and the by-name filters
        in :meth:`extract` would drop it without a word -- a run with no privileged
        observation at all. A key the dict carries nowhere is not judged here: a critic key
        is refused by the critic split in :meth:`extract`, and a channel that shares a role's
        name is that channel.

        Raises:
            ValueError: a policy, critic or teacher key names a Dict role, or
                :func:`flatten_role_obs` refuses the dict.
        """
        channels = flatten_role_obs(raw_obs)
        for keys in (self.policy_keys, self.critic_keys, self.teacher_keys):
            for k in keys or ():
                role = raw_obs.get(k)
                if k not in channels and isinstance(role, dict):
                    raise role_key_error(k, list(role))
        return channels

    def extract(
        self, raw_obs: Tensor | dict[str, Tensor | dict[str, Tensor]]
    ) -> tuple[dict[str, Tensor], Tensor | None]:
        """Split raw env obs into (policy_obs_dict, critic_obs_flat | None).

        The authoritative split, driven by the resolved policy/critic keys.
        The env wrapper caches the result (``TrainingEnv.critic_obs``) so
        collectors reuse it rather than re-deriving the split.

        Raises:
            ValueError: a critic key names no channel of the dict (see
                :meth:`_critic_obs`), or :meth:`flatten` refuses it.
        """
        if not isinstance(raw_obs, dict):
            # A plain tensor carries no named critic channels.
            return {"obs": raw_obs.float()}, self._critic_obs({})
        # A role-keyed layout ({"policy": {...}, "critic": {...} | tensor}) is
        # flattened into one channel namespace so per-key lookups
        # (``policy_keys``, ``critic_keys``) work identically whether the env
        # nests or not -- the same rule the schema-introspection side
        # (``EnvInfo._probe_from_space``) applies to the declared space.
        channels = self.flatten(raw_obs)
        policy_obs = self._policy_obs(raw_obs, channels)
        return policy_obs, self._critic_obs(channels)

    def extract_policy(
        self, raw_obs: Tensor | dict[str, Tensor | dict[str, Tensor]]
    ) -> dict[str, Tensor]:
        """The policy half of :meth:`extract` alone, for an observation with no critic
        counterpart: an env's ``final_obs`` report, which may carry the policy channels
        only, so its critic keys are not judged."""
        if not isinstance(raw_obs, dict):
            return {"obs": raw_obs.float()}
        return self._policy_obs(raw_obs, self.flatten(raw_obs))

    def _critic_obs(self, channels: dict[str, Tensor]) -> Tensor | None:
        """The critic keys' channels concatenated in key order; ``None`` without critic keys.

        Raises:
            ValueError: a critic key names no channel of the dict. Dropping it would train
                the critic without that observation -- on none at all when every key is
                absent -- and the space-side width readers, which let a name the declared
                space carries nowhere add 0, would agree with the narrowed tensor.
        """
        if not self.critic_keys:
            return None
        missing = [k for k in self.critic_keys if k not in channels]
        if missing:
            raise ValueError(
                f"critic observation keys {missing} (obs_groups.states) are not in the env's "
                f"observation (channels {sorted(channels)}); the critic would train without "
                f"them. Remove them from obs_groups.states or make the env emit them")
        parts = [channels[k].float() for k in self.critic_keys]
        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    def _policy_obs(
        self, roles: dict[str, Tensor | dict[str, Tensor]], channels: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """The policy observation from the role-keyed dict ``roles`` and its flattened
        ``channels``: the policy keys (or, without them, the policy role or the
        whole flat dict), the passthrough keys, the legacy ``obs`` alias and packing."""
        # Passthrough keys must exist per-key whichever branch runs below —
        # an absent key raises before any branch can silently drop it. A
        # requested "obs" is in the list only when the env declares a channel
        # of that name (``TrainingEnv.__init__`` drops it where the legacy
        # alias below is the "obs" asked for), so a missing one here is a
        # declaration the env broke, never the alias's to fill.
        for k in self.passthrough_keys or []:
            if k not in channels:
                raise KeyError(
                    f"passthrough obs key {k!r} is not in the env's obs dict "
                    f"(have {sorted(channels)}). The key was declared (e.g. by "
                    f"algo_cfg.exploration.obs_specs) but the env does not "
                    f"emit it per-key.")

        # Extract policy obs
        if self.policy_keys:
            policy_obs = {k: channels[k].float() for k in self.policy_keys
                          if k in channels}
        elif any(isinstance(value, dict) for value in roles.values()):
            # No filter resolved and the env nests: the roles are the only
            # statement of who reads what, so the policy role's channels pass
            # and the other roles' (the critic's privileged ones) do not --
            # after the flatten every role's channel looks like any other.
            if "policy" not in roles:
                raise ValueError(
                    f"observation dict has roles {list(roles)} and no 'policy' role, "
                    f"and no policy keys are resolved: nothing says which channels the "
                    f"policy reads; declare obs_groups (obs: [...]) naming the policy "
                    f"channels")
            policy_role = roles["policy"]
            if not isinstance(policy_role, dict):
                policy_role = {"policy": policy_role}
            policy_obs = {k: v.float() for k, v in policy_role.items()
                          if not k.startswith("_")}
        else:
            # A flat dict: pass through all non-internal keys
            policy_obs = {k: v.float() for k, v in channels.items()
                          if isinstance(v, Tensor) and not k.startswith("_")}

        # Forward passthrough keys whichever branch ran (existence validated
        # above); an explicitly-supplied list is honored in every convention.
        for k in self.passthrough_keys or []:
            if k not in policy_obs:
                policy_obs[k] = channels[k].float()

        # Backward-compat alias: legacy checkpoints (trained when
        # ``detect_obs_groups`` returned ``None`` for the Box-policy
        # Isaac Lab case and ObsConfig renamed the lone ``policy`` tensor
        # to ``obs``) carry ``policy.obs_keys=[obs]`` in their saved yaml
        # and an ``obs_normalizer`` whose state_dict is keyed by
        # ``"obs"``. With the current convention ``policy_keys=
        # ["policy"]``, ``extract`` only emits ``{"policy": tensor}``
        # — the legacy policy then ``KeyError``s on ``obs["obs"]``.
        # Mirror the lone "policy" tensor under "obs" too so both
        # the legacy ``obs_keys=[obs]`` and the current
        # ``obs_keys=[policy]`` LSTM backbones find their key. The
        # alias shares memory (same tensor object) — no extra
        # allocation. Only fires when "policy" is the sole policy
        # key, so multi-key configs are unaffected.
        # ``emits_obs_alias`` withholds it when a teacher key is named
        # "obs": that channel owns the name, and the wrapper forwards it
        # under that name after this split. A real "obs" channel a
        # passthrough key forwarded above already holds the name here, so
        # the alias yields to it -- a critic channel named "obs" that an
        # exploration block reads must reach it, never the policy tensor
        # where the widths happen to agree.
        if (self.emits_obs_alias and "policy" in policy_obs
                and "obs" not in policy_obs):
            policy_obs["obs"] = policy_obs["policy"]

        if self.pack_policy_obs:
            if not self.policy_keys:
                raise ValueError("Packed observations require ordered policy_keys")
            packed = torch.cat([channels[key].float() for key in self.policy_keys], dim=-1)
            policy_obs = {"obs": packed, **{key: policy_obs[key] for key in self.passthrough_keys or []}}
        return policy_obs

def resolve_obs_config(
    env,
    obs_groups: Optional[dict] = None,
    task_id: Optional[str] = None,
    teacher_keys: Optional[List[str]] = None,
) -> ObsConfig:
    """Create an ObsConfig from obs_groups or auto-detect from env.

    Resolution order:
    1. Explicit ``obs_groups`` argument
    2. Auto-detect from the observation space's roles (``detect_obs_groups``; every
       space with a ``policy`` role resolves here)
    3. Load from YAML via ``load_obs_groups(task_id)``
    4. Plain env (no obs structure, or no ``policy`` role)

    Args:
        env:          The (unwrapped) environment.
        obs_groups:   Explicit obs_groups dict from YAML.
        task_id:      Task ID for YAML fallback.
        teacher_keys: Teacher observation keys (BC only).
    """
    from dex_rl.utils.env import detect_obs_groups, load_obs_groups

    # Try explicit obs_groups
    if obs_groups is None:
        obs_groups = detect_obs_groups(env)
    if obs_groups is None and task_id is not None:
        obs_groups = load_obs_groups(task_id)

    # obs_groups found: use it
    if obs_groups is not None:
        return ObsConfig(
            policy_keys=obs_groups.get("obs"),
            critic_keys=obs_groups.get("states"),
            teacher_keys=teacher_keys or obs_groups.get("teacher"),
        )

    # Plain env
    return ObsConfig(teacher_keys=teacher_keys)
