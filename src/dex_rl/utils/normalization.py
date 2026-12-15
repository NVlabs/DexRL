"""Parsing for the nested ``algo_cfg.normalization`` block.

Replaces the flat ``normalize_obs`` / ``normalize_value`` / ``obs_clip`` /
``value_clip`` / ``reward_scale`` / ``ignore_keys_normalize_input`` fields.
Layout::

    normalization:
      obs:       {enabled: bool, clip: float|null, ignore_keys: [...]}
      reward:    {enabled: bool, mode: scalar|return_std|reward_std, scale | g_max, clip}
      value:     {enabled: bool, mode: running, clip: float|null, update_from: returns|values_and_returns}
      advantage: {enabled: bool, scope: rollout|minibatch, cross_rank: bool}

Contract (CLAUDE.md principle #1 — no silent fallbacks): every sub-block has an
``enabled`` switch that defaults to **False** (so an omitted block / omitted
sub-block is simply off — the one sanctioned default). Once a sub-block is
``enabled: true`` *all* of its behaviour parameters are **required** and raise if
missing — nothing is silently defaulted:

- obs:       ``clip`` (``null`` = no clipping)
- value:     ``mode`` (``running``), ``clip`` (``null`` = no clipping), ``update_from``
- advantage: ``scope``
- reward:    ``mode`` (``scalar`` | ``return_std`` | ``reward_std``) + its params (``scale`` / ``g_max`` / ``clip``) —
             validated in :meth:`RewardNormalizer.from_config`; ``reward_std`` is unclamped (no floor).

``eps`` is a fixed internal constant, not a config knob. The return-accumulator
discount comes from the algo discount, not the reward block.

A key outside this layout raises, naming the key and the keys allowed there, whether
or not its sub-block is enabled: these readers take only the keys they know, so a
misspelled one (``clipp``, ``enabeld``) would otherwise be ignored with no notice and
the setting it was meant to change left as it was (a misspelled ``enabled`` leaves
the sub-block off). :meth:`RewardNormalizer.from_config` runs the same reward-key check
(:func:`reject_unknown_reward_keys`) for ``exploration.reward_normalization``, which shares the
schema but does not go through this parser.
"""
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Optional

# Fixed numerical guard for advantage normalization (denominator floor). Single
# definition, used directly — deliberately not a config knob.
ADVANTAGE_EPS = 1e-8
# Fixed variance/denominator floor for the reward block's return_std mode; single definition,
# not a config knob.
RETURN_STD_EPS = 1e-8


# 'running': one pooled RunningNorm on the policy (value_normalizer)
_VALUE_MODES = ("running",)
_ADV_SCOPES = ("rollout", "minibatch")
_UPDATE_FROM = ("returns", "values_and_returns")
# The keys each level takes.
_NORMALIZATION_KEYS = ("obs", "reward", "value", "advantage")
_OBS_KEYS = ("enabled", "clip", "ignore_keys")
_VALUE_KEYS = ("enabled", "mode", "clip", "update_from")
_ADV_KEYS = ("enabled", "scope", "group_by", "cross_rank")
# the reward block, RewardNormalizer.from_config's keys: the mode and its parameters only
_REWARD_KEYS = ("enabled", "mode", "scale", "g_max", "clip")
# Reward-block fields that once existed and have a single source elsewhere now.
_REMOVED_REWARD_KEYS = ("gamma", "eps")


def reject_unknown_keys(block: Mapping[Any, Any], allowed: Iterable[str], *, where: str) -> None:
    """Raise naming every key of ``block`` outside ``allowed``.

    For blocks whose reader takes only the keys it knows: a misspelled key would
    otherwise be ignored and the setting it was meant to change left as it was.
    ``block`` keys are not assumed to be str: YAML 1.1 loads a bare ``on`` / ``yes`` key as a bool.
    """
    taken = list(allowed)
    # key=str: a bool key does not sort with str ones.
    unknown = sorted(set(block) - set(taken), key=str)
    if unknown:
        raise ValueError(f"{where} has unknown key(s) {unknown}; it takes {taken}")


def reject_unknown_reward_keys(block: Mapping[Any, Any], *, where: str) -> None:
    """The reward block's key check, shared by :func:`parse_normalization_cfg` and
    :meth:`RewardNormalizer.from_config`, whose ``exploration.reward_normalization`` caller (RND)
    does not go through the parser.

    A removed field gets its own message before the generic unknown-key one.
    """
    removed = [k for k in _REMOVED_REWARD_KEYS if k in block]
    if removed:
        raise ValueError(
            f"{where} has removed field(s) {removed}: 'gamma' now comes from "
            f"the algo discount (single source) and 'eps' is a fixed constant ({RETURN_STD_EPS}). "
            f"Remove them from the config.")
    reject_unknown_keys(block, _REWARD_KEYS, where=where)


def require_explicit(block: dict, key: str, *, where: str):
    """Return ``block[key]`` (value may be ``None``); raise if the key is absent.

    Used for parameters that must be spelled out once their sub-block is enabled.
    ``null`` is a valid explicit value (e.g. ``clip: null`` = no clip). Shared by
    every nested config block that follows this contract (``normalization``,
    the off-policy ``entropy`` / ``target`` blocks).
    """
    if key not in block:
        raise ValueError(
            f"{where} requires an explicit '{key}'; no default is substituted "
            "(use null to disable where applicable, e.g. clip: null).")
    return block[key]


def require_choice(block: dict, key: str, choices: Sequence[str],
                   *, where: str) -> str:
    """Return ``block[key]`` lower-cased, requiring it to name one of ``choices``.

    The mode fields across these configs all read, lower-case and range-check one
    string the same way; doing it in one place keeps the rejection message
    uniform across them.
    """
    value = str(require_explicit(block, key, where=where)).lower()
    if value not in choices:
        raise ValueError(
            f"{where}.{key} must be one of {tuple(choices)}, got {value!r}")
    return value


def parse_normalization_cfg(cfg: dict, *, scope: str = "algo_cfg") -> dict:
    """Return the resolved normalization settings; raise on invalid input."""
    norm = dict(cfg.get("normalization") or {})
    reject_unknown_keys(norm, _NORMALIZATION_KEYS, where=f"{scope}.normalization")
    obs = dict(norm.get("obs") or {})
    value = dict(norm.get("value") or {})
    reward = dict(norm.get("reward") or {})   # absent ⇒ disabled (mode checked in from_config)
    adv = dict(norm.get("advantage") or {})
    reject_unknown_keys(obs, _OBS_KEYS, where=f"{scope}.normalization.obs")

    # obs: clip required (may be null) once enabled.
    obs_enabled = bool(obs.get("enabled", False))
    obs_clip = (require_explicit(obs, "clip", where=f"{scope}.normalization.obs with enabled=true")
                if obs_enabled else None)

    # value: mode/clip/update_from required once enabled; a closed key set, so a misspelled
    # key cannot leave a field at its default
    reject_unknown_keys(value, _VALUE_KEYS, where=f"{scope}.normalization.value")
    reject_unknown_keys(adv, _ADV_KEYS, where=f"{scope}.normalization.advantage")
    reject_unknown_reward_keys(reward, where=f"{scope}.normalization.reward")
    value_enabled = bool(value.get("enabled", False))
    if value_enabled:
        val_mode = require_explicit(value, "mode", where=f"{scope}.normalization.value with enabled=true")
        if val_mode not in _VALUE_MODES:
            raise ValueError(
                f"{scope}.normalization.value.mode must be one of {_VALUE_MODES} (got {val_mode!r}).")
        value_clip = require_explicit(value, "clip", where=f"{scope}.normalization.value with enabled=true")
        update_from = require_explicit(value, "update_from", where=f"{scope}.normalization.value with enabled=true")
        if update_from not in _UPDATE_FROM:
            raise ValueError(
                f"{scope}.normalization.value.update_from must be one of {_UPDATE_FROM} (got {update_from!r}).")
    else:
        value_clip = None
        update_from = None

    # advantage: enabled defaults off (opt in like the others); scope required once enabled.
    if "eps" in adv:
        raise ValueError(
            f"{scope}.normalization.advantage.eps is no longer configurable; it is a fixed "
            f"numerical guard ({ADVANTAGE_EPS}). Remove it from the config.")
    adv_enabled = bool(adv.get("enabled", False))
    if adv_enabled:
        adv_scope = require_explicit(adv, "scope", where=f"{scope}.normalization.advantage with enabled=true")
        if adv_scope not in _ADV_SCOPES:
            raise ValueError(
                f"{scope}.normalization.advantage.scope must be one of {_ADV_SCOPES} (got {adv_scope!r}).")
        raw_adv = norm.get("advantage")
        if isinstance(raw_adv, dict):
            raw_adv.setdefault("group_by", "pooled")                 # recorded on the run config
        adv_group_by = str(adv.get("group_by", "pooled")).lower()
        if adv_group_by != "pooled":
            raise ValueError(
                f"{scope}.normalization.advantage.group_by={adv_group_by!r}: per-task advantage "
                "standardization is not in this release; the key admits only 'pooled'.")
    else:
        adv_scope = None
        if "group_by" in adv:
            raise ValueError(
                f"{scope}.normalization.advantage.group_by is set but advantage normalization "
                f"is not enabled.")

    return {
        "normalize_obs": obs_enabled,
        "obs_clip": obs_clip,
        "ignore_keys_normalize": list(obs.get("ignore_keys", [])),
        "normalize_value": value_enabled,
        "value_clip": value_clip,
        "value_update_from": update_from,
        "reward": reward,
        "normalize_advantage": adv_enabled,
        "advantage_scope": adv_scope,
        "advantage_cross_rank": bool(adv.get("cross_rank", False)),
        "advantage_eps": ADVANTAGE_EPS,
    }


def obs_clip_from_cfg(algo_cfg: Optional[dict]) -> Optional[float]:
    """Read the obs-normalizer clip from the nested block (lenient; no reject).

    Returns ``None`` when no clip is configured — inference applies no obs clip
    unless one is explicitly set.
    """
    obs = ((algo_cfg or {}).get("normalization") or {}).get("obs") or {}
    return obs.get("clip")


def resolve_raw_observation_clip(cfg: dict) -> float | None:
    """Preserve pre-field recipes/snapshots; an explicit null disables raw clipping.

    Legacy collection used the enabled observation normalizer's clip. Resolve
    that compatibility rule once and persist the result in new run snapshots.
    """
    if "clip_observations" in cfg:
        return cfg["clip_observations"]
    return parse_normalization_cfg(cfg.get("algo_cfg") or {})["obs_clip"]
