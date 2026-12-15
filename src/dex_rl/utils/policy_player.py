"""Policy player for inference and deployment.

Thin runtime wrapper around a :class:`Policy` instance.  Construction
goes through the algorithm registry: PolicyPlayer reads
``cfg["algorithm"]`` (or the equivalent attribute), looks up the algo
class via :func:`get_algorithm_class`, and calls its
:meth:`Algorithm.load_policy` classmethod to reconstruct the policy
from the saved checkpoint + config.  The result is wrapped with the
training-time obs / action clip contract plus a minimal step / reset
interface.

This pattern means new algorithms
plug into eval / deployment by implementing ``load_policy`` on their
algorithm class — no changes to ``PolicyPlayer`` or downstream call
sites.

Usage::

    from dex_rl.utils.policy_player import PolicyPlayer

    player = PolicyPlayer("checkpoint.pth", exp_cfg,
                          device="cuda", num_envs=1)
    action = player.step(obs_dict)
    player.reset(done_mask)
"""
from __future__ import annotations

from typing import Any

from torch import Tensor

from dex_rl.algos.registry import get_algorithm_class
from dex_rl.utils.normalization import resolve_raw_observation_clip
from dex_rl.utils.policy_runtime import PolicyOutput, PolicyRuntime, RuntimePolicy


def _algo_name(cfg: Any) -> str:
    """Pull the algorithm name out of a cfg dict or dataclass."""
    if isinstance(cfg, dict):
        name = cfg.get("algorithm")
    else:
        name = getattr(cfg, "algorithm", None)
    if not name:
        raise ValueError(
            "cfg must specify 'algorithm' (e.g. 'ppo', 'dagger', "
            "'sapg').  PolicyPlayer dispatches policy "
            "construction through dex_rl.algos.registry — each "
            "algorithm registers its eval-time builder there.")
    return name


def _clip_values(cfg: Any) -> tuple[float | None, float | None]:
    """Read training-time obs / action clips for the eval contract."""
    if isinstance(cfg, dict):
        return cfg.get("clip_actions"), resolve_raw_observation_clip(cfg)
    return getattr(cfg, "clip_actions", None), getattr(cfg, "clip_observations", None)


class PolicyPlayer:
    """Self-contained policy player for inference and deployment.

    Args:
        ckpt_path: Path to the checkpoint file.
        cfg:       Experiment config — a ``dex_rl_exp.yaml``-shaped dict
                   (PPO / DAgger), a project-specific run-config
                   dataclass, or anything with
                   an ``algorithm`` attribute / key.  Forwarded to the
                   registered builder for the algorithm.
        device:    Torch device.
        num_envs:  Number of parallel environments (1 for real robot).
    """

    def __init__(
        self,
        ckpt_path: str,
        cfg: Any,
        *,
        device: str = "cuda",
        num_envs: int = 1,
        **_unused: Any,
    ) -> None:
        algo_name = _algo_name(cfg)
        algo_cls = get_algorithm_class(algo_name)
        policy = algo_cls.load_policy(
            ckpt_path=ckpt_path, cfg=cfg,
            num_envs=num_envs, device=device,
        )
        # Training-time contract enforced by TrainingEnv — replicate so
        # callers (eval, robot deploy) get the same behaviour without a
        # wrapper.
        clip_actions, clip_observations = _clip_values(cfg)
        self.runtime = PolicyRuntime(
            policy,
            device=device,
            num_envs=num_envs,
            clip_observations=clip_observations,
            clip_actions=clip_actions,
        )

    @property
    def policy(self) -> RuntimePolicy:
        """The checkpoint-loaded policy owned by this player."""
        return self.runtime.policy

    @property
    def is_recurrent(self) -> bool:
        """Whether the loaded policy carries recurrent state."""
        return self.runtime.is_recurrent

    def predict(self, obs: dict[str, Tensor]) -> PolicyOutput:
        """Return deterministic actions and the complete policy output bus."""
        return self.runtime.predict(obs)

    def step(self, obs: dict[str, Tensor]) -> Tensor:
        """Return the next deterministic control-step action."""
        return self.runtime.step(obs)

    def reset(
        self,
        dones: Tensor | None = None,
        *,
        preserve_state_addresses: bool = False,
    ) -> None:
        """Reset recurrent state for finished envs (or all when ``dones=None``).

        Always delegates to ``policy.reset(mask)`` — the policy owns
        its state structure, so a custom tuple, GRU's single ``h``,
        and LSTM's ``(h, c)`` all just work. Set
        ``preserve_state_addresses`` after CUDA graph capture so reset values
        are copied back into the storage referenced by the graph.
        """
        self.runtime.reset(dones, preserve_state_addresses=preserve_state_addresses)

    def validate_capture_state_storage(self, obs: dict[str, Tensor]) -> None:
        """Require recurrent inference to update state tensors in place.

        CUDA graphs bind tensor addresses. Stateful policies that replace
        their state tensors during inference would replay against stale
        storage and silently freeze recurrence.
        """
        self.runtime.validate_capture_state_storage(obs)

    def get_action(
        self,
        obs: dict[str, Tensor],
        is_deterministic: bool = True,
    ) -> Tensor:
        """RL-Games compatible interface. Applies the same obs/action clips."""
        return self.runtime.get_action(obs, deterministic=is_deterministic)
