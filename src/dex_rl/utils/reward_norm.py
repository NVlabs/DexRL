import logging
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.core.reward_statistics import RewardStatisticsCollector
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.normalization import RETURN_STD_EPS, reject_unknown_reward_keys
from dex_rl.utils.running_norm import RunningNorm, clamp_finite, merge_running_norms_across_ranks

_log = logging.getLogger(__name__)

MODES = ("scalar", "return_std", "reward_std")


def _require_reward_param(cfg: dict, key: str, mode: str, *, where: str):
    """Return ``cfg[key]``; raise if a parameter required by ``mode`` is absent."""
    if key not in cfg:
        raise ValueError(
            f"{where}.mode={mode!r} requires an explicit '{key}' "
            "(no default is substituted).")
    return cfg[key]


def per_env_resize_allowed(held: tuple[int, ...], current: tuple[int, ...]) -> bool:
    """Whether a collector-sized buffer a checkpoint holds at ``held`` may restore into this
    run's ``current``: the two differ in the collector axis (the last) alone. Another rank, or
    other leading axes, is another layout of the statistic, not another collector count."""
    return len(held) == len(current) and tuple(held[:-1]) == tuple(current[:-1])


def _load_state_dict_tolerating_per_env_buffers(self: nn.Module, state_dict, strict: bool = True):
    """Restore, tolerating a collector-size change only in the class's ``PER_ENV_BUFFERS``.

    ``PER_ENV_BUFFERS`` maps each buffer sized by the collector along its last axis (one
    entry per environment) to its fresh fill value. A checkpoint from another ``num_envs``
    cannot fill such a buffer, so a restore keeps this run's fresh one. A buffer the
    checkpoint holds in another layout (:func:`per_env_resize_allowed`) is refused naming
    the key and both shapes, never reshaped into place. Everything else stays strict, a
    per-env buffer the checkpoint lacks included: a mismatched running statistic is a
    different normalizer, not a different number of collectors, and must raise.
    """
    state = dict(state_dict)
    for key, fill in self.PER_ENV_BUFFERS.items():
        current = getattr(self, key, None)
        if current is None or key not in state or tuple(state[key].shape) == tuple(current.shape):
            continue
        held = tuple(state[key].shape)
        if not per_env_resize_allowed(held, tuple(current.shape)):
            raise ValueError(
                f"{type(self).__name__}.{key}: the checkpoint holds shape {held}, this run has shape "
                f"{tuple(current.shape)}; a collector-sized buffer may differ in its collector axis "
                f"(the last) alone, so this checkpoint holds another layout of the statistic, not "
                f"another collector count")
        _log.warning(
            "%s.%s: the checkpoint holds shape %s, this run has shape %s; keeping this run's fresh "
            "per-env buffer and restoring the remaining statistics",
            type(self).__name__, key, held, tuple(current.shape))
        state[key] = torch.full_like(current, fill)
    return nn.Module.load_state_dict(self, state, strict)


class RewardNormalizer(nn.Module, RewardStatisticsCollector):
    """Reward transform with decoupled stat update and apply.

    ``update_stats`` is called where rewards arrive in order; ``normalize``
    applies the transform anywhere. Modes:

    - ``scalar``      ``reward * scale`` (``scale=1.0`` is identity — this is the
      disabled state ``from_config`` builds when ``reward.enabled`` is false).
    - ``return_std``  ``reward / max(sqrt(var + eps), G_max / g_max)`` where
      ``var`` / ``G_max`` track ``G_t = gamma * G_{t-1} + reward_t`` (reset per
      env on ``done``); no mean subtraction.
    - ``reward_std``  ``reward / sqrt(var + eps)`` where ``var`` is the running
      variance of the rewards themselves. Stateless across steps (no
      accumulator, ``done`` is ignored), so statistics can advance from any batch,
      ordered or sampled; no mean subtraction, no denominator floor.

    """

    def __init__(
        self,
        num_envs: int,
        *,
        mode: str = "scalar",
        scale: float = 1.0,
        gamma: float = 0.99,
        eps: float = RETURN_STD_EPS,
        g_max: float = 10.0,
        clip: Optional[float] = None,
        device: str = "cpu",
    ) -> None:
        """Bind the mode and its parameters; the running-std modes allocate their statistics.

        ``return_std`` holds the per-env discounted return ``G``, the ``G_max`` high-water
        mark and a scalar :class:`RunningNorm`; ``reward_std`` holds the :class:`RunningNorm`
        alone; all on ``device``. Raises for a mode outside :data:`MODES`; ``scale`` is read
        only in ``scalar`` mode, ``g_max`` only in ``return_std``, ``clip`` in both
        running-std modes. A restored state re-derives the ``normalize`` guard from its count.
        """
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"unknown reward normalization mode {mode!r}; choices: {MODES}")
        self.mode = mode
        self.scale = float(scale)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.g_max = float(g_max)
        self.clip = None if clip is None else float(clip)
        self._rms: Optional[RunningNorm] = None
        # normalize()'s call-order guard, kept on the host because the device count is
        # not readable without a synchronization. It attests a batch that was actually
        # COUNTED (the running norm skips a non-finite one), read from the count only
        # while nothing is recorded yet: one host read on the first update_stats() call,
        # none after (test_reward_normalizer_makes_no_host_read_once_stats_exist).
        self._stats_recorded = False
        if mode == "return_std":
            self.register_buffer("G", torch.zeros(num_envs, dtype=torch.float64, device=device))
            self.register_buffer("G_max", torch.zeros(1, dtype=torch.float64, device=device))
        if mode in ("return_std", "reward_std"):
            self._rms = RunningNorm((1,), eps=eps, clip=None, initial_count=0.0).to(device)
            # A restored normalizer has recorded whatever its checkpoint had: read the
            # count once, after the child's buffers are in (a post hook, because the
            # parent's own _load_from_state_dict runs before its children load).
            self.register_load_state_dict_post_hook(RewardNormalizer._mark_recorded_from_state)

    PER_ENV_BUFFERS = {"G": 0.0}
    load_state_dict = _load_state_dict_tolerating_per_env_buffers

    @classmethod
    def from_config(cls, cfg: dict, *, num_envs: int, gamma: float,
                    device: str = "cpu", where: str) -> "RewardNormalizer":
        """Build from the parsed ``normalization.reward`` block.

        ``reward_std`` is UNCLAMPED: its divisor is the running std of the rewards
        themselves with no floor (``return_std`` has ``g_max``), so a stream that stays
        near zero for long -- a sparse extrinsic reward -- is divided by a near-zero std
        once it moves. It exists for the RND bonus stream; on an extrinsic block it is
        admitted as configured, and ``return_std`` with ``g_max`` is the bounded choice.

        ``enabled`` defaults False ⇒ identity (built as ``scalar`` with
        ``scale=1.0``). When ``enabled: true`` an explicit ``mode`` (``scalar`` |
        ``return_std`` | ``reward_std``) is required — it is **not** defaulted —
        along with that mode's parameters: ``scalar`` takes ``scale``;
        ``return_std`` takes ``g_max`` and the optional ``clip``; ``reward_std``
        has only the optional ``clip``. A parameter of another mode is rejected,
        not ignored: ``scale`` under either running-std mode, ``g_max`` under
        ``reward_std``, ``clip`` and ``g_max`` under ``scalar``. ``gamma`` (the
        algo discount) is the sole source for the
        return accumulator and ``eps`` is a fixed constant — both are rejected if
        present in ``cfg``. Any other key outside the block's closed key set raises too,
        enabled or not: a misspelled ``enabled`` would otherwise leave the block off.
        ``where`` is the block's config path, named in every message.
        """
        cfg = dict(cfg)
        reject_unknown_reward_keys(cfg, where=where)
        if not bool(cfg.get("enabled", False)):
            return cls(num_envs, mode="scalar", scale=1.0, gamma=gamma, device=device)
        if "mode" not in cfg:
            raise ValueError(
                f"{where}.enabled=true requires an explicit 'mode' "
                f"{MODES}; it is not defaulted.")
        mode = cfg["mode"]
        if mode not in MODES:
            raise ValueError(
                f"{where}.mode must be one of {MODES} "
                f"when enabled (got {mode!r}).")
        kwargs = dict(mode=mode, gamma=gamma, device=device)
        if mode in ("return_std", "reward_std") and "scale" in cfg:
            raise ValueError(
                f"{where}.mode={mode!r} does not apply a scale; "
                "remove 'scale' (it belongs to scalar mode).")
        if mode == "scalar":
            surplus = [k for k in ("clip", "g_max") if k in cfg]
            if surplus:
                raise ValueError(
                    f"{where}.mode='scalar' applies only a scale; remove "
                    f"{surplus} (clip and g_max belong to the running-std modes).")
            kwargs["scale"] = _require_reward_param(cfg, "scale", mode, where=where)
        elif mode == "return_std":
            kwargs["g_max"] = _require_reward_param(cfg, "g_max", mode, where=where)
            kwargs["clip"] = cfg.get("clip", None)  # optional: null/absent = no clip
        else:  # reward_std -- unclamped by design: no floor, so no g_max to name
            if "g_max" in cfg:
                raise ValueError(
                    f"{where}.mode='reward_std' has no denominator floor; "
                    "remove 'g_max' (it belongs to return_std, the bounded running-std mode).")
            kwargs["clip"] = cfg.get("clip", None)  # optional: null/absent = no clip
        return cls(num_envs, **kwargs)

    @property
    def statistics_config(self) -> dict:
        return {"mode": self.mode, "gamma": self.gamma}

    @property
    def has_running_stats(self) -> bool:
        """Whether normalization requires running statistics rather than a fixed scale.

        The owner feeds ordered collection steps or installs merged collector
        moments. Only return filters require temporal continuity.
        """
        return self._rms is not None

    @property
    def scored_batch_statistic(self) -> bool:
        """``reward_std``: the divisor is the running std of the rewards themselves, order-free,
        so it advances from whatever batch is scored — RND advances it inside ``score_batch``.
        The one predicate for that fact, so a caller never names the mode."""
        return self.mode == "reward_std"

    @property
    def return_filter(self) -> bool:
        """``return_std``: the divisor is the running std of a per-env discounted return, so it
        advances one step at a time from ordered ``(T, N)`` rows — fresh collection rows — and
        nowhere else."""
        return self.mode == "return_std"

    def validate_external_collection(self) -> None:
        """Reject a collector-dependent transform when only raw rewards are shared.

        Learner-computed intrinsic rewards own their ordered statistics updates
        locally; their normalizers do not need this collection check.
        """
        if self.has_running_stats:
            raise ValueError(
                f"normalization.reward.mode='{self.mode}' is not supported with external collection: "
                "this algorithm has no bound collector reward-statistics source. "
                "OffPolicy hosts must bind RewardStatisticsSource before validation; "
                "otherwise use reward.mode='scalar' or disable reward normalization.")

    @torch.no_grad()
    def update_stats(self, reward: Tensor, done: Tensor, *,
                     valid: Tensor | None = None, advance_invalid: bool = False) -> None:
        """Record one step of ``reward``/``done`` into the running statistics; a no-op in
        ``scalar`` mode.

        ``return_std`` accumulates ``G`` before the running stats and ``G_max`` observe it,
        then resets where ``done``, so it must see every step in collection order.
        ``reward_std`` updates on the rewards themselves from any batch, ordered or sampled,
        and ignores ``done``. The first counted batch attests statistics for ``normalize``.
        ``valid`` excludes samples from statistics. Invalid samples hold the return filter
        unless ``advance_invalid``: elapsed time then discounts its previous return with zero
        reward. This separates padding from elapsed
        decisions whose endpoint cannot be scored.
        """
        if self.mode == "scalar":
            return
        valid_mask = None
        if valid is not None:
            if valid.dtype != torch.bool or valid.shape != done.shape:
                raise ValueError("Reward validity must be bool and match done shape.")
            valid_mask = valid.detach().reshape(-1)
        if self.mode == "reward_std":
            # The statistic is of the rewards themselves, so rows need no env
            # identity or order — a sampled minibatch advances it as well as a
            # rollout does. ``done`` has nothing to reset.
            samples = reward.detach().to(torch.float64).reshape(-1)
            if valid_mask is None:
                self._rms.update(samples.unsqueeze(-1))
            else:
                self._rms.update(samples.unsqueeze(-1), valid=valid_mask)
        else:
            self._advance_return(reward, done, valid=valid_mask,
                                 advance_invalid=advance_invalid)
        if not self._stats_recorded:
            # Attest only what was counted, after the update: a first batch that was
            # entirely non-finite was skipped (count still 0), and normalize() must keep
            # raising rather than divide by the poisoned divisor. The read stops the
            # moment a batch has been counted.
            self._mark_recorded_from_state()

    def _advance_return(self, reward: Tensor, done: Tensor,
                        *, valid: Tensor | None = None, advance_invalid: bool = False) -> None:
        """One step of the return filter: each env's return is advanced (``gamma * G + r``),
        folded into the running statistics and ``G_max``, then reset where ``done``, in place
        on the ``(num_envs,)`` accumulator (the default path pays this per rollout step).
        Sync-free: no host read."""
        r = reward.detach().to(self.G.dtype).reshape(-1)
        d = done.detach().to(self.G.dtype).reshape(-1)
        if valid is not None:
            previous = self.gamma * self.G if advance_invalid else self.G
            self.G.copy_(torch.where(valid, self.gamma * self.G + r, previous))
            self._rms.update(self.G.unsqueeze(-1), valid=valid)
            self.G_max.copy_(torch.maximum(
                self.G_max, torch.where(valid, self.G.abs(), 0.0).max()
            ))
            self.G.masked_fill_(d.bool() & valid, 0.0)
            return
        self.G.mul_(self.gamma).add_(r)
        self._rms.update(self.G.unsqueeze(-1))
        self.G_max.copy_(torch.maximum(self.G_max, self.G.abs().max()))
        self.G.mul_(1.0 - d)  # reset after recording

    @torch.no_grad()
    def moments(self) -> Tensor:
        """Cumulative [count, mean, M2, max_abs] for a running reward statistic."""
        if self._rms is None:
            raise ValueError("scalar rewards have no statistical moments")
        maximum = self.G_max if self.return_filter else torch.zeros_like(self._rms.count)
        return torch.cat((self._rms.count, self._rms.mean,
                          self._rms.var * self._rms.count, maximum)).detach().clone()

    @torch.no_grad()
    def replace_moments(self, moments: Tensor) -> None:
        """Install globally merged collector statistics; never add a snapshot twice.

        This replaces the distribution only. Collector-local return accumulators
        stay on the collectors. Do not also call the delta-based rank merge.
        """
        if self._rms is None:
            raise ValueError("scalar rewards have no statistical moments")
        count, mean, m2, maximum = moments.to(self._rms.count).unbind()
        self._rms.count.copy_(count)
        self._rms.mean.copy_(mean)
        self._rms.var.copy_(torch.where(count > 0, m2 / count.clamp_min(1),
                                        torch.ones_like(m2)))
        if self.return_filter:
            self.G_max.copy_(maximum)
        if not self._stats_recorded:
            self._mark_recorded_from_state()

    def normalize(self, reward: Tensor) -> Tensor:
        """Apply the transform to ``reward`` without touching statistics.

        ``scalar`` multiplies (identity at ``scale=1.0``); the running-std modes divide by
        :meth:`denominator`, clip the finite results, and raise until ``update_stats`` has
        counted a batch.
        """
        if self.mode == "scalar" and self.scale == 1.0:
            return reward
        if self.mode == "scalar":
            return reward * self.scale
        # scale is not applied in the running-std modes: they are self-scaling
        # (from_config rejects a scale configured under them).
        # Stats come from update_stats(); the running norm's variance seeds at 1.0,
        # so normalizing before anything is recorded would divide by a plausible ~1
        # and train on rewards that only look normalized. Fail loud instead.
        if not self._stats_recorded:
            raise RuntimeError(
                f"RewardNormalizer.normalize() called in {self.mode} mode before "
                "update_stats() counted a batch — either it was never called, or every "
                "batch so far was non-finite and skipped; statistics must advance before "
                "the learner normalizes.")
        out = reward / self.denominator().to(reward.dtype)
        if self.clip is not None:
            out = clamp_finite(out, self.clip)   # never launders a non-finite reward into ±clip
        return out

    @torch.no_grad()
    def _mark_recorded_from_state(
        self, incompatible_keys: tuple[list[str], list[str]] | None = None
    ) -> None:
        """Re-derive the ``normalize`` guard from the running count (one host read): a
        restored or merged state that holds a counted batch may normalize at once.

        ``incompatible_keys`` is unused; it matches the ``register_load_state_dict_post_hook``
        signature, the method's call site after a load."""
        self._stats_recorded = bool((self._rms.count > 0).any())

    @torch.no_grad()
    def reset_accumulator(self) -> None:
        """Reset discounted returns without changing running statistics."""
        if self.mode == "return_std":
            self.G.zero_()

    def denominator(self) -> Optional[Tensor]:
        """Current running-std divisor (``None`` in scalar mode).

        Exposed for diagnostics — e.g. the intrinsic-reward channel reports it
        so a decaying bonus can be told apart from a growing divisor.
        """
        if self.mode == "scalar":
            return None
        std = torch.sqrt(self._rms.var + self.eps)
        # Nothing counted (a state that reached here past the call-order guard with
        # count 0): var is still its 1.0 seed and the divisor would be a plausible ~1.
        # Poison it instead — no host read here — so the loss it feeds fails loud.
        std = torch.where(self._rms.count > 0, std, torch.full_like(std, float("nan")))
        if self.mode == "reward_std":
            return std
        return torch.maximum(std, self.G_max / self.g_max)

    def return_mean(self) -> Optional[Tensor]:
        """Mean of the per-env discounted-return accumulator ``G`` (``None``
        outside ``return_std``).

        The true discounted return of the raw stream, where ``denominator()``
        is its history-weighted spread — together they show how far the
        current stream has drifted from the statistics dividing it.
        """
        if self.mode != "return_std":
            return None
        return self.G.mean()

    def forward(self, reward: Tensor, done: Tensor) -> Tensor:
        """Record the step then normalize it: ``update_stats`` followed by ``normalize``."""
        self.update_stats(reward, done)
        return self.normalize(reward)

    @torch.no_grad()
    def merge_across_ranks(self, dist_ctx: DistributedContext | None = None) -> None:
        """Merge the running-std statistics across DDP ranks.

        The running norm takes the delta-snapshot Welford merge in both modes and ``G_max``
        a MAX all-reduce under ``return_std``. No-op in ``scalar`` mode or outside DDP; a
        rank whose own batches never counted learns from the merged count that statistics
        exist.
        """
        if self._rms is None:
            return
        context = DistributedContext.from_initialized() if dist_ctx is None else dist_ctx
        merge_running_norms_across_ranks([self._rms], dist_ctx=context)
        if not self._stats_recorded:
            # The merged count may have advanced through the peers alone: a rank whose own
            # batches never counted (no fresh round yet, a count-0 checkpoint) now holds
            # their statistics and a finite divisor, and must normalize like they do — a
            # guard that raised on this rank only would leave it out of the next
            # collective. One host read, only while nothing is recorded yet; the merge
            # itself has none.
            self._mark_recorded_from_state()
        if self.mode != "return_std":
            return
        import torch.distributed as dist
        context.all_reduce(self.G_max, op=dist.ReduceOp.MAX)

    def summary(self) -> str:
        """One-line description for the architecture summary (:class:`Summarizable`)."""
        if self.mode == "scalar":
            if self.scale == 1.0:
                return "RewardNormalizer  disabled (scalar identity)"
            return f"RewardNormalizer  mode=scalar  scale={self.scale}"
        if self.mode == "reward_std":
            return f"RewardNormalizer  mode=reward_std  clip={self.clip}"
        return f"RewardNormalizer  mode=return_std  gamma={self.gamma}  g_max={self.g_max}  clip={self.clip}"
