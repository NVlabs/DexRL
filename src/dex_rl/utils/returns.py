"""Return and advantage computation utilities.

Algorithms call these functions to assemble training targets from raw buffer rows.
"""
from typing import Optional, Tuple

import torch
from torch import Tensor

from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.kernels.gae import GAE_IMPLS

#: Where a time-limit truncation bootstraps (see ``bootstrap_offset``).
TRUNCATION_BOOTSTRAPS = ("pre_timeout", "terminal_obs")


def compute_gae_torch(
    values: Tensor,
    rewards: Tensor,
    dones: Tensor,
    terminal_value: Tensor,
    terminal_done: Tensor,
    gamma: float,
    lam: float,
    truncated: Optional[Tensor] = None,
) -> tuple:
    """Compute GAE-Lambda advantages and returns (eager PyTorch loop).

    This is the reference implementation; :func:`compute_gae` dispatches here
    for ``gae_impl="torch"`` and to fused CUDA kernels otherwise.

    Works with both single-env ``(T,)`` and vectorized ``(T, N)`` tensors.

    Args:
        values:         Value predictions ``(T,)`` or ``(T, N)``.
        rewards:        Rewards ``(T,)`` or ``(T, N)``.
        dones:          Done flags ``(T,)`` or ``(T, N)``.
        terminal_value: Bootstrap value ``()`` or ``(N,)``.
        terminal_done:  Bootstrap done ``()`` or ``(N,)``.
        gamma:          Discount factor.
        lam:            GAE lambda.
        truncated:      Optional truncation flags for time-limit correction.

    Returns:
        ``(advantages, returns)`` with same shape as inputs.
    """
    T = values.shape[0]
    advantages = torch.zeros_like(rewards)
    last_adv = torch.zeros_like(terminal_value)

    for t in reversed(range(T)):
        if t == T - 1:
            next_val = terminal_value
            next_nonterminal = 1.0 - terminal_done.float()
        else:
            next_val = values[t + 1]
            next_nonterminal = 1.0 - dones[t + 1].float()
        reward_t = rewards[t]
        if truncated is not None:
            reward_t = reward_t + gamma * values[t] * truncated[t]
        delta = reward_t + gamma * next_val * next_nonterminal - values[t]
        last_adv = delta + gamma * lam * next_nonterminal * last_adv
        advantages[t] = last_adv

    returns = advantages + values
    return advantages, returns


def compute_gae(
    values: Tensor,
    rewards: Tensor,
    dones: Tensor,
    terminal_value: Tensor,
    terminal_done: Tensor,
    gamma: float,
    lam: float,
    truncated: Optional[Tensor] = None,
    *,
    gae_impl: str = "torch",
    truncation_discount: Tensor | None = None,
) -> tuple:
    """Compute GAE-Lambda advantages and returns, selecting an implementation.

    ``gae_impl="torch"`` (default) runs the eager :func:`compute_gae_torch`
    loop; any key of :data:`GAE_IMPLS` selects a fused CUDA kernel. Kernels are
    CUDA-only and strict — a kernel that can't run raises rather than silently
    falling back. The positional signature matches :func:`compute_gae_torch`;
    ``gae_impl`` is keyword-only.

    ``truncation_discount`` optionally supplies the per-row discount for a
    timeout's executed prefix. Continuing transitions still use ``gamma``
    (the full decision interval). Apply the correction before dispatch so
    eager and fused kernels share the same timeout semantics.
    """
    if truncation_discount is not None:
        if truncated is None:
            raise ValueError("truncation_discount requires truncated flags")
        if truncation_discount.shape != values.shape:
            raise ValueError("truncation_discount must have the same shape as values")
        rewards = rewards + truncation_discount * values * truncated
        truncated = None
    base_kwargs = dict(
        values=values,
        rewards=rewards,
        dones=dones,
        terminal_value=terminal_value,
        terminal_done=terminal_done,
        gamma=gamma,
        lam=lam,
        truncated=truncated,
    )
    if not gae_impl or gae_impl == "torch":
        return compute_gae_torch(**base_kwargs)
    if gae_impl not in GAE_IMPLS:
        raise ValueError(
            f"unknown gae_impl {gae_impl!r}; choices: {['torch', *GAE_IMPLS]}"
        )
    if values.device.type != "cuda":
        raise RuntimeError(
            f"gae_impl={gae_impl!r} requires CUDA tensors; got "
            f"{values.device.type!r} (use gae_impl='torch' on CPU)"
        )
    if gae_impl in ("warp", "warp_tiled", "warp_scan") and values.dtype not in (
        torch.float32,
        torch.float16,
    ):
        raise RuntimeError(
            f"gae_impl={gae_impl!r} supports fp32/fp16 only; got {values.dtype}"
        )
    return GAE_IMPLS[gae_impl]()(**base_kwargs)


def nstep_window_boundary(
    terminated: Tensor,
    truncated: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Where each ``(B, n)`` transition window meets its first episode boundary.

    The window is cut at the first step flagged ``terminated`` or ``truncated``; a step
    flagged both counts as terminated (no bootstrap). Searched once per window: the replay
    draw runs it to pick the bootstrap row (:func:`bootstrap_offset`) and hands the result
    on to the algorithm's reduction (:func:`compute_n_step_rewards`) as ``window_steps`` /
    ``window_terminated``, so the search is not repeated inside the recorded step.

    Args:
        terminated: ``(B, n)`` bool — transition ended the episode (MDP terminal).
        truncated:  ``(B, n)`` bool — transition hit the time limit.

    Returns:
        ``(steps, ended_terminated, ended_truncated)``:

        - ``steps`` ``(B,)`` int64 — ``K``, the transitions the window keeps: the boundary
          step's offset plus one, or ``n`` without a boundary.
        - ``ended_terminated`` ``(B,)`` bool — the window ended in a termination.
        - ``ended_truncated`` ``(B,)`` bool — the window ended in a truncation.
    """
    if terminated.dim() != 2:
        raise ValueError(f"n-step windows are (B, n), got {tuple(terminated.shape)}")
    if terminated.dtype != torch.bool or truncated.dtype != torch.bool:
        raise TypeError(
            f"terminated/truncated must be bool, got {terminated.dtype}/{truncated.dtype}"
        )

    batch, n = terminated.shape
    device = terminated.device
    done = terminated | truncated

    # S_k — 1 up to and including the boundary step, 0 after it.
    survived = torch.cumprod(
        torch.cat([torch.ones(batch, 1, device=device), (~done[:, :-1]).to(torch.float32)], dim=1),
        dim=1,
    )

    # First boundary inside the window: exactly one nonzero entry per row when
    # present (later boundaries are zeroed by ``survived``), so argmax is exact.
    boundary = done.to(torch.float32) * survived
    has_boundary = boundary.sum(dim=1) > 0
    last_step = torch.where(
        has_boundary, boundary.argmax(dim=1),
        torch.full((batch,), n - 1, device=device, dtype=torch.int64))

    at_boundary = last_step.unsqueeze(1)
    ended_terminated = terminated.gather(1, at_boundary).squeeze(1) & has_boundary
    ended_truncated = (truncated.gather(1, at_boundary).squeeze(1)
                       & has_boundary & ~ended_terminated)
    return last_step + 1, ended_terminated, ended_truncated


def compute_n_step_rewards(
    rewards: Tensor,
    steps: Tensor,
    ended_terminated: Tensor,
    gamma: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Reduce an n-step transition window into the parts of a bootstrapped TD target.

    The off-policy counterpart of :func:`compute_gae`: instead of a whole
    ``(T, N)`` rollout it consumes ``B`` independent windows of ``n`` consecutive
    transitions (as drawn by :func:`~dex_rl.algos.off_policy.replay.draw_nstep` over
    :meth:`~dex_rl.core.buffer.Buffer.draw_anchors` / :meth:`~dex_rl.core.buffer.Buffer.gather`)
    and returns everything needed for

    ``y = nstep_reward + discount · bootstrap_mask · Q(next_·, a')``.

    The window is cut at its first episode boundary, found once by
    :func:`nstep_window_boundary` and passed in as ``steps`` / ``ended_terminated``. A
    **termination** ends it with no bootstrap. A **truncation** (time limit) ends it
    with the bootstrap on; *where* that bootstrap is taken from is the draw's decision
    (:func:`bootstrap_offset`), not this reduction's, which is the same under either
    ``truncation_bootstrap`` mode. Pure device arithmetic on fixed shapes, so the
    algorithm runs it inside its recorded critic step.

    Args:
        rewards:          ``(B, n)`` rewards of the ``n`` transitions from the sampled step.
        steps:            ``(B,)`` int64 — ``K``, the transitions the window keeps.
        ended_terminated: ``(B,)`` bool — the window ended in a termination.
        gamma:            Discount factor.

    Returns:
        ``(nstep_reward, discount, bootstrap_mask, step_weights)``:

        - ``nstep_reward`` ``(B,)`` — ``Σ_k γ^k S_k r_{t+k}`` with survival
          ``S_k = 1[k < K]`` (1 up to and including the boundary step), so rewards past
          the boundary drop out.
        - ``discount`` ``(B,)`` — ``γ^K`` for the ``K`` accumulated steps.
        - ``bootstrap_mask`` ``(B,)`` — 0 when the window ended in a termination.
        - ``step_weights`` ``(B, n)`` — ``γ^k · S_k``, the per-step discount already
          zeroed past the boundary. Returned so any *other* per-step quantity can
          be reduced identically without recomputing the survival mask: SAC's
          multi-step entropy correction sums ``log π`` against exactly these.
    """
    if rewards.dim() != 2:
        raise ValueError(
            f"compute_n_step_rewards expects (B, n) windows, got {tuple(rewards.shape)}"
        )
    batch, n = rewards.shape
    if steps.shape != (batch,) or ended_terminated.shape != (batch,):
        raise ValueError(
            f"steps / ended_terminated must be ({batch},) for {batch} windows, got "
            f"{tuple(steps.shape)} / {tuple(ended_terminated.shape)}"
        )
    if steps.dtype != torch.int64 or ended_terminated.dtype != torch.bool:
        raise TypeError(
            f"steps must be int64 and ended_terminated bool, got "
            f"{steps.dtype}/{ended_terminated.dtype}"
        )
    positions = torch.arange(n, device=rewards.device)
    survived = (positions < steps.unsqueeze(1)).to(rewards.dtype)
    step_weights = survived * gamma ** positions.to(rewards.dtype)
    nstep_reward = (rewards * step_weights).sum(dim=1)
    return (
        nstep_reward,
        gamma ** steps.to(rewards.dtype),
        (~ended_terminated).to(rewards.dtype),
        step_weights,
    )


def bootstrap_offset(
    steps: Tensor,
    ended_truncated: Tensor,
    *,
    truncation_bootstrap: str,
) -> Tensor:
    """The row each window bootstraps from, as an offset from its anchor row.

    A window of ``K`` kept transitions (``steps``, from :func:`nstep_window_boundary`)
    bootstraps from the observation at offset ``K`` — the boundary step's successor, or the
    row after the window without a boundary. A window that ended in a truncation is the
    exception the mode decides: under ``"pre_timeout"`` the true ``s_{t+K}`` is unobservable
    (the env auto-resets before emitting the next observation), so the bootstrap is taken
    off the observation the truncated transition *started* from, offset ``K − 1`` — the
    off-policy analogue of the ``reward + γ·V(s_t)·truncated`` correction
    :func:`compute_gae_torch` applies on-policy. Under ``"terminal_obs"`` the env has
    reported that observation (``info["final_obs"]``, stored per step by the collector as
    ``final_<key>``), the offset stays at ``K`` and the draw reads the field at the
    truncated step's own row.

    The pre-timeout bootstrap (only) RE-COUNTS the boundary reward: with the window
    truncating at offset ``k``, the target holds ``γ^k·r_k`` in the reward sum
    *and* ``γ^{k+1}·Q(s_k, a')`` where ``Q(s_k,·) ≈ r_k + γV(s_{k+1})`` — an
    upward bias of about ``γ^{k+1}·r_k`` on every time-limit transition (and
    the truncation step's ``log π`` enters ``step_weights``-reduced quantities
    the same way). Deliberate: it is the price of not observing ``s_{t+1}``,
    shared with the on-policy correction above so the two paths value a
    timeout identically rather than one of them inventing a different bias.

    Args:
        steps:           ``(B,)`` int64 — ``K``, the transitions the window keeps.
        ended_truncated: ``(B,)`` bool — the window ended in a truncation.
        truncation_bootstrap:
                         Where a window that ended in a truncation bootstraps — one of
                         ``TRUNCATION_BOOTSTRAPS``.

    Returns:
        ``(B,)`` int64 — the row offset of the observation to bootstrap from.
    """
    if truncation_bootstrap not in TRUNCATION_BOOTSTRAPS:
        raise ValueError(
            f"truncation_bootstrap must be one of {TRUNCATION_BOOTSTRAPS}, got "
            f"{truncation_bootstrap!r}"
        )
    if truncation_bootstrap == "terminal_obs":
        return steps
    return steps - ended_truncated.to(torch.int64)


def reduce_intermediate_steps(values: Tensor, step_weights: Tensor) -> Tensor:
    """Discounted, survival-masked sum over a window's *interior* steps.

    Drops k=0. The soft Bellman backup carries an entropy term at every step
    from t+1 onward — the action at t is given, so its log-probability is not
    part of Q(s_t, a_t) — and the step at the bootstrap is accounted for by
    the target's own entropy term rather than here.
    """
    return (values * step_weights)[:, 1:].sum(dim=1)


def _merge_rank_moments(
    count: Tensor, total: Tensor, m2: Tensor, context: DistributedContext,
) -> tuple[Tensor, Tensor]:
    """Pool every rank's ``(count, sum, sum of squares about its own mean)`` into the group's
    mean and population variance, in one collective.

    Each rank writes its float64 triple into its own slot of a zero ``(world_size, 3, ...)``
    buffer and the buffer is summed, which hands every rank every triple intact. The merge is
    the parallel-variance formula of Chan et al.: the pooled second moment is the sum of the
    per-rank centered moments plus the between-rank spread ``Σ nᵢ (mᵢ − M)²`` — exact when the
    ranks' rows share a large common offset, where the pooled ``Σx² − N·M²`` cancels. A rank
    with no rows contributes zeros (its between-rank term is ``0²/1``).
    """
    rows = torch.zeros((context.world_size, 3) + count.shape, dtype=torch.float64,
                       device=count.device)
    rows[context.global_rank] = torch.stack([count, total, m2])
    context.all_reduce(rows)
    counts, totals, centered = rows.unbind(1)
    pooled_count = counts.sum(0).clamp(min=1.0)
    mean = totals.sum(0) / pooled_count
    between = (totals - counts * mean).square() / counts.clamp(min=1.0)
    var = (centered.sum(0) + between.sum(0)) / pooled_count
    return mean, var


def normalize_advantages(
    advantages: Tensor,
    eps: float = 1e-8,
    *,
    cross_rank: bool = False,
    dist_ctx: DistributedContext | None = None,
) -> Tensor:
    """Standardize advantages to zero mean, unit variance over the full input.

    ``cross_rank`` pools the moments across ranks so every rank standardizes by the
    global statistics (no-op outside a multi-rank group): one all-reduce carries every
    rank's count, sum and centered second moment, merged by :func:`_merge_rank_moments`.
    One float64 copy of the rows carries the moments and the output.
    """
    if cross_rank:
        context = DistributedContext.from_initialized() if dist_ctx is None else dist_ctx
        if context.is_distributed:
            # One float64 copy of the rows carries the moments and, in place, the output: the
            # squares of FP16 rows (and of FP32 rows beyond ~1e19) overflow in their own dtype,
            # and a denominator cast to FP16 loses eps, so neither the second moment nor the
            # division is formed in the input dtype.
            flat64 = advantages.reshape(-1).to(torch.float64, copy=True)   # a float64 input must not be normalized in place
            count = torch.tensor(float(flat64.numel()), device=flat64.device, dtype=torch.float64)
            total = flat64.sum()
            m2 = (flat64 - total / count.clamp(min=1.0)).square().sum()
            mean, var = _merge_rank_moments(count, total, m2, context)
            flat64.sub_(mean).div_(var.sqrt() + eps)
            return flat64.to(advantages.dtype).reshape(advantages.shape)
    # unbiased=False (population variance) matches the cross-rank branch above,
    # so single-rank and multi-rank runs standardize identically.
    return (advantages - advantages.mean()) / (advantages.std(unbiased=False) + eps)


def normalize_value_targets(
    values: Tensor,
    returns: Tensor,
    value_normalizer,
    update_from: str = "values_and_returns",
    fresh: Optional[Tensor] = None,
) -> tuple:
    """Normalize value predictions and returns with a running normalizer.

    ``update_from`` selects which tensors advance the running stats:
    ``values_and_returns`` (both) or ``returns`` (targets only). ``fresh`` is
    the bool mask of rows no update has trained on yet (see
    :func:`dex_rl.core.buffer.fresh_rows`); only those rows advance the stats,
    every row is normalized. ``None`` means all rows are fresh.

    Returns ``(norm_values, norm_returns)``.
    """
    update_values = update_from == "values_and_returns"

    def _fresh(x: Tensor) -> Tensor:
        return x if fresh is None else x[fresh]

    if update_values:
        value_normalizer.update(_fresh(values).unsqueeze(-1))
    norm_values = value_normalizer.normalize(values.unsqueeze(-1)).squeeze(-1).detach()
    value_normalizer.update(_fresh(returns).unsqueeze(-1))
    norm_returns = value_normalizer.normalize(returns.unsqueeze(-1)).squeeze(-1).detach()
    return norm_values, norm_returns
