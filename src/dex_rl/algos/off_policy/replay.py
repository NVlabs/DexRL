"""Off-policy replay draws — the ALGORITHM's, not the buffer's.

The buffer stores slots and hands back rows; it knows nothing about n-step
returns, bootstraps or truncation. This module is where an off-policy learner
draws the rows its update reads, using only the buffer's generic primitives:
``draw_anchors`` (a ``span``-row window), ``gather`` (per-step rows),
``gather_boundary`` (declared per-slot fields), and ``end_draw`` (release read
ownership after gathers, including on failure). A draw returns rows, not
targets: the reward (and any ``window_keys`` asked for) over the whole ``n_step``
window as ``(B, n_step)``, every other field at the anchor row, the bootstrap
observation ``next_<key>`` at the row the window's first episode boundary
selects, and that boundary itself — ``window_steps`` (``K``, the transitions the
window keeps) and ``window_terminated`` — which the draw had to search
(:func:`dex_rl.utils.returns.nstep_window_boundary`) to pick the bootstrap row
(:func:`dex_rl.utils.returns.bootstrap_offset`) and hands on so nothing is
searched twice. The discounting, the bootstrap mask and the entropy correction
are the algorithm's, computed inside its critic step (``OffPolicy.reduce_windows``)
so a recording replays them with the rest of the update — as PPO computes its
advantages in the update, not in the buffer.

Boundary bootstrap: if the learner declared a per-slot ``terminal_<key>`` (the
observation ``s_T`` after the last step) for every bootstrap key, the n-step
window may end at the slot's boundary observation — so ``span = n_step`` and
one additional anchor is recovered. Without it ``span = n_step + 1`` reserves
an observation row. Default replay without boundary fields excludes the last
``n_step`` anchors; logical replay reads successor slots and trailing replay
reads TensorSpec-declared context appended to each nominal horizon.

Truncation bootstrap (``algo_cfg.truncation_bootstrap``): under the default
``pre_timeout`` a window that ends in a time-limit truncation bootstraps off the
observation the truncated step started from (the env auto-reset before emitting
its successor). Under ``terminal_obs`` the collector stored that successor per
step as ``final_<key>`` (from ``info["final_obs"]``), so the truncated window's
``next_<key>`` is read from that field at the truncated step's own row, the
offset stays at ``K`` and nothing is re-counted. ``final_<key>`` is a per-step
field, ``(T, N, *obs)``; it is not the per-slot boundary ``terminal_<key>``.
The buffer does not interpret returns or bootstrap masks.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
from torch import Tensor

from dex_rl.core.buffer import Buffer
from dex_rl.core.replay_sampler import ReplaySampler
from dex_rl.utils.returns import bootstrap_offset, nstep_window_boundary

#: Per-step fields every n-step draw reads over the whole window: the reward the reduction
#: sums and the boundary flags the draw searches.
REQUIRED_FIELDS = ("reward", "terminated", "truncated")


def _terminal_field(next_key: str) -> str:
    """The per-slot boundary field holding ``s_T`` for ``next_key`` (``obs`` →
    ``terminal_obs``). The naming convention is the algorithm's; the buffer only
    stores and returns a field by this name."""
    return f"terminal_{next_key}"


def _final_field(next_key: str) -> str:
    """The PER-STEP field holding the observation step ``t`` led to (``obs`` →
    ``final_obs``), written by the collector from ``info["final_obs"]`` under
    ``truncation_bootstrap: terminal_obs``. Not the per-slot boundary
    ``terminal_<key>`` (:func:`_terminal_field`)."""
    return f"final_{next_key}"


def _terminal_bootstrap_declared(buffer: Buffer, next_keys: Sequence[str]) -> bool:
    """Whether every bootstrap key has its ``terminal_<key>`` boundary field declared, so
    the n-step window may end at the slot's boundary observation (``span = n_step``)."""
    return all(_terminal_field(k) in buffer.declared_batch_keys for k in next_keys)


def _gather_bootstrap(buffer: Buffer, rows: Tensor, cols: Optional[Tensor],
                      keys: Sequence[str], terminal: bool) -> Dict[str, Tensor]:
    """Bootstrap obs at ``rows``; a row of ``T`` reads the slot's ``s_T``
    (``terminal_<key>``) when declared; otherwise the buffer resolves rows
    according to its window mode."""
    if not terminal:
        return buffer.gather(rows, cols, keys)
    at_T = rows == buffer.T
    if not bool(at_T.any()):
        return buffer.gather(rows, cols, keys)
    safe = torch.where(at_T, torch.full_like(rows, buffer.T - 1), rows)
    out = buffer.gather(safe, cols, keys)
    boundary_slots = cols[at_T] if cols is not None else None
    term = buffer.gather_boundary(boundary_slots, [_terminal_field(k) for k in keys])
    idx = torch.nonzero(at_T, as_tuple=False).flatten()
    for k in keys:
        out[k] = out[k].clone()
        out[k][idx] = term[_terminal_field(k)].to(out[k].dtype)
    return out


def draw_nstep(
    buffer: Buffer,
    batch_size: int,
    *,
    strategy: ReplaySampler,
    n_step: int,
    next_keys: Sequence[str],
    window_keys: Sequence[str] = (),
    truncation_bootstrap: str = "pre_timeout",
) -> Dict[str, Tensor]:
    """Draw ``batch_size`` n-step windows: the reward and ``window_keys`` over the window,
    every other field at the anchor row, the window's boundary (``window_steps``,
    ``window_terminated``) and the bootstrap observation ``next_<key>`` for each of
    ``next_keys``.

    Two-phase: reward / boundary flags / ``window_keys`` (a stored log-probability, say)
    are gathered over the ``n_step`` window as ``(B, n_step)``; obs-sized fields at exactly
    the anchor row and the bootstrap row, so obs never pay for the window. The bootstrap
    row is the window's first episode boundary's successor, or the truncated step's own
    row under ``pre_timeout`` (:func:`~dex_rl.utils.returns.bootstrap_offset`);
    ``truncation_bootstrap`` is one of :data:`dex_rl.utils.returns.TRUNCATION_BOOTSTRAPS`
    (see the module docstring), and ``terminal_obs`` needs ``final_<key>`` declared per
    step for every ``next_keys`` entry. The boundary flags themselves stay at the anchor
    row in the batch; the search's result travels as the two ``window_*`` fields.
    """
    if n_step < 1:
        raise ValueError(f"n_step must be >= 1, got {n_step}")
    for key in next_keys:
        if key not in buffer.timestep_keys:
            raise KeyError(
                f"next_keys requests '{key}' but it is not declared. "
                f"Declared: {sorted(buffer.timestep_keys)}")
        if truncation_bootstrap == "terminal_obs" and _final_field(key) not in buffer.timestep_keys:
            raise KeyError(
                f"truncation_bootstrap='terminal_obs' needs '{_final_field(key)}' declared per "
                f"step (the algorithm declares it and the collector writes it from "
                f"info['final_obs']). Declared: {sorted(buffer.timestep_keys)}")
    terminal = _terminal_bootstrap_declared(buffer, next_keys)
    span = n_step if terminal else n_step + 1
    rows, cols = buffer.draw_anchors(strategy, batch_size, span=span)
    try:
        window = rows.unsqueeze(1) + torch.arange(n_step, device=rows.device)
        summed = ["reward"] + [k for k in window_keys if k != "reward"]
        small = buffer.gather(window, cols, list(REQUIRED_FIELDS) + summed[1:])
        steps, ended_terminated, ended_truncated = nstep_window_boundary(
            small["terminated"], small["truncated"]
        )
        offset = bootstrap_offset(steps, ended_truncated, truncation_bootstrap=truncation_bootstrap)

        batch = buffer.gather(
            rows, cols, [k for k in sorted(buffer.timestep_keys) if k not in summed]
        )
        batch.update({k: small[k] for k in summed})
        batch["window_steps"] = steps
        batch["window_terminated"] = ended_terminated
        bootstrap = _gather_bootstrap(buffer, rows + offset, cols, list(next_keys), terminal)
        if truncation_bootstrap == "terminal_obs":
            # A truncated window's offset is K, the first row of the next episode;
            # its true successor sits on the truncated step's own row (offset K − 1)
            # under ``final_<key>``. Gathered for every window and selected with
            # ``where`` — no host read of the truncation mask.
            final = buffer.gather(rows + offset - 1, cols, [_final_field(k) for k in next_keys])
            for key in next_keys:
                nxt = bootstrap[key]
                mask = ended_truncated.reshape(-1, *([1] * (nxt.dim() - 1)))
                bootstrap[key] = torch.where(mask, final[_final_field(key)].to(nxt.dtype), nxt)
        for key, value in bootstrap.items():
            batch[f"next_{key}"] = value
        return batch
    finally:
        buffer.end_draw()


def draw_sequences(
    buffer: Buffer,
    batch_size: int,
    *,
    strategy: ReplaySampler,
    seq_length: int,
    burn_in: int,
    n_step: int,
    stride: Optional[int] = None,
) -> Dict[str, Tensor]:
    """Draw contiguous ``burn_in + seq_length + n_step`` windows for a recurrent
    update: every per-step field over the whole span, ``(B, span, ...)``, plus the
    stored recurrent state at each window's start (``snapshot_at``). Per training
    step ``t`` its n-step sub-window sits at span positions
    ``[burn_in + t, burn_in + t + n_step)``, which the algorithm's reduction reads.
    Recurrent variant of :func:`draw_nstep`; the span includes the bootstrap
    context. Logical mode may resolve it across physical slots; no per-slot boundary
    field is used."""
    if seq_length < 1:
        raise ValueError(f"seq_length must be >= 1, got {seq_length}")
    if burn_in < 0:
        raise ValueError(f"burn_in must be >= 0, got {burn_in}")
    if n_step < 1:
        raise ValueError(f"n_step must be >= 1, got {n_step}")
    stride = seq_length if stride is None else stride
    if stride < 1 or seq_length % stride:
        raise ValueError(
            f"stride must be >= 1 and divide seq_length={seq_length}, got {stride}. A stride that "
            f"does not divide the window would put window starts on a grid the stored-state "
            f"snapshots are not written on.")

    span = burn_in + seq_length + n_step
    starts, cols = buffer.draw_anchors(strategy, batch_size, span=span, stride=stride)
    try:
        rows = starts.unsqueeze(1) + torch.arange(span, device=starts.device)
        batch = buffer.gather(rows, cols, sorted(buffer.timestep_keys))
        batch.update(buffer.snapshot_at(starts, cols))
        return batch
    finally:
        buffer.end_draw()
