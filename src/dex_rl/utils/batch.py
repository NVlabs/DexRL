"""Rollout data reshaping utilities.

Pure functions that reshape raw ``(T, N, *)`` rollout data into training-ready
formats.  The buffer returns data via ``get_data()``, these functions reshape it.
The algorithm controls shuffling and slicing.
"""
from typing import Dict, Tuple

from torch import Tensor

from dex_rl.core.types import is_rnn_state_key


def flatten_rollout(
    data: Dict[str, Tensor],
    T: int,
    N: int,
    extra: Dict[str, Tensor] = None,
) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
    """Reshape ``(T, N, *)`` rollout tensors to ``(T*N, *)`` for feed-forward training.

    Args:
        data:   Raw rollout data from ``buffer.get_data()``.
        T:      Rollout horizon.
        N:      Number of environments.
        extra:  Optional algo-computed tensors to reshape alongside.

    Returns:
        ``(view, rnn_initials)`` where:
        - ``view``: flat ``(T*N, *)`` tensors for non-RNN keys.
        - ``rnn_initials``: per-(env, step) initial hidden states for
          ``_rnn_*`` keys, flattened to ``(T*N, layers, units)``. Each
          sample carries the recurrent state at the start of *that*
          timestep — so when a minibatch samples by index ``idx``, the
          matching hidden state slices in lockstep. This is what lets
          ``minibatch_size != num_envs`` work in the seq_length=1 path.
          Empty dict when no ``_rnn_*`` keys are present in ``data``.
    """
    all_tensors = dict(data)
    if extra:
        all_tensors.update(extra)
    total = T * N
    view: Dict[str, Tensor] = {}
    rnn_initials: Dict[str, Tensor] = {}
    for k, v in all_tensors.items():
        if not isinstance(v, Tensor) or v.dim() == 0:
            continue
        if is_rnn_state_key(k):
            # Flatten per-(env, step) hidden state — same layout as obs.
            # Only valid in the seq_length=1 path (where ``_rnn_*``'s
            # custom time dim equals T). Other shapes (reduced-time
            # windows) belong to ``window_rollout``.
            if N > 1 and v.dim() >= 3 and v.shape[0] == T and v.shape[1] == N:
                rnn_initials[k] = v.transpose(0, 1).reshape(total, *v.shape[2:])
            elif N == 1 and v.dim() >= 2 and v.shape[0] == T:
                rnn_initials[k] = v
            continue
        # Only reshape tensors with the expected (T, N, *) or (T, *) layout
        if N > 1 and v.dim() >= 2 and v.shape[0] == T and v.shape[1] == N:
            view[k] = v.transpose(0, 1).reshape(total, *v.shape[2:])
        elif N == 1 and v.dim() >= 1 and v.shape[0] == T:
            view[k] = v
        # Skip batch-level tensors (terminal_value, etc.)
    return view, rnn_initials


def window_rollout(
    data: Dict[str, Tensor],
    T: int,
    N: int,
    seq_length: int,
    extra: Dict[str, Tensor] = None,
) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
    """Window ``(T, N, *)`` rollout tensors for BPTT training.

    Args:
        data:       Raw rollout data from ``buffer.get_data()``.
        T:          Rollout horizon.
        N:          Number of environments.
        seq_length: BPTT window length.
        extra:      Optional algo-computed tensors to window alongside.

    Returns:
        ``(seqs, rnn_initials)`` where:
        - ``seqs``: ``(num_windows, seq_length, *)`` — non-RNN tensors
        - ``rnn_initials``: ``(num_windows, layers, units)`` — first step of each window
    """
    assert T % seq_length == 0, f"T={T} must be divisible by seq_length={seq_length}"
    num_windows = (T // seq_length) * N

    all_tensors = dict(data)
    if extra:
        all_tensors.update(extra)

    seqs: Dict[str, Tensor] = {}
    for name, t in all_tensors.items():
        if not isinstance(t, Tensor) or t.dim() == 0 or is_rnn_state_key(name):
            continue
        # Skip batch-level tensors that don't have (T, N, *) layout
        if N > 1 and (t.dim() < 2 or t.shape[0] != T or t.shape[1] != N):
            continue
        if N == 1 and t.shape[0] != T:
            continue
        if N > 1:
            perm = t.permute(1, 0, *range(2, t.dim()))
            tail = perm.shape[2:]
            perm = perm.reshape(N, T // seq_length, seq_length, *tail)
            seqs[name] = perm.reshape(num_windows, seq_length, *tail)
        else:
            tail = t.shape[1:]
            seqs[name] = t.reshape(T // seq_length, seq_length, *tail)

    rnn_keys = {k for k in all_tensors if isinstance(all_tensors.get(k), Tensor)
                and is_rnn_state_key(k)}
    rnn_initials: Dict[str, Tensor] = {}
    for name in rnn_keys:
        t = all_tensors[name]
        # RNN tensors may already have reduced time dim (num_windows, N, ...)
        # from TensorSpec(time_steps=num_windows). Detect by checking if
        # first dim matches T (old full-size) or is smaller (already reduced).
        if N > 1:
            if t.shape[0] == T:
                # Legacy full-size: stride to extract window boundaries
                perm = t.permute(1, 0, *range(2, t.dim()))
                perm = perm[:, ::seq_length]
                rnn_initials[name] = perm.reshape(num_windows, *perm.shape[2:])
            else:
                # Already reduced (num_windows_per_env, N, ...): just permute+reshape
                perm = t.permute(1, 0, *range(2, t.dim()))
                rnn_initials[name] = perm.reshape(num_windows, *perm.shape[2:])
        else:
            if t.shape[0] == T:
                rnn_initials[name] = t[::seq_length]
            else:
                rnn_initials[name] = t

    return seqs, rnn_initials


def flatten_seq(t: Tensor, seq_length: int) -> Tensor:
    """Flatten sequence batch ``(B, T, ...) → (B*T, ...)`` when ``seq_length > 1``.

    Feed-forward batches (dim < 2) are returned unchanged.
    """
    if seq_length > 1 and t.dim() >= 2:
        return t.reshape(t.shape[0] * t.shape[1], *t.shape[2:])
    return t
