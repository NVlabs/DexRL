"""Frozen copy of the on-policy buffer SlotBuffer replaced — the byte-identity oracle.
Never imported by production code; deleted only when the pin it serves is."""
from typing import Dict, Tuple

import torch
from torch import Tensor

from dex_rl.core.types import is_rnn_state_key

_DTYPE_MAP = {"float32": torch.float32, "float64": torch.float64, "float16": torch.float16,
              "int32": torch.int32, "int64": torch.int64, "bool": torch.bool}


class Buffer:
    """The slice of the legacy base the legacy buffer relied on, frozen with it."""

    def __init__(self) -> None:
        self._batch_tensors: Dict[str, Tensor] = {}
        self._declared_batch_keys: set = set()

    def create_from_specs(self, specs) -> None:
        for spec in specs:
            dtype = _DTYPE_MAP.get(spec.dtype, torch.float32)
            if not spec.per_timestep and spec.time_steps == 0:
                self._declared_batch_keys.add(spec.name)
                continue
            self.create_tensor(spec.name, spec.shape, dtype=dtype, time_steps=spec.time_steps)

    def set_batch_tensor(self, name: str, value: Tensor) -> None:
        self._batch_tensors[name] = value.detach()

    def get_batch_tensor(self, name: str) -> Tensor:
        return self._batch_tensors[name]

    @property
    def declared_batch_keys(self) -> set:
        return set(self._declared_batch_keys)


class LegacyOnPolicyBuffer(Buffer):
    """
    On-policy rollout buffer with GAE-Lambda return computation.

    Supports both single-env (N=1) and vectorized (N>1) environments.

    Storage layout:
        N=1:  tensors are (T, *shape)       — no env dim
        N>1:  tensors are (T, N, *shape)    — time-first, env-second

    Custom-time tensors (``time_steps > 0`` in TensorSpec) use a reduced
    first dimension — useful for data that doesn't align with the per-step
    timeline (e.g. RNN initial states at BPTT window boundaries).

    All tensors are GPU-resident when device != "cpu".

    Args:
        rollout_horizon:  Steps collected per rollout (T).
        num_envs:         Number of parallel environments (N). Default 1.
        device:           Torch device for all buffer tensors.
    """

    def __init__(self, rollout_horizon: int, num_envs: int = 1,
                 device: str = "cpu") -> None:
        self.T = rollout_horizon
        self.N = num_envs
        self.device = device
        super().__init__()
        self._tensors: Dict[str, Tensor] = {}
        self._batch_data_keys: set = set()  # custom-time tensors (written via add_batch_data)
        self._step: int = 0
        # Pre-allocated training views — populated in-place via get_*_view().
        # Allocated lazily on first call; reused across updates to match
        # rl_games' "allocate once, copy_() forever" pattern.
        self._flat_cache: Dict[str, Tensor] = {}
        self._flat_rnn_cache: Dict[str, Tensor] = {}
        self._seq_cache: Dict[str, Tensor] = {}
        self._rnn_initial_cache: Dict[str, Tensor] = {}

    # ------------------------------------------------------------------
    # Buffer ABC
    # ------------------------------------------------------------------

    def create_tensor(self, name: str, shape: Tuple,
                      dtype: torch.dtype = torch.float32,
                      time_steps: int = 0) -> None:
        """
        Allocate a named tensor.

        time_steps=0 (default):
            N=1  → (T, *shape)
            N>1  → (T, N, *shape)

        time_steps>0 (custom time dim):
            N=1  → (time_steps, *shape)
            N>1  → (time_steps, N, *shape)
            Written via add_batch_data(name, idx, value) instead of add_timestep.
        """
        t = time_steps if time_steps > 0 else self.T
        if self.N > 1:
            full_shape = (t, self.N) + shape
        else:
            full_shape = (t,) + shape
        self._tensors[name] = torch.zeros(
            full_shape, dtype=dtype, device=self.device
        )
        if time_steps > 0:
            self._batch_data_keys.add(name)

    @property
    def declared_keys(self) -> set:
        return set(self._tensors.keys())

    def add_timestep(self, **tensors: Tensor) -> None:
        """Write one timestep. All keys must be pre-declared via
        create_tensor() / create_from_specs() before the first write."""
        for name, val in tensors.items():
            if name not in self._tensors:
                raise KeyError(
                    f"Tensor '{name}' not declared. Call create_tensor() or "
                    f"create_from_specs() before add_timestep()."
                )
            if name in self._batch_data_keys:
                continue  # written via add_batch_data, not per-step
            self._tensors[name][self._step].copy_(val.detach())
        self._step += 1

    def add_state_snapshot(self, name: str, value: Tensor) -> None:
        """Store a recurrent-state snapshot for the window holding the next write.

        The buffer owns the placement so callers need no window arithmetic; here
        the windows tile the rollout, so the current step maps straight onto one.
        """
        snapshots = self._tensors[name]
        self.add_batch_data(name, self._step * snapshots.shape[0] // self.T, value)

    def add_batch_data(self, name: str, idx: int, value: Tensor) -> None:
        """Write to a custom-time tensor by index.

        For data that doesn't align with the per-step timeline — e.g.
        RNN initial states at BPTT window boundaries.

        Args:
            name:  Tensor name (must be declared with time_steps > 0).
            idx:   Index along the time dimension.
            value: Value to write, shape ``(N, *shape)`` or ``(*shape,)`` for N=1.
        """
        self._tensors[name][idx].copy_(value.detach())

    def get_data(self) -> Dict[str, Tensor]:
        """Return all rollout data (per-timestep + batch + custom-time) in one dict."""
        data = dict(self._tensors)
        data.update(self._batch_tensors)
        data["T"] = self.T
        data["N"] = self.N
        return data

    # ------------------------------------------------------------------
    # Pre-allocated training views (zero-allocation update path)
    # ------------------------------------------------------------------

    def _matches_tn_layout(self, v: Tensor) -> bool:
        """True iff ``v`` has the per-step ``(T, N, *)`` (or ``(T, *)`` for N=1)
        layout that flatten/window expect."""
        if not isinstance(v, Tensor) or v.dim() == 0:
            return False
        if self.N > 1:
            return v.dim() >= 2 and v.shape[0] == self.T and v.shape[1] == self.N
        return v.dim() >= 1 and v.shape[0] == self.T

    def get_flat_view(
        self, extra: Dict[str, Tensor] = None,
    ) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """Return pre-allocated ``(view, rnn_initials)`` for feed-forward training.

        Populated in-place from rollout tensors plus ``extra`` (algo-side
        outputs like advantages / returns). Reuses the same memory across
        updates — zero allocation after the first call.

        ``view`` holds ``(T*N, *)`` non-RNN tensors. ``rnn_initials``
        holds per-(env, step) ``(T*N, layers, units)`` hidden-state
        initials for ``_rnn_*`` keys — present when the buffer carries
        per-step RNN snapshots (i.e. the seq_length=1 path, where each
        sample owns the LSTM state at its own timestep). The seq_length
        > 1 BPTT path uses :meth:`get_seq_view` instead.

        Tensors that don't match the ``(T, N, *)`` layout (e.g.
        ``terminal_value`` with shape ``(N,)``) are skipped here.
        """
        total = self.T * self.N
        sources = dict(self._tensors)
        if extra:
            sources.update(extra)

        seen = set()
        seen_rnn = set()
        for name, v in sources.items():
            if is_rnn_state_key(name):
                # Per-(env, step) hidden initials — only flattenable when
                # the RNN tensor's custom time dim equals T (seq_length=1
                # specs). Other shapes belong to :meth:`get_seq_view`.
                if not isinstance(v, Tensor):
                    continue
                if self.N > 1:
                    if not (v.dim() >= 3 and v.shape[0] == self.T
                            and v.shape[1] == self.N):
                        continue
                    rnn_shape = (total,) + v.shape[2:]
                else:
                    if not (v.dim() >= 2 and v.shape[0] == self.T):
                        continue
                    rnn_shape = v.shape
                seen_rnn.add(name)
                cache = self._flat_rnn_cache
                if (name not in cache or cache[name].shape != rnn_shape
                        or cache[name].dtype != v.dtype):
                    cache[name] = torch.empty(rnn_shape, dtype=v.dtype,
                                              device=self.device)
                if self.N > 1:
                    cache[name].copy_(v.transpose(0, 1).reshape(rnn_shape))
                else:
                    cache[name].copy_(v)
                continue
            if not self._matches_tn_layout(v):
                continue
            flat_shape = ((total,) + v.shape[2:]) if self.N > 1 else v.shape
            seen.add(name)
            cache = self._flat_cache
            if (name not in cache or cache[name].shape != flat_shape
                    or cache[name].dtype != v.dtype):
                cache[name] = torch.empty(flat_shape, dtype=v.dtype,
                                          device=self.device)
            if self.N > 1:
                cache[name].copy_(v.transpose(0, 1).reshape(flat_shape))
            else:
                cache[name].copy_(v)

        for k in list(self._flat_cache.keys()):
            if k not in seen:
                del self._flat_cache[k]
        for k in list(self._flat_rnn_cache.keys()):
            if k not in seen_rnn:
                del self._flat_rnn_cache[k]
        return self._flat_cache, self._flat_rnn_cache

    def get_seq_view(
        self, seq_length: int, extra: Dict[str, Tensor] = None,
    ) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """Return pre-allocated ``(num_windows, seq_length, *)`` view + RNN initials.

        Handles both ``_rnn_*`` layouts: the full ``(T, N, *)`` shape and the
        reduced ``(num_windows_per_env, N, *)`` shape from custom-time RNN tensors.
        """
        assert self.T % seq_length == 0, (
            f"T={self.T} must be divisible by seq_length={seq_length}")
        windows_per_env = self.T // seq_length
        num_windows = windows_per_env * self.N

        sources = dict(self._tensors)
        if extra:
            sources.update(extra)

        seen_seq = set()
        for name, v in sources.items():
            if is_rnn_state_key(name) or not self._matches_tn_layout(v):
                continue
            if self.N > 1:
                seq_shape = (num_windows, seq_length) + v.shape[2:]
            else:
                seq_shape = (windows_per_env, seq_length) + v.shape[1:]
            seen_seq.add(name)
            cache = self._seq_cache
            if (name not in cache or cache[name].shape != seq_shape
                    or cache[name].dtype != v.dtype):
                cache[name] = torch.empty(seq_shape, dtype=v.dtype,
                                          device=self.device)
            if self.N > 1:
                perm = v.permute(1, 0, *range(2, v.dim()))
                tail = perm.shape[2:]
                windowed = perm.reshape(self.N, windows_per_env, seq_length, *tail)
                cache[name].copy_(windowed.reshape(seq_shape))
            else:
                cache[name].copy_(v.reshape(windows_per_env, seq_length, *v.shape[1:]))

        seen_rnn = set()
        for name, v in sources.items():
            if not (is_rnn_state_key(name) and isinstance(v, Tensor)):
                continue
            seen_rnn.add(name)
            if self.N > 1:
                if v.shape[0] == self.T:
                    # Legacy full-size: stride to extract window boundaries.
                    perm = v.permute(1, 0, *range(2, v.dim()))
                    sliced = perm[:, ::seq_length]
                else:
                    # Already reduced (windows_per_env, N, *): just permute.
                    perm = v.permute(1, 0, *range(2, v.dim()))
                    sliced = perm
                rnn_shape = (num_windows,) + sliced.shape[2:]
                windowed = sliced.reshape(rnn_shape)
            else:
                windowed = v[::seq_length] if v.shape[0] == self.T else v
                rnn_shape = windowed.shape
            cache = self._rnn_initial_cache
            if (name not in cache or cache[name].shape != rnn_shape
                    or cache[name].dtype != v.dtype):
                cache[name] = torch.empty(rnn_shape, dtype=v.dtype,
                                          device=self.device)
            cache[name].copy_(windowed)

        for k in list(self._seq_cache.keys()):
            if k not in seen_seq:
                del self._seq_cache[k]
        for k in list(self._rnn_initial_cache.keys()):
            if k not in seen_rnn:
                del self._rnn_initial_cache[k]

        return self._seq_cache, self._rnn_initial_cache

    def reset(self) -> None:
        """Clear step pointer. Tensor memory (incl. caches) is reused."""
        self._step = 0
        self._batch_tensors.clear()

    def close(self) -> None:
        """Release all tensor memory."""
        self._tensors.clear()
        self._batch_tensors.clear()
        self._batch_data_keys.clear()
        self._flat_cache.clear()
        self._flat_rnn_cache.clear()
        self._seq_cache.clear()
        self._rnn_initial_cache.clear()
        self._step = 0
