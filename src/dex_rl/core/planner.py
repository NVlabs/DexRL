"""Minibatch planning — WHICH samples compose each minibatch, in what order.

The update loop (:meth:`Algorithm._iter_minibatch_plan`, then
:meth:`Algorithm._gather_minibatch`) owns the *mechanics* of a minibatch: the
gather, the per-window RNN initial states, the ``_batch_idx`` / ``_epoch``
bookkeeping. It does not own the *composition* decision — that is a
:class:`MinibatchPlanner`, which yields ``(epoch, idx)`` pairs and nothing else.

Splitting the two is what lets the data plane change how a batch is composed
(staleness-stratified, filter-and-refill, prioritized) without touching the
loop, and lets the loop keep one implementation across flat and sequence mode.

Three contracts every planner honours:

``covers_all_once``
    ``True`` means each epoch visits every one of ``total`` samples exactly once
    — the yielded indices are a permutation of ``range(total)``. Two PPO
    features assume this: the target-anchor log-prob snapshot is filled at
    epoch 0 and read at later epochs, so a sample skipped at epoch 0 is read
    uninitialized; dist-param writeback updates the visited rows in place and
    later minibatches read them as the reference. An algorithm declares which
    of those it has active in ``requires_full_coverage`` and refuses a planner
    that cannot promise the permutation — at construction, not mid-update.
    (RND is *not* on the list: it trains its predictor on whichever rows a
    minibatch visits and reads nothing it did not write.)

epoch order
    Epochs arrive in order ``0 .. num_epochs-1`` and are never interleaved.
    PPO and DAgger key their per-epoch work — the obs-normalizer freeze, the
    cross-rank normalizer merge, the per-epoch LR step, the target pre-pass
    fill — on the ``_epoch`` transition the loop stamps, *not* on a minibatch
    count, so a planner is free to cut an epoch into however many minibatches
    it needs (the last may be shorter than ``chunk``). The loop raises on an
    out-of-order epoch. Coverage within an epoch is ``covers_all_once``'s
    business, above.

``meta``
    The per-sample metadata columns available for this update, keyed by name
    (:data:`dex_rl.core.buffer.META_COLUMNS` — the schema is the base
    Buffer's, this module only reads it). Every :class:`~dex_rl.buffers.SlotBuffer`
    read carries all of them, one value per slot repeated over its steps — a
    local round is a single version, a dex_scale batch may span several. A
    planner that needs a column it does not find raises naming the column and
    where it comes from — never falls back to a silently uniform plan.
"""
from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, Optional, Tuple, Union

import torch
from torch import Tensor

from dex_rl.core.buffer import META_COLUMNS

Index = Union[slice, Tensor]
Plan = Iterator[Tuple[int, Index]]



def extract_planner_metadata(view: dict[str, Tensor], total: int) -> dict[str, Tensor]:
    """Reduce declared slot metadata to one value per flat sample or uniform window.

    Args:
        view: Flat or sequence-window training tensors.
        total: Number of samples or windows presented to the planner.

    Raises:
        ValueError: If a metadata column varies within a sequence window.
    """
    metadata = {}
    for name in META_COLUMNS:
        if name not in view:
            continue
        column = view[name].reshape(total, -1)
        if column.shape[1] > 1 and not torch.equal(column, column[:, :1].expand_as(column)):
            raise ValueError(
                f"metadata column {name!r} varies within a sequence window; "
                "slot metadata must be uniform across a window's steps for "
                "the planner to see one value per window. "
                f"column_shape={tuple(view[name].shape)}, planner_units={total}, "
                f"first_field={next(iter(view))!r}, "
                f"first_shape={tuple(next(iter(view.values())).shape)}"
            )
        metadata[name] = column[:, 0]
    return metadata


class MinibatchPlanner(ABC):
    """Decide the ``(epoch, idx)`` sequence one update trains on.

    Subclasses are constructed from ``algo_cfg.planner`` (``type`` is a dotted
    class path; remaining keys are constructor kwargs) via :func:`build_planner`.
    """

    #: See module docstring. Every concrete planner must declare this itself —
    #: there is deliberately no inherited value. A planner that forgot it
    #: would otherwise inherit ``True``, pass the construction-time check, and
    #: let the target-anchor snapshot / RND / dist-param writeback misbehave
    #: silently at runtime, which is the exact failure the check exists to
    #: catch. Enforced at class-definition time by ``__init_subclass__``.
    covers_all_once: bool

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        from dex_rl.core.plugin import register_builtin, require_declarations
        require_declarations(cls, MinibatchPlanner, ("covers_all_once",),
                             "True if each epoch visits every sample exactly once, else False")
        register_builtin(cls, MinibatchPlanner)

    @abstractmethod
    def plan(
        self,
        total: int,
        chunk: int,
        num_epochs: int,
        *,
        device: torch.device,
        can_slice: bool,
        meta: Dict[str, Tensor],
    ) -> Plan:
        """Yield ``(epoch, idx)`` for every minibatch of the update.

        Args:
            total:      Samples in the training view — flat steps ``T*N`` in
                        flat mode, windows in sequence mode. The algorithm
                        computes this; the planner never re-derives it from
                        ``seq_length``.
            chunk:      Samples per minibatch, in the same unit as ``total``.
            num_epochs: Passes over the data.
            device:     Where index tensors must live.
            can_slice:  The algorithm can gather with a Python ``slice`` (no
                        shuffle, flat mode). A planner may yield a ``slice`` for
                        a contiguous run only when this is ``True``; otherwise
                        it yields an index tensor.
            meta:       Per-sample metadata columns, see :data:`META_COLUMNS`.

        Epochs must arrive in order and never interleave — see the module
        docstring; the loop enforces it. The number of minibatches per epoch
        is the planner's (``ceil(total / chunk)`` for a permutation), and the
        last one may be shorter than ``chunk``.
        """

    @staticmethod
    def require_meta(meta: Dict[str, Tensor], name: str, planner: str) -> Tensor:
        """Return ``meta[name]`` or raise naming the column and its producer."""
        col = meta.get(name)
        if col is None:
            dtype = META_COLUMNS.get(name, "not a declared metadata column")
            raise ValueError(
                f"{planner} needs the per-sample column {name!r} ({dtype}; see "
                f"dex_rl.core.buffer), which this batch does not carry. Every "
                f"SlotBuffer read carries the metadata columns; a training view "
                f"assembled without the buffer does not.")
        return col


class EpochPermutation(MinibatchPlanner):
    """Today's composition, unchanged: each epoch is one fresh permutation
    (or the identity order) cut into consecutive chunks.

    This is the implicit planner when ``algo_cfg.planner`` is absent, taking
    ``shuffle`` from ``algo_cfg.shuffle_data`` — it is not a user-selected
    planner, so that the flat/sequence split stays derived from ``seq_length``
    rather than becoming a second knob to keep in step. It handles both modes
    from ``(total, chunk)`` alone.
    """

    covers_all_once = True

    def __init__(self, shuffle: bool) -> None:
        """Bind ``shuffle``: a fresh permutation per epoch when True, identity order (and the
        slice fast path) when False."""
        self.shuffle = bool(shuffle)

    def plan(self, total, chunk, num_epochs, *, device, can_slice, meta) -> Plan:
        """One permutation (or identity order) per epoch, cut into consecutive ``chunk``-sized
        minibatches; yields slices when ``can_slice``."""
        for ep in range(num_epochs):
            order = (torch.randperm(total, device=device) if self.shuffle
                     else torch.arange(total, device=device))
            for start in range(0, total, chunk):
                end = min(start + chunk, total)
                yield ep, (slice(start, end) if can_slice else order[start:end])


def build_planner(
    cfg: Optional[Union[str, Dict[str, Any]]],
    *,
    shuffle: bool,
    block_path: str = "algo_cfg.planner",
) -> MinibatchPlanner:
    """Construct the planner for ``algo_cfg.planner``.

    Absent (``None`` / empty) means :class:`EpochPermutation` with the
    algorithm's ``shuffle_data``. Present means ``type`` names a
    :class:`MinibatchPlanner` — a bare built-in name (``EpochPermutation``,
    ``VersionStratifiedBatchSampler``) or a third-party dotted path — resolved through
    :func:`~dex_rl.core.plugin.build_plugin`; every other key is a constructor
    kwarg. Misconfiguration raises here, not at the first update.

    A planner whose constructor takes ``shuffle`` (both shipped planners do)
    gets it from ``shuffle_data``, which the algorithm already owns (it also
    decides the slice fast path). Spelling it a second time in the block is
    accepted only when it agrees, so the two knobs can never drift apart
    silently.
    """
    import dex_rl.algos.batch_samplers  # noqa: F401  — registers the shipped planners' bare names
    from dex_rl.core.plugin import build_plugin, normalize_block, resolve_plugin_class
    block = normalize_block(cfg, block_path)
    if block is None:
        return EpochPermutation(shuffle=shuffle)
    cls = resolve_plugin_class(str(block["type"]), base=MinibatchPlanner, block=block_path)
    if "shuffle" in inspect.signature(cls).parameters:
        stated = block.get("shuffle")
        if stated is not None and bool(stated) != bool(shuffle):
            parent_path = block_path.rsplit(".", 1)[0]
            raise ValueError(
                f"{block_path}: {cls.__name__} shuffle={stated!r} disagrees with "
                f"{parent_path}.shuffle_data={shuffle!r}; state it once, as shuffle_data.")
        block["shuffle"] = bool(shuffle)
    return build_plugin(block, base=MinibatchPlanner, default=EpochPermutation, block=block_path)
