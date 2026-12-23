"""Micro-batches: a minibatch cut into equal parts whose gradients are accumulated.

``micro_batch_size`` on an update block bounds the rows one forward and backward hold. The
gradient step is unchanged: the parts' losses, each weighted by one over their number, sum to
the minibatch's mean loss, and the optimizer steps once. Every quantity that is defined over
the whole minibatch -- the count of the rows a masked term finds usable, a statistic that
advances once per minibatch, the moments a minibatch's advantages are normalized by, a draw
made once per minibatch -- is computed once, before the minibatch is cut, and handed to its
parts: the schedule computes it on the host from the update's view and adds it to every part's
step inputs under :data:`WHOLE_MINIBATCH_PREFIX`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from torch import Tensor

#: Prefix of the step inputs the schedule computes over a whole minibatch before cutting it and
#: hands to each of its micro-batches. A minibatch taken whole carries none.
WHOLE_MINIBATCH_PREFIX = "_minibatch_"


def micro_batch_samples(
    micro_batch_size: int | None, *, minibatch_size: int, seq_length: int, where: str
) -> int | None:
    """The samples per micro-batch, or None when the block declares none.

    A sample is a row, or a window of ``seq_length`` rows under recurrent training: the unit
    a minibatch is planned in.

    Args:
        micro_batch_size: The block's ``micro_batch_size``, in ``minibatch_size``'s unit.
        minibatch_size: The block's ``minibatch_size``.
        seq_length: Rows per sample.
        where: The block's name, for the refusal.

    Raises:
        ValueError: The micro-batch does not cut the minibatch into equal parts of whole
            samples.
    """
    if micro_batch_size is None:
        return None
    if type(micro_batch_size) is not int or micro_batch_size <= 0:
        raise ValueError(
            f"{where}.micro_batch_size must be a positive integer or null, got {micro_batch_size!r}"
        )
    if minibatch_size % micro_batch_size:
        raise ValueError(
            f"{where}.micro_batch_size={micro_batch_size} does not divide "
            f"{where}.minibatch_size={minibatch_size}: a minibatch is cut into equal micro-batches"
        )
    if micro_batch_size % seq_length:
        raise ValueError(
            f"{where}.micro_batch_size={micro_batch_size} is not a whole number of the update's "
            f"{seq_length}-row sequences"
        )
    return micro_batch_size // seq_length


def check_micro_batches_cut(
    samples: int, *, minibatch_samples: int, micro_samples: int, where: str
) -> None:
    """Refuse a batch whose shorter last minibatch is not a whole number of micro-batches.

    Args:
        samples: The samples an update holds.
        minibatch_samples: Samples per minibatch.
        micro_samples: Samples per micro-batch, a divisor of ``minibatch_samples``.
        where: The block's name, for the refusal.
    """
    tail = samples % minibatch_samples
    if tail % micro_samples:
        raise ValueError(
            f"{where}: the update's {samples} samples leave a last minibatch of {tail}, which "
            f"micro-batches of {micro_samples} do not cut into equal parts. Choose a "
            f"minibatch_size that divides the batch, or a micro_batch_size that divides {tail}."
        )


def split_minibatch(
    idx: slice | Tensor, micro_samples: int | None, total: int
) -> list[slice | Tensor]:
    """A planned minibatch's samples, cut into its micro-batches before anything is gathered.

    Args:
        idx: The minibatch's samples: a contiguous slice of the view, or their indices (S,).
        micro_samples: Samples per micro-batch; None leaves the minibatch whole.
        total: The view's sample count, which resolves a slice.

    Returns:
        The parts in order, each a slice or an index tensor as ``idx`` is.
    """
    if micro_samples is None:
        return [idx]
    if isinstance(idx, slice):
        start, stop, stride = idx.indices(total)
        if stride != 1:
            raise ValueError(f"a minibatch slice has stride 1, got {stride}")
        count = stop - start
    else:
        start, count = 0, idx.numel()
    if count % micro_samples:
        raise ValueError(
            f"a minibatch of {count} samples does not cut into micro-batches of {micro_samples}"
        )
    bounds = range(start, start + count, micro_samples)
    if isinstance(idx, slice):
        return [slice(low, low + micro_samples) for low in bounds]
    return [idx[low : low + micro_samples] for low in bounds]


def part_rows(rows: Tensor, part: int, parts: int) -> Tensor:
    """One micro-batch's rows of a tensor that holds an entry per row of its minibatch.

    Args:
        rows: The whole minibatch's entries in its order (R, ...).
        part: The micro-batch's position among the minibatch's.
        parts: The equal micro-batches the minibatch is cut into (:func:`split_minibatch`).
    """
    return rows.unflatten(0, (parts, -1))[part]


def whole_minibatch_entries(batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """The entries of a micro-batch's step inputs that the schedule computed over its whole
    minibatch (:data:`WHOLE_MINIBATCH_PREFIX`), for the loss context; none in a minibatch
    taken whole."""
    return {name: value for name, value in batch.items() if name.startswith(WHOLE_MINIBATCH_PREFIX)}


def merge_part_metrics(parts: Sequence[Mapping[str, Tensor]]) -> dict[str, Tensor]:
    """A minibatch's metrics from its micro-batches': each metric averaged over the parts that
    report it. The parts are equal, so a per-row mean averages exactly, and so does a sum
    over a part's usable rows divided by the minibatch's count per part; the gradient norm
    comes with the last part alone."""
    if len(parts) == 1:
        return dict(parts[0])
    merged: dict[str, Tensor] = {}
    for name in dict.fromkeys(name for part in parts for name in part):
        values = [part[name] for part in parts if name in part]
        merged[name] = sum(values[1:], values[0]) / len(values)
    return merged
