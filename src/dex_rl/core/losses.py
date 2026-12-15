"""Loss ABC and LossRegistry — core loss infrastructure.

Every loss declares the context keys it reads via its ``consumes``
attribute, and the metric keys it reports via ``produces``:

- Static losses set them as class attributes — visible at the class
  definition for grep / IDE / readers (the common case).
- Losses whose input or output set depends on instance state (e.g. an
  action head's ``dist_param_specs``, or a list of configured auxiliary
  predictions) advertise the dynamic portion with placeholder strings
  like ``"teacher_<param>"`` at the class level and overwrite
  ``self.consumes`` / ``self.produces`` in ``__init__`` with the
  resolved tuple of real keys.  That way the contract is always
  discoverable by reading the class, and the registry only has to look
  at one attribute.

``produces`` exists because a loss usually computes quantities worth
logging on the way to its scalar — the fraction of samples a surrogate
clipped, the TD target a critic regressed onto — and without a channel
to report them every caller that wanted one recomputed it from the same
inputs, outside the loss and outside its autocast region.
"""
from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor


class Loss(ABC):
    """A single loss term with declared inputs and reported metrics.

    ``consumes`` is the loss's full input contract — the registry pulls
    those keys out of the per-update context dict and passes them to
    :meth:`compute` as kwargs.  ``produces`` is its output contract: the
    metric keys :meth:`compute` returns alongside the scalar.

    For static losses (PPOClipLoss, ValueLoss, …), declare both as class
    attributes and you're done.  For losses whose input or output set
    depends on construction-time state, document the dynamic portion
    at the class level with a placeholder string (e.g.
    ``"teacher_<param>"``) and resolve it to the real keys in
    ``__init__`` by setting ``self.consumes`` / ``self.produces`` to the
    concrete tuple.

    Args:
        name:     Unique identifier — also the logging key.
        weight:   Scalar multiplier applied by the registry before summing.
        apply_at: Optimizer-group tag (``"policy"``, ``"critic"``, etc.).
    """

    consumes: Tuple[str, ...] = ()
    produces: Tuple[str, ...] = ()

    def __init__(self, name: str, weight: float = 1.0,
                 apply_at: str = "policy") -> None:
        self.name = name
        self.weight = weight
        self.apply_at = apply_at
        self.enabled = True

    @abstractmethod
    def compute(self, **kwargs) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute the loss from consumed context keys.

        Returns:
            ``(scalar, metrics)`` — the loss to be weighted and summed, and
            the metrics it reports, keyed exactly by ``produces`` (``{}`` when
            it declares none).  Each metric is a 0-dim tensor and stays on
            device; the registry detaches them.  Compute them under
            :func:`torch.no_grad` unless they are losses in their own right,
            so reporting one costs no autograd graph.
        """

    def __repr__(self) -> str:
        return (f"{self.__class__.__name__}(name={self.name!r}, "
                f"weight={self.weight}, apply_at={self.apply_at!r})")


def _log_keys(loss: Loss) -> Tuple[str, ...]:
    """Every key a loss claims in the flat log dict: its own name (under which
    the registry logs the scalar) plus the metrics it reports."""
    return (loss.name,) + tuple(loss.produces)


class LossRegistry:
    """Collection of ``Loss`` objects with context-based routing."""

    def __init__(self) -> None:
        self._losses: Dict[str, Loss] = {}

    def add(self, loss: Loss) -> None:
        """Register a loss, replacing any already registered under its name.

        Raises:
            ValueError: if the loss claims a log key another registered loss
                already claims.  Scalars and reported metrics share one flat
                log dict, so a collision would silently overwrite one of them —
                caught here, at construction, rather than on the first
                minibatch of a run.
        """
        claimed: Dict[str, str] = {}
        for other in self._losses.values():
            if other.name == loss.name:
                continue                      # being replaced, not collided with
            for key in _log_keys(other):
                claimed[key] = other.name
        for key in _log_keys(loss):
            if key in claimed:
                raise ValueError(
                    f"{type(loss).__name__} {loss.name!r} claims log key "
                    f"{key!r}, already claimed by {claimed[key]!r}. Loss names "
                    f"and reported metrics share one flat log dict.")
            claimed[key] = loss.name
        self._losses[loss.name] = loss

    def remove(self, name: str) -> None:
        del self._losses[name]

    def clear(self) -> None:
        """Drop every term, keeping this registry object: the bound optimizer steps hold it."""
        self._losses.clear()

    def __getitem__(self, name: str) -> Loss:
        return self._losses[name]

    def __contains__(self, name: str) -> bool:
        return name in self._losses

    def __len__(self) -> int:
        return len(self._losses)

    def __iter__(self):
        return iter(self._losses.values())

    def summary(self) -> str:
        """Name, type, and weight of each registered loss."""
        lines = [f"losses ({len(self._losses)}):"]
        for loss in self._losses.values():
            lines.append(f"  {loss.name}  ({type(loss).__name__})  weight={loss.weight}")
        return "\n".join(lines)

    def compute_all(
        self,
        apply_at: Optional[str] = None,
        **context,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Evaluate all matching losses, routing context by ``consumes``.

        Returns ``(total_weighted_loss, logs)``, where ``logs`` holds each
        loss's unweighted scalar under its name plus every metric it reported
        under that metric's own key. The values are **detached device
        tensors**, not floats: reading one here costs a device-to-host
        synchronization per key per minibatch, and they are only ever logged.
        Accumulate them with
        :class:`~dex_rl.utils.metrics.MetricAccumulator`, which transfers the
        whole update's worth once.

        Raises:
            ValueError: if a loss reports metric keys other than the ones it
                declares in ``produces``. :meth:`add` reserves the declared
                keys against every other loss, so an undeclared one is a key
                nothing checked for collisions.
        """
        total: Optional[Tensor] = None
        logs: Dict[str, Tensor] = {}

        for loss in self._losses.values():
            if not loss.enabled:
                continue
            if apply_at is not None and loss.apply_at != apply_at:
                continue

            kwargs = {k: context[k] for k in loss.consumes if k in context}
            scalar, metrics = loss.compute(**kwargs)

            # a unit weight adds the scalar itself: x * 1.0 is x to the bit, so the multiply
            # (and its backward) is two kernels for nothing on every weight-1 term
            weighted = scalar if loss.weight == 1.0 else loss.weight * scalar
            total = weighted if total is None else total + weighted
            if set(metrics) != set(loss.produces):
                raise ValueError(
                    f"{type(loss).__name__} {loss.name!r} reported metrics "
                    f"{tuple(metrics)} but declares produces="
                    f"{tuple(loss.produces)}.")
            # detach(): holding a graph-attached scalar for logging would keep
            # every minibatch's autograd graph alive until the metrics are read.
            logs[loss.name] = scalar.detach()
            for key, value in metrics.items():
                logs[key] = value.detach()

        if total is None:
            total = torch.tensor(0.0)

        return total, logs
