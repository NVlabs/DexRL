"""Shared bus/spec utilities used by Block and Loss.

`KeySpec` is the wiring schema both Block and Loss accept for `inputs`
and `outputs` — either:
  - list  (positional): `[bus_key, ...]`
  - dict  (named):      `{param_or_result_name: bus_key}`

`ImplOutput` is the return-shape contract for `_forward_impl` /
`_compute_impl` — a Tensor (or shallow container of tensors) that the
helpers below match against the spec.

Free functions:
  - `read_spec(bus, spec, validator=None)`
        Translate bus → (args, kwargs) for an `_impl` call.
  - `write_spec(spec, result, validator=None)`
        Map an `_impl` result back to {bus_key: value} per `spec`.

The optional `validator` is a pure `Callable[[Tensor], None]` — checks
the tensor itself and raises on failure. `read_spec` / `write_spec`
catch its error and re-raise with the offending bus key (and Input/
Output label) attached.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from torch import Tensor

# inputs/outputs can be a list (positional) or a dict (named mapping)
KeySpec = Union[List[str], Dict[str, str]]

# Concrete return shape of `_*_impl` — tensor or shallow container of tensors.
ImplOutput = Union[Tensor, Tuple[Tensor, ...], List[Tensor], Dict[str, Tensor]]

# A validator inspects a tensor and raises on bad shape/properties.
Validator = Callable[[Tensor], None]


def bus_keys(spec: KeySpec) -> set:
    """Return the set of bus keys referenced by a `KeySpec`."""
    if isinstance(spec, dict):
        return set(spec.values())
    if isinstance(spec, list):
        return set(spec)
    raise TypeError(
        f"KeySpec must be a dict or list, got {type(spec).__name__}"
    )


def flatten_outputs(result: ImplOutput) -> List[Tensor]:
    """Flatten one level of nested tuples/lists into a flat list of tensors."""
    if isinstance(result, Tensor):
        return [result]
    flat: List[Tensor] = []
    for item in result:
        if isinstance(item, (tuple, list)):
            flat.extend(item)
        else:
            flat.append(item)
    return flat


def check_bus_shape(t: Tensor) -> None:
    """Bus tensors must have at least a batch dim.

    ``(B,)`` per-sample scalars (e.g. ``log_prob``, ``entropy``,
    ``value`` in RL) are valid; 0-D scalars (single global values)
    belong on ``Block.aux``, not the bus.

    The framework does not enforce rank beyond this — sequence- vs
    flat-shape consistency between blocks is a per-block contract.
    Blocks with stricter input requirements should validate at the
    boundary of their ``_forward_impl``.
    """
    if t.dim() < 1:
        raise ValueError(
            f"shape {tuple(t.shape)}, expected at least 1 dim (B, ...)"
        )


def check_scalar(t: Tensor) -> None:
    """Loss components must be 0-dim scalar tensors."""
    if t.dim() != 0:
        raise ValueError(
            f"shape {tuple(t.shape)}, expected a scalar (0 dims)"
        )


def _validate(validator: Validator, key: str, t: Tensor, label: str) -> None:
    """Run `validator(t)`; on failure, re-raise with bus-key + label context."""
    try:
        validator(t)
    except Exception as e:
        raise type(e)(f"{label} '{key}' {e}") from e


def read_spec(
    bus: Dict[str, Tensor],
    spec: KeySpec,
    validator: Optional[Validator] = None,
) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    """Translate `bus` → (args, kwargs) per `spec`.

    Dict spec → kwargs (missing keys pass None for optional state).
    List spec → positional args (missing keys raise KeyError).
    `validator(value)` runs on each present tensor before binding.
    """
    if isinstance(spec, list):
        args: List[Any] = []
        for key in spec:
            if key not in bus:
                raise KeyError(
                    f"Required bus key '{key}' not found. "
                    f"Available: {sorted(bus.keys())}"
                )
            if validator is not None:
                _validate(validator, key, bus[key], "Input")
            args.append(bus[key])
        return tuple(args), {}
    elif isinstance(spec, dict):
        kwargs: Dict[str, Any] = {}
        for param, key in spec.items():
            t = bus.get(key)
            if t is not None and validator is not None:
                _validate(validator, key, t, "Input")
            kwargs[param] = t
        return (), kwargs
    else:
        raise TypeError(
            f"KeySpec must be a dict or list, got {type(spec).__name__}"
        )


def write_spec(
    spec: KeySpec,
    result: ImplOutput,
    validator: Optional[Validator] = None,
) -> Dict[str, Tensor]:
    """Map an `_*_impl` result to {bus_key: value} per `spec`.

    Pure function — never mutates anything. Caller decides whether to
    write the dict to a bus, accumulate it as components, etc.

      Dict spec   <-> dict result   (each spec param must appear in result)
      List spec   <-> tuple/list/Tensor result (lengths must match after flatten)

    `validator(value)` runs on each value before returning.
    """
    if isinstance(spec, dict):
        if not isinstance(result, dict):
            raise TypeError(
                f"Dict outputs spec requires dict return, "
                f"got {type(result).__name__}"
            )
        missing = [r for r in spec if r not in result]
        if missing:
            raise KeyError(
                f"Result missing keys {missing} declared in outputs spec"
            )
        out = {key: result[r] for r, key in spec.items()}
    elif isinstance(spec, list):
        if isinstance(result, dict):
            raise TypeError(
                "List outputs spec requires Tensor/tuple/list return, got dict"
            )
        flat = flatten_outputs(result)
        if len(flat) != len(spec):
            raise ValueError(
                f"List outputs has {len(spec)} keys but result has {len(flat)} values"
            )
        out = dict(zip(spec, flat))
    else:
        raise TypeError(
            f"KeySpec must be a dict or list, got {type(spec).__name__}"
        )
    if validator is not None:
        for key, val in out.items():
            _validate(validator, key, val, "Output")
    return out
