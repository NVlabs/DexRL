"""GAE kernel implementations, one module per backend.

``GAE_IMPLS`` maps each impl name to a zero-arg factory that imports and returns
its kernel callable on demand. Nothing is imported until a kernel is actually
selected, so importing this package (or ``returns.py``, which reads
``GAE_IMPLS``) never pulls in Triton/Warp — a box with only one backend
installed can still select it.
"""
from importlib import import_module


def _triton():
    return import_module(f"{__name__}.triton").compute_gae_triton


def _triton_scalar():
    return import_module(f"{__name__}.triton").compute_gae_triton_scalar


def _triton_scan():
    return import_module(f"{__name__}.triton").compute_gae_triton_scan


def _warp():
    return import_module(f"{__name__}.warp").compute_gae_warp


def _warp_tiled():
    return import_module(f"{__name__}.warp").compute_gae_warp_tiled


def _warp_scan():
    return import_module(f"{__name__}.warp").compute_gae_warp_scan


def _scan():
    return import_module(f"{__name__}.torch_scan").compute_gae_scan


# impl name -> factory returning a callable with the baseline GAE signature.
GAE_IMPLS = {
    "triton": _triton,
    "triton_scalar": _triton_scalar,
    "triton_scan": _triton_scan,
    "warp": _warp,
    "warp_tiled": _warp_tiled,
    "warp_scan": _warp_scan,
    "scan": _scan,
}

# Lazily expose each kernel as a package attribute (PEP 562) so
# ``from dex_rl.utils.kernels.gae import compute_gae_triton`` works without
# importing the other backends.
_ATTRS = {
    "compute_gae_triton": "triton",
    "compute_gae_triton_scalar": "triton_scalar",
    "compute_gae_triton_scan": "triton_scan",
    "compute_gae_warp": "warp",
    "compute_gae_warp_tiled": "warp_tiled",
    "compute_gae_warp_scan": "warp_scan",
    "compute_gae_scan": "scan",
}


def __getattr__(name):
    if name in _ATTRS:
        return GAE_IMPLS[_ATTRS[name]]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["GAE_IMPLS", *_ATTRS]
