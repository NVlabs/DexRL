"""Compatibility shims for Isaac Sim / numpy / scipy version mismatches."""
import math


def patch_scipy():
    """Fix scipy._lib._util.prod missing in newer scipy + older numpy combos.

    Isaac Sim containers sometimes have scipy/numpy version mismatches
    where scipy._lib._util.prod was removed but is still referenced.
    """
    try:
        import scipy._lib._util
        if not hasattr(scipy._lib._util, "prod"):
            scipy._lib._util.prod = math.prod
    except ImportError:
        pass
