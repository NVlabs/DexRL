"""dex-rl blocks built on the neural_blocks framework.

Importing this package triggers registration of all dex-rl blocks
with the neural_blocks registry.
"""

from dex_rl.nn import blocks  # noqa: F401  — triggers block registration

__all__ = ["blocks"]
