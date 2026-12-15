"""Reproducibility utilities."""
import random
import time

import numpy as np
import torch


def set_seed(seed: int = 42, rank_offset: int = 0) -> int:
    """Seed all RNGs for reproducibility.

    Args:
        seed:        Base seed. Pass ``-1`` to use current time.
        rank_offset: Added to seed (e.g. ``global_rank`` for multi-GPU).

    Returns:
        The effective seed used.
    """
    if seed == -1:
        seed = int(time.time())
    seed += rank_offset

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True

    return seed
