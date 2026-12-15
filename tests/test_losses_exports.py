"""The losses package exports only terms the algorithms consume."""
import re
from pathlib import Path

import dex_rl.algos.losses as losses
from dex_rl.core.losses import Loss

_PKG = Path(losses.__file__).resolve().parent
_ROOT = _PKG.parents[1]


def test_every_exported_loss_has_a_consumer_outside_the_package():
    """An exported ``Loss`` nobody constructs is dead code the registry never sees: each one
    must be named by a module outside ``dex_rl.algos.losses``."""
    sources = [p.read_text() for p in _ROOT.rglob("*.py") if _PKG not in p.parents]
    exported = [name for name in losses.__all__
                if isinstance(getattr(losses, name), type) and issubclass(getattr(losses, name), Loss)]
    assert len(exported) > 10
    unconsumed = [name for name in exported if not any(re.search(rf"\b{name}\b", src) for src in sources)]
    assert unconsumed == []
