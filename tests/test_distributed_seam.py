"""FSDP-readiness seam tests — verify wrap_fsdp placeholder behaves correctly."""
import pytest
from dex_rl.utils.distributed import DistributedContext


def test_wrap_fsdp_raises_not_implemented():
    ctx = DistributedContext(device="cpu", world_size=1, global_rank=0)
    import torch.nn as nn
    mod = nn.Linear(4, 4)
    with pytest.raises(NotImplementedError, match="FSDP wrapping not yet implemented"):
        ctx.wrap_fsdp(mod)


def test_wrap_fsdp_error_references_spec_doc():
    ctx = DistributedContext(device="cpu", world_size=1, global_rank=0)
    import torch.nn as nn
    try:
        ctx.wrap_fsdp(nn.Linear(4, 4))
    except NotImplementedError as e:
        # Error message should help future-me find the spec
        assert "2026-05-20-intra-node-multi-learner-design.md" in str(e)


def _ctx_and_cfg(strategy):
    import torch.nn as nn
    from dex_rl.utils.distributed import DistributedConfig, DistributedContext
    ctx = DistributedContext(device="cpu", world_size=1, global_rank=0)
    return ctx, nn.Linear(4, 4), DistributedConfig(shard_strategy=strategy)


def test_wrap_for_training_routes_fsdp_to_wrap_fsdp():
    """shard_strategy='fsdp' dispatches to the (placeholder) FSDP branch."""
    ctx, mod, cfg = _ctx_and_cfg("fsdp")
    with pytest.raises(NotImplementedError, match="FSDP"):
        ctx.wrap_for_training(mod, cfg)


def test_wrap_for_training_routes_ddp_to_wrap_ddp():
    """shard_strategy='ddp' wraps via DDP (no-op single-rank)."""
    ctx, mod, cfg = _ctx_and_cfg("ddp")
    assert ctx.wrap_for_training(mod, cfg) is mod


def test_wrap_for_training_rejects_unknown_strategy():
    ctx, mod, cfg = _ctx_and_cfg("totally_made_up")
    with pytest.raises(ValueError, match="Unknown shard_strategy"):
        ctx.wrap_for_training(mod, cfg)


def test_validate_wrapped_raises_on_bare_module_under_ddp():
    """A bare (non-DDP) module under distributed ddp fails at setup."""
    import torch.nn as nn
    from dex_rl.utils.distributed import DistributedConfig, DistributedContext
    ctx = DistributedContext(device="cpu", world_size=2, global_rank=0)
    with pytest.raises(RuntimeError, match="DDP-wrapped"):
        ctx.validate_wrapped(nn.Linear(4, 4), DistributedConfig(), name="policy")


def test_validate_wrapped_noop_single_rank():
    import torch.nn as nn
    from dex_rl.utils.distributed import DistributedConfig, DistributedContext
    ctx = DistributedContext(device="cpu", world_size=1, global_rank=0)
    ctx.validate_wrapped(nn.Linear(4, 4), DistributedConfig(), name="policy")  # no raise
