"""``soft_update`` — the Polyak interpolation, its buffer handling and its guards."""
import pytest
import torch
import torch.nn as nn

from dex_rl.utils.optim import soft_update


def _pair(seed: int = 0):
    """Two independently-initialized copies of one architecture."""
    torch.manual_seed(seed)
    target = nn.Sequential(nn.Linear(4, 8), nn.ELU(), nn.Linear(8, 3))
    source = nn.Sequential(nn.Linear(4, 8), nn.ELU(), nn.Linear(8, 3))
    return target, source


def _reference_soft_update(target, source, tau):
    """The per-parameter loop the batched implementation replaces."""
    with torch.no_grad():
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.mul_(1.0 - tau).add_(param.detach(), alpha=tau)


def test_matches_the_per_parameter_loop_bitwise():
    """Batching the update must not change the arithmetic. Bitwise, because
    these are the same ops in the same order on each tensor — anything less
    exact would mean the batched form is not the interpolation it claims."""
    batched_target, source = _pair()
    looped_target, _ = _pair()

    soft_update(batched_target, source, tau=0.05)
    _reference_soft_update(looped_target, source, tau=0.05)

    for batched, looped in zip(batched_target.parameters(),
                               looped_target.parameters()):
        assert torch.equal(batched, looped)


def test_interpolates_toward_the_source():
    target, source = _pair()
    before = [p.clone() for p in target.parameters()]
    tau = 0.25

    soft_update(target, source, tau)

    for updated, original, param in zip(target.parameters(), before,
                                        source.parameters()):
        torch.testing.assert_close(updated, (1 - tau) * original + tau * param)


def test_tau_one_copies_the_source():
    """``tau=1`` needs no separate path — the interpolation already does it."""
    target, source = _pair()
    soft_update(target, source, tau=1.0)
    for updated, param in zip(target.parameters(), source.parameters()):
        torch.testing.assert_close(updated, param)


def test_the_target_does_not_pick_up_a_gradient():
    """The target is a lagged copy, never differentiated through."""
    target, source = _pair()
    for param in source.parameters():
        param.requires_grad_(True)

    soft_update(target, source, tau=0.5)

    for param in target.parameters():
        assert param.grad_fn is None


def test_buffers_are_copied_not_interpolated():
    """A running mean has no meaningful EMA of its own, and a target
    normalizing with different statistics compares values in another space."""
    target = nn.BatchNorm1d(4)
    source = nn.BatchNorm1d(4)
    source.running_mean.fill_(3.0)

    soft_update(target, source, tau=0.01)

    torch.testing.assert_close(target.running_mean, source.running_mean)


@pytest.mark.parametrize("tau", [0.0, -0.1, 1.5])
def test_tau_outside_the_unit_interval_raises(tau):
    target, source = _pair()
    with pytest.raises(ValueError, match="tau must be in"):
        soft_update(target, source, tau)


def test_mismatched_parameter_counts_raise():
    """The per-parameter loop zipped, so a shape/count mismatch silently updated
    the shorter prefix and left the rest of the target frozen — a target that
    quietly stops tracking is exactly the failure that hides."""
    target = nn.Sequential(nn.Linear(4, 8))
    source = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 3))
    with pytest.raises(RuntimeError):
        soft_update(target, source, tau=0.5)


def test_mismatched_buffer_counts_raise():
    """The parameter path fails loud on a count mismatch because ``_foreach_``
    does; the buffer loop needs ``strict=True`` to match it.

    Buffers are the likelier mismatch: both modules here have identical
    parameters, and only the normalizer on one side moves the buffer count. A
    bare ``zip`` copied the shared prefix and left the rest of the target's
    statistics frozen at their initial values, so the target would keep
    normalizing in a space the source had long since left.
    """
    # affine=False on purpose: a normalizer with learnable scale/shift would
    # change the parameter count too, and _foreach_ would raise before the
    # buffer loop ever ran. Here both sides have exactly the Linear's two
    # parameters, so only the buffer counts (0 vs 3) disagree.
    target = nn.Sequential(nn.Linear(4, 4))
    source = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4, affine=False))
    assert len(list(target.parameters())) == len(list(source.parameters()))

    with pytest.raises(ValueError, match="zip"):
        soft_update(target, source, tau=0.5)
