"""Tests for the shared dotted-path class importer."""
import pytest
import torch

from dex_rl.utils.imports import import_class


def test_imports_class():
    assert import_class("torch.optim.Adam") is torch.optim.Adam


def test_imports_nested_class():
    assert (import_class("torch.optim.lr_scheduler.CosineAnnealingLR")
            is torch.optim.lr_scheduler.CosineAnnealingLR)


def test_expected_base_accepts_subclass():
    cls = import_class("torch.optim.SGD", expected_base=torch.optim.Optimizer)
    assert cls is torch.optim.SGD


@pytest.mark.parametrize("path", ["Adam", "torch", "noseparator"])
def test_non_dotted_path_raises(path):
    with pytest.raises(ValueError, match="dotted path"):
        import_class(path)


def test_missing_module_raises():
    with pytest.raises(ValueError, match="cannot import module"):
        import_class("torch.optim.nope_module.Thing")


def test_missing_attr_raises():
    with pytest.raises(ValueError, match="not found in module"):
        import_class("torch.optim.NoSuchOptimizer")


def test_not_a_class_raises():
    # torch.float32 is a dtype instance attribute of the torch module, not a class.
    with pytest.raises(ValueError, match="is not a class"):
        import_class("torch.float32")


def test_expected_base_rejects_non_subclass():
    # torch.nn.Linear is a class but not an Optimizer — must be rejected by the
    # subclass guard (a class-level check, before any instantiation).
    with pytest.raises(ValueError, match="must be a subclass of torch.optim.optimizer.Optimizer"):
        import_class("torch.nn.Linear", expected_base=torch.optim.Optimizer)


def test_guard_does_not_instantiate_on_mismatch():
    """The subclass guard must reject without invoking the target constructor.

    ``torch.nn.Linear()`` (no args) would raise ``TypeError`` if it were
    instantiated; the guard instead raises the subclass ``ValueError``, proving
    the class is never constructed when the base check fails.
    """
    with pytest.raises(ValueError, match="must be a subclass"):
        import_class("torch.nn.Linear", expected_base=torch.optim.Optimizer)
