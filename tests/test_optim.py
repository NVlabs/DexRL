"""Tests for the config-driven optimizer factory (dotted-path only)."""
import pytest
import torch

from dex_rl.utils.optim import (
    build_optimizer,
    current_lr,
    restore_optimizer_state,
    set_lr,
    tensorize_lr,
)


def _params():
    return [torch.nn.Parameter(torch.randn(3, 2))]


@pytest.mark.parametrize("path,cls", [
    ("torch.optim.Adam", torch.optim.Adam),
    ("torch.optim.AdamW", torch.optim.AdamW),
    ("torch.optim.RMSprop", torch.optim.RMSprop),
    ("torch.optim.SGD", torch.optim.SGD),
])
def test_build_each_type(path, cls):
    opt = build_optimizer(_params(), {"type": path, "lr": 1e-3})
    assert isinstance(opt, cls)
    assert opt.param_groups[0]["lr"] == 1e-3


def test_kwargs_forwarded():
    opt = build_optimizer(_params(), {"type": "torch.optim.AdamW", "lr": 1e-3,
                                      "weight_decay": 0.01, "eps": 1e-7})
    pg = opt.param_groups[0]
    assert pg["weight_decay"] == 0.01
    assert pg["eps"] == 1e-7


def test_rmsprop_specific_kwargs():
    opt = build_optimizer(_params(), {"type": "torch.optim.RMSprop", "lr": 1e-3,
                                      "alpha": 0.95, "momentum": 0.9})
    pg = opt.param_groups[0]
    assert pg["alpha"] == 0.95
    assert pg["momentum"] == 0.9


def test_sgd_momentum():
    opt = build_optimizer(_params(), {"type": "torch.optim.SGD", "lr": 1e-2, "momentum": 0.9})
    assert opt.param_groups[0]["momentum"] == 0.9


def test_betas_as_list():
    opt = build_optimizer(_params(), {"type": "torch.optim.Adam", "lr": 1e-3,
                                      "betas": [0.8, 0.99]})
    assert tuple(opt.param_groups[0]["betas"]) == (0.8, 0.99)


def test_missing_type_raises():
    with pytest.raises(ValueError, match="must declare 'type'"):
        build_optimizer(_params(), {"lr": 1e-3})


def test_missing_lr_raises():
    with pytest.raises(ValueError, match="requires 'lr'"):
        build_optimizer(_params(), {"type": "torch.optim.Adam"})


def test_short_alias_rejected():
    """Short aliases are no longer accepted — type must be a dotted path."""
    with pytest.raises(ValueError, match="dotted path"):
        build_optimizer(_params(), {"type": "adam", "lr": 1e-3})


def test_bad_kwarg_raises():
    with pytest.raises(ValueError, match="bad kwargs"):
        build_optimizer(_params(), {"type": "torch.optim.Adam", "lr": 1e-3, "bogus": 1})


def test_non_optimizer_rejected_before_instantiation():
    """A dotted path to a non-Optimizer class is rejected by the subclass guard
    (a class-level check) rather than instantiated."""
    with pytest.raises(ValueError, match="must be a subclass of torch.optim"):
        build_optimizer(_params(), {"type": "torch.nn.Linear", "lr": 1e-3})


def test_missing_attr_raises():
    with pytest.raises(ValueError, match="not found in module"):
        build_optimizer(_params(), {"type": "torch.optim.Nope", "lr": 1e-3})


def _count_device_reads():
    """Patch ``Tensor.item`` / ``Tensor.__float__`` to count host reads; returns (counter, restore)."""
    count = {"n": 0}
    orig_item, orig_float = torch.Tensor.item, torch.Tensor.__float__

    def item(self):
        count["n"] += 1
        return orig_item(self)

    def as_float(self):
        count["n"] += 1
        return orig_float(self)
    torch.Tensor.item, torch.Tensor.__float__ = item, as_float

    def restore():
        torch.Tensor.item, torch.Tensor.__float__ = orig_item, orig_float
    return count, restore


def _capturable(groups=None, lr=2.5e-4):
    params = groups if groups is not None else _params()
    return build_optimizer(params, {"type": "torch.optim.Adam", "lr": lr, "capturable": True})


def test_build_optimizer_keeps_a_float_lr_even_when_capturable():
    """The tensor lr exists for one reader -- a captured step -- and ``OffPolicy`` converts its two
    captured optimizers itself (``tensorize_lr``) when ``algo_cfg.cuda_graph`` is on. A ``capturable:
    true`` optimizer on any other run (PPO, DAgger, RND, DDP -- where capture is refused) keeps the
    float: a tensor there would buy nothing and cost a device read per metric."""
    lr = _capturable().param_groups[0]["lr"]
    assert isinstance(lr, float) and lr == pytest.approx(2.5e-4)


def test_tensorize_lr_makes_every_param_groups_lr_a_tensor_with_a_host_copy():
    """A captured step reads the lr tensor at replay; a float would be baked into the recorded
    launch. A group's own lr overrides the default, so every group is converted, each on its
    parameters' device, and the float stays beside it for the metrics. Construction only:
    stepping a capturable Adam needs a CUDA device (tests/test_off_policy_cuda_graph.py)."""
    trunk, head = _params()[0], torch.nn.Parameter(torch.randn(2))
    opt = _capturable([{"params": [trunk]}, {"params": [head], "lr": 1e-3}])
    tensorize_lr(opt)
    for group, expected in zip(opt.param_groups, (2.5e-4, 1e-3)):
        lr = group["lr"]
        assert isinstance(lr, torch.Tensor) and lr.ndim == 0 and lr.device == trunk.device
        assert lr.item() == pytest.approx(expected) and lr.host_value == pytest.approx(expected)


def test_tensorize_lr_leaves_a_non_capturable_optimizer_alone():
    opt = build_optimizer(_params(), {"type": "torch.optim.Adam", "lr": 2.5e-4})
    tensorize_lr(opt)
    assert isinstance(opt.param_groups[0]["lr"], float)
    sgd = build_optimizer(_params(), {"type": "torch.optim.SGD", "lr": 1e-2})   # no such flag
    tensorize_lr(sgd)
    assert isinstance(sgd.param_groups[0]["lr"], float)


def test_capturable_keeps_every_parameter_of_a_generator_group():
    """Finding the device must not consume a group's ``params``: a generator that lost its
    first element would leave that parameter out of the optimizer with nothing saying so."""
    net = torch.nn.Linear(2, 3)
    opt = _capturable([{"params": net.parameters()}], lr=1e-3)
    tensorize_lr(opt)
    assert sum(len(group["params"]) for group in opt.param_groups) == len(list(net.parameters()))


def test_capturable_without_parameters_raises():
    with pytest.raises(ValueError, match="empty parameter list"):
        build_optimizer([], {"type": "torch.optim.Adam", "lr": 1e-3, "capturable": True})


def test_current_lr_never_reads_the_device():
    """``OffPolicy.update`` reports the lr up to three times per update; on a captured run the
    lr is a device tensor, and a ``.item()`` there is a device-to-host synchronization each time.
    The float is kept beside the tensor (``tensorize_lr`` / ``set_lr`` / ``restore_optimizer_state``)
    and a scheduler's own host copy is preferred when one drives the lr, so the read is exact
    and sync-free for a float lr, a tensor lr, and both scheduler families."""
    from dex_rl.utils.lr_scheduler import LinearLRScheduler
    eager = build_optimizer(_params(), {"type": "torch.optim.Adam", "lr": 2.5e-4})
    tensor = _capturable()
    tensorize_lr(tensor)
    set_lr(tensor, 4e-4)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(_capturable(lr=1e-3), T_max=10)
    linear = LinearLRScheduler(eager, num_updates=10, lr_min=0.0)
    count, restore = _count_device_reads()
    try:
        assert current_lr(eager) == pytest.approx(2.5e-4)
        assert current_lr(tensor) == pytest.approx(4e-4)
        assert current_lr(cosine.optimizer, cosine) == pytest.approx(1e-3)
        assert current_lr(eager, linear) == pytest.approx(2.5e-4)
    finally:
        restore()
    assert count["n"] == 0, f"{count['n']} device read(s) in current_lr"
    for value in (current_lr(eager), current_lr(tensor)):
        assert isinstance(value, float)


def test_current_lr_refuses_a_tensor_lr_written_behind_the_three_writers():
    """A tensor lr with no host copy came from somewhere other than tensorize_lr / set_lr /
    restore_optimizer_state; reading it would sync every update, so it raises instead."""
    opt = torch.optim.Adam(_params(), lr=torch.tensor(1e-3), capturable=True)
    with pytest.raises(RuntimeError, match="no host copy"):
        current_lr(opt)


def test_set_lr_fills_a_capturable_tensor_lr_in_place_and_rebinds_a_float():
    """A scheduler value or a restored checkpoint lr reaches a captured optimizer through the
    tensor the recorded launch reads: ``set_lr`` fills that tensor (same object, new value, host
    copy refreshed) and only rebinds a group that holds a float."""
    opt = _capturable([{"params": _params()}, {"params": _params(), "lr": 1e-3}])
    tensorize_lr(opt)
    before = [g["lr"] for g in opt.param_groups]
    set_lr(opt, 5e-4)
    for group, tensor in zip(opt.param_groups, before):
        assert group["lr"] is tensor and tensor.item() == pytest.approx(5e-4)
        assert tensor.host_value == pytest.approx(5e-4)
    eager = build_optimizer(_params(), {"type": "torch.optim.Adam", "lr": 2.5e-4})
    set_lr(eager, 5e-4)
    assert isinstance(eager.param_groups[0]["lr"], float)
    assert eager.param_groups[0]["lr"] == pytest.approx(5e-4)


def test_restore_optimizer_state_keeps_the_live_lr_tensor():
    """``Optimizer.load_state_dict`` deep-copies the saved lr (a new tensor) or rebinds the group to
    the saved float; a captured graph keeps reading the tensor it recorded. The restore writes the
    saved value into the LIVE tensor and keeps that object in the group -- for a tensor checkpoint
    and for a pre-tensor-lr float checkpoint alike -- and a float group stays float."""
    trunk, head = _params()[0], torch.nn.Parameter(torch.randn(2))
    opt = _capturable([{"params": [trunk]}, {"params": [head], "lr": 1e-3}])
    tensorize_lr(opt)
    live = [g["lr"] for g in opt.param_groups]
    state = opt.state_dict()
    state["param_groups"][0]["lr"] = torch.tensor(4e-4)          # a tensor checkpoint
    state["param_groups"][1]["lr"] = 2e-3                          # a float checkpoint
    restore_optimizer_state(opt, state)
    for group, tensor, expected in zip(opt.param_groups, live, (4e-4, 2e-3)):
        assert group["lr"] is tensor, "the recorded tensor must stay the group's lr"
        assert tensor.item() == pytest.approx(expected) and tensor.host_value == pytest.approx(expected)
    eager = build_optimizer(_params(), {"type": "torch.optim.Adam", "lr": 2.5e-4})
    saved = eager.state_dict()
    saved["param_groups"][0]["lr"] = 7e-4
    restore_optimizer_state(eager, saved)
    assert isinstance(eager.param_groups[0]["lr"], float)
    assert eager.param_groups[0]["lr"] == pytest.approx(7e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_tensorize_lr_moves_an_off_device_tensor_lr_to_the_parameters():
    """A tensor lr found on another device (a checkpoint mapped to the host, or written by another
    rank) is moved to the parameters' device, where the fused kernel reads it, and gets its host copy."""
    param = torch.nn.Parameter(torch.randn(3, 2, device="cuda"))
    opt = build_optimizer([param], {"type": "torch.optim.Adam", "lr": 2.5e-4, "capturable": True})
    opt.param_groups[0]["lr"] = torch.tensor(4e-4)                # host tensor, as map_location="cpu"
    tensorize_lr(opt)
    lr = opt.param_groups[0]["lr"]
    assert isinstance(lr, torch.Tensor) and lr.device == param.device
    assert lr.item() == pytest.approx(4e-4) and lr.host_value == pytest.approx(4e-4)
