"""A clamp-era free log-sigma (plain log-sigma, no space marker) converts on load into the
pre-tanh raw the head stores under finite log_std_bounds, so warm starts keep their sigma."""
import math

import pytest
import torch

from dex_rl.nn.blocks.action_heads.gaussian import (
    LEGACY_LOG_STD_MARGIN,
    GaussianActionHeadBlock,
    GaussianActionHeadConfig,
)

IN, A = 8, 4


def _head(log_std_bounds, log_std_init=-2.0, sigma_mode="free", **sigma_kwargs):
    cfg = dict(input_dim=IN, action_dim=A, log_std_init=log_std_init, mean_activation="none",
               sigma_mode=sigma_mode, log_std_bounds=list(log_std_bounds), sampling_mode="icdf",
               inputs={"emb": "emb", "action": "action"},
               outputs={"loc": "loc", "scale": "scale", "log_prob": "log_prob", "entropy": "entropy"},
               **sigma_kwargs)
    return GaussianActionHeadBlock(GaussianActionHeadConfig(**cfg))


def _sigma(head):
    return head._bound_log_std(head.log_std, head._free_log_std_mode()).exp().detach()


def _legacy_state(head, log_std):
    """A clamp-era checkpoint: plain log-sigma in ``log_std`` and no space marker."""
    sd = {k: v.clone() for k, v in head.state_dict().items() if k not in ("_free_log_std_space", "_free_log_std_bounds")}
    sd["log_std"] = torch.as_tensor(log_std, dtype=torch.float32)
    return sd


def test_clamp_era_log_std_keeps_its_sigma_under_tanh_bounds():
    lo, hi = -5.0, -1.2
    head = _head((lo, hi))
    legacy = _legacy_state(head, [-2.0, -4.0, 3.0, -0.5])  # clamp era: the last two sat on the cap
    head.load_state_dict(legacy, strict=True)
    sigma = _sigma(head)
    expected = torch.tensor([-2.0, -4.0, hi - LEGACY_LOG_STD_MARGIN * (hi - lo), hi - LEGACY_LOG_STD_MARGIN * (hi - lo)]).exp()
    assert torch.allclose(sigma, expected, rtol=1e-4)
    assert int(head._free_log_std_space.item()) == 1


def test_new_checkpoint_round_trips_untouched():
    src = _head((-5.0, -0.7))
    dst = _head((-5.0, -0.7), log_std_init=-1.0)
    with torch.no_grad():
        src.log_std.copy_(torch.tensor([0.3, -1.5, 2.0, -3.0]))
    dst.load_state_dict(src.state_dict(), strict=True)
    assert torch.equal(dst.log_std, src.log_std) and torch.allclose(_sigma(dst), _sigma(src))


def test_unbounded_head_loads_legacy_raw_unchanged():
    head = _head((float("-inf"), float("inf")))
    head.load_state_dict(_legacy_state(head, [-2.0, -4.0, 3.0, -0.5]), strict=True)
    assert torch.allclose(_sigma(head), torch.tensor([-2.0, -4.0, 3.0, -0.5]).exp())
    assert int(head._free_log_std_space.item()) == 0


def test_tanh_space_into_unbounded_head_preserves_sigma():
    src = _head((-5.0, -1.2))
    dst = _head((float("-inf"), float("inf")))
    dst.load_state_dict(src.state_dict(), strict=True)
    torch.testing.assert_close(_sigma(src), _sigma(dst))


def test_leader_remap_without_conversion_would_have_shrunk_sigma():
    # The failure this guards: reading clamped log-sigma through tanh. Raw -2.58 under [-5,-1.2]
    # was sigma 0.076 in the clamp era; through tanh it would read exp(-3.1 + 1.9*tanh(-2.58)) = 0.0069.
    lo, hi = -5.0, -1.2
    mid, half = 0.5 * (hi + lo), 0.5 * (hi - lo)
    assert math.exp(mid + half * math.tanh(-2.58)) < 0.01 < math.exp(-2.58)
    head = _head((lo, hi))
    head.load_state_dict(_legacy_state(head, torch.full((A,), -2.58)), strict=True)
    assert torch.allclose(_sigma(head), torch.full((A,), math.exp(-2.58)), rtol=1e-4)


@pytest.mark.parametrize("bounds", [(-5., 1.), (-5., 2.), (-8., .3)])
def test_checkpoint_bounds_change_preserves_effective_sigma(bounds):
    src = _head((-5., .3))
    dst = _head(bounds)
    with torch.no_grad():
        src.log_std.copy_(src._unbound_log_std(torch.tensor([.05, .15, .5, 1.]).log(), "tanh"))
    dst.load_state_dict(src.state_dict())
    torch.testing.assert_close(_sigma(src), _sigma(dst))


def test_unpin_uses_requested_absolute_margin():
    head = _head((-5., 2.))
    with torch.no_grad():
        head.log_std.fill_(30.)
    assert head.unpin_log_std(.05) == A
    torch.testing.assert_close(head._bound_log_std(head.log_std, "tanh"), torch.full((A,), 1.95))


def test_predicted_sigma_parameters_are_not_perturbed():
    from dex_rl.utils.checkpoint import perturb_policy
    cfg = GaussianActionHeadConfig(input_dim=IN, action_dim=A, sigma_mode="predicted_diagonal",
        log_std_init=-2., mean_activation="none", log_std_bounds=(-5., 2.), sampling_mode="icdf",
        inputs={"emb": "emb", "action": "action"},
        outputs={"loc": "loc", "scale": "scale", "log_prob": "log_prob", "entropy": "entropy"})
    head = GaussianActionHeadBlock(cfg)
    policy = torch.nn.ModuleDict({"head": head})
    before = {k: v.clone() for k, v in head.sigma_layer.state_dict().items()}
    result = perturb_policy(policy, {"shrink": .5})
    assert result["skipped"] == 2
    for k, v in head.sigma_layer.state_dict().items():
        torch.testing.assert_close(v, before[k])


def test_load_reports_sigma_clipped_to_destination_bounds():
    source = _head((-5., .3), log_std_init=-.5)
    destination = _head((-5., -1.2))
    with pytest.warns(UserWarning, match="adjusted 4 log-sigma entries"):
        destination.load_state_dict(source.state_dict())


def test_external_sigma_perturbation_is_refused_before_mutation():
    from dex_rl.utils.checkpoint import perturb_policy

    cfg = GaussianActionHeadConfig(
        input_dim=IN, action_dim=A, sigma_mode="external_diagonal", log_std_init=0., mean_activation="none",
        log_std_bounds=(-math.inf, math.inf), sampling_mode="icdf",
        inputs={"emb": "emb", "action": "action", "log_std": "sigma"},
        outputs={"loc": "loc", "scale": "scale", "log_prob": "log_prob", "entropy": "entropy"},
    )
    policy = torch.nn.ModuleDict({"sigma": torch.nn.Embedding(2, A), "head": GaussianActionHeadBlock(cfg)})
    before = {name: value.clone() for name, value in policy.state_dict().items()}
    with pytest.raises(ValueError, match="external_diagonal.*head"):
        perturb_policy(policy, {"shrink": .5, "noise_std": .01})
    for name, value in policy.state_dict().items():
        torch.testing.assert_close(value, before[name])


@pytest.mark.parametrize("bounds", [(-math.inf, math.inf), (-5., 2.)])
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matching_load_preserves_storage_contract(bounds, assign, dtype):
    source, target = _head(bounds).to(dtype), _head(bounds)
    # Non-contiguous shared views must retain their offsets and strides too.
    state = {}
    for name, value in source.state_dict().items():
        backing = torch.empty(value.numel() * 2 + 1, dtype=value.dtype)
        view = backing[1::2].reshape(value.shape)
        view.copy_(value)
        state[name] = view
    destination = target.state_dict()
    target.load_state_dict(state, strict=True, assign=assign)
    for name, actual in target.state_dict().items():
        expected_storage = state[name] if assign else destination[name]
        assert actual.data_ptr() == expected_storage.data_ptr(), name
        assert actual.stride() == expected_storage.stride(), name
        assert actual.dtype == expected_storage.dtype, name
        torch.testing.assert_close(actual, state[name].to(actual.dtype))
    if assign:
        with torch.no_grad():
            state["log_std"].add_(.1)
        torch.testing.assert_close(target.log_std, state["log_std"])


@pytest.mark.parametrize("source_bounds,target_bounds", [
    ((-math.inf, math.inf), (-5., 2.)),
    ((-5., 2.), (-math.inf, math.inf)),
    ((-5., 2.), (-6., 1.)),
])
@pytest.mark.parametrize("assign", [False, True])
def test_conversion_preserves_sigma_without_mutating_checkpoint(source_bounds, target_bounds, assign):
    source, target = _head(source_bounds), _head(target_bounds)
    state = source.state_dict()
    before = {name: value.clone() for name, value in state.items()}
    destination = target.state_dict()
    target.load_state_dict(state, strict=True, assign=assign)
    torch.testing.assert_close(_sigma(target), _sigma(source))
    for name, value in state.items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    if assign:
        assert target.log_std.data_ptr() != state["log_std"].data_ptr()
        assert target.mean_layer.weight.data_ptr() == state["mean_layer.weight"].data_ptr()
    else:
        for name, value in target.state_dict().items():
            assert value.data_ptr() == destination[name].data_ptr()
    # Converted metadata must describe the target, so its next attachment aliases.
    attached = _head(target_bounds)
    converted = target.state_dict()
    attached.load_state_dict(converted, assign=True)
    for name, value in attached.state_dict().items():
        assert value.data_ptr() == converted[name].data_ptr(), name


@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("marker_only", [False, True])
def test_legacy_metadata_migration_remains_attachable(assign, marker_only):
    source, target = _head((-5., 2.)), _head((-5., 2.))
    state = source.state_dict() if marker_only else _legacy_state(source, [-2.] * A)
    state.pop("_free_log_std_bounds", None)
    if marker_only:
        with pytest.warns(UserWarning, match="lacks source bounds|has no source bounds"):
            target.load_state_dict(state, assign=assign)
    else:
        target.load_state_dict(state, assign=assign)
    torch.testing.assert_close(_sigma(target), torch.full((A,), math.exp(-2.)))
    converted = target.state_dict()
    attached = _head((-5., 2.))
    attached.load_state_dict(converted, assign=True)
    for name, value in attached.state_dict().items():
        assert value.data_ptr() == converted[name].data_ptr(), name


def test_only_the_free_vector_carries_the_space_markers():
    """The free head's key set is the mean layer, ``log_std`` and the two markers; fixed and
    predicted heads carry no marker, so their existing checkpoints keep loading strict."""
    markers = {"_free_log_std_space", "_free_log_std_bounds"}
    assert set(_head((-5.0, -0.7)).state_dict()) == {"mean_layer.weight", "mean_layer.bias", "log_std"} | markers
    for mode, kw in (("fixed", {"fixed_sigma": 0.3}), ("predicted_diagonal", {})):
        assert not markers & set(_head((-5.0, -0.7), sigma_mode=mode, **kw).state_dict())
